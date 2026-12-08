/*
 * Stage 6 of mesh_to_flexible_dual_grid_gpu: solve the QEF of every voxel for its dual vertex
 * (the loop at the end of mesh_to_flexible_dual_grid_cpu in src/convert/flexible_dual_grid.cpp).
 *
 *   6.1  solve_unconstrained_kernel   one thread per voxel: the point that minimizes the QEF
 *                                     anywhere in space, and a mark if it falls outside the voxel
 *   6.2  solve_constrained_kernel     one thread per marked voxel: the point with the smallest
 *                                     error on the 6 faces, 12 edges and 8 corners of the voxel
 *
 * The two steps are separate kernels so that every thread of step 6.2 has a voxel to constrain:
 * the threads of a warp run together, and the constrained cases are far more work than the
 * unconstrained solve. flexible_dual_grid_gpu.cu collects the marked voxels in between.
 *
 * The regularization term of the CPU version is already part of what the voxels accumulated
 * (see VOXEL_QEF_SIZE in flexible_dual_grid_gpu.cuh), so the solve does not add it.
 *
 * The CPU version solves with Eigen's colPivHouseholderQr(). The same algorithm
 * (Eigen/src/QR/ColPivHouseholderQR.h, Eigen/src/Householder/Householder.h) is
 * written out here for N x N float matrices, N = 2 or 3.
 *
 * Contents of this file, top to bottom:
 *   the QR decomposition and the solve with it
 *   the QEF of one voxel: its matrix, the error of a point, the two solves
 *   the two kernels and their launchers
 */

#include <cfloat>
#include <cmath>

#include "flexible_dual_grid_gpu.cuh"


// ---------------------------------------------------------------------------
// QR decomposition with column pivoting, as in Eigen
// ---------------------------------------------------------------------------

// QR decomposition with column pivoting: matrix * P = Q * R.
template <int N>
struct ColPivHouseholderQr {
    float qr[N][N];         // R on and above the diagonal, Householder vectors below it
    float h_coeffs[N];      // scaling factor of each Householder transformation
    int permutation[N];     // column permutation P
    int nonzero_pivots;     // number of pivots that are not negligible
};


// Sum of the squares of `count` values (count <= 3), added in Eigen's order.
__forceinline__ __device__ float sum_of_squares(const float* values, int count) {
    if (count == 0) return 0.0f;
    float sum = values[count - 1] * values[count - 1];
    for (int i = count - 2; i >= 0; --i) sum = values[i] * values[i] + sum;
    return sum;
}


// Same as ColPivHouseholderQR::computeInPlace() in Eigen.
template <int N>
__forceinline__ __device__ void col_piv_householder_qr(const float matrix[N][N], ColPivHouseholderQr<N>& out) {
    for (int row = 0; row < N; ++row)
        for (int col = 0; col < N; ++col)
            out.qr[row][col] = matrix[row][col];

    float column[N];
    float col_norms_updated[N], col_norms_direct[N];
    float max_col_norm = 0.0f;
    for (int k = 0; k < N; ++k) {
        for (int row = 0; row < N; ++row) column[row] = out.qr[row][k];
        col_norms_direct[k] = sqrtf(sum_of_squares(column, N));
        col_norms_updated[k] = col_norms_direct[k];
        if (k == 0 || col_norms_updated[k] > max_col_norm) max_col_norm = col_norms_updated[k];
    }

    float threshold_helper = (max_col_norm * FLT_EPSILON) * (max_col_norm * FLT_EPSILON) / float(N);
    float norm_downdate_threshold = sqrtf(FLT_EPSILON);

    out.nonzero_pivots = N;
    int transpositions[N];

    for (int k = 0; k < N; ++k) {
        // first, look up which remaining column has the biggest norm
        int biggest_col_index = k;
        for (int col = k + 1; col < N; ++col)
            if (col_norms_updated[col] > col_norms_updated[biggest_col_index]) biggest_col_index = col;
        float biggest_col_sq_norm = col_norms_updated[biggest_col_index] * col_norms_updated[biggest_col_index];

        // Track the number of meaningful pivots but do not stop the decomposition
        if (out.nonzero_pivots == N && biggest_col_sq_norm < threshold_helper * float(N - k)) out.nonzero_pivots = k;

        // apply the transposition to the columns
        transpositions[k] = biggest_col_index;
        if (k != biggest_col_index) {
            for (int row = 0; row < N; ++row) {
                float swap = out.qr[row][k];
                out.qr[row][k] = out.qr[row][biggest_col_index];
                out.qr[row][biggest_col_index] = swap;
            }
            float swap_updated = col_norms_updated[k];
            col_norms_updated[k] = col_norms_updated[biggest_col_index];
            col_norms_updated[biggest_col_index] = swap_updated;
            float swap_direct = col_norms_direct[k];
            col_norms_direct[k] = col_norms_direct[biggest_col_index];
            col_norms_direct[biggest_col_index] = swap_direct;
        }

        // generate the householder vector, store it below the diagonal
        // (MatrixBase::makeHouseholder in Eigen)
        int tail_size = N - k - 1;
        for (int i = 0; i < tail_size; ++i) column[i] = out.qr[k + 1 + i][k];
        float tail_sq_norm = sum_of_squares(column, tail_size);
        float c0 = out.qr[k][k];
        float tau, beta;
        if (tail_sq_norm <= FLT_MIN) {
            tau = 0.0f;
            beta = c0;
            for (int row = k + 1; row < N; ++row) out.qr[row][k] = 0.0f;
        } else {
            beta = sqrtf(c0 * c0 + tail_sq_norm);
            if (c0 >= 0.0f) beta = -beta;
            for (int row = k + 1; row < N; ++row) out.qr[row][k] = out.qr[row][k] / (c0 - beta);
            tau = (beta - c0) / beta;
        }
        out.h_coeffs[k] = tau;

        // apply the householder transformation to the diagonal coefficient
        out.qr[k][k] = beta;

        // apply the householder transformation to the columns on the right
        // (MatrixBase::applyHouseholderOnTheLeft in Eigen)
        if (tail_size > 0 && tau != 0.0f) {
            for (int col = k + 1; col < N; ++col) {
                float tmp = 0.0f;
                for (int row = N - 1; row > k; --row) {
                    float term = out.qr[row][k] * out.qr[row][col];
                    tmp = (row == N - 1) ? term : term + tmp;
                }
                tmp += out.qr[k][col];
                out.qr[k][col] -= tau * tmp;
                for (int row = k + 1; row < N; ++row) out.qr[row][col] -= tau * out.qr[row][k] * tmp;
            }
        }

        // update our table of norms of the columns
        for (int col = k + 1; col < N; ++col) {
            if (col_norms_updated[col] != 0.0f) {
                float temp = fabsf(out.qr[k][col]) / col_norms_updated[col];
                temp = (1.0f + temp) * (1.0f - temp);
                temp = temp < 0.0f ? 0.0f : temp;
                float ratio = col_norms_updated[col] / col_norms_direct[col];
                float temp2 = temp * (ratio * ratio);
                if (temp2 <= norm_downdate_threshold) {
                    // The updated norm has become too inaccurate so re-compute the column norm directly.
                    for (int i = 0; i < tail_size; ++i) column[i] = out.qr[k + 1 + i][col];
                    col_norms_direct[col] = sqrtf(sum_of_squares(column, tail_size));
                    col_norms_updated[col] = col_norms_direct[col];
                } else {
                    col_norms_updated[col] *= sqrtf(temp);
                }
            }
        }
    }

    for (int k = 0; k < N; ++k) out.permutation[k] = k;
    for (int k = 0; k < N; ++k) {
        int swap = out.permutation[k];
        out.permutation[k] = out.permutation[transpositions[k]];
        out.permutation[transpositions[k]] = swap;
    }
}


// Same as ColPivHouseholderQR::_solve_impl() in Eigen: solves matrix * x = rhs.
template <int N>
__forceinline__ __device__ void col_piv_householder_qr_solve(
    const ColPivHouseholderQr<N>& decomposition,
    const float rhs[N],
    float x[N]
) {
    const int nonzero_pivots = decomposition.nonzero_pivots;
    if (nonzero_pivots == 0) {
        for (int i = 0; i < N; ++i) x[i] = 0.0f;
        return;
    }

    float c[N];
    for (int i = 0; i < N; ++i) c[i] = rhs[i];

    // c = Q^T * c
    for (int k = 0; k < nonzero_pivots; ++k) {
        float tau = decomposition.h_coeffs[k];
        if (N - k == 1) {
            c[k] *= 1.0f - tau;
        } else if (tau != 0.0f) {
            float tmp = 0.0f;
            for (int row = N - 1; row > k; --row) {
                float term = decomposition.qr[row][k] * c[row];
                tmp = (row == N - 1) ? term : term + tmp;
            }
            tmp += c[k];
            c[k] -= tau * tmp;
            for (int row = k + 1; row < N; ++row) c[row] -= tau * decomposition.qr[row][k] * tmp;
        }
    }

    // Solve R * y = c on the top left nonzero_pivots x nonzero_pivots block (back substitution)
    // Like Eigen, an entry that is exactly zero is left untouched.
    for (int i = nonzero_pivots - 1; i >= 0; --i) {
        if (c[i] != 0.0f) {
            c[i] /= decomposition.qr[i][i];
            for (int row = 0; row < i; ++row) c[row] -= c[i] * decomposition.qr[row][i];
        }
    }

    for (int i = 0; i < nonzero_pivots; ++i) x[decomposition.permutation[i]] = c[i];
    for (int i = nonzero_pivots; i < N; ++i) x[decomposition.permutation[i]] = 0.0f;
}


// ---------------------------------------------------------------------------
// The QEF of one voxel
// ---------------------------------------------------------------------------

// The full symmetric 4x4 QEF matrix of one voxel from the VOXEL_QEF_SIZE entries accumulated on it.
// The constant entry (3,3) is not accumulated and counts as 0: it would add the same amount to
// the error of every candidate point, so it does not change which point has the smallest error.
__forceinline__ __device__ void build_voxel_qef(const float voxel_qef[VOXEL_QEF_SIZE], float Q[4][4]) {
    int entry = 0;
    for (int row = 0; row < 3; ++row) {
        for (int col = row; col < 4; ++col) {
            Q[row][col] = voxel_qef[entry++];
            Q[col][row] = Q[row][col];
        }
    }
    Q[3][3] = 0.0f;
}


__forceinline__ __device__ void voxel_corners(
    const int coord[3],
    const GridParams& grid,
    float min_corner[3],
    float max_corner[3]
) {
    for (int axis = 0; axis < 3; ++axis) {
        min_corner[axis] = coord[axis] * grid.voxel_size[axis];
        max_corner[axis] = (coord[axis] + 1) * grid.voxel_size[axis];
    }
}


__forceinline__ __device__ bool inside_voxel(const float v[3], const float min_corner[3], const float max_corner[3]) {
    return v[0] >= min_corner[0] && v[0] <= max_corner[0] &&
           v[1] >= min_corner[1] && v[1] <= max_corner[1] &&
           v[2] >= min_corner[2] && v[2] <= max_corner[2];
}


// Error of the point p = (x, y, z, 1) under the QEF matrix Q: p^T * Q * p
// Eigen adds four floats as (a0 + a2) + (a1 + a3) here (measured bit by bit against Eigen).
__forceinline__ __device__ float qef_error(const float Q[4][4], const float p[4]) {
    float p_times_Q[4];
    for (int col = 0; col < 4; ++col)
        p_times_Q[col] = (p[0] * Q[0][col] + p[2] * Q[2][col]) + (p[1] * Q[1][col] + p[3] * Q[3][col]);
    return (p_times_Q[0] * p[0] + p_times_Q[2] * p[2]) + (p_times_Q[1] * p[1] + p_times_Q[3] * p[3]);
}


// Keeps the candidate point p if its error is smaller than the best error so far.
__forceinline__ __device__ void keep_if_better(const float Q[4][4], const float p[4], float& best, float v_new[3]) {
    float err = qef_error(Q, p);
    if (err < best) {
        best = err;
        v_new[0] = p[0]; v_new[1] = p[1]; v_new[2] = p[2];
    }
}


// Solve unconstrained: the point that minimizes the QEF anywhere in space.
__forceinline__ __device__ void solve_unconstrained_qef(const float Q[4][4], float v_new[3]) {
    float A[3][3], b[3];
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) A[row][col] = Q[row][col];
        b[row] = -Q[row][3];
    }
    ColPivHouseholderQr<3> A_decomposition;
    col_piv_householder_qr(A, A_decomposition);
    col_piv_householder_qr_solve(A_decomposition, b, v_new);
}


// Solve constrained: the point with the smallest error on the 6 faces, 12 edges and
// 8 corners of the voxel. v_new holds the unconstrained solution on entry and keeps
// it if no constrained case is accepted. The cases are tried in the order of the CPU
// version, and a later case replaces an earlier one only if its error is strictly smaller.
__forceinline__ __device__ void solve_constrained_qef(
    const float Q[4][4],
    const float min_corner[3],
    const float max_corner[3],
    float v_new[3]
) {
    // Starting enumeration of constraints
    float best = INFINITY;

    // Solve single-constraint: one coordinate is fixed on a face of the voxel
    for (int fixed_axis = 0; fixed_axis < 3; ++fixed_axis) {
        int ax1 = (fixed_axis + 1) % 3;
        int ax2 = (fixed_axis + 2) % 3;

        float A2[2][2] = {
            {Q[ax1][ax1], Q[ax1][ax2]},
            {Q[ax2][ax1], Q[ax2][ax2]}
        };
        float B[2][2] = {
            {Q[ax1][fixed_axis], Q[ax1][3]},
            {Q[ax2][fixed_axis], Q[ax2][3]}
        };
        ColPivHouseholderQr<2> A2_decomposition;
        col_piv_householder_qr(A2, A2_decomposition);

        // lower bound first, then upper bound
        for (int bound = 0; bound < 2; ++bound) {
            float fixed_value = (bound == 0) ? min_corner[fixed_axis] : max_corner[fixed_axis];
            float b2[2], x[2];
            for (int row = 0; row < 2; ++row) b2[row] = -B[row][0] * fixed_value + -B[row][1] * 1.0f;
            col_piv_householder_qr_solve(A2_decomposition, b2, x);
            if (
                x[0] >= min_corner[ax1] && x[0] <= max_corner[ax1] &&
                x[1] >= min_corner[ax2] && x[1] <= max_corner[ax2]
            ) {
                float p[4];
                p[fixed_axis] = fixed_value;
                p[ax1] = x[0];
                p[ax2] = x[1];
                p[3] = 1.0f;
                keep_if_better(Q, p, best, v_new);
            }
        }
    }

    // Solve two-constraint: two coordinates are fixed on an edge of the voxel
    for (int free_axis = 0; free_axis < 3; ++free_axis) {
        int ax1 = (free_axis + 1) % 3;
        int ax2 = (free_axis + 2) % 3;

        float a = Q[free_axis][free_axis];
        float b3[3] = {Q[free_axis][ax1], Q[free_axis][ax2], Q[free_axis][3]};

        // lower-lower, lower-upper, upper-lower, upper-upper
        for (int bound1 = 0; bound1 < 2; ++bound1) {
            for (int bound2 = 0; bound2 < 2; ++bound2) {
                float value1 = (bound1 == 0) ? min_corner[ax1] : max_corner[ax1];
                float value2 = (bound2 == 0) ? min_corner[ax2] : max_corner[ax2];
                float q[3] = {value1, value2, 1.0f};
                float x = -(dot3(b3, q)) / a;
                if (x >= min_corner[free_axis] && x <= max_corner[free_axis]) {
                    float p[4];
                    p[free_axis] = x;
                    p[ax1] = value1;
                    p[ax2] = value2;
                    p[3] = 1.0f;
                    keep_if_better(Q, p, best, v_new);
                }
            }
        }
    }

    // Solve three-constraint: the corners of the voxel
    for (int x_constraint = 0; x_constraint < 2; ++x_constraint) {
        for (int y_constraint = 0; y_constraint < 2; ++y_constraint) {
            for (int z_constraint = 0; z_constraint < 2; ++z_constraint) {
                float p[4];
                p[0] = x_constraint ? min_corner[0] : max_corner[0];
                p[1] = y_constraint ? min_corner[1] : max_corner[1];
                p[2] = z_constraint ? min_corner[2] : max_corner[2];
                p[3] = 1.0f;
                keep_if_better(Q, p, best, v_new);
            }
        }
    }
}


// ---------------------------------------------------------------------------
// Step 6.1: unconstrained solve of every voxel
// ---------------------------------------------------------------------------

// A solution with a NaN coordinate fails every comparison of inside_voxel, so it is marked as well.
static __global__ void solve_unconstrained_kernel(
    const long long num_voxels,
    const GridParams grid,
    const int* __restrict__ coords,
    const float* __restrict__ voxel_qefs,
    float* __restrict__ dual_vertices,
    bool* __restrict__ outside
) {
    const long long voxel = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (voxel >= num_voxels) return;

    float Q[4][4], min_corner[3], max_corner[3], v_new[3];
    build_voxel_qef(&voxel_qefs[voxel * VOXEL_QEF_SIZE], Q);
    voxel_corners(&coords[voxel * 3], grid, min_corner, max_corner);
    solve_unconstrained_qef(Q, v_new);

    for (int axis = 0; axis < 3; ++axis) dual_vertices[voxel * 3 + axis] = v_new[axis];
    outside[voxel] = !inside_voxel(v_new, min_corner, max_corner);
}


void launch_solve_unconstrained(
    cudaStream_t stream, long long num_voxels, GridParams grid, const int* coords, const float* voxel_qefs,
    float* dual_vertices, bool* outside
) {
    solve_unconstrained_kernel<<<(num_voxels + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        num_voxels, grid, coords, voxel_qefs, dual_vertices, outside
    );
}


// ---------------------------------------------------------------------------
// Step 6.2: constrained solve of the marked voxels
// ---------------------------------------------------------------------------

static __global__ void solve_constrained_kernel(
    const long long* __restrict__ outside_voxels,
    const long long num_outside,
    const GridParams grid,
    const int* __restrict__ coords,
    const float* __restrict__ voxel_qefs,
    float* __restrict__ dual_vertices
) {
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_outside) return;
    const long long voxel = outside_voxels[index];

    float Q[4][4], min_corner[3], max_corner[3], v_new[3];
    build_voxel_qef(&voxel_qefs[voxel * VOXEL_QEF_SIZE], Q);
    voxel_corners(&coords[voxel * 3], grid, min_corner, max_corner);
    // The unconstrained solution of step 6.1 stays if no constrained case is accepted
    for (int axis = 0; axis < 3; ++axis) v_new[axis] = dual_vertices[voxel * 3 + axis];
    solve_constrained_qef(Q, min_corner, max_corner, v_new);

    for (int axis = 0; axis < 3; ++axis) dual_vertices[voxel * 3 + axis] = v_new[axis];
}


void launch_solve_constrained(
    cudaStream_t stream, const long long* outside_voxels, long long num_outside, GridParams grid,
    const int* coords, const float* voxel_qefs, float* dual_vertices
) {
    solve_constrained_kernel<<<(num_outside + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        outside_voxels, num_outside, grid, coords, voxel_qefs, dual_vertices
    );
}
