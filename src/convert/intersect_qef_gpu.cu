/*
 * GPU version of mesh_to_flexible_dual_grid_cpu (src/convert/flexible_dual_grid.cpp):
 * stages 1 to 3, which do the work of intersect_qef of the CPU version.
 *
 * Stage 1 finds every intersection of a grid line with a triangle exactly once and stores it
 * as a 16-byte record. The work is cut into pieces of bounded size:
 *   1.1  count_scan_rows_kernel, write_scan_rows_kernel
 *        list the scan rows of every (triangle, scan direction)
 *   1.2  count_row_points_kernel, write_segments_kernel
 *        count the grid points of every scan row, cut the rows into segments of at most 16 grid points
 *   1.3  scan_segments_kernel
 *        one thread per segment computes the intersection at each of its grid points
 * Stage 2 groups the records by brick (8 x 8 x 8 voxels):
 *        count_brick_records_kernel, list_bricks_kernel, fill_brick_records_kernel
 * Stage 3 handles one brick per thread block:
 *   3.1  mark_brick_voxels_kernel    marks the voxels of the brick that have content
 *   3.3  accumulate_bricks_kernel    accumulates in shared memory what the CPU version accumulates
 *                                    per voxel, then writes the voxels of the brick to the result
 *   (Step 3.2, the prefix sum that gives every voxel its row in the result, is done by the caller.)
 *
 * The scan uses the formulas of the CPU version. A quantity is first computed in single precision
 * together with a bound on its error. The single-precision result is used only when the bound proves
 * that it leads to the same grid point or voxel index as the double-precision formula of the CPU
 * version and, for the depth of an intersection, that it is within DEPTH_TOLERANCE of the depth of
 * the CPU version. Otherwise the double-precision formula of the CPU version is evaluated.
 * The proofs are next to the functions.
 */

#include "flexible_dual_grid_gpu.cuh"


// ---------------------------------------------------------------------------
// Scan geometry
//
// Notation used in the proofs below:
//   u   = 2^-24, the largest relative rounding error of one single-precision operation
//   eps = 2^-53, the same for double precision
//   "x_cpu" is the double-precision number the CPU version computes for a quantity.
// A single-precision result is used only if it is proven to give the same integer
// (grid point or voxel index) as x_cpu; otherwise the formula of the CPU version is
// evaluated in double precision, so the integer is the one of the CPU version in every case.
//
// Axes: ax2 is the scan direction, ax0 = (ax2 + 1) % 3 runs along a scan row and
// ax1 = (ax2 + 2) % 3 across the rows. A vertex is handled as (x, y, z) = its coordinates
// along (ax0, ax1, ax2).
// ---------------------------------------------------------------------------

constexpr float FLOAT_ROUNDING = 5.96046448e-8f;        // u = 2^-24


__forceinline__ __device__ int clamp_to_grid(int value, int low, int high) {
    return (value < low) ? low : (high < value) ? high : value;
}


// int(coordinate / voxel_size) as the CPU version computes it in double precision.
// With try_single_precision the division is done in single precision. If that quotient is not
// a whole number, truncating it gives the same result as truncating the double quotient.
//
// Proof. Both quotients are the exact quotient q rounded to the nearest representable
// number, single (q_f) or double (q_d). Rounding never moves a number across a whole
// number, because whole numbers below 2^24 are representable in both formats: if
// n <= q < n + 1 then n <= q_f <= n + 1 and n <= q_d <= n + 1. So if q_f is not a whole
// number, then n < q_f < n + 1, hence q is not a whole number either and lies strictly
// between n and n + 1, where q_d can at most reach n + 1. q_d = n + 1 would need q within
// eps of n + 1, but then q_f, which is rounded 2^29 times more coarsely, would be n + 1 too.
// So n <= q_d < n + 1 and both truncate to n. (For negative q the same holds mirrored.)
// A single-precision number of 2^24 or more is a whole number, so such a quotient goes to
// double precision. The proof uses only that both divisions round to nearest, so it needs no
// limit on the coordinate or on the voxel size as long as the quotient is inside the range of
// int (outside it the conversion to int is not defined in the CPU version either).
__forceinline__ __device__ int cell_of(float coordinate, float voxel_size, bool try_single_precision) {
    if (try_single_precision) {
        float quotient = coordinate / voxel_size;
        int cell = int(quotient);
        if (quotient != float(cell)) return cell;
    }
    return int(double(coordinate) / double(voxel_size));
}


// The three vertices of a triangle as (x, y, z) = (ax0, ax1, ax2), sorted by y.
// std::sort on three elements is an insertion sort; the same insertion sort is
// written out here so that ties keep the same order as in the CPU version.
__forceinline__ __device__ void load_sorted_triangle(
    const float* vertices, const int* faces, long long triangle, int ax2, float t[3][3]
) {
    int ax0 = (ax2 + 1) % 3;
    int ax1 = (ax2 + 2) % 3;
    for (int corner = 0; corner < 3; ++corner) {
        const float* vertex = &vertices[faces[triangle * 3 + corner] * 3];
        float point[3] = {vertex[ax0], vertex[ax1], vertex[ax2]};
        int j = corner;
        while (j > 0 && point[1] < t[j - 1][1]) {
            for (int axis = 0; axis < 3; ++axis) t[j][axis] = t[j - 1][axis];
            --j;
        }
        for (int axis = 0; axis < 3; ++axis) t[j][axis] = point[axis];
    }
}


// Scan row of the middle vertex (y is its coordinate across the rows): clamp(int(y / voxel_size)).
// The rows before it belong to the upper half of the triangle, whose rows run between the edges
// t0 - t1 and t0 - t2; the other rows belong to the lower half, between the edges t2 - t1 and t2 - t0.
__forceinline__ __device__ int middle_row(float y, const GridParams& grid, int ax1, bool try_single_precision) {
    return clamp_to_grid(cell_of(y, grid.voxel_size[ax1], try_single_precision), grid.grid_min[ax1], grid.grid_max[ax1] - 1);
}


// ---------------------------------------------------------------------------
// The double-precision formulas of the CPU version
// ---------------------------------------------------------------------------

// Same as lerp() in the CPU version, for double.
__forceinline__ __device__ double lerp_double(double a, double b, double t, double value_a, double value_b) {
    if (a == b) return value_a; // Avoid divide by zero
    double alpha = (t - a) / (b - a);
    return (1 - alpha) * value_a + alpha * value_b;
}


// The two ends of a scan row (t3 and t4 in the CPU version), ordered by x as the CPU version orders them.
struct RowEnds {
    double x_low, z_low, x_high, z_high;
};


// Ends of the scan row at height y. t: vertices sorted by y, as (x, y, z).
// (apex, side_1, side_2) are (t0, t1, t2) for the upper half of the triangle and (t2, t1, t0) for the lower half.
__forceinline__ __device__ void row_ends_double(const float t[3][3], bool upper_half, float y_float, RowEnds& ends) {
    const float* apex = upper_half ? t[0] : t[2];
    const float* side_1 = t[1];
    const float* side_2 = upper_half ? t[2] : t[0];
    double y = y_float;
    double x3 = lerp_double(apex[1], side_1[1], y, apex[0], side_1[0]);
    double z3 = lerp_double(apex[1], side_1[1], y, apex[2], side_1[2]);
    double x4 = lerp_double(apex[1], side_2[1], y, apex[0], side_2[0]);
    double z4 = lerp_double(apex[1], side_2[1], y, apex[2], side_2[2]);
    if (x3 > x4) {
        ends.x_low = x4; ends.z_low = z4; ends.x_high = x3; ends.z_high = z3;
    } else {
        ends.x_low = x3; ends.z_low = z3; ends.x_high = x4; ends.z_high = z4;
    }
}


// Depth and voxel index of the intersection at grid point `point` of a row.
__forceinline__ __device__ void intersection_depth_double(
    const RowEnds& ends, int point, const GridParams& grid, int ax0, int ax2, float& depth, int& depth_voxel
) {
    // int * float is a float product in the CPU version, widened to double afterwards
    double x = (point + 1) * grid.voxel_size[ax0];
    double z = lerp_double(ends.x_low, ends.x_high, x, ends.z_low, ends.z_high);
    depth_voxel = int(z / grid.voxel_size[ax2]);
    depth = float(z);
}


// ---------------------------------------------------------------------------
// Input range of the single-precision scan, and what happens outside it.
//
// The proofs below hold for:
//   - voxel sizes between 2^-20 and 2^20 and grid indices between -2^22 and 2^22. The caller checks
//     this once per call and passes the answer as try_single_precision; if it does not hold, every
//     row and every depth is computed in double precision.
//   - coordinates whose magnitudes add up to less than 1e12 for the numbers that enter one triangle
//     edge (edge_in_range) or one triangle (plane_row_in_range). This is tested for every row; NaN
//     and infinity fail the test. If it does not hold, the row is computed in double precision.
// Inside this range:
//   - Overflow. Every intermediate number is a sum or a product of at most three numbers below 1e12
//     and factors below 2^21, far below the largest single-precision number (3.4e38). If a number
//     nevertheless is infinite or not a number, every comparison with it is false, and all acceptance
//     tests are written so that a false comparison means "not certain": double precision is used.
//   - Underflow. An operation whose result is smaller than 2^-126 can be off by 2^-149 instead of by
//     the relative u the proofs use. Such an error is multiplied by at most 2e12 on its way into a
//     coordinate (the difference of two coordinates), so it stays below 1e-32 per operation. Every
//     error bound has the constant SCAN_ABSOLUTE_ERROR = 1e-30 added, which covers all of them.
//   - A result is accepted only if the cell is the same at both ends of [q - margin, q + margin]
//     (certified_cell, single_cell). If the bound cannot guarantee the cell, double precision is used.
// ---------------------------------------------------------------------------
constexpr float SCAN_MAX_MAGNITUDE = 1.0e12f;
constexpr float SCAN_ABSOLUTE_ERROR = 1.0e-30f;

// True if the numbers that enter the edge apex -> side at height y are inside the supported range.
__forceinline__ __device__ bool edge_in_range(const float apex[3], const float side[3], float y) {
    float magnitude = fabsf(apex[0]) + fabsf(side[0]) + fabsf(apex[1]) + fabsf(side[1]) + fabsf(y);
    magnitude += fabsf(apex[2]) + fabsf(side[2]);
    return magnitude < SCAN_MAX_MAGNITUDE;      // false for NaN and infinity
}


// ===========================================================================
// Grid points of a scan row in single precision
//
// The x of both row ends is the lerp of the CPU version, evaluated as it is written, in single
// precision. Proof of the bounds:
// (1) lerp_float. Let alpha* be the exact parameter and v* = (1 - alpha*) va + alpha* vb. With
//     |alpha| <= 1.01: alpha has 3 roundings (two subtractions and the division), which moves the
//     value by 3.03u (|va| + |vb|); 1 - alpha, the two products and the sum are rounded once each,
//     3.03u (|va| + |vb|) more. The CPU version does the same operations in double precision: it is
//     within 6.1 eps (|va| + |vb|) of v*. Together less than 6.2u (|va| + |vb|); LERP_ERROR is 8u.
//     1e-30 is added for underflow (see above).
// (2) certified_cell. q = fl(value / voxel_size) is within u |q| of the exact quotient of value,
//     the quotient of the CPU version within error / voxel_size + eps |q| of that. The margin adds
//     3u |q| for the rounding of the margin itself and of q - margin, q + margin. So the quotient of
//     the CPU version lies between q - margin and q + margin as computed, and if both truncate to
//     the same cell, that is the cell of the CPU version (int() never decreases when its argument
//     increases).
// (3) The row. The CPU version computes the two ends x3 and x4, swaps them if x3 > x4, and takes
//         line_start = g(smaller), line_end = g(larger),   g(x) = clamp(int(x / voxel_size)).
//     g never decreases when x increases (the voxel size is positive inside the input range), so
//     g(smaller) <= g(larger), which means
//         line_start = min(g(x3), g(x4)),  line_end = max(g(x3), g(x4))
//     whichever end is the smaller one. So the two cells are enough: which end is the left one does
//     not have to be known.
// Outside the input range (edge_in_range, NaN, infinity, quotients beyond 1e9) the row goes to double.
// ===========================================================================

// |single-precision lerp - double-precision lerp| <= LERP_ERROR * (|value_a| + |value_b|)
// when the interpolation parameter lies in [-0.01, 1.01]. Derived: 6.2 roundings; 8 are allowed.
constexpr float LERP_ERROR = 8.0f * FLOAT_ROUNDING;


// lerp() in single precision, with a bound on its distance to the double-precision result.
// The bound is infinite if the interpolation parameter is outside [-0.01, 1.01] (possible for rows
// of negative coordinates, where int() rounds towards zero), because the bound was derived for
// that range only.
__forceinline__ __device__ void lerp_float(
    float a, float b, float t, float value_a, float value_b, float& value, float& error
) {
    if (a == b) { value = value_a; error = 0.0f; return; }
    float alpha = (t - a) / (b - a);
    value = (1 - alpha) * value_a + alpha * value_b;
    const bool covered = alpha >= -0.01f && alpha <= 1.01f;     // false for NaN
    error = covered ? LERP_ERROR * (fabsf(value_a) + fabsf(value_b)) + SCAN_ABSOLUTE_ERROR : INFINITY;
}


// int(value / voxel_size) for a single-precision value known up to `error`.
// Returns false when the bound cannot prove which cell the double-precision value falls into.
__forceinline__ __device__ bool certified_cell(float value, float error, float voxel_size, int& cell) {
    float quotient = value / voxel_size;
    float margin = 1.01f * (error / voxel_size) + 4.0f * FLOAT_ROUNDING * fabsf(quotient);
    // int() of a float is only defined inside the range of int; NaN and infinity fail both comparisons
    if (!(fabsf(quotient) < 1.0e9f) || !(margin < 1.0e9f)) return false;
    cell = int(quotient);
    return int(quotient - margin) == cell && int(quotient + margin) == cell;
}


// The cells int(x / voxel_size) of the two ends of the scan row at height y, the smaller one first.
// t and upper_half as for row_ends_double. Returns false if single precision cannot prove both cells.
__forceinline__ __device__ bool row_ends_float(
    const float t[3][3], bool upper_half, float y, float voxel_size, int& first_cell, int& last_cell
) {
    const float* apex = upper_half ? t[0] : t[2];
    const float* side_1 = t[1];
    const float* side_2 = upper_half ? t[2] : t[0];
    if (!edge_in_range(apex, side_1, y) || !edge_in_range(apex, side_2, y)) return false;
    float x3, x4, x3_error, x4_error;
    lerp_float(apex[1], side_1[1], y, apex[0], side_1[0], x3, x3_error);
    lerp_float(apex[1], side_2[1], y, apex[0], side_2[0], x4, x4_error);
    int cell_3, cell_4;
    if (!certified_cell(x3, x3_error, voxel_size, cell_3)) return false;
    if (!certified_cell(x4, x4_error, voxel_size, cell_4)) return false;
    first_cell = min(cell_3, cell_4);
    last_cell = max(cell_3, cell_4);
    return true;
}


// ===========================================================================
// Accuracy a single-precision depth must have
//
// The voxel index of an intersection decides which voxels it is added to, so it has to be the one
// of the CPU version. The depth itself is only added up, in one place: an intersection with scan
// direction a adds
//     q - w * depth        (q: entry (a,3) of the QEF of its triangle, w: regularization weight)
// to the linear entry (a,3) of each of its 4 voxels (accumulate_bricks_kernel). Its other two
// coordinates are grid coordinates, the same numbers as in the CPU version. So of the 9 numbers of
// a voxel, the 3 diagonal and the 3 off-diagonal entries do not depend on any depth, and the linear
// entry (a,3) depends only on the depths of the intersections with scan direction a.
//
// 1. How far an accepted depth is from the depth the CPU version adds. With u = 2^-24, a
//    single-precision depth d is used only if its bound proves
//        |d - z| <= DEPTH_TOLERANCE * |d| = 2u |d|,
//    z being the double-precision depth of the CPU version. The CPU version adds f = float(z),
//    |f - z| <= u |z|. Together: |d - f| <= 3.01u |f|. A depth whose bound is larger is computed
//    in double precision with the formulas of the CPU version and is f itself.
//
// 2. The error standard. For a voxel with K intersections, the accumulated entry (i,j) is held
//    against E_ij, the same entry computed from what the CPU version accumulates (its sum of QEFs,
//    its sum and its count of intersection points):
//        |accumulated - E_ij| <= 4 (K + 2) u * (D_i + D_j) / 2
//        D_0, D_1, D_2 = E_00, E_11, E_22
//        D_3 = (sum of the entries (3,3) of the QEFs added) + w * (sum of all 3 coordinates of the K points)
//    The standard is stated for a mesh inside the unit cube: every coordinate is in [0, 1].
//
// 3. What the accepted depths cost. Replacing every f by the accepted d moves the exact sum of the
//    entry (a,3) by w * (sum of d - f over the intersections with scan direction a), at most
//        3.01u * w * (sum of those f)  <=  3.01u * D_3  <=  6.02u * (D_a + D_3) / 2.
//    First step: point 1. Second step: those f are among the coordinates summed in D_3, no
//    coordinate is negative, and an entry (3,3) is a square. Third step: D_a >= 0. (D_3 is built
//    from single-precision sums of non-negative terms, which can fall short of the exact sums by a
//    factor 1 - K u; 3.01 in place of 3 covers that up to K = 50000.) The other 6 entries do not move.
//    So accepting single-precision depths uses at most 6.02 of the 4K + 8 units of u (D_i + D_j) / 2
//    the standard allows: 6.02 of 12 for K = 1, a smaller share for more intersections.
//
// 4. The whole difference. Besides the depths, the two sides differ only by rounding: the same n
//    terms are added in another order, n = K + the triangles of the face term + the boundary edges
//    added to the voxel. Adding n single-precision numbers in any order is off by at most
//    (n - 1) u S, S being the sum of their absolute values, on each side, and a term carries at most
//    2 roundings of its own on each side: (2n + 2) u S, to first order in u. With coordinates in
//    [0, 1], S <= (D_i + D_j) / 2 for every entry: every QEF added is positive semi-definite, so
//    |q_ij| <= (q_ii + q_jj) / 2, and w * coordinate <= (w + w * (sum of the 3 coordinates)) / 2.
//    With point 3:
//        |accumulated - E_ij| <= (2n + 8.02) u * (D_i + D_j) / 2.
//    This is inside the standard if 2n + 8.02 <= 4K + 8: for every voxel that gets fewer face and
//    boundary terms than intersections (1.98 units are then left for the terms of second order in u).
//    For the other voxels this worst-case bound is above the standard. What is missing there is a
//    bound for the rounding of n additions that grows with K only, and there is none: the rounding
//    grows with n. It is the same when every depth is computed in double precision, so it is not a
//    matter of DEPTH_TOLERANCE; for those voxels the standard is a threshold that is measured.
// ===========================================================================
constexpr float DEPTH_TOLERANCE = 2.0f * FLOAT_ROUNDING;


// ===========================================================================
// Depth from the plane of the triangle
//
// For the grid point (x, y) of a scan row the CPU version computes in double precision, with t3 and
// t4 the two ends of the row (each a lerp along a triangle edge):
//     beta = (x - x3) / (x4 - x3);     z_cpu = (1 - beta) * z3 + beta * z4
// In exact arithmetic t3, t4 and every point on the line through them lie in the plane of the
// triangle. So the exact value of the CPU formula is the height of that plane over (x, y):
//     z* = z0 + A (x - x0) + B (y - y0)
// with t0 = (x0, y0, z0) a vertex and A, B the slopes of the plane. Two things follow:
//   - The scan does not need the row ends at all: one division per segment (for A and B), then one
//     product and one sum per grid point.
//   - The errors are relative to the size of the triangle, not to the size of its coordinates: x - x0
//     and y - y0 are differences of nearby numbers.
// z_cpu differs from z* by the rounding errors of the CPU version: |z_cpu - z*| <= E_cpu, derived
// below operation by operation. The plane is evaluated with pairs of single-precision numbers, with
// a bound E on its own error. The depth d is used if E + E_cpu <= DEPTH_TOLERANCE |d| and single_cell
// proves the voxel index.
// Why pairs: rounding the result to the one single-precision number that is stored already takes up
// to u |d| of the 2u |d| that DEPTH_TOLERANCE allows, so the plane itself has to be evaluated far more
// accurately than single-precision operations can.
//
// Conditions (each one is tested; NaN and infinity fail them; a row that fails goes to double):
//  (c1) Input range: the magnitudes of the 9 coordinates and of y add up to less than 1e12, and the
//       grid is inside the range the caller checks (try_single_precision).
//  (c2) y lies between the two vertices of both edges the CPU version uses for the row, and the two
//       vertices of an edge differ in y. A comparison of input numbers, so it is exact. Then the
//       interpolation parameters alpha* of both edges are in [0, 1]. (For negative coordinates the
//       CPU version can extrapolate beyond an edge; such rows go to double.)
//  (c3) The row is at least 2^-14 X long. Its exact length is S* = |y - y_apex| |nz*| / (|d1| |d2|),
//       d1 and d2 being the y differences of the two edges; tested as
//       |nz| |y - y_apex| >= 2^-13 X |d1 d2|, the factor 2 covers the rounding of both sides.
//  (c4) The triangle is not on edge as seen along the scan direction: |nz| > 4096 E_nz and
//       |nz| > 2^-60.
//  (c5) |x| <= 2 X for the grid point.
// X is the sum of |x| over the three vertices, Z the sum of |z|.
//
// E_cpu, along the operations of the CPU version (eps = 2^-53; every operation is rounded once).
//  (1) One end, lerp along an edge from a to b. alpha = (y - ya) / (yb - ya): two subtractions and one
//      division, so alpha_cpu = alpha* (1 + 3.01 eps) and 0 <= alpha_cpu <= 1 + 3.01 eps by (c2).
//      v_cpu = fl(fl(fl(1 - alpha) va) + fl(alpha vb)): replacing alpha* by alpha_cpu moves the value by
//      3.01 eps |alpha*| |vb - va|; 1 - alpha, the two products and the sum add eps each. Together
//          |v_cpu - v*| <= 6.1 eps (|va| + |vb|),   at most 7 eps X for x and 7 eps Z for z.
//      The exact ends are convex combinations of two vertices: |z_end*| <= Z, |x_end*| <= X.
//  (2) beta. n' = x - x_low_cpu and S' = x_high_cpu - x_low_cpu are within 7 eps X and 14 eps X of
//      the exact n*, S*. By (c3) S' = S* (1 + 2^-34) and by (c5) |n*| <= 3 X, so |beta*| <= 3 * 2^14
//      and |beta_cpu| < M = 2^16. The CPU version rounds n', S' and their quotient:
//          |beta_cpu - beta*| <= (7 + 14 |beta*|) eps X / S' + 3.01 eps |n' / S'|.
//  (3) z_cpu = fl(fl(fl(1 - beta) z_low) + fl(beta z_high)). The four roundings add at most
//      5.1 M eps Z, the errors of the two ends 14.1 M eps Z, and the error of beta is multiplied by
//      z_high* - z_low* = A* S* (both ends lie in the plane), which gives 20.9 M eps |A*| X:
//          |z_cpu - z*| <= M eps (19.2 Z + 20.9 |A*| X),    E_cpu = 2^-37 * 22 (Z + (|A| + E_A) X) is used.
//      (M is a crude bound; for a grid point inside its row beta is in [0, 1].) If the CPU version was
//      compiled to use fused multiply-add, it has fewer roundings and the bound still holds.
// ===========================================================================

// ---------------------------------------------------------------------------
// Pairs of single-precision numbers. A pair (high, low) stands for the number high + low, with
// |low| <= u |high|. Error bounds of the operations (u^2 = 2^-48), barring overflow and underflow:
//   exact_sum(a, b)       a + b exactly (the classical branch-free two-sum of Knuth).
//   pair_product(a, b)    p = fl(ah bh) and e = fma(ah, bh, -p) give ah bh exactly. The terms ah bl and
//                         al bh (each at most u |ah bh|) and their sum are rounded (4 u^2), the sum with e
//                         is rounded (3 u^2), al bl (u^2) is dropped:  error <= 9 u^2 |a b|.
//   pair_sum(a, b)        ah + bh is exact as a pair; al + bl and the sum with the error term are
//                         rounded:  error <= 4 u^2 (|a| + |b|).
//   pair_reciprocal(b)    q1 = fl(1 / bh) has a relative error of at most u. r = 1 - q1 b is computed
//                         (one fma, one product, one difference) up to 4.1 u^2, and |r| <= 2.1u;
//                         q2 = fl(r q1). 1 / b = q1 + r / b = q1 + r q1 + r^2 / b up to higher orders,
//                         so the error is at most (4.1 + 2.2 + 4.5) u^2 / |b|. 64 u^2 / |b| is allowed
//                         for in the bounds below.
// Underflow: an operation whose result is below 2^-126 can be off by 2^-149 instead. The bounds
// below add PAIR_ABSOLUTE_ERROR = 2^-140 or SCAN_ABSOLUTE_ERROR for that. Overflow gives infinity or
// NaN, which fail every acceptance test (they are all written as "accept only if the comparison is true").
// ---------------------------------------------------------------------------

constexpr float PAIR_ROUNDING = 0x1p-48f;       // u^2
constexpr float PAIR_ABSOLUTE_ERROR = 0x1p-140f;

__forceinline__ __device__ FloatPair exact_sum(float a, float b) {
    float sum = a + b;
    float b_part = sum - a;
    float error = (a - (sum - b_part)) + (b - b_part);
    return FloatPair{sum, error};
}

__forceinline__ __device__ FloatPair pair_product(FloatPair a, FloatPair b) {
    float product = a.high * b.high;
    float error = fmaf(a.high, b.high, -product);
    error += a.high * b.low + a.low * b.high;
    float sum = product + error;        // |error| < |product|, so this sum and the next line are exact as a pair
    return FloatPair{sum, error - (sum - product)};
}

__forceinline__ __device__ FloatPair pair_sum(FloatPair a, FloatPair b) {
    FloatPair sum = exact_sum(a.high, b.high);
    return exact_sum(sum.high, sum.low + (a.low + b.low));
}

__forceinline__ __device__ FloatPair pair_difference(FloatPair a, FloatPair b) {
    return pair_sum(a, FloatPair{-b.high, -b.low});
}

__forceinline__ __device__ FloatPair pair_reciprocal(FloatPair b) {
    float q1 = 1.0f / b.high;
    float remainder = fmaf(-q1, b.high, 1.0f) - q1 * b.low;
    float q2 = remainder * q1;
    float sum = q1 + q2;
    return FloatPair{sum, q2 - (sum - q1)};
}


// What is computed once for a row segment: the plane restricted to the row.
struct PlaneDepth {
    FloatPair slope;        // A
    FloatPair row_height;   // C = z0 + B (y - y0), the height of the plane over (x0, y)
    float x0;
    float x_limit;          // 2 X, for (c5)
    float slope_error;      // |A - A*| <= slope_error
    float row_error;        // the part of the bound that is the same for every grid point of the row
};


// (c1) and (c2). Returns X and Z as well.
__forceinline__ __device__ bool plane_row_in_range(
    const float t[3][3], bool upper_half, float y, float& x_magnitude, float& z_magnitude
) {
    x_magnitude = fabsf(t[0][0]) + fabsf(t[1][0]) + fabsf(t[2][0]);
    z_magnitude = fabsf(t[0][2]) + fabsf(t[1][2]) + fabsf(t[2][2]);
    const float y_magnitude = fabsf(t[0][1]) + fabsf(t[1][1]) + fabsf(t[2][1]);
    if (!(x_magnitude + y_magnitude + z_magnitude + fabsf(y) < SCAN_MAX_MAGNITUDE)) return false;
    // The edges of the upper half are t0 - t1 and t0 - t2, those of the lower half t2 - t1 and t2 - t0
    const float y_from = upper_half ? t[0][1] : t[1][1];
    const float y_to = upper_half ? t[1][1] : t[2][1];
    return y_from < y_to && y >= y_from && y <= y_to;
}

// (c3)
__forceinline__ __device__ bool plane_row_long_enough(const float t[3][3], bool upper_half, float y, float nz, float x_magnitude) {
    const float* apex = upper_half ? t[0] : t[2];
    const float* other = upper_half ? t[2] : t[0];
    const float d1 = t[1][1] - apex[1], d2 = other[1] - apex[1];
    return fabsf(nz) * fabsf(y - apex[1]) >= 0x1p-13f * x_magnitude * fabsf(d1 * d2);
}

// E_cpu
__forceinline__ __device__ float plane_cpu_error(float slope, float slope_error, float x_magnitude, float z_magnitude) {
    return 0x1p-37f * 22.0f * (z_magnitude + (fabsf(slope) + slope_error) * x_magnitude);
}


// The plane of the triangle over the scan row at height y. t: vertices sorted by y, as (x, y, z).
// Returns false if a condition of the proof does not hold for this row.
//
// Bound. The differences e1 = t1 - t0, e2 = t2 - t0 are exact pairs. With
//     nz = e1x e2y - e1y e2x,   na = e1z e2y - e1y e2z,   nb = e1x e2z - e1z e2x
// the slopes are A = na / nz, B = nb / nz. Each of nz, na, nb is a difference of two pair
// products P, Q: error <= (9 + 4) u^2 (|P| + |Q|), E_n = 16 u^2 (|P| + |Q|) + 2^-140 is used.
// r = pair_reciprocal(nz), A = pair_product(na, r). With (c4):
//     |A - A*| <= 1.01 |r| (E_na + |A| E_nz) + 74 u^2 |A|,   80 u^2 and the factor 1.02 are used.
// Row: C = z0 + B (y - y0), with y - y0 an exact pair:   |C - C*| <= E_B |y - y0| + 13.1 u^2 |B (y - y0)| + 4 u^2 |z0|.
// Grid point (depth_plane_pairs): z = C + A (x - x0), with x - x0 an exact pair:
//     |z - z*| <= |C - C*| + E_A |x - x0| + 13.1 u^2 |A (x - x0)| + 4 u^2 |C|.
// The depth written is z.high, so |z.low| is added to the bound.
__forceinline__ __device__ bool prepare_plane_pairs(const float t[3][3], bool upper_half, float y, PlaneDepth& plane) {
    float x_magnitude, z_magnitude;
    if (!plane_row_in_range(t, upper_half, y, x_magnitude, z_magnitude)) return false;
    const FloatPair e1x = exact_sum(t[1][0], -t[0][0]), e1y = exact_sum(t[1][1], -t[0][1]), e1z = exact_sum(t[1][2], -t[0][2]);
    const FloatPair e2x = exact_sum(t[2][0], -t[0][0]), e2y = exact_sum(t[2][1], -t[0][1]), e2z = exact_sum(t[2][2], -t[0][2]);
    const FloatPair xy = pair_product(e1x, e2y), yx = pair_product(e1y, e2x);
    const FloatPair zy = pair_product(e1z, e2y), yz = pair_product(e1y, e2z);
    const FloatPair xz = pair_product(e1x, e2z), zx = pair_product(e1z, e2x);
    const FloatPair nz = pair_difference(xy, yx);
    const FloatPair na = pair_difference(zy, yz);
    const FloatPair nb = pair_difference(xz, zx);
    const float nz_error = 16.0f * PAIR_ROUNDING * (fabsf(xy.high) + fabsf(yx.high)) + PAIR_ABSOLUTE_ERROR;
    const float na_error = 16.0f * PAIR_ROUNDING * (fabsf(zy.high) + fabsf(yz.high)) + PAIR_ABSOLUTE_ERROR;
    const float nb_error = 16.0f * PAIR_ROUNDING * (fabsf(xz.high) + fabsf(zx.high)) + PAIR_ABSOLUTE_ERROR;
    if (!(fabsf(nz.high) > 4096.0f * nz_error && fabsf(nz.high) > 0x1p-60f)) return false;      // (c4)
    if (!plane_row_long_enough(t, upper_half, y, nz.high, x_magnitude)) return false;           // (c3)

    const FloatPair r = pair_reciprocal(nz);
    const FloatPair slope_x = pair_product(na, r);      // A
    const FloatPair slope_y = pair_product(nb, r);      // B
    const float slope_x_error = 1.02f * fabsf(r.high) * (na_error + fabsf(slope_x.high) * nz_error)
                                + 80.0f * PAIR_ROUNDING * fabsf(slope_x.high) + PAIR_ABSOLUTE_ERROR;
    const float slope_y_error = 1.02f * fabsf(r.high) * (nb_error + fabsf(slope_y.high) * nz_error)
                                + 80.0f * PAIR_ROUNDING * fabsf(slope_y.high) + PAIR_ABSOLUTE_ERROR;

    const FloatPair dy = exact_sum(y, -t[0][1]);
    const FloatPair rise = pair_product(slope_y, dy);
    plane.row_height = pair_sum(rise, FloatPair{t[0][2], 0.0f});
    plane.slope = slope_x;
    plane.slope_error = slope_x_error;
    plane.row_error = 1.01f * slope_y_error * fabsf(dy.high) + 16.0f * PAIR_ROUNDING * (fabsf(rise.high) + fabsf(t[0][2]))
                      + 16.0f * PAIR_ROUNDING * fabsf(plane.row_height.high)
                      + plane_cpu_error(slope_x.high, slope_x_error, x_magnitude, z_magnitude);
    plane.x0 = t[0][0];
    plane.x_limit = 2.0f * x_magnitude;
    return true;
}


// int(value_cpu / voxel_size) for a single-precision value known up to `error`:
// |value - value_cpu| <= error. Returns false if the result is not certain.
// The CPU version does not clamp the voxel index along the scan direction, so nothing is clamped here.
//
// Proof. inverse_voxel_size is 1 / voxel_size rounded to single precision (relative error u), the
// product q = value * inverse_voxel_size is rounded once more: q = (value / voxel_size)(1 + 2.01u).
// q_cpu = (value_cpu / voxel_size)(1 + eps). So |q - q_cpu| <= error / voxel_size + 2.02u |q|.
// q - margin and q + margin are rounded when they are computed (u (|q| + margin) each), and margin
// itself is computed with 3 roundings. margin = 1.02 error * inverse + 3.2u |q| covers all of it:
// q_cpu lies between q - margin and q + margin as computed. int() (truncation) never decreases when
// its argument increases, so int(q - margin) <= int(q_cpu) <= int(q + margin), and if the two outer
// values are equal, the middle one is that value.
__forceinline__ __device__ bool single_cell(float value, float error, float inverse_voxel_size, int& cell) {
    float q = value * inverse_voxel_size;
    float margin = 1.02f * error * inverse_voxel_size + 3.2f * FLOAT_ROUNDING * fabsf(q) + SCAN_ABSOLUTE_ERROR;
    // int() of a float is only defined inside the range of int; NaN fails both comparisons
    if (!(fabsf(q) < 1.0e9f) || !(margin < 1.0e9f)) return false;
    cell = int(q + margin);
    return int(q - margin) == cell;
}


// Voxel index and depth at grid point `point` from the plane.
// Returns false if (c5) fails or the bound cannot prove the voxel index.
// depth_error: |depth - z_cpu| <= depth_error.
__forceinline__ __device__ bool depth_plane_pairs(
    const PlaneDepth& plane, int point, const GridParams& grid, const ScanParams& scan, int ax0, int ax2,
    float& depth, int& depth_voxel, float& depth_error
) {
    const float x = (point + 1) * grid.voxel_size[ax0];
    if (!(fabsf(x) <= plane.x_limit)) return false;     // (c5)
    const FloatPair dx = exact_sum(x, -plane.x0);
    const FloatPair run = pair_product(plane.slope, dx);
    const FloatPair z = pair_sum(plane.row_height, run);
    const float bound = 1.01f * (plane.row_error + 1.01f * plane.slope_error * fabsf(dx.high) + 16.0f * PAIR_ROUNDING * fabsf(run.high))
                        + 1.01f * fabsf(z.low) + SCAN_ABSOLUTE_ERROR;
    if (!single_cell(z.high, bound, scan.inverse_voxel_size_float[ax2], depth_voxel)) return false;
    depth = z.high;
    depth_error = bound;
    return true;
}


// ---------------------------------------------------------------------------
// Step 1.1: list the scan rows of every (triangle, scan direction)
//
// One thread per pair = triangle * 3 + scan direction.
// ---------------------------------------------------------------------------

// First and one-past-last scan row of a (triangle, scan direction) pair: the rows between the
// smallest and the largest y of the triangle, as the CPU version computes them.
// cell_of always tries single precision here; its proof does not depend on the input range.
__forceinline__ __device__ void scan_row_range(
    const float* vertices, const int* faces, long long pair, const GridParams& grid, int& first_row, int& end_row
) {
    long long triangle = pair / 3;
    int ax1 = (int(pair % 3) + 2) % 3;
    float y0 = vertices[faces[triangle * 3 + 0] * 3 + ax1];
    float y1 = vertices[faces[triangle * 3 + 1] * 3 + ax1];
    float y2 = vertices[faces[triangle * 3 + 2] * 3 + ax1];
    float y_min = fminf(fminf(y0, y1), y2);
    float y_max = fmaxf(fmaxf(y0, y1), y2);
    first_row = clamp_to_grid(cell_of(y_min, grid.voxel_size[ax1], true), grid.grid_min[ax1], grid.grid_max[ax1] - 1);
    end_row = clamp_to_grid(cell_of(y_max, grid.voxel_size[ax1], true), grid.grid_min[ax1], grid.grid_max[ax1] - 1);
}


static __global__ void count_scan_rows_kernel(
    const float* __restrict__ vertices,
    const int* __restrict__ faces,
    const long long num_pairs,
    const GridParams grid,
    int* __restrict__ row_counts
) {
    const long long pair = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= num_pairs) return;
    int first_row, end_row;
    scan_row_range(vertices, faces, pair, grid, first_row, end_row);
    row_counts[pair] = end_row - first_row;
}


void launch_count_scan_rows(
    cudaStream_t stream, const float* vertices, const int* faces, long long num_faces, GridParams grid,
    int* row_counts
) {
    const long long num_pairs = num_faces * 3;
    count_scan_rows_kernel<<<(num_pairs + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        vertices, faces, num_pairs, grid, row_counts
    );
}


static __global__ void write_scan_rows_kernel(
    const float* __restrict__ vertices,
    const int* __restrict__ faces,
    const long long num_pairs,
    const GridParams grid,
    const int* __restrict__ row_ends,
    ScanRow* __restrict__ scan_rows
) {
    const long long pair = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= num_pairs) return;
    int first_row, end_row;
    scan_row_range(vertices, faces, pair, grid, first_row, end_row);
    int position = row_ends[pair] - (end_row - first_row);
    for (int row = first_row; row < end_row; ++row) {
        // One 8-byte store: the same 8 bytes as ScanRow{pair, row}
        *reinterpret_cast<unsigned long long*>(&scan_rows[position++]) = (unsigned long long)(unsigned)pair | ((unsigned long long)(unsigned)row << 32);
    }
}


void launch_write_scan_rows(
    cudaStream_t stream, const float* vertices, const int* faces, long long num_faces, GridParams grid,
    const int* row_ends, ScanRow* scan_rows
) {
    const long long num_pairs = num_faces * 3;
    write_scan_rows_kernel<<<(num_pairs + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        vertices, faces, num_pairs, grid, row_ends, scan_rows
    );
}


// ---------------------------------------------------------------------------
// Step 1.2: count the grid points of every scan row, cut the rows into segments
// ---------------------------------------------------------------------------

// One thread per scan row. The grid points of a row are line_start .. line_end - 1 of the CPU version.
static __global__ void count_row_points_kernel(
    const float* __restrict__ vertices,
    const int* __restrict__ faces,
    const GridParams grid,
    const bool try_single_precision,
    const ScanRow* __restrict__ scan_rows,
    const long long num_rows,
    int* __restrict__ row_first_point,
    int* __restrict__ row_num_points
) {
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_rows) return;
    const ScanRow scan_row = scan_rows[index];
    const int ax2 = scan_row.pair % 3;
    const int ax0 = (ax2 + 1) % 3;
    const int ax1 = (ax2 + 2) % 3;
    float t[3][3];
    load_sorted_triangle(vertices, faces, scan_row.pair / 3, ax2, t);
    const bool upper_half = scan_row.row < middle_row(t[1][1], grid, ax1, try_single_precision);
    // int * float is a float product in the CPU version, widened to double afterwards
    const float y = (scan_row.row + 1) * grid.voxel_size[ax1];

    // Cells of the two row ends: from single precision if it proves them, else with the formulas of the CPU version
    int line_start, line_end;
    if (!(try_single_precision && row_ends_float(t, upper_half, y, grid.voxel_size[ax0], line_start, line_end))) {
        RowEnds ends;
        row_ends_double(t, upper_half, y, ends);
        line_start = int(ends.x_low / grid.voxel_size[ax0]);
        line_end = int(ends.x_high / grid.voxel_size[ax0]);
    }
    line_start = clamp_to_grid(line_start, grid.grid_min[ax0], grid.grid_max[ax0] - 1);
    line_end = clamp_to_grid(line_end, grid.grid_min[ax0], grid.grid_max[ax0] - 1);
    row_first_point[index] = line_start;
    row_num_points[index] = max(line_end - line_start, 0);
}


void launch_count_row_points(
    cudaStream_t stream, const float* vertices, const int* faces, GridParams grid, bool try_single_precision,
    const ScanRow* scan_rows, long long num_rows, int* row_first_point, int* row_num_points
) {
    count_row_points_kernel<<<(num_rows + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        vertices, faces, grid, try_single_precision, scan_rows, num_rows, row_first_point, row_num_points
    );
}


// One thread per scan row writes the segments of the row. A segment has at most SEGMENT_POINTS grid
// points, so that every thread of the scan has a bounded amount of work however long the rows are.
static __global__ void write_segments_kernel(
    const long long num_rows,
    const int* __restrict__ row_first_point,
    const int* __restrict__ row_num_points,
    const int* __restrict__ point_ends,
    const int* __restrict__ segment_ends,
    RowSegment* __restrict__ segments
) {
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_rows) return;
    const int num_points = row_num_points[index];
    const int num_segments = (num_points + SEGMENT_POINTS - 1) / SEGMENT_POINTS;
    const int record_start = point_ends[index] - num_points;
    const int segment_start = segment_ends[index] - num_segments;
    for (int segment = 0; segment < num_segments; ++segment) {
        int offset = segment * SEGMENT_POINTS;
        segments[segment_start + segment] = RowSegment{
            int(index), row_first_point[index] + offset, min(SEGMENT_POINTS, num_points - offset), record_start + offset
        };
    }
}


void launch_write_segments(
    cudaStream_t stream, long long num_rows, const int* row_first_point, const int* row_num_points,
    const int* point_ends, const int* segment_ends, RowSegment* segments
) {
    write_segments_kernel<<<(num_rows + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        num_rows, row_first_point, row_num_points, point_ends, segment_ends, segments
    );
}


// ---------------------------------------------------------------------------
// Step 1.3: scan. One thread per segment writes one record per grid point.
// ---------------------------------------------------------------------------

static __global__ void scan_segments_kernel(
    const float* __restrict__ vertices,
    const int* __restrict__ faces,
    const GridParams grid,
    const ScanParams scan,
    const bool try_single_precision,
    const ScanRow* __restrict__ scan_rows,
    const RowSegment* __restrict__ segments,
    const long long num_segments,
    IntersectionRecord* __restrict__ records
) {
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_segments) return;
    const RowSegment segment = segments[index];
    const ScanRow scan_row = scan_rows[segment.scan_row];
    const int triangle = scan_row.pair / 3;
    const int ax2 = scan_row.pair % 3;
    const int ax0 = (ax2 + 1) % 3;
    const int ax1 = (ax2 + 2) % 3;

    float t[3][3];
    load_sorted_triangle(vertices, faces, triangle, ax2, t);
    const bool upper_half = scan_row.row < middle_row(t[1][1], grid, ax1, try_single_precision);
    // int * float is a float product in the CPU version, widened to double afterwards
    const float y = (scan_row.row + 1) * grid.voxel_size[ax1];

    // Once per segment: the plane over this row, if the row meets the conditions of its proof
    PlaneDepth plane;
    const bool plane_ready = try_single_precision && prepare_plane_pairs(t, upper_half, y, plane);
    // Double-precision row ends, computed only if a grid point needs them, and then once for the segment
    RowEnds ends;
    bool have_ends = false;

    for (int i = 0; i < segment.num_points; ++i) {
        int point = segment.first_point + i;
        float depth;
        float depth_error;      // bound of the single-precision depth: |depth - depth of the CPU version| <= depth_error
        int depth_voxel;
        // The single-precision depth is used if the voxel index is proven and the depth is accurate
        // enough (see DEPTH_TOLERANCE). NaN fails the comparison.
        const bool single = plane_ready
                            && depth_plane_pairs(plane, point, grid, scan, ax0, ax2, depth, depth_voxel, depth_error)
                            && depth_error <= DEPTH_TOLERANCE * fabsf(depth);
        if (!single) {
            // From the vertices with the formulas of the CPU version
            if (!have_ends) {
                row_ends_double(t, upper_half, y, ends);
                have_ends = true;
            }
            intersection_depth_double(ends, point, grid, ax0, ax2, depth, depth_voxel);
        }
        // The CPU version drops an intersection whose voxel index along the scan direction is outside the grid
        bool in_grid = depth_voxel >= grid.grid_min[ax2] && depth_voxel < grid.grid_max[ax2];
        // Two 8-byte stores: the same 16 bytes as
        // IntersectionRecord{in_grid ? triangle : -1, depth, point, row, in_grid ? depth_voxel : 0, ax2, 0}
        // (little-endian: triangle, depth | point, row, depth_voxel, direction, padding)
        unsigned long long* words = reinterpret_cast<unsigned long long*>(&records[segment.record_start + i]);
        words[0] = (unsigned long long)(unsigned)(in_grid ? triangle : -1) | ((unsigned long long)__float_as_uint(depth) << 32);
        words[1] = (unsigned long long)(unsigned short)point | ((unsigned long long)(unsigned short)scan_row.row << 16)
                   | ((unsigned long long)(unsigned short)(in_grid ? depth_voxel : 0) << 32) | ((unsigned long long)(unsigned char)ax2 << 48);
    }
}


void launch_scan_segments(
    cudaStream_t stream, const float* vertices, const int* faces, GridParams grid, ScanParams scan,
    bool try_single_precision, const ScanRow* scan_rows, const RowSegment* segments, long long num_segments,
    IntersectionRecord* records
) {
    scan_segments_kernel<<<(num_segments + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        vertices, faces, grid, scan, try_single_precision, scan_rows, segments, num_segments, records
    );
}


// ---------------------------------------------------------------------------
// Stage 2: group the records by brick
//
// One thread per record. The 4 voxels around an intersection lie in 1, 2 or 4
// bricks; the record is listed once in each of them. Most threads of a warp hold
// records of neighbouring grid points, which fall into the same brick, so the
// threads of a warp that share a brick let the lowest of them do one atomic add
// for all of them.
// ---------------------------------------------------------------------------

// The brick of a record in round (i, j): the brick of its voxel at offset (i, j).
// Round (1, j) exists only if the two voxels along the row lie in different bricks, likewise (i, 1).
// Returns false, with key = EMPTY_KEY, if the record has no brick in this round.
__forceinline__ __device__ bool record_brick_key(
    const IntersectionRecord& record, bool valid, int round, const GridParams& grid, unsigned long long& key
) {
    key = EMPTY_KEY;
    if (!valid) return false;
    int i = round >> 1, j = round & 1;
    // The scan direction is only known at run time. Indexing small arrays with it would force
    // them into thread-private memory, so the three values of every array are selected instead.
    // Along the row is axis (d + 1) % 3, across the rows (d + 2) % 3, the depth is axis d.
    const int d = record.direction;
    const int min_along = (d == 0) ? grid.grid_min[1] : (d == 1) ? grid.grid_min[2] : grid.grid_min[0];
    const int min_across = (d == 0) ? grid.grid_min[2] : (d == 1) ? grid.grid_min[0] : grid.grid_min[1];
    const int min_depth = (d == 0) ? grid.grid_min[0] : (d == 1) ? grid.grid_min[1] : grid.grid_min[2];
    const int near_along = (int(record.point) - min_along) >> BRICK_SHIFT;
    const int near_across = (int(record.row) - min_across) >> BRICK_SHIFT;
    const int brick_along = (int(record.point) + i - min_along) >> BRICK_SHIFT;
    const int brick_across = (int(record.row) + j - min_across) >> BRICK_SHIFT;
    const int brick_depth = (int(record.depth_voxel) - min_depth) >> BRICK_SHIFT;
    if (i == 1 && brick_along == near_along) return false;
    if (j == 1 && brick_across == near_across) return false;
    const int bx = (d == 0) ? brick_depth : (d == 1) ? brick_across : brick_along;
    const int by = (d == 0) ? brick_along : (d == 1) ? brick_depth : brick_across;
    const int bz = (d == 0) ? brick_across : (d == 1) ? brick_along : brick_depth;
    key = pack_brick_key(bx, by, bz);
    return true;
}


// Puts the brick of every record into the brick table and counts the records of every brick.
static __global__ void count_brick_records_kernel(
    const IntersectionRecord* __restrict__ records,
    const long long num_records,
    const GridParams grid,
    unsigned long long* __restrict__ brick_keys,
    const long long brick_capacity,
    int* __restrict__ slot_record_counts
) {
    // Every thread of the warp takes part in the warp-wide comparisons below, also the ones without a record
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int lane = threadIdx.x & 31;
    const bool valid = index < num_records && records[min(index, num_records - 1)].triangle >= 0;
    const IntersectionRecord record = records[min(index, num_records - 1)];

    for (int round = 0; round < 4; ++round) {
        unsigned long long key;
        bool in_round = record_brick_key(record, valid, round, grid, key);
        // Threads of this warp whose record falls into the same brick in this round
        unsigned int same_brick = __match_any_sync(0xFFFFFFFFu, key);
        if (in_round && lane == (unsigned int)(__ffs(same_brick) - 1)) {
            unsigned long long slot = table_insert(brick_keys, (unsigned long long)brick_capacity, key);
            atomicAdd(&slot_record_counts[slot], __popc(same_brick));
        }
    }
}


void launch_count_brick_records(
    cudaStream_t stream, const IntersectionRecord* records, long long num_records, GridParams grid,
    unsigned long long* brick_keys, long long brick_capacity, int* slot_record_counts
) {
    count_brick_records_kernel<<<(num_records + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        records, num_records, grid, brick_keys, brick_capacity, slot_record_counts
    );
}


// Bricks are numbered in the order of their table slots. This kernel lists the slot of every brick.
static __global__ void list_bricks_kernel(
    const long long brick_capacity,
    const int* __restrict__ slot_record_counts,
    const int* __restrict__ slot_brick_ends,
    int* __restrict__ brick_slots
) {
    const long long slot = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= brick_capacity) return;
    if (slot_record_counts[slot] > 0) brick_slots[slot_brick_ends[slot] - 1] = int(slot);
}


void launch_list_bricks(
    cudaStream_t stream, long long brick_capacity, const int* slot_record_counts, const int* slot_brick_ends,
    int* brick_slots
) {
    list_bricks_kernel<<<(brick_capacity + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        brick_capacity, slot_record_counts, slot_brick_ends, brick_slots
    );
}


// Writes the index of every record into the part of grouped_records that belongs to its brick.
static __global__ void fill_brick_records_kernel(
    const IntersectionRecord* __restrict__ records,
    const long long num_records,
    const GridParams grid,
    const unsigned long long* __restrict__ brick_keys,
    const long long brick_capacity,
    const int* __restrict__ slot_record_ends,
    const int* __restrict__ slot_record_counts,
    int* __restrict__ slot_cursors,
    int* __restrict__ grouped_records
) {
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int lane = threadIdx.x & 31;
    const bool valid = index < num_records && records[min(index, num_records - 1)].triangle >= 0;
    const IntersectionRecord record = records[min(index, num_records - 1)];

    for (int round = 0; round < 4; ++round) {
        unsigned long long key;
        bool in_round = record_brick_key(record, valid, round, grid, key);
        unsigned int same_brick = __match_any_sync(0xFFFFFFFFu, key);
        unsigned int leader = __ffs(same_brick) - 1;
        // The lowest thread reserves the positions for all threads of its brick with one atomic add
        int first_position = 0;
        if (in_round && lane == leader) {
            long long slot = table_lookup(brick_keys, (unsigned long long)brick_capacity, key);
            first_position = slot_record_ends[slot] - slot_record_counts[slot]
                             + atomicAdd(&slot_cursors[slot], __popc(same_brick));
        }
        first_position = __shfl_sync(0xFFFFFFFFu, first_position, leader);
        if (in_round) {
            int rank_in_warp = __popc(same_brick & ((1u << lane) - 1u));
            grouped_records[first_position + rank_in_warp] = int(index);
        }
    }
}


void launch_fill_brick_records(
    cudaStream_t stream, const IntersectionRecord* records, long long num_records, GridParams grid,
    const unsigned long long* brick_keys, long long brick_capacity, const int* slot_record_ends,
    const int* slot_record_counts, int* slot_cursors, int* grouped_records
) {
    fill_brick_records_kernel<<<(num_records + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        records, num_records, grid, brick_keys, brick_capacity, slot_record_ends, slot_record_counts,
        slot_cursors, grouped_records
    );
}


// ---------------------------------------------------------------------------
// Step 3.1: one thread block per brick marks the voxels that have content
//
// A voxel has content if it is one of the 4 voxels of an intersection. The 512 bits of the brick
// are built in shared memory and written to brick_masks once.
// ---------------------------------------------------------------------------

static __global__ void mark_brick_voxels_kernel(
    const int* __restrict__ brick_slots,
    const unsigned long long* __restrict__ brick_keys,
    const int* __restrict__ slot_record_ends,
    const int* __restrict__ slot_record_counts,
    const int* __restrict__ grouped_records,
    const IntersectionRecord* __restrict__ records,
    const GridParams grid,
    const long long num_bricks,
    unsigned int* __restrict__ brick_masks,
    int* __restrict__ brick_voxel_counts,
    int* __restrict__ tier_counts,
    int* __restrict__ tier_lists
) {
    __shared__ unsigned int mask[BRICK_MASK_WORDS];

    const int brick_index = blockIdx.x;
    const int slot = brick_slots[brick_index];
    const int num_records = slot_record_counts[slot];
    const int first_record = slot_record_ends[slot] - num_records;
    int brick[3];
    unpack_brick_key(brick_keys[slot], brick);

    if (threadIdx.x < BRICK_MASK_WORDS) mask[threadIdx.x] = 0u;
    __syncthreads();

    // The threads of the block share the records of the brick
    for (int i = threadIdx.x; i < num_records; i += blockDim.x) {
        const IntersectionRecord record = records[grouped_records[first_record + i]];
        for (int dx = 0; dx < 2; ++dx) {
            for (int dy = 0; dy < 2; ++dy) {
                int coord[3], voxel_brick[3];
                record_voxel(record, dx, dy, coord);
                brick_of_voxel(coord, grid, voxel_brick);
                if (voxel_brick[0] != brick[0] || voxel_brick[1] != brick[1] || voxel_brick[2] != brick[2]) continue;
                int local = local_voxel_index(coord, grid);
                atomicOr(&mask[local >> 5], 1u << (local & 31));
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < BRICK_MASK_WORDS) brick_masks[brick_index * BRICK_MASK_WORDS + threadIdx.x] = mask[threadIdx.x];
    if (threadIdx.x == 0) {
        int num_voxels = 0;
        for (int word = 0; word < BRICK_MASK_WORDS; ++word) num_voxels += __popc(mask[word]);
        brick_voxel_counts[brick_index] = num_voxels;
        // File the brick under its tier
        int tier = tier_of_voxel_count(num_voxels);
        int position = atomicAdd(&tier_counts[tier], 1);
        tier_lists[tier * num_bricks + position] = brick_index;
    }
}


void launch_mark_brick_voxels(
    cudaStream_t stream, long long num_bricks, const int* brick_slots, const unsigned long long* brick_keys,
    const int* slot_record_ends, const int* slot_record_counts, const int* grouped_records,
    const IntersectionRecord* records, GridParams grid,
    unsigned int* brick_masks, int* brick_voxel_counts, int* tier_counts, int* tier_lists
) {
    // One block of 256 threads per brick
    mark_brick_voxels_kernel<<<num_bricks, 256, 0, stream>>>(
        brick_slots, brick_keys, slot_record_ends, slot_record_counts, grouped_records, records, grid, num_bricks,
        brick_masks, brick_voxel_counts, tier_counts, tier_lists
    );
}


// ---------------------------------------------------------------------------
// Step 3.3: one thread block per brick accumulates the intersections of the brick
// and writes the voxels of the brick to the result arrays
//
// Who does what. A block owns one brick; its threads share the records of the brick, one record per
// thread and round. For its record a thread gets the QEF of the triangle, adds the regularization
// term of the intersection point to it, and adds the 9 numbers to each of the (up to 4) voxels of
// the record that lie in this brick. The voxels in other bricks get the same record from the blocks
// of those bricks, where stage 2 listed it too.
//
// What is in shared memory:
//   mask           the 512 bits of the brick (which voxels have content)
//   shared_sums    VOXEL_QEF_SIZE sums for each voxel with content, at index rank * VOXEL_QEF_SIZE,
//                  rank being the position of the voxel among the voxels with content of the brick
//   shared_flags   behind the sums: 3 bytes for each voxel with content, flag d says that an edge
//                  of the voxel along direction d is intersected by a triangle
// Several threads add to the same voxel, so the additions are atomic; they stay inside the block.
//
// When global memory is written: only after all records of the brick are added. Then every voxel
// with content is written once, to result row brick_voxel_ends[brick] - brick_voxel_counts[brick]
// + rank: its coordinate, its 3 flags and its 9 sums. A voxel belongs to one brick and a brick to
// one block, so no other block writes these rows.
// ---------------------------------------------------------------------------

static __global__ void accumulate_bricks_kernel(
    const int* __restrict__ tier_list,
    const int max_voxels,
    const int* __restrict__ brick_slots,
    const unsigned long long* __restrict__ brick_keys,
    const int* __restrict__ slot_record_ends,
    const int* __restrict__ slot_record_counts,
    const int* __restrict__ grouped_records,
    const IntersectionRecord* __restrict__ records,
    const float* __restrict__ vertices,
    const int* __restrict__ faces,
    const GridParams grid,
    const unsigned int* __restrict__ brick_masks,
    const int* __restrict__ brick_voxel_ends,
    const int* __restrict__ brick_voxel_counts,
    const float regularization_weight,
    int* __restrict__ coords,
    float* __restrict__ voxel_qefs,
    bool* __restrict__ intersected
) {
    // max_voxels * VOXEL_QEF_SIZE sums, followed by max_voxels * 3 flags
    extern __shared__ float shared_sums[];
    __shared__ unsigned int mask[BRICK_MASK_WORDS];
    unsigned char* shared_flags = reinterpret_cast<unsigned char*>(shared_sums + max_voxels * VOXEL_QEF_SIZE);

    const int brick_index = tier_list[blockIdx.x];
    const int slot = brick_slots[brick_index];
    const int num_records = slot_record_counts[slot];
    const int first_record = slot_record_ends[slot] - num_records;
    const int num_voxels = brick_voxel_counts[brick_index];
    const int first_row = brick_voxel_ends[brick_index] - num_voxels;
    const unsigned int lane = threadIdx.x & 31;
    int brick[3];
    unpack_brick_key(brick_keys[slot], brick);

    if (threadIdx.x < BRICK_MASK_WORDS) mask[threadIdx.x] = brick_masks[brick_index * BRICK_MASK_WORDS + threadIdx.x];
    // The sums start from -0.0: -0.0 + x is exactly x for every x, like storing the first value
    for (int i = threadIdx.x; i < num_voxels * VOXEL_QEF_SIZE; i += blockDim.x) shared_sums[i] = -0.0f;
    for (int i = threadIdx.x; i < num_voxels * 3; i += blockDim.x) shared_flags[i] = 0;
    __syncthreads();

    // The threads of the block share the records of the brick: thread k takes the records
    // k, k + blockDim.x, k + 2 * blockDim.x, ...
    for (int i = threadIdx.x; ; i += blockDim.x) {
        // All threads of a warp must take part in the comparison below, so all threads leave the loop
        // in the same round: the first one in which no thread has a record. A thread without a record
        // in an earlier round is not active; it reads record 0 of the brick as a placeholder.
        const bool active = i < num_records;
        if (i - int(threadIdx.x) >= num_records) break;
        const IntersectionRecord record = records[grouped_records[first_record + (active ? i : 0)]];

        // Records that follow each other in a brick often come from the same scan row, that is from
        // the same triangle, and the QEF of a triangle is the same for all of its intersections.
        // Threads of the warp with the same triangle: the lowest computes the QEF, the others copy it.
        // A thread that is not active compares a number no other thread has. Only the first
        // VOXEL_QEF_SIZE entries are copied: a voxel does not accumulate the constant entry.
        float qef[QEF_SIZE];
        const int triangle = active ? record.triangle : -1 - int(threadIdx.x);
        const unsigned int same_triangle = __match_any_sync(0xFFFFFFFFu, triangle);
        const unsigned int leader = __ffs(same_triangle) - 1;
        if (active && lane == leader) {
            float v0[3], v1[3], v2[3], normal[3];
            load_triangle(vertices, faces, triangle, v0, v1, v2);
            triangle_plane_qef(v0, v1, v2, normal, qef);
        }
        for (int entry = 0; entry < VOXEL_QEF_SIZE; ++entry) qef[entry] = __shfl_sync(0xFFFFFFFFu, qef[entry], leader);
        if (!active) continue;

        const int ax2 = record.direction;
        const int ax0 = (ax2 + 1) % 3;
        const int ax1 = (ax2 + 2) % 3;
        float intersect[3];
        intersect[ax0] = (record.point + 1) * grid.voxel_size[ax0];
        intersect[ax1] = (record.row + 1) * grid.voxel_size[ax1];
        intersect[ax2] = record.depth;

        // What this intersection adds to each of its voxels: the QEF of its triangle and the
        // regularization term of this one intersection point (see VOXEL_QEF_SIZE):
        // weight on the diagonal entries (0,0) (1,1) (2,2), -weight * point on the linear entries (0,3) (1,3) (2,3)
        float contribution[VOXEL_QEF_SIZE];
        for (int entry = 0; entry < VOXEL_QEF_SIZE; ++entry) contribution[entry] = qef[entry];
        contribution[0] += regularization_weight;
        contribution[4] += regularization_weight;
        contribution[7] += regularization_weight;
        contribution[3] -= regularization_weight * intersect[0];
        contribution[6] -= regularization_weight * intersect[1];
        contribution[8] -= regularization_weight * intersect[2];

        // For 4-connected voxels, the ones inside this brick
        for (int dx = 0; dx < 2; ++dx) {
            for (int dy = 0; dy < 2; ++dy) {
                int coord[3], voxel_brick[3];
                record_voxel(record, dx, dy, coord);
                brick_of_voxel(coord, grid, voxel_brick);
                if (voxel_brick[0] != brick[0] || voxel_brick[1] != brick[1] || voxel_brick[2] != brick[2]) continue;
                int rank = voxel_rank(mask, local_voxel_index(coord, grid));
                for (int entry = 0; entry < VOXEL_QEF_SIZE; ++entry)
                    atomicAdd(&shared_sums[rank * VOXEL_QEF_SIZE + entry], contribution[entry]);
                // As in the CPU version, the flag belongs to the voxel at offset (0, 0)
                if (dx == 0 && dy == 0) shared_flags[rank * 3 + ax2] = 1;
            }
        }
    }
    __syncthreads();

    // The threads of the block share the 512 positions of the brick; every voxel with content is written once
    for (int local = threadIdx.x; local < BRICK_VOXELS; local += blockDim.x) {
        if (!voxel_has_content(mask, local)) continue;
        int rank = voxel_rank(mask, local);
        long long row = first_row + rank;
        int coord[3];
        voxel_of_local_index(brick, local, grid, coord);
        for (int axis = 0; axis < 3; ++axis) {
            coords[row * 3 + axis] = coord[axis];
            intersected[row * 3 + axis] = shared_flags[rank * 3 + axis] != 0;
        }
        for (int entry = 0; entry < VOXEL_QEF_SIZE; ++entry)
            voxel_qefs[row * VOXEL_QEF_SIZE + entry] = shared_sums[rank * VOXEL_QEF_SIZE + entry];
    }
}


void launch_accumulate_bricks(
    cudaStream_t stream, int tier, const int* tier_list, long long tier_size,
    const int* brick_slots, const unsigned long long* brick_keys,
    const int* slot_record_ends, const int* slot_record_counts, const int* grouped_records,
    const IntersectionRecord* records, const float* vertices, const int* faces, GridParams grid,
    const unsigned int* brick_masks, const int* brick_voxel_ends, const int* brick_voxel_counts,
    float regularization_weight, int* coords, float* voxel_qefs, bool* intersected
) {
    if (tier_size == 0) return;
    const int max_voxels = tier_max_voxels(tier);
    // Small bricks get 128 threads, the others 256
    const int threads = (tier == 0) ? 128 : 256;
    // Shared memory: the sums of every voxel and 3 flags per voxel (rounded up to whole floats).
    // At most 19968 bytes (512 voxels), which a block gets without asking for more.
    const size_t shared_bytes = sizeof(float) * (max_voxels * VOXEL_QEF_SIZE + (max_voxels * 3 + 3) / 4);
    accumulate_bricks_kernel<<<tier_size, threads, shared_bytes, stream>>>(
        tier_list, max_voxels, brick_slots, brick_keys, slot_record_ends, slot_record_counts, grouped_records,
        records, vertices, faces, grid, brick_masks, brick_voxel_ends, brick_voxel_counts,
        regularization_weight, coords, voxel_qefs, intersected
    );
}
