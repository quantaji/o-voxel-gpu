/*
 * Stage 5 of mesh_to_flexible_dual_grid_gpu: boundary contributions
 * (boundary_qef in src/convert/flexible_dual_grid.cpp).
 *
 * A boundary edge is an edge used by exactly one triangle. Every voxel with content that a
 * boundary edge runs through gets boundary_weight * (QEF of the line through the edge).
 *
 *   5.1  the boundary edges
 *        count_edges_kernel            one thread per triangle: puts its 3 edges into the edge
 *                                      table and counts how many triangles use every edge
 *        count_boundary_edges_kernel   one thread per table slot: counts the edges used once
 *        write_boundary_edges_kernel   one thread per table slot: collects these edges into one array
 *   5.2  boundary_qef_kernel           one thread per boundary edge: walks along the edge voxel by
 *                                      voxel and adds the QEF of the edge to every voxel with
 *                                      content on the way
 *
 * The boundary edges are collected into an array of their own so that every thread of step 5.2
 * has an edge to walk: the threads of a warp run together, and a thread without an edge would
 * still wait for the threads of its warp that walk.
 *
 * The QEF of an edge and the walk are those of the CPU version, operation by operation.
 */

#include <cmath>

#include "flexible_dual_grid_gpu.cuh"


// ---------------------------------------------------------------------------
// Step 5.1: collect the boundary edges
// ---------------------------------------------------------------------------

// An edge is the pair (smaller vertex index, larger vertex index), like the CPU version,
// so the triangles that share an edge produce the same key.
// Several triangles insert and count the same edge at the same time: table_insert keeps
// one slot per key, and the count is an atomic add.
static __global__ void count_edges_kernel(
    const int* __restrict__ faces,
    const long long num_faces,
    unsigned long long* __restrict__ edge_keys,
    int* __restrict__ edge_counts,
    const long long edge_capacity
) {
    const long long triangle = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (triangle >= num_faces) return;

    for (int corner = 0; corner < 3; ++corner) {
        int e0 = faces[triangle * 3 + corner];
        int e1 = faces[triangle * 3 + (corner + 1) % 3];
        if (e0 > e1) { int swap = e0; e0 = e1; e1 = swap; }
        unsigned long long key = ((unsigned long long)(unsigned int)e0 << 32) | (unsigned long long)(unsigned int)e1;
        unsigned long long slot = table_insert(edge_keys, (unsigned long long)edge_capacity, key);
        atomicAdd(&edge_counts[slot], 1);
    }
}


void launch_count_edges(
    cudaStream_t stream, const int* faces, long long num_faces,
    unsigned long long* edge_keys, int* edge_counts, long long edge_capacity
) {
    count_edges_kernel<<<(num_faces + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        faces, num_faces, edge_keys, edge_counts, edge_capacity
    );
}


// An empty slot has the count 0 and an edge shared by triangles a count above 1,
// so the count 1 alone tells a boundary edge.
static __global__ void count_boundary_edges_kernel(
    const int* __restrict__ edge_counts,
    const long long edge_capacity,
    int* __restrict__ boundary_edge_counter
) {
    const long long slot = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= edge_capacity) return;
    if (edge_counts[slot] == 1) atomicAdd(boundary_edge_counter, 1);
}


void launch_count_boundary_edges(
    cudaStream_t stream, const int* edge_counts, long long edge_capacity, int* boundary_edge_counter
) {
    count_boundary_edges_kernel<<<(edge_capacity + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        edge_counts, edge_capacity, boundary_edge_counter
    );
}


// The counter starts at 0 again; its value before the atomic add is a position no other edge gets.
static __global__ void write_boundary_edges_kernel(
    const unsigned long long* __restrict__ edge_keys,
    const int* __restrict__ edge_counts,
    const long long edge_capacity,
    int* __restrict__ boundary_edge_counter,
    unsigned long long* __restrict__ boundary_edges
) {
    const long long slot = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= edge_capacity) return;
    // An edge is stored as its key: (smaller vertex index << 32) | larger vertex index
    if (edge_counts[slot] == 1) boundary_edges[atomicAdd(boundary_edge_counter, 1)] = edge_keys[slot];
}


void launch_write_boundary_edges(
    cudaStream_t stream, const unsigned long long* edge_keys, const int* edge_counts, long long edge_capacity,
    int* boundary_edge_counter, unsigned long long* boundary_edges
) {
    write_boundary_edges_kernel<<<(edge_capacity + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        edge_keys, edge_counts, edge_capacity, boundary_edge_counter, boundary_edges
    );
}


// ---------------------------------------------------------------------------
// Step 5.2: walk along every boundary edge
// ---------------------------------------------------------------------------

// The brick the walk is currently in. Consecutive voxels of a walk mostly lie in the same
// brick, so the brick table is looked up only when the brick changes.
struct CurrentBrick {
    int brick[3];
    int brick_index;    // -1: this brick has no voxel with content
    bool known;         // false until the first lookup
};


// Adds weighted_qef to the voxel at coord, if the voxel is inside the grid and has content.
// The add is atomic: two boundary edges can run through the same voxel (for example where
// they meet in a vertex), and each of them is walked by a thread of its own.
__forceinline__ __device__ void add_boundary_qef_to_voxel(
    const int coord[3],
    const GridParams& grid,
    const unsigned long long* brick_keys,
    unsigned long long brick_capacity,
    const int* slot_brick_ends,
    const unsigned int* brick_masks,
    const int* brick_voxel_ends,
    const int* brick_voxel_counts,
    const float weighted_qef[VOXEL_QEF_SIZE],
    float* voxel_qefs,
    CurrentBrick& current_brick
) {
    // Make sure the voxel is within bounds
    for (int axis = 0; axis < 3; ++axis)
        if (coord[axis] < grid.grid_min[axis] || coord[axis] >= grid.grid_max[axis]) return;

    int brick[3];
    brick_of_voxel(coord, grid, brick);
    if (
        !current_brick.known || brick[0] != current_brick.brick[0] ||
        brick[1] != current_brick.brick[1] || brick[2] != current_brick.brick[2]
    ) {
        long long slot = table_lookup(brick_keys, brick_capacity, pack_brick_key(brick[0], brick[1], brick[2]));
        // Bricks are numbered in the order of their table slots
        current_brick.brick_index = (slot < 0) ? -1 : slot_brick_ends[slot] - 1;
        for (int axis = 0; axis < 3; ++axis) current_brick.brick[axis] = brick[axis];
        current_brick.known = true;
    }
    if (current_brick.brick_index < 0) return;

    const unsigned int* mask = &brick_masks[current_brick.brick_index * BRICK_MASK_WORDS];
    int local = local_voxel_index(coord, grid);
    if (!voxel_has_content(mask, local)) return; // Skip if voxel has no content
    // Result row: first row of the brick + number of voxels with content before this one in the brick
    long long row = brick_voxel_ends[current_brick.brick_index] - brick_voxel_counts[current_brick.brick_index]
                  + voxel_rank(mask, local);
    for (int entry = 0; entry < VOXEL_QEF_SIZE; ++entry)
        atomicAdd(&voxel_qefs[row * VOXEL_QEF_SIZE + entry], weighted_qef[entry]);
}


static __global__ void boundary_qef_kernel(
    const float* __restrict__ vertices,
    const unsigned long long* __restrict__ boundary_edges,
    const long long num_boundary_edges,
    const GridParams grid,
    const float boundary_weight,
    const unsigned long long* __restrict__ brick_keys,
    const long long brick_capacity,
    const int* __restrict__ slot_brick_ends,
    const unsigned int* __restrict__ brick_masks,
    const int* __restrict__ brick_voxel_ends,
    const int* __restrict__ brick_voxel_counts,
    float* __restrict__ voxel_qefs
) {
    const long long edge = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (edge >= num_boundary_edges) return;

    // The edge runs from the smaller vertex index to the larger one, like the CPU version
    const unsigned long long key = boundary_edges[edge];
    const long long index0 = (long long)(key >> 32);
    const long long index1 = (long long)(key & 0xFFFFFFFFull);
    float v0[3], v1[3];
    for (int axis = 0; axis < 3; ++axis) {
        v0[axis] = vertices[index0 * 3 + axis];
        v1[axis] = vertices[index1 * 3 + axis];
    }
    const float* voxel_size = grid.voxel_size;

    // Calculate the QEF for the edge (boundary) defined by v0 and v1
    double dir[3] = {v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]};
    // Eigen adds the three squares of a double vector as (d0*d0 + d1*d1) + d2*d2
    // (measured bit by bit against Eigen; the float vectors use a different order)
    double squared_length = (dir[0] * dir[0] + dir[1] * dir[1]) + dir[2] * dir[2];
    double segment_length = sqrt(squared_length);
    if (segment_length < 1e-6) return; // Skip degenerate edges (zero-length)
    for (int axis = 0; axis < 3; ++axis) dir[axis] /= segment_length;  // unit direction vector

    // Projection matrix orthogonal to the direction: I - d d^T
    float A[3][3];
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col)
            A[row][col] = (row == col ? 1.0f : 0.0f) - (float)(dir[row] * dir[col]);

    // b = -A * v0
    float b[3];
    for (int row = 0; row < 3; ++row)
        b[row] = sum3(-A[row][0] * v0[0], -A[row][1] * v0[1], -A[row][2] * v0[2]);

    // The entries of the 4x4 QEF matrix [[A, b], [b^T, c]] that a voxel accumulates, scaled by
    // boundary weight. The constant entry c = v0^T * A * v0 is not among them (see VOXEL_QEF_SIZE).
    float weighted_qef[VOXEL_QEF_SIZE] = {
        boundary_weight * A[0][0], boundary_weight * A[0][1], boundary_weight * A[0][2], boundary_weight * b[0],
        boundary_weight * A[1][1], boundary_weight * A[1][2], boundary_weight * b[1],
        boundary_weight * A[2][2], boundary_weight * b[2]
    };

    // DDA Traversal

    // Starting voxel coordinates
    int current[3];
    for (int axis = 0; axis < 3; ++axis) current[axis] = (int)floorf(v0[axis] / voxel_size[axis]);

    // Determine step direction for each axis based on the line direction
    // tMax: distance along the edge to the next voxel border of this axis
    // tDelta: distance along the edge between two voxel borders of this axis
    int step[3];
    double tMax[3], tDelta[3];
    for (int axis = 0; axis < 3; ++axis) {
        step[axis] = (dir[axis] > 0) ? 1 : -1;
        if (dir[axis] == 0.0) {
            tMax[axis] = INFINITY;
            tDelta[axis] = INFINITY;
        } else {
            float voxel_border = voxel_size[axis] * (current[axis] + (step[axis] > 0 ? 1 : 0));
            tMax[axis] = (voxel_border - v0[axis]) / dir[axis];
            tDelta[axis] = voxel_size[axis] / fabs(dir[axis]);
        }
    }

    // The CPU version lists the voxels on the way first and adds the QEF afterwards.
    // Here the QEF is added while walking: the same voxels, the same number of times.
    CurrentBrick current_brick;
    current_brick.known = false;
    add_boundary_qef_to_voxel(
        current, grid, brick_keys, (unsigned long long)brick_capacity, slot_brick_ends, brick_masks,
        brick_voxel_ends, brick_voxel_counts, weighted_qef, voxel_qefs, current_brick
    );

    // Traverse the voxels
    while (true) {
        int axis;
        if (tMax[0] < tMax[1]) {
            axis = (tMax[0] < tMax[2]) ? 0 : 2;
        } else {
            axis = (tMax[1] < tMax[2]) ? 1 : 2;
        }

        if (tMax[axis] > segment_length) break;

        current[axis] += step[axis];
        tMax[axis] += tDelta[axis];

        add_boundary_qef_to_voxel(
            current, grid, brick_keys, (unsigned long long)brick_capacity, slot_brick_ends, brick_masks,
            brick_voxel_ends, brick_voxel_counts, weighted_qef, voxel_qefs, current_brick
        );
    }
}


void launch_boundary_qef(
    cudaStream_t stream, const float* vertices, const unsigned long long* boundary_edges,
    long long num_boundary_edges, GridParams grid, float boundary_weight,
    const unsigned long long* brick_keys, long long brick_capacity, const int* slot_brick_ends,
    const unsigned int* brick_masks, const int* brick_voxel_ends, const int* brick_voxel_counts,
    float* voxel_qefs
) {
    boundary_qef_kernel<<<(num_boundary_edges + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        vertices, boundary_edges, num_boundary_edges, grid, boundary_weight, brick_keys, brick_capacity,
        slot_brick_ends, brick_masks, brick_voxel_ends, brick_voxel_counts, voxel_qefs
    );
}
