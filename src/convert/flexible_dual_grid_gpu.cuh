/*
 * GPU version of mesh_to_flexible_dual_grid_cpu (src/convert/flexible_dual_grid.cpp):
 * definitions shared by the *_gpu.cu files of this directory.
 *
 * The grid is cut into bricks of 8 x 8 x 8 voxels. One hash table has a slot for every
 * brick that holds a voxel with content, and 512 bits per brick tell which of its voxels
 * have content. Grouping the work by brick gives every GPU thread a bounded amount of
 * work and lets almost all sums happen in the shared memory of a thread block.
 *
 * Six stages (flexible_dual_grid_gpu.cu runs them in this order):
 *   1  scan the triangles: every intersection of a grid line with a triangle is found
 *      once and stored as a 16-byte record                       (intersect_qef_gpu.cu)
 *   2  group the records by brick                                (intersect_qef_gpu.cu)
 *   3  per brick: mark the voxels with content, give them a row in the result and
 *      accumulate the QEF of their intersections                 (intersect_qef_gpu.cu)
 *   4  add the QEF of every triangle to the voxels it overlaps   (face_qef_gpu.cu)
 *   5  add the QEF of every boundary edge to the voxels it runs through
 *                                                                (boundary_qef_gpu.cu)
 *   6  solve the QEF of every voxel for its dual vertex          (solve_qef_gpu.cu)
 */

#pragma once
#include <cuda_runtime.h>


// Threads per block of the kernels that give one item (triangle, row, record, ...) to one thread.
constexpr int GPU_BLOCK_SIZE = 256;

// A table slot that holds no key yet.
constexpr unsigned long long EMPTY_KEY = 0xFFFFFFFFFFFFFFFFull;

// A QEF matrix is a symmetric 4x4 matrix. Only its 10 distinct entries are stored,
// in this order: (0,0) (0,1) (0,2) (0,3) (1,1) (1,2) (1,3) (2,2) (2,3) (3,3).
constexpr int QEF_SIZE = 10;

// A voxel accumulates the first 9 of these entries. The constant entry (3,3) is left out:
// it adds the same amount to the error of every candidate point, and the solve counts it as 0.
// The regularization term of the CPU version pulls the solution towards the mean of the
// intersection points of the voxel. Its entries other than the constant one are sums over those
// points (the weight on the diagonal, -weight * point on the linear entries), so every
// intersection adds its share while accumulating and no sum or count of points is stored.
constexpr int VOXEL_QEF_SIZE = 9;

constexpr int BRICK_SHIFT = 3;              // a brick is 8 voxels wide
constexpr int BRICK_VOXELS = 512;           // 8 * 8 * 8
constexpr int BRICK_MASK_WORDS = 16;        // 512 bits = 16 words of 32 bits
constexpr int SEGMENT_POINTS = 16;          // a row segment has at most 16 grid points

// Bricks are sorted into three tiers by their number of voxels with content,
// so that small bricks do not reserve threads and shared memory for 512 voxels.
constexpr int NUM_TIERS = 3;

// Largest number of voxels with content a brick of this tier can have.
__forceinline__ __host__ __device__ int tier_max_voxels(int tier) {
    return (tier == 0) ? 128 : (tier == 1) ? 320 : 512;
}

__forceinline__ __host__ __device__ int tier_of_voxel_count(int num_voxels) {
    return (num_voxels <= 128) ? 0 : (num_voxels <= 320) ? 1 : 2;
}


// ---------------------------------------------------------------------------
// Structures passed to the kernels or stored in arrays.
// The arrays of ScanRow, RowSegment and IntersectionRecord live in int32 tensors,
// so their sizes must stay whole multiples of 4 bytes.
// ---------------------------------------------------------------------------

struct GridParams {
    float voxel_size[3];
    int grid_min[3];
    int grid_max[3];
};

// Reciprocals of the voxel size, computed once on the CPU. The scan multiplies a depth by
// inverse_voxel_size_float to get its voxel index, which avoids one division per grid point.
struct ScanParams {
    double inverse_voxel_size[3];       // 1 / voxel_size in double precision
    float inverse_voxel_size_float[3];  // the same, rounded to single precision
};

// One scan row of one triangle in one scan direction.
struct ScanRow {
    int pair;       // triangle * 3 + scan direction
    int row;        // index of the scan row
};

// A piece of a scan row with at most SEGMENT_POINTS grid points.
struct RowSegment {
    int scan_row;       // index into the ScanRow array
    int first_point;    // index of its first grid point along the row
    int num_points;
    int record_start;   // where its intersection records start
};

// A pair of single-precision numbers: stands for high + low, |low| <= 2^-24 |high| (see intersect_qef_gpu.cu).
struct FloatPair { float high, low; };

// One intersection of a grid line with a triangle.
// Every grid point of every scan row has a record; triangle == -1 marks a grid
// point without intersection (its depth falls outside the grid).
struct IntersectionRecord {
    int triangle;
    float depth;                    // coordinate of the intersection along the scan direction
    unsigned short point;           // index of the grid point along the row
    unsigned short row;             // index of the scan row
    unsigned short depth_voxel;     // index of the voxel along the scan direction
    unsigned char direction;        // scan direction: 0, 1 or 2
    unsigned char padding;
};

static_assert(sizeof(ScanRow) == 2 * sizeof(int), "a ScanRow is stored as 2 int32");
static_assert(sizeof(RowSegment) == 4 * sizeof(int), "a RowSegment is stored as 4 int32");
static_assert(sizeof(IntersectionRecord) == 4 * sizeof(int), "an IntersectionRecord is stored as 4 int32");


// Writes `count` 32-bit patterns to consecutive 4-byte positions, with 8-byte stores wherever the address
// allows it (an 8-byte store needs an address that is a multiple of 8): at most one 4-byte store at each end.
__forceinline__ __device__ void store_words_wide(void* destination, const unsigned* bits, int count) {
    unsigned* out = static_cast<unsigned*>(destination);
    int index = 0;
    if ((reinterpret_cast<unsigned long long>(out) & 4ull) != 0) { out[0] = bits[0]; index = 1; }
    for (; index + 1 < count; index += 2)
        *reinterpret_cast<unsigned long long*>(out + index) = (unsigned long long)bits[index] | ((unsigned long long)bits[index + 1] << 32);
    if (index < count) out[index] = bits[index];
}


// ---------------------------------------------------------------------------
// Hash table (used for the brick table and for the edge table)
//
// The table is one array of 64-bit keys. Its length is a power of two, so the slot
// of a key is the lowest bits of its hash: hash & (length - 1), without a 64-bit
// division. Collisions are resolved by moving to the next slot (linear probing).
// ---------------------------------------------------------------------------

// 64 bit Murmur3 hash, same constants as src/hash/hash.cuh
__forceinline__ __device__ unsigned long long hash_to_slot(unsigned long long key, unsigned long long capacity) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ULL;
    key ^= key >> 33;
    return key & (capacity - 1);
}


// Puts the key into the table if it is not there yet and returns its slot.
// The caller sizes the table to hold every distinct key, so a free slot always exists.
__forceinline__ __device__ unsigned long long table_insert(
    unsigned long long* keys, unsigned long long capacity, unsigned long long key
) {
    unsigned long long slot = hash_to_slot(key, capacity);
    while (true) {
        unsigned long long previous = atomicCAS(&keys[slot], EMPTY_KEY, key);
        if (previous == EMPTY_KEY || previous == key) return slot;
        slot = (slot + 1 == capacity) ? 0 : slot + 1;
    }
}


// Returns the slot of the key, or -1 if the key is not in the table.
// The search ends at an empty slot, or after one full round: the brick table may be
// completely full, in which case no empty slot exists to end the search.
__forceinline__ __device__ long long table_lookup(
    const unsigned long long* keys, unsigned long long capacity, unsigned long long key
) {
    unsigned long long slot = hash_to_slot(key, capacity);
    for (unsigned long long probe = 0; probe < capacity; ++probe) {
        unsigned long long stored = keys[slot];
        if (stored == key) return (long long)slot;
        if (stored == EMPTY_KEY) return -1;
        slot = (slot + 1 == capacity) ? 0 : slot + 1;
    }
    return -1;
}


// ---------------------------------------------------------------------------
// Bricks and the voxels inside them
//
// A brick coordinate is (voxel coordinate - grid_min) >> BRICK_SHIFT, so it starts at 0.
// ---------------------------------------------------------------------------

// A brick coordinate packed into one key: 21 bits per axis.
__forceinline__ __device__ unsigned long long pack_brick_key(int bx, int by, int bz) {
    return (unsigned long long)bx | ((unsigned long long)by << 21) | ((unsigned long long)bz << 42);
}


__forceinline__ __device__ void unpack_brick_key(unsigned long long key, int brick[3]) {
    brick[0] = (int)(key & 0x1FFFFFull);
    brick[1] = (int)((key >> 21) & 0x1FFFFFull);
    brick[2] = (int)((key >> 42) & 0x1FFFFFull);
}


// Brick that contains a voxel.
__forceinline__ __device__ void brick_of_voxel(const int coord[3], const GridParams& grid, int brick[3]) {
    for (int axis = 0; axis < 3; ++axis) brick[axis] = (coord[axis] - grid.grid_min[axis]) >> BRICK_SHIFT;
}


// Position of a voxel inside its brick: 0 .. 511. This is also its bit in the brick's 512 bits.
__forceinline__ __device__ int local_voxel_index(const int coord[3], const GridParams& grid) {
    int lx = (coord[0] - grid.grid_min[0]) & 7;
    int ly = (coord[1] - grid.grid_min[1]) & 7;
    int lz = (coord[2] - grid.grid_min[2]) & 7;
    return lx | (ly << 3) | (lz << 6);
}


// Voxel coordinate from its brick and its position inside the brick.
__forceinline__ __device__ void voxel_of_local_index(const int brick[3], int local, const GridParams& grid, int coord[3]) {
    coord[0] = (brick[0] << BRICK_SHIFT) + (local & 7) + grid.grid_min[0];
    coord[1] = (brick[1] << BRICK_SHIFT) + ((local >> 3) & 7) + grid.grid_min[1];
    coord[2] = (brick[2] << BRICK_SHIFT) + ((local >> 6) & 7) + grid.grid_min[2];
}


__forceinline__ __device__ bool voxel_has_content(const unsigned int* brick_mask, int local) {
    return (brick_mask[local >> 5] >> (local & 31)) & 1u;
}


// Number of voxels with content before position `local` in the brick's 512 bits.
// A voxel with content sits at this row inside its brick: the voxels of brick b are the result
// rows brick_voxel_ends[b] - brick_voxel_counts[b] + rank.
__forceinline__ __device__ int voxel_rank(const unsigned int* brick_mask, int local) {
    int rank = 0;
    for (int word = 0; word < (local >> 5); ++word) rank += __popc(brick_mask[word]);
    return rank + __popc(brick_mask[local >> 5] & ((1u << (local & 31)) - 1u));
}


// An intersection belongs to the 4 voxels around its grid line. This is the one at offset
// (dx, dy) across the scan direction, dx and dy being 0 or 1.
__forceinline__ __device__ void record_voxel(const IntersectionRecord& record, int dx, int dy, int coord[3]) {
    int ax2 = record.direction;
    int ax0 = (ax2 + 1) % 3;
    int ax1 = (ax2 + 2) % 3;
    coord[ax0] = record.point + dx; coord[ax1] = record.row + dy; coord[ax2] = record.depth_voxel;
}


// ---------------------------------------------------------------------------
// Triangle helpers
// ---------------------------------------------------------------------------

__forceinline__ __device__ void load_triangle(
    const float* vertices,
    const int* faces,
    long long triangle,
    float v0[3],
    float v1[3],
    float v2[3]
) {
    for (int axis = 0; axis < 3; ++axis) {
        v0[axis] = vertices[faces[triangle * 3 + 0] * 3 + axis];
        v1[axis] = vertices[faces[triangle * 3 + 1] * 3 + axis];
        v2[axis] = vertices[faces[triangle * 3 + 2] * 3 + axis];
    }
}


// Float addition is not associative, so the three helpers below add their terms in
// exactly the order Eigen uses in the CPU version. The orders were measured against
// Eigen bit by bit (built with the project's compiler and flags), not guessed:
//   a.dot(b)          (a0*b0 + a1*b1) + a2*b2
//   a.squaredNorm()   a0*a0 + (a1*a1 + a2*a2)
//   row of (M * v)    m0*v0 + (m1*v1 + m2*v2)

__forceinline__ __device__ float dot3(const float a[3], const float b[3]) {
    return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
}


__forceinline__ __device__ float squared_norm3(const float a[3]) {
    return a[0] * a[0] + (a[1] * a[1] + a[2] * a[2]);
}


// One row of a 3x3 matrix times a vector, given the three products.
__forceinline__ __device__ float sum3(float a0, float a1, float a2) {
    return a0 + (a1 + a2);
}


// Unit normal of the triangle and the QEF matrix of its plane (plane * plane^T),
// in float like the CPU version.
__forceinline__ __device__ void triangle_plane_qef(
    const float v0[3],
    const float v1[3],
    const float v2[3],
    float normal[3],
    float qef[QEF_SIZE]
) {
    float e0[3], e1[3];
    for (int axis = 0; axis < 3; ++axis) {
        e0[axis] = v1[axis] - v0[axis];
        e1[axis] = v2[axis] - v1[axis];
    }
    normal[0] = e0[1] * e1[2] - e0[2] * e1[1];
    normal[1] = e0[2] * e1[0] - e0[0] * e1[2];
    normal[2] = e0[0] * e1[1] - e0[1] * e1[0];
    float squared_norm = squared_norm3(normal);
    if (squared_norm > 0.0f) {
        float norm = sqrtf(squared_norm);
        for (int axis = 0; axis < 3; ++axis) normal[axis] = normal[axis] / norm;
    }
    float plane[4] = {normal[0], normal[1], normal[2], -dot3(normal, v0)};
    int entry = 0;
    for (int row = 0; row < 4; ++row)
        for (int col = row; col < 4; ++col)
            qef[entry++] = plane[row] * plane[col];
}


// ---------------------------------------------------------------------------
// Kernel launchers. All of them queue the kernel on `stream` and return without waiting.
//
// Naming of the prefix sums: an array "x_ends" is the running total of the array
// "x_counts"; item i owns the positions x_ends[i] - x_counts[i] .. x_ends[i] - 1.
//
// Arrays that appear in several launchers:
//   vertices            float [V, 3]
//   faces               int [F, 3]
//   brick_keys          the brick table, [brick_capacity]; brick_capacity is a power of two
//   slot_*              [brick_capacity], one entry per slot of the brick table
//   brick_slots         [num_bricks], the table slot of every brick; bricks are numbered in slot order
//   brick_masks         [num_bricks, BRICK_MASK_WORDS], the 512 bits of every brick
//   brick_voxel_counts  [num_bricks], number of voxels with content
//   brick_voxel_ends    [num_bricks], running total of brick_voxel_counts
//   tier_list           the bricks of one tier, tier_size of them
//   coords              int [N, 3], voxel coordinates, one row per voxel with content
//   voxel_qefs          float [N, VOXEL_QEF_SIZE], what the voxels have accumulated
// ---------------------------------------------------------------------------

// Stage 1, step 1.1: the scan rows of every (triangle, scan direction)
void launch_count_scan_rows(
    cudaStream_t stream, const float* vertices, const int* faces, long long num_faces, GridParams grid,
    int* row_counts                 // [num_faces * 3]
);
void launch_write_scan_rows(
    cudaStream_t stream, const float* vertices, const int* faces, long long num_faces, GridParams grid,
    const int* row_ends,            // [num_faces * 3]
    ScanRow* scan_rows              // [num_rows]
);

// Stage 1, step 1.2: the grid points of every scan row, cut into segments.
// try_single_precision: the grid is inside the input range the proofs of the single-precision scan
// cover (checked once per call on the CPU). If false, every row and every depth is computed with
// the double-precision formulas of the CPU version.
void launch_count_row_points(
    cudaStream_t stream, const float* vertices, const int* faces, GridParams grid, bool try_single_precision,
    const ScanRow* scan_rows, long long num_rows,
    int* row_first_point,           // [num_rows]
    int* row_num_points             // [num_rows]
);
void launch_write_segments(
    cudaStream_t stream, long long num_rows, const int* row_first_point, const int* row_num_points,
    const int* point_ends,          // [num_rows], running total of row_num_points
    const int* segment_ends,        // [num_rows], running total of the segments per row
    RowSegment* segments            // [num_segments]
);

// Stage 1, step 1.3: one record per grid point
void launch_scan_segments(
    cudaStream_t stream, const float* vertices, const int* faces, GridParams grid, ScanParams scan,
    bool try_single_precision, const ScanRow* scan_rows, const RowSegment* segments, long long num_segments,
    IntersectionRecord* records     // [num_records]
);

// Stage 2: a record is listed in every brick that holds one of its 4 voxels
void launch_count_brick_records(
    cudaStream_t stream, const IntersectionRecord* records, long long num_records, GridParams grid,
    unsigned long long* brick_keys, long long brick_capacity,
    int* slot_record_counts         // [brick_capacity], starts at 0
);
void launch_list_bricks(
    cudaStream_t stream, long long brick_capacity, const int* slot_record_counts,
    const int* slot_brick_ends,     // [brick_capacity], running total of the slots in use
    int* brick_slots
);
void launch_fill_brick_records(
    cudaStream_t stream, const IntersectionRecord* records, long long num_records, GridParams grid,
    const unsigned long long* brick_keys, long long brick_capacity, const int* slot_record_ends,
    const int* slot_record_counts,
    int* slot_cursors,              // [brick_capacity], starts at 0
    int* grouped_records            // [slot_record_ends of the last slot], record indices brick after brick
);

// Stage 3, step 3.1: the voxels with content of every brick, and the tier of every brick
void launch_mark_brick_voxels(
    cudaStream_t stream, long long num_bricks, const int* brick_slots, const unsigned long long* brick_keys,
    const int* slot_record_ends, const int* slot_record_counts, const int* grouped_records,
    const IntersectionRecord* records, GridParams grid,
    unsigned int* brick_masks, int* brick_voxel_counts,
    int* tier_counts,               // [NUM_TIERS], starts at 0
    int* tier_lists                 // [NUM_TIERS, num_bricks]
);

// Stage 3, step 3.3: accumulates the intersections of the bricks of one tier and writes
// coords, voxel_qefs and intersected of their voxels. Does nothing if tier_size is 0.
void launch_accumulate_bricks(
    cudaStream_t stream, int tier, const int* tier_list, long long tier_size,
    const int* brick_slots, const unsigned long long* brick_keys,
    const int* slot_record_ends, const int* slot_record_counts, const int* grouped_records,
    const IntersectionRecord* records, const float* vertices, const int* faces, GridParams grid,
    const unsigned int* brick_masks, const int* brick_voxel_ends, const int* brick_voxel_counts,
    float regularization_weight, int* coords, float* voxel_qefs,
    bool* intersected               // [N, 3]
);

// Stage 4, step 4.1: face tasks, one per (triangle, brick its bounding box touches)
void launch_count_face_tasks(
    cudaStream_t stream, const float* vertices, const int* faces, long long num_faces, GridParams grid,
    int* task_counts                // [num_faces]
);
void launch_write_face_tasks(
    cudaStream_t stream, const float* vertices, const int* faces, long long num_faces, GridParams grid,
    const long long* task_ends,     // [num_faces]
    const int* task_counts,
    int* task_triangles,            // [num_tasks]
    int* task_bricks                // [num_tasks], brick coordinate with 10 bits per axis
);

// Stage 4, step 4.2: the face tasks grouped by brick. A task whose brick is not in the table is dropped.
void launch_count_brick_tasks(
    cudaStream_t stream, long long num_tasks, const int* task_bricks,
    const unsigned long long* brick_keys, long long brick_capacity,
    int* task_slots,                // [num_tasks], table slot of the brick of every task, -1 if dropped
    int* slot_task_counts           // [brick_capacity], starts at 0
);
void launch_fill_brick_tasks(
    cudaStream_t stream, long long num_tasks, const int* task_triangles, const int* task_slots,
    const int* slot_task_ends, const int* slot_task_counts,
    int* slot_cursors,              // [brick_capacity], starts at 0
    int* grouped_tasks              // [num_tasks], triangle indices brick after brick
);

// Stage 4, step 4.3: adds face_weight * (QEF of the triangle) to the voxels of the bricks of one
// tier that the triangle overlaps. Does nothing if tier_size is 0.
void launch_face_qef_bricks(
    cudaStream_t stream, int tier, const int* tier_list, long long tier_size,
    const int* brick_slots, const unsigned long long* brick_keys,
    const int* slot_task_ends, const int* slot_task_counts, const int* grouped_tasks,
    const float* vertices, const int* faces, GridParams grid, float face_weight,
    const unsigned int* brick_masks, const int* brick_voxel_ends, const int* brick_voxel_counts,
    float* voxel_qefs
);

// Stage 5, step 5.1: the edges used by exactly one triangle.
// An edge key is (smaller vertex index << 32) | larger vertex index.
void launch_count_edges(
    cudaStream_t stream, const int* faces, long long num_faces,
    unsigned long long* edge_keys,  // [edge_capacity], the edge table; edge_capacity is a power of two
    int* edge_counts,               // [edge_capacity], starts at 0
    long long edge_capacity
);
void launch_count_boundary_edges(
    cudaStream_t stream, const int* edge_counts, long long edge_capacity,
    int* boundary_edge_counter      // [1], starts at 0
);
void launch_write_boundary_edges(
    cudaStream_t stream, const unsigned long long* edge_keys, const int* edge_counts, long long edge_capacity,
    int* boundary_edge_counter,     // [1], starts at 0
    unsigned long long* boundary_edges  // [num_boundary_edges], edge keys
);

// Stage 5, step 5.2: adds boundary_weight * (QEF of the edge line) to the voxels with content along every boundary edge
void launch_boundary_qef(
    cudaStream_t stream, const float* vertices, const unsigned long long* boundary_edges,
    long long num_boundary_edges, GridParams grid, float boundary_weight,
    const unsigned long long* brick_keys, long long brick_capacity, const int* slot_brick_ends,
    const unsigned int* brick_masks, const int* brick_voxel_ends, const int* brick_voxel_counts,
    float* voxel_qefs
);

// Stage 6, step 6.1: the unconstrained solution of every voxel, and whether it falls outside the voxel
void launch_solve_unconstrained(
    cudaStream_t stream, long long num_voxels, GridParams grid, const int* coords, const float* voxel_qefs,
    float* dual_vertices,           // [N, 3]
    bool* outside                   // [N]
);

// Stage 6, step 6.2: the constrained solution of the voxels listed in outside_voxels
void launch_solve_constrained(
    cudaStream_t stream,
    const long long* outside_voxels,    // [num_outside], rows of the voxels to solve again
    long long num_outside, GridParams grid, const int* coords, const float* voxel_qefs,
    float* dual_vertices
);
