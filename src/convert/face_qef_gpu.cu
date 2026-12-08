/*
 * GPU version of face_qef (src/convert/flexible_dual_grid.cpp): stage 4 of
 * mesh_to_flexible_dual_grid_gpu.
 *
 * Every triangle adds the QEF of its plane to every voxel with content that it overlaps.
 * Whether a triangle overlaps a voxel is decided by the overlap test of the CPU version,
 * with the same float operations in the same order: the voxel lies in the bounding box of
 * the triangle, the plane of the triangle passes through the voxel, and the triangle and
 * the voxel overlap in the XY, YZ and ZX projections.
 *
 *   4.1  face tasks: every triangle lists the bricks its bounding box touches, one task
 *        (triangle, brick) each. Counted first, then written.
 *   4.2  the tasks are grouped by brick, so that a brick knows every triangle that can
 *        overlap one of its voxels.
 *   4.3  one thread block per brick, one thread per voxel with content: the thread tests
 *        its voxel against every triangle of the brick, adds up the QEFs of the triangles
 *        that overlap it and adds that sum to the voxel.
 *
 * A face task only decides which (triangle, voxel) pairs are tested; the test decides what
 * is added. No pair that the CPU version adds is left untested:
 *   - The CPU version adds a triangle only to the voxels bb_min .. bb_max - 1 of its bounding
 *     box, and only to voxels with content. triangle_voxel_box computes the same box.
 *   - The brick of a voxel is (coordinate - grid_min) >> 3 on every axis, which never gets
 *     smaller when the coordinate grows. So every voxel of the box lies in a brick between
 *     the brick of bb_min and the brick of bb_max - 1 on every axis, and step 4.1 lists all
 *     of these bricks.
 *   - Step 4.2 drops a task only if its brick is not in the brick table, which means that
 *     the brick has no voxel with content.
 *   - Step 4.3 tests every voxel with content of a brick against every task of the brick.
 * No pair is added twice: a triangle lists a brick once, and a voxel lies in one brick.
 */

#include "flexible_dual_grid_gpu.cuh"


// Everything the overlap test of the CPU version needs about one triangle.
struct FaceTest {
    float n[3];                     // unit normal
    float d1, d2;                   // plane test
    float edge_normal[3][3][2];     // [projection plane][edge][2D component]
    float edge_offset[3][3];        // [projection plane][edge]
};


// Triangle bounding box in voxel coordinates, as the CPU version computes it:
// the voxels bb_min .. bb_max - 1 along every axis.
__forceinline__ __device__ void triangle_voxel_box(
    const float v[3][3], const GridParams& grid, int bb_min[3], int bb_max[3]
) {
    for (int axis = 0; axis < 3; ++axis) {
        float bb_min_f = fminf(fminf(v[0][axis], v[1][axis]), v[2][axis]) / grid.voxel_size[axis];
        float bb_max_f = fmaxf(fmaxf(v[0][axis], v[1][axis]), v[2][axis]) / grid.voxel_size[axis];
        bb_min[axis] = max(static_cast<int>(bb_min_f), grid.grid_min[axis]);
        bb_max[axis] = min(static_cast<int>(bb_max_f + 1), grid.grid_max[axis]);
    }
}


// Same set-up as face_qef in the CPU version. v[i] is vertex i.
// test.n must already hold the unit normal of the triangle; the other fields are written here.
__forceinline__ __device__ void prepare_face_test(const float v[3][3], const GridParams& grid, FaceTest& test) {
    const float* voxel_size = grid.voxel_size;

    // Compute edge vectors: e[i] is the edge that starts at vertex i
    float e[3][3];
    for (int axis = 0; axis < 3; ++axis) {
        e[0][axis] = v[1][axis] - v[0][axis];
        e[1][axis] = v[2][axis] - v[1][axis];
        e[2][axis] = v[0][axis] - v[2][axis];
    }

    // Plane test setup
    float c_minus_v0[3], voxel_minus_c_minus_v0[3];
    for (int axis = 0; axis < 3; ++axis) {
        float c = test.n[axis] > 0.0f ? voxel_size[axis] : 0.0f;
        c_minus_v0[axis] = c - v[0][axis];
        voxel_minus_c_minus_v0[axis] = voxel_size[axis] - c - v[0][axis];
    }
    test.d1 = dot3(test.n, c_minus_v0);
    test.d2 = dot3(test.n, voxel_minus_c_minus_v0);

    // Projection test setup for the XY, YZ and ZX planes.
    // Plane p uses the axes (a, b) = (p, p + 1) and takes its sign from the third axis.
    for (int plane = 0; plane < 3; ++plane) {
        int a = plane;
        int b = (plane + 1) % 3;
        int third = (plane + 2) % 3;
        int mul = (test.n[third] < 0.0f) ? -1 : 1;
        for (int edge = 0; edge < 3; ++edge) {
            float normal_a = -mul * e[edge][b];
            float normal_b = mul * e[edge][a];
            test.edge_normal[plane][edge][0] = normal_a;
            test.edge_normal[plane][edge][1] = normal_b;
            test.edge_offset[plane][edge] =
                -(normal_a * v[edge][a] + normal_b * v[edge][b])
                + (fmaxf(normal_a, 0.0f) * voxel_size[a] + fmaxf(normal_b, 0.0f) * voxel_size[b]);
        }
    }
}


// The part of the overlap test after the bounding box: does the triangle overlap the voxel
// with min corner p? Stops at the first condition that fails.
__forceinline__ __device__ bool passes_plane_and_projection_tests(const FaceTest& test, const float p[3]) {
    // Plane through box test
    float nDOTp = dot3(test.n, p);
    if (((nDOTp + test.d1) * (nDOTp + test.d2)) > 0.0f) return false;

    // XY, YZ and ZX projection tests
    for (int plane = 0; plane < 3; ++plane) {
        int a = plane;
        int b = (plane + 1) % 3;
        for (int edge = 0; edge < 3; ++edge) {
            float distance =
                (test.edge_normal[plane][edge][0] * p[a] + test.edge_normal[plane][edge][1] * p[b])
                + test.edge_offset[plane][edge];
            if (distance < 0) return false;
        }
    }
    return true;
}


// ---------------------------------------------------------------------------
// Step 4.1: face tasks
// ---------------------------------------------------------------------------

// A brick coordinate packed into 32 bits, 10 bits per axis: up to 1024 bricks (8192 voxels) per axis.
__forceinline__ __device__ int pack_task_brick(int bx, int by, int bz) {
    return bx | (by << 10) | (bz << 20);
}


// The bricks brick_min .. brick_max (both included) that the bounding box of a triangle touches.
// Returns false if the box holds no voxel: the triangle has no face task.
__forceinline__ __device__ bool triangle_brick_range(
    const float* vertices, const int* faces, long long triangle, const GridParams& grid, int brick_min[3], int brick_max[3]
) {
    float v[3][3];
    load_triangle(vertices, faces, triangle, v[0], v[1], v[2]);
    int bb_min[3], bb_max[3];
    triangle_voxel_box(v, grid, bb_min, bb_max);
    for (int axis = 0; axis < 3; ++axis) {
        if (bb_min[axis] >= bb_max[axis]) return false;
        brick_min[axis] = (bb_min[axis] - grid.grid_min[axis]) >> BRICK_SHIFT;
        brick_max[axis] = (bb_max[axis] - 1 - grid.grid_min[axis]) >> BRICK_SHIFT;
    }
    return true;
}


// One thread per triangle: the number of bricks its bounding box touches.
static __global__ void count_face_tasks_kernel(
    const float* __restrict__ vertices,
    const int* __restrict__ faces,
    const long long num_faces,
    const GridParams grid,
    int* __restrict__ task_counts
) {
    const long long triangle = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (triangle >= num_faces) return;
    int brick_min[3], brick_max[3];
    int count = 0;
    if (triangle_brick_range(vertices, faces, triangle, grid, brick_min, brick_max))
        count = (brick_max[0] - brick_min[0] + 1) * (brick_max[1] - brick_min[1] + 1) * (brick_max[2] - brick_min[2] + 1);
    task_counts[triangle] = count;
}


void launch_count_face_tasks(
    cudaStream_t stream, const float* vertices, const int* faces, long long num_faces, GridParams grid,
    int* task_counts
) {
    count_face_tasks_kernel<<<(num_faces + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        vertices, faces, num_faces, grid, task_counts
    );
}


// One thread per triangle: writes its tasks into the positions the prefix sum of the counts gave it.
static __global__ void write_face_tasks_kernel(
    const float* __restrict__ vertices,
    const int* __restrict__ faces,
    const long long num_faces,
    const GridParams grid,
    const long long* __restrict__ task_ends,
    const int* __restrict__ task_counts,
    int* __restrict__ task_triangles,
    int* __restrict__ task_bricks
) {
    const long long triangle = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (triangle >= num_faces) return;
    int brick_min[3], brick_max[3];
    if (!triangle_brick_range(vertices, faces, triangle, grid, brick_min, brick_max)) return;
    long long position = task_ends[triangle] - task_counts[triangle];
    for (int bz = brick_min[2]; bz <= brick_max[2]; ++bz)
        for (int by = brick_min[1]; by <= brick_max[1]; ++by)
            for (int bx = brick_min[0]; bx <= brick_max[0]; ++bx) {
                task_triangles[position] = int(triangle);
                task_bricks[position] = pack_task_brick(bx, by, bz);
                ++position;
            }
}


void launch_write_face_tasks(
    cudaStream_t stream, const float* vertices, const int* faces, long long num_faces, GridParams grid,
    const long long* task_ends, const int* task_counts, int* task_triangles, int* task_bricks
) {
    write_face_tasks_kernel<<<(num_faces + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        vertices, faces, num_faces, grid, task_ends, task_counts, task_triangles, task_bricks
    );
}


// ---------------------------------------------------------------------------
// Step 4.2: group the face tasks by brick (same scheme as the records in stage 2)
//
// Count the tasks of every brick, prefix sum, then every task takes a position inside the
// range of its brick. Threads of one warp whose tasks fall into the same brick act as a
// group: the first of them does one atomic add for the whole group.
// ---------------------------------------------------------------------------

// One thread per task: looks up the table slot of its brick and counts the tasks per slot.
static __global__ void count_brick_tasks_kernel(
    const long long num_tasks,
    const int* __restrict__ task_bricks,
    const unsigned long long* __restrict__ brick_keys,
    const long long brick_capacity,
    int* __restrict__ task_slots,
    int* __restrict__ slot_task_counts
) {
    // Every thread of the warp takes part in the warp-wide comparison, also the ones without a task
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int lane = threadIdx.x & 31;
    int slot = -1;
    if (index < num_tasks) {
        int packed = task_bricks[index];
        unsigned long long key = pack_brick_key(packed & 1023, (packed >> 10) & 1023, (packed >> 20) & 1023);
        // A brick without any voxel with content is not in the table: its task is dropped
        slot = int(table_lookup(brick_keys, (unsigned long long)brick_capacity, key));
        task_slots[index] = slot;
    }
    unsigned int same_brick = __match_any_sync(0xFFFFFFFFu, slot);
    if (slot >= 0 && lane == (unsigned int)(__ffs(same_brick) - 1)) {
        atomicAdd(&slot_task_counts[slot], __popc(same_brick));
    }
}


void launch_count_brick_tasks(
    cudaStream_t stream, long long num_tasks, const int* task_bricks,
    const unsigned long long* brick_keys, long long brick_capacity, int* task_slots, int* slot_task_counts
) {
    count_brick_tasks_kernel<<<(num_tasks + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        num_tasks, task_bricks, brick_keys, brick_capacity, task_slots, slot_task_counts
    );
}


// One thread per task: writes its triangle into the range of its brick.
// The order of the triangles inside a range depends on which warp reserves its positions
// first, so it can differ from run to run.
static __global__ void fill_brick_tasks_kernel(
    const long long num_tasks,
    const int* __restrict__ task_triangles,
    const int* __restrict__ task_slots,
    const int* __restrict__ slot_task_ends,
    const int* __restrict__ slot_task_counts,
    int* __restrict__ slot_cursors,
    int* __restrict__ grouped_tasks
) {
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int lane = threadIdx.x & 31;
    // The slot found by count_brick_tasks_kernel: no second look-up
    const int slot = (index < num_tasks) ? task_slots[index] : -1;
    unsigned int same_brick = __match_any_sync(0xFFFFFFFFu, slot);
    unsigned int leader = __ffs(same_brick) - 1;
    // The first thread of a group reserves positions for the whole group and hands the first one to the others
    int first_position = 0;
    if (slot >= 0 && lane == leader) {
        first_position = slot_task_ends[slot] - slot_task_counts[slot]
                         + atomicAdd(&slot_cursors[slot], __popc(same_brick));
    }
    first_position = __shfl_sync(0xFFFFFFFFu, first_position, leader);
    if (slot >= 0) {
        int rank_in_warp = __popc(same_brick & ((1u << lane) - 1u));
        grouped_tasks[first_position + rank_in_warp] = task_triangles[index];
    }
}


void launch_fill_brick_tasks(
    cudaStream_t stream, long long num_tasks, const int* task_triangles, const int* task_slots,
    const int* slot_task_ends, const int* slot_task_counts, int* slot_cursors, int* grouped_tasks
) {
    fill_brick_tasks_kernel<<<(num_tasks + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE, GPU_BLOCK_SIZE, 0, stream>>>(
        num_tasks, task_triangles, task_slots, slot_task_ends, slot_task_counts, slot_cursors, grouped_tasks
    );
}


// ---------------------------------------------------------------------------
// Step 4.3: add the triangles to the voxels they overlap, one thread block per brick
// ---------------------------------------------------------------------------

// The tasks of a brick go through shared memory in batches of this many.
constexpr int FACE_TASK_BATCH = 64;

// Everything a thread needs about one triangle. Computed once per face task by one thread
// and then read by all threads of the block, instead of once per (triangle, voxel).
struct FaceTask {
    FaceTest test;
    float qef[VOXEL_QEF_SIZE];      // what the triangle adds to a voxel it overlaps
    int bb_min[3], bb_max[3];       // bounding box of the triangle: the voxels bb_min .. bb_max - 1
};


// Like the CPU version, the QEF of the plane is multiplied by face_weight before it is added.
__forceinline__ __device__ void prepare_face_task(
    const float* vertices, const int* faces, long long triangle, const GridParams& grid, float face_weight,
    FaceTask& task
) {
    float v[3][3];
    load_triangle(vertices, faces, triangle, v[0], v[1], v[2]);
    float qef[QEF_SIZE];
    triangle_plane_qef(v[0], v[1], v[2], task.test.n, qef);
    for (int entry = 0; entry < VOXEL_QEF_SIZE; ++entry) task.qef[entry] = face_weight * qef[entry];
    prepare_face_test(v, grid, task.test);
    // Compute triangle bounding box in voxel coordinates
    triangle_voxel_box(v, grid, task.bb_min, task.bb_max);
}


// First part of the overlap test: is the voxel inside the bounding box of the triangle?
__forceinline__ __device__ bool voxel_in_task_box(const FaceTask& task, const int coord[3]) {
    for (int axis = 0; axis < 3; ++axis)
        if (coord[axis] < task.bb_min[axis] || coord[axis] >= task.bb_max[axis]) return false;
    return true;
}


// One thread block per brick; thread k owns the k-th voxel with content of the brick.
//
// Shared memory of the block:
//   tasks          one batch of face tasks
//   mask           the 512 bits of the brick
//   voxel_locals   position inside the brick of the k-th voxel with content
//
// The tasks of the brick are handled batch by batch: the first threads of the block prepare
// one task each, then every thread tests its own voxel against the whole batch.
//
// A thread keeps the sum of the triangles that overlap its voxel in its own registers and
// touches the voxel in global memory only after the last batch. A voxel that no triangle of
// the brick overlaps is neither read nor written; a voxel that several triangles overlap is
// still read once and written once. The triangles of a voxel are therefore added to each
// other before they are added to the voxel, while the CPU version adds them to the voxel
// one after the other; the two results can differ by the rounding of float additions.
//
// Nothing is atomic: row first_row + k of voxel_qefs belongs to thread k of this block alone.
// The rows of different bricks do not overlap, and no other kernel runs on these rows at the
// same time (the kernels of a stream run one after the other).
static __global__ void face_qef_bricks_kernel(
    const int* __restrict__ tier_list,
    const int* __restrict__ brick_slots,
    const unsigned long long* __restrict__ brick_keys,
    const int* __restrict__ slot_task_ends,
    const int* __restrict__ slot_task_counts,
    const int* __restrict__ grouped_tasks,
    const float* __restrict__ vertices,
    const int* __restrict__ faces,
    const GridParams grid,
    const float face_weight,
    const unsigned int* __restrict__ brick_masks,
    const int* __restrict__ brick_voxel_ends,
    const int* __restrict__ brick_voxel_counts,
    float* __restrict__ voxel_qefs
) {
    __shared__ FaceTask tasks[FACE_TASK_BATCH];
    __shared__ unsigned int mask[BRICK_MASK_WORDS];
    __shared__ short voxel_locals[BRICK_VOXELS];

    const int brick_index = tier_list[blockIdx.x];
    const int slot = brick_slots[brick_index];
    const int num_tasks = slot_task_counts[slot];
    // No triangle has this brick in its bounding box. The whole block leaves together.
    if (num_tasks == 0) return;
    const int first_task = slot_task_ends[slot] - num_tasks;
    const int num_voxels = brick_voxel_counts[brick_index];
    const int first_row = brick_voxel_ends[brick_index] - num_voxels;
    int brick[3];
    unpack_brick_key(brick_keys[slot], brick);

    // Find the position of the k-th voxel with content: every thread looks at a few of the 512
    // positions, and the rank of a position with content is the k it belongs to.
    if (threadIdx.x < BRICK_MASK_WORDS) mask[threadIdx.x] = brick_masks[brick_index * BRICK_MASK_WORDS + threadIdx.x];
    __syncthreads();
    for (int local = threadIdx.x; local < BRICK_VOXELS; local += blockDim.x)
        if (voxel_has_content(mask, local)) voxel_locals[voxel_rank(mask, local)] = short(local);
    __syncthreads();

    // The block has as many threads as the largest brick of the tier has voxels with content
    const bool has_voxel = threadIdx.x < num_voxels;
    const long long row = first_row + threadIdx.x;
    int coord[3];
    float p[3], sum[VOXEL_QEF_SIZE];
    if (has_voxel) {
        voxel_of_local_index(brick, voxel_locals[threadIdx.x], grid, coord);
        // Voxel min corner
        for (int axis = 0; axis < 3; ++axis) p[axis] = grid.voxel_size[axis] * coord[axis];
        // The sum starts at -0.0: adding the first triangle to it gives exactly that triangle, also where an entry is -0.0
        for (int entry = 0; entry < VOXEL_QEF_SIZE; ++entry) sum[entry] = -0.0f;
    }
    int added = 0;      // number of triangles added to this voxel

    for (int batch = 0; batch < num_tasks; batch += FACE_TASK_BATCH) {
        const int batch_size = min(FACE_TASK_BATCH, num_tasks - batch);
        // A block has at least 128 threads, so there is a thread for every task of the batch
        if (threadIdx.x < batch_size)
            prepare_face_task(vertices, faces, grouped_tasks[first_task + batch + threadIdx.x], grid, face_weight, tasks[threadIdx.x]);
        __syncthreads();
        if (has_voxel) {
            for (int i = 0; i < batch_size; ++i) {
                if (!voxel_in_task_box(tasks[i], coord) || !passes_plane_and_projection_tests(tasks[i].test, p)) continue;
                for (int entry = 0; entry < VOXEL_QEF_SIZE; ++entry) sum[entry] += tasks[i].qef[entry];
                ++added;
            }
        }
        // The next batch overwrites the tasks: wait until every thread has finished reading them
        __syncthreads();
    }

    if (has_voxel && added > 0) {
        // The 9 values of a voxel lie next to each other and are written back with 8-byte stores:
        // 5 stores instead of 9
        unsigned sum_bits[VOXEL_QEF_SIZE];
        for (int entry = 0; entry < VOXEL_QEF_SIZE; ++entry)
            sum_bits[entry] = __float_as_uint(voxel_qefs[row * VOXEL_QEF_SIZE + entry] + sum[entry]);
        store_words_wide(&voxel_qefs[row * VOXEL_QEF_SIZE], sum_bits, VOXEL_QEF_SIZE);
    }
}


void launch_face_qef_bricks(
    cudaStream_t stream, int tier, const int* tier_list, long long tier_size,
    const int* brick_slots, const unsigned long long* brick_keys,
    const int* slot_task_ends, const int* slot_task_counts, const int* grouped_tasks,
    const float* vertices, const int* faces, GridParams grid, float face_weight,
    const unsigned int* brick_masks, const int* brick_voxel_ends, const int* brick_voxel_counts,
    float* voxel_qefs
) {
    if (tier_size == 0) return;
    // One thread per voxel with content: the block is as large as the tier's largest brick
    face_qef_bricks_kernel<<<tier_size, tier_max_voxels(tier), 0, stream>>>(
        tier_list, brick_slots, brick_keys, slot_task_ends, slot_task_counts, grouped_tasks,
        vertices, faces, grid, face_weight, brick_masks, brick_voxel_ends, brick_voxel_counts, voxel_qefs
    );
}
