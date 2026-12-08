/*
 * GPU version of mesh_to_flexible_dual_grid_cpu (src/convert/flexible_dual_grid.cpp): entry point.
 *
 * Allocates every array as a torch tensor and runs the six stages in order on PyTorch's
 * current stream. The kernels live in intersect_qef_gpu.cu, face_qef_gpu.cu,
 * boundary_qef_gpu.cu and solve_qef_gpu.cu; flexible_dual_grid_gpu.cuh describes the
 * stages and the arrays.
 *
 * Naming of the prefix sums: an array "x_ends" is the running total of the array
 * "x_counts"; item i owns the positions x_ends[i] - x_counts[i] .. x_ends[i] - 1.
 */

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <initializer_list>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include "api.h"
#include "flexible_dual_grid_gpu.cuh"


namespace {

// Prints how long the steps of a call take. Does nothing when timing is off.
// begin() and end() wait for the GPU to finish what is queued on the stream, so the time
// between them is the real time of the work in between.
// begin()/end() measure one step (one kernel or one group of torch calls);
// module_begin()/module_end() measure a whole module made of several steps.
class StepTimer {
public:
    StepTimer(bool enabled, cudaStream_t stream)
        : enabled_(enabled), stream_(stream), call_start_(std::chrono::steady_clock::now()) {}

    void begin() {
        if (!enabled_) return;
        cudaStreamSynchronize(stream_);
        step_start_ = std::chrono::steady_clock::now();
    }

    void end(const char* label) {
        if (!enabled_) return;
        print(label, step_start_);
    }

    void module_begin() {
        if (!enabled_) return;
        cudaStreamSynchronize(stream_);
        module_start_ = std::chrono::steady_clock::now();
    }

    void module_end(const char* label) {
        if (!enabled_) return;
        print(label, module_start_);
    }

    // Time since the timer was created, at the start of the call.
    void print_total() {
        if (!enabled_) return;
        print("total, including the waits added by the timer", call_start_);
        std::fflush(stdout);
    }

private:
    void print(const char* label, std::chrono::steady_clock::time_point since) {
        cudaStreamSynchronize(stream_);
        std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - since;
        std::printf("[gpu] %-58s %10.3f ms\n", label, elapsed.count());
    }

    bool enabled_;
    cudaStream_t stream_;
    std::chrono::steady_clock::time_point call_start_;
    std::chrono::steady_clock::time_point step_start_;
    std::chrono::steady_clock::time_point module_start_;
};

}  // namespace


static GridParams read_grid_params(const torch::Tensor& voxel_size, const torch::Tensor& grid_range) {
    const float* voxel_size_ptr = voxel_size.data_ptr<float>();
    const int* grid_range_ptr = grid_range.data_ptr<int>();
    GridParams grid;
    for (int axis = 0; axis < 3; ++axis) {
        grid.voxel_size[axis] = voxel_size_ptr[axis];
        grid.grid_min[axis] = grid_range_ptr[axis];
        grid.grid_max[axis] = grid_range_ptr[3 + axis];
    }
    return grid;
}


// True if the grid is inside the input range the proofs of the single-precision scan cover
// (see "Input range ..." in intersect_qef_gpu.cu).
static bool scan_supports_single_precision(const GridParams& grid) {
    for (int axis = 0; axis < 3; ++axis) {
        if (!(grid.voxel_size[axis] >= 0x1p-20f && grid.voxel_size[axis] <= 0x1p20f)) return false;
        if (grid.grid_min[axis] < -(1 << 22) || grid.grid_max[axis] > (1 << 22)) return false;
    }
    return true;
}


// Smallest power of two that is not below value.
static long long power_of_two_at_least(long long value) {
    long long power = 1;
    while (power < value) power <<= 1;
    return power;
}


static unsigned long long* keys_pointer(torch::Tensor& keys) {
    // torch has no unsigned 64-bit tensor; the kernels read the same bits as unsigned. All bits set is EMPTY_KEY.
    return reinterpret_cast<unsigned long long*>(keys.data_ptr<int64_t>());
}


// The result of a mesh that crosses no grid line inside the grid: no voxel.
static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> empty_result(const torch::Device& device) {
    return std::make_tuple(
        torch::empty({0, 3}, torch::TensorOptions().dtype(torch::kInt32).device(device)),
        torch::empty({0, 3}, torch::TensorOptions().dtype(torch::kFloat32).device(device)),
        torch::empty({0, 3}, torch::TensorOptions().dtype(torch::kBool).device(device))
    );
}


/**
 * Extract flexible dual grid from a triangle mesh on the GPU.
 *
 * @param vertices: float32 CUDA tensor of shape (V, 3), contiguous.
 * @param faces: int32 CUDA tensor of shape (F, 3), contiguous, on the same device as vertices.
 * @param voxel_size: float32 CPU tensor of shape (3,).
 * @param grid_range: int32 CPU tensor of shape (2, 3).
 * @param face_weight, boundary_weight, regularization_weight: same meaning as the CPU version.
 * @param timing: print the time of every step.
 *
 * @return (voxel coordinates int32 (N, 3), dual vertices float32 (N, 3), intersected flags bool (N, 3)),
 *         all on the device of the input. The rows are ordered by brick, and inside a brick by voxel position.
 */
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mesh_to_flexible_dual_grid_gpu(
    const torch::Tensor& vertices,
    const torch::Tensor& faces,
    const torch::Tensor& voxel_size,
    const torch::Tensor& grid_range,
    float face_weight,
    float boundary_weight,
    float regularization_weight,
    bool timing
) {
    const GridParams grid = read_grid_params(voxel_size, grid_range);
    const torch::Device device = vertices.device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device.index());
    StepTimer timer(timing, stream);

    const long long F = faces.size(0);
    const float* v_ptr = vertices.data_ptr<float>();
    const int* f_ptr = faces.data_ptr<int>();

    const auto int32_on_device = torch::TensorOptions().dtype(torch::kInt32).device(device);
    const auto int64_on_device = torch::TensorOptions().dtype(torch::kInt64).device(device);
    const auto float_on_device = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    const auto bool_on_device = torch::TensorOptions().dtype(torch::kBool).device(device);

    if (F == 0) {
        timer.print_total();
        return empty_result(device);
    }
    timer.module_begin();

    ScanParams scan;
    for (int axis = 0; axis < 3; ++axis) {
        scan.inverse_voxel_size[axis] = 1.0 / double(grid.voxel_size[axis]);
        scan.inverse_voxel_size_float[axis] = float(scan.inverse_voxel_size[axis]);
    }
    // Single precision is only tried for the rows and depths of the scan inside the input range its proofs cover
    const bool try_single_precision = scan_supports_single_precision(grid);

    // ================= Stage 1: scan the triangles for intersections =================

    // ---- Step 1.1: list the scan rows of every (triangle, scan direction) ----
    timer.begin();
    torch::Tensor row_counts = torch::empty({F * 3}, int32_on_device);
    launch_count_scan_rows(stream, v_ptr, f_ptr, F, grid, row_counts.data_ptr<int>());
    timer.end("1.1 | kernel | count_scan_rows");

    timer.begin();
    torch::Tensor row_ends = row_counts.cumsum(0, torch::kInt32);
    const long long num_rows = row_ends[F * 3 - 1].item<int>();
    timer.end("1.1 | torch  | prefix sum, read back");
    if (num_rows == 0) {
        timer.print_total();
        return empty_result(device);
    }

    timer.begin();
    torch::Tensor scan_rows = torch::empty({num_rows, 2}, int32_on_device);
    ScanRow* scan_rows_ptr = reinterpret_cast<ScanRow*>(scan_rows.data_ptr<int>());
    launch_write_scan_rows(stream, v_ptr, f_ptr, F, grid, row_ends.data_ptr<int>(), scan_rows_ptr);
    timer.end("1.1 | kernel | write_scan_rows");

    // ---- Step 1.2: count the grid points of every scan row, cut the rows into segments ----
    timer.begin();
    torch::Tensor row_first_point = torch::empty({num_rows}, int32_on_device);
    torch::Tensor row_num_points = torch::empty({num_rows}, int32_on_device);
    launch_count_row_points(
        stream, v_ptr, f_ptr, grid, try_single_precision, scan_rows_ptr, num_rows,
        row_first_point.data_ptr<int>(), row_num_points.data_ptr<int>()
    );
    timer.end("1.2 | kernel | count_row_points");

    timer.begin();
    // Every grid point gets a record, so the records of a row start where the grid points before it end
    torch::Tensor point_ends = row_num_points.cumsum(0, torch::kInt32);
    torch::Tensor segment_ends = (row_num_points + (SEGMENT_POINTS - 1)).floor_divide(SEGMENT_POINTS).cumsum(0, torch::kInt32);
    // Both totals come back in one transfer
    const torch::Tensor scan_totals = torch::stack({point_ends[num_rows - 1], segment_ends[num_rows - 1]}).cpu();
    const long long num_records = scan_totals[0].item<int>();
    const long long num_segments = scan_totals[1].item<int>();
    timer.end("1.2 | torch  | prefix sums, read back");
    if (num_records == 0) {
        timer.print_total();
        return empty_result(device);
    }

    timer.begin();
    torch::Tensor segments = torch::empty({num_segments, 4}, int32_on_device);
    RowSegment* segments_ptr = reinterpret_cast<RowSegment*>(segments.data_ptr<int>());
    launch_write_segments(
        stream, num_rows, row_first_point.data_ptr<int>(), row_num_points.data_ptr<int>(),
        point_ends.data_ptr<int>(), segment_ends.data_ptr<int>(), segments_ptr
    );
    timer.end("1.2 | kernel | write_segments");

    // ---- Step 1.3: scan the segments, one record per grid point ----
    timer.begin();
    torch::Tensor records = torch::empty({num_records, 4}, int32_on_device);
    IntersectionRecord* records_ptr = reinterpret_cast<IntersectionRecord*>(records.data_ptr<int>());
    launch_scan_segments(
        stream, v_ptr, f_ptr, grid, scan, try_single_precision, scan_rows_ptr, segments_ptr, num_segments, records_ptr
    );
    timer.end("1.3 | kernel | scan_segments");

    // The scan rows and the segments were only needed to produce the records. The kernels that
    // read them are already queued on the stream, ahead of anything that could reuse the memory.
    scan_rows = torch::Tensor();
    segments = torch::Tensor();

    // ================= Stage 2: group the records by brick =================

    // A record touches at most 4 bricks, and the grid holds only so many bricks
    long long bricks_in_grid = 1;
    for (int axis = 0; axis < 3; ++axis)
        bricks_in_grid *= (grid.grid_max[axis] - grid.grid_min[axis] + 7) >> BRICK_SHIFT;
    const long long brick_capacity = power_of_two_at_least(std::min(num_records * 4, bricks_in_grid));

    timer.begin();
    torch::Tensor brick_keys = torch::full({brick_capacity}, -1, int64_on_device);
    torch::Tensor slot_record_counts = torch::zeros({brick_capacity}, int32_on_device);
    launch_count_brick_records(
        stream, records_ptr, num_records, grid, keys_pointer(brick_keys), brick_capacity, slot_record_counts.data_ptr<int>()
    );
    timer.end("2   | kernel | count_brick_records");

    timer.begin();
    torch::Tensor slot_record_ends = slot_record_counts.cumsum(0, torch::kInt32);
    // Bricks are numbered in the order of their table slots: slot_brick_ends[slot] - 1 is the brick of a used slot
    torch::Tensor slot_brick_ends = (slot_record_counts > 0).cumsum(0, torch::kInt32);
    const torch::Tensor brick_totals = torch::stack({slot_brick_ends[brick_capacity - 1], slot_record_ends[brick_capacity - 1]}).cpu();
    const long long num_bricks = brick_totals[0].item<int>();
    const long long num_grouped = brick_totals[1].item<int>();
    timer.end("2   | torch  | prefix sums, read back");
    if (num_bricks == 0) {
        timer.print_total();
        return empty_result(device);
    }

    timer.begin();
    torch::Tensor brick_slots = torch::empty({num_bricks}, int32_on_device);
    launch_list_bricks(
        stream, brick_capacity, slot_record_counts.data_ptr<int>(), slot_brick_ends.data_ptr<int>(), brick_slots.data_ptr<int>()
    );
    timer.end("2   | kernel | list_bricks");

    timer.begin();
    torch::Tensor slot_cursors = torch::zeros({brick_capacity}, int32_on_device);
    torch::Tensor grouped_records = torch::empty({num_grouped}, int32_on_device);
    launch_fill_brick_records(
        stream, records_ptr, num_records, grid, keys_pointer(brick_keys), brick_capacity,
        slot_record_ends.data_ptr<int>(), slot_record_counts.data_ptr<int>(), slot_cursors.data_ptr<int>(),
        grouped_records.data_ptr<int>()
    );
    timer.end("2   | kernel | fill_brick_records");

    // ================= Stage 3: accumulate the intersections inside every brick =================

    // ---- Step 3.1: mark the voxels with content, file the bricks under three tiers ----
    timer.begin();
    torch::Tensor brick_masks = torch::empty({num_bricks, BRICK_MASK_WORDS}, int32_on_device);
    torch::Tensor brick_voxel_counts = torch::empty({num_bricks}, int32_on_device);
    torch::Tensor tier_counts = torch::zeros({NUM_TIERS}, int32_on_device);
    torch::Tensor tier_lists = torch::empty({NUM_TIERS, num_bricks}, int32_on_device);
    unsigned int* brick_masks_ptr = reinterpret_cast<unsigned int*>(brick_masks.data_ptr<int>());
    launch_mark_brick_voxels(
        stream, num_bricks, brick_slots.data_ptr<int>(), keys_pointer(brick_keys),
        slot_record_ends.data_ptr<int>(), slot_record_counts.data_ptr<int>(), grouped_records.data_ptr<int>(),
        records_ptr, grid, brick_masks_ptr, brick_voxel_counts.data_ptr<int>(),
        tier_counts.data_ptr<int>(), tier_lists.data_ptr<int>()
    );
    timer.end("3.1 | kernel | mark_brick_voxels");

    // ---- Step 3.2: give every voxel with content its row in the result ----
    timer.begin();
    torch::Tensor brick_voxel_ends = brick_voxel_counts.cumsum(0, torch::kInt32);
    const torch::Tensor voxel_totals = torch::cat({brick_voxel_ends[num_bricks - 1].reshape({1}), tier_counts}).cpu();
    // Every brick holds at least one voxel with content (it has a record, and that record marks a voxel in it), so N > 0
    const long long N = voxel_totals[0].item<int>();
    long long tier_sizes[NUM_TIERS];
    for (int tier = 0; tier < NUM_TIERS; ++tier) tier_sizes[tier] = voxel_totals[1 + tier].item<int>();
    // One row per voxel with content. Stage 3 writes every row of all three arrays.
    torch::Tensor coords = torch::empty({N, 3}, int32_on_device);
    torch::Tensor intersected = torch::empty({N, 3}, bool_on_device);
    torch::Tensor voxel_qefs = torch::empty({N, VOXEL_QEF_SIZE}, float_on_device);
    timer.end("3.2 | torch  | prefix sum, read back, allocate results");

    // ---- Step 3.3: accumulate and write, one launch per tier ----
    // Like the CPU version, the regularization term is only added for a positive weight.
    // With weight 0 every term the accumulation adds for it is 0.
    const float applied_regularization_weight = regularization_weight > 0.0f ? regularization_weight : 0.0f;
    const char* accumulate_labels[NUM_TIERS] = {
        "3.3 | kernel | accumulate_bricks, small", "3.3 | kernel | accumulate_bricks, medium", "3.3 | kernel | accumulate_bricks, large"
    };
    for (int tier = 0; tier < NUM_TIERS; ++tier) {
        timer.begin();
        launch_accumulate_bricks(
            stream, tier, tier_lists.data_ptr<int>() + tier * num_bricks, tier_sizes[tier],
            brick_slots.data_ptr<int>(), keys_pointer(brick_keys),
            slot_record_ends.data_ptr<int>(), slot_record_counts.data_ptr<int>(), grouped_records.data_ptr<int>(),
            records_ptr, v_ptr, f_ptr, grid, brick_masks_ptr, brick_voxel_ends.data_ptr<int>(),
            brick_voxel_counts.data_ptr<int>(), applied_regularization_weight,
            coords.data_ptr<int>(), voxel_qefs.data_ptr<float>(), intersected.data_ptr<bool>()
        );
        timer.end(accumulate_labels[tier]);
    }
    timer.module_end("module | intersect_qef");

    // Records and grouped record indices were only needed by the accumulation inside the bricks
    records = torch::Tensor();
    grouped_records = torch::Tensor();

    // ================= Stage 4: face contributions =================
    if (face_weight > 0.0f) {
        timer.module_begin();

        // ---- Step 4.1: face tasks ----
        timer.begin();
        torch::Tensor task_counts = torch::empty({F}, int32_on_device);
        launch_count_face_tasks(stream, v_ptr, f_ptr, F, grid, task_counts.data_ptr<int>());
        timer.end("4.1 | kernel | count_face_tasks");

        timer.begin();
        torch::Tensor task_ends = task_counts.cumsum(0, torch::kInt64);
        const long long num_tasks = task_ends[F - 1].item<int64_t>();
        timer.end("4.1 | torch  | prefix sum, read back");

        if (num_tasks > 0) {
            timer.begin();
            torch::Tensor task_triangles = torch::empty({num_tasks}, int32_on_device);
            torch::Tensor task_bricks = torch::empty({num_tasks}, int32_on_device);
            launch_write_face_tasks(
                stream, v_ptr, f_ptr, F, grid, reinterpret_cast<const long long*>(task_ends.data_ptr<int64_t>()),
                task_counts.data_ptr<int>(), task_triangles.data_ptr<int>(), task_bricks.data_ptr<int>()
            );
            timer.end("4.1 | kernel | write_face_tasks");

            // ---- Step 4.2: group the face tasks by brick ----
            timer.begin();
            torch::Tensor task_slots = torch::empty({num_tasks}, int32_on_device);
            torch::Tensor slot_task_counts = torch::zeros({brick_capacity}, int32_on_device);
            launch_count_brick_tasks(
                stream, num_tasks, task_bricks.data_ptr<int>(), keys_pointer(brick_keys), brick_capacity,
                task_slots.data_ptr<int>(), slot_task_counts.data_ptr<int>()
            );
            timer.end("4.2 | kernel | count_brick_tasks");

            timer.begin();
            // No read back: the grouped array is as long as the task array, dropped tasks leave its end unused
            torch::Tensor slot_task_ends = slot_task_counts.cumsum(0, torch::kInt32);
            slot_cursors.zero_();
            torch::Tensor grouped_tasks = torch::empty({num_tasks}, int32_on_device);
            launch_fill_brick_tasks(
                stream, num_tasks, task_triangles.data_ptr<int>(), task_slots.data_ptr<int>(),
                slot_task_ends.data_ptr<int>(), slot_task_counts.data_ptr<int>(), slot_cursors.data_ptr<int>(),
                grouped_tasks.data_ptr<int>()
            );
            timer.end("4.2 | torch + kernel | prefix sum, fill_brick_tasks");

            // ---- Step 4.3: add the triangles to the voxels they overlap, one launch per tier ----
            const char* face_labels[NUM_TIERS] = {
                "4.3 | kernel | face_qef_bricks, small", "4.3 | kernel | face_qef_bricks, medium", "4.3 | kernel | face_qef_bricks, large"
            };
            for (int tier = 0; tier < NUM_TIERS; ++tier) {
                timer.begin();
                launch_face_qef_bricks(
                    stream, tier, tier_lists.data_ptr<int>() + tier * num_bricks, tier_sizes[tier],
                    brick_slots.data_ptr<int>(), keys_pointer(brick_keys),
                    slot_task_ends.data_ptr<int>(), slot_task_counts.data_ptr<int>(), grouped_tasks.data_ptr<int>(),
                    v_ptr, f_ptr, grid, face_weight, brick_masks_ptr, brick_voxel_ends.data_ptr<int>(),
                    brick_voxel_counts.data_ptr<int>(), voxel_qefs.data_ptr<float>()
                );
                timer.end(face_labels[tier]);
            }
        }
        timer.module_end("module | face_qef");
    }

    // ================= Stage 5: boundary contributions =================
    if (boundary_weight > 0.0f) {
        timer.module_begin();

        // ---- Step 5.1: boundary edges ----
        // Every triangle has 3 edges, so there are at most 3 * F different edges
        const long long edge_capacity = power_of_two_at_least(F * 3);
        timer.begin();
        torch::Tensor edge_keys = torch::full({edge_capacity}, -1, int64_on_device);
        torch::Tensor edge_counts = torch::zeros({edge_capacity}, int32_on_device);
        launch_count_edges(stream, f_ptr, F, keys_pointer(edge_keys), edge_counts.data_ptr<int>(), edge_capacity);
        timer.end("5.1 | kernel | count_edges");

        timer.begin();
        torch::Tensor boundary_edge_counter = torch::zeros({1}, int32_on_device);
        launch_count_boundary_edges(stream, edge_counts.data_ptr<int>(), edge_capacity, boundary_edge_counter.data_ptr<int>());
        const long long num_boundary_edges = boundary_edge_counter.item<int>();
        timer.end("5.1 | kernel | count_boundary_edges, read back");

        if (num_boundary_edges > 0) {
            timer.begin();
            torch::Tensor boundary_edges = torch::empty({num_boundary_edges}, int64_on_device);
            boundary_edge_counter.zero_();
            launch_write_boundary_edges(
                stream, keys_pointer(edge_keys), edge_counts.data_ptr<int>(), edge_capacity,
                boundary_edge_counter.data_ptr<int>(), keys_pointer(boundary_edges)
            );
            timer.end("5.1 | kernel | write_boundary_edges");

            // ---- Step 5.2: walk along every boundary edge ----
            timer.begin();
            launch_boundary_qef(
                stream, v_ptr, keys_pointer(boundary_edges), num_boundary_edges, grid, boundary_weight,
                keys_pointer(brick_keys), brick_capacity, slot_brick_ends.data_ptr<int>(), brick_masks_ptr,
                brick_voxel_ends.data_ptr<int>(), brick_voxel_counts.data_ptr<int>(), voxel_qefs.data_ptr<float>()
            );
            timer.end("5.2 | kernel | boundary_qef");
        }
        timer.module_end("module | boundary_qef");
    }

    // ================= Stage 6: solve for the dual vertices =================

    // The solve reads only coords and voxel_qefs. What stages 1 to 5 still hold besides the result is
    // released first, so that the arrays of the solve can take that memory. The kernels that read
    // these arrays are already queued on the stream, ahead of anything that could reuse the memory.
    for (torch::Tensor* finished : {
        &row_counts, &row_ends, &row_first_point, &row_num_points, &point_ends, &segment_ends,
        &brick_keys, &slot_record_counts, &slot_record_ends, &slot_brick_ends, &brick_slots, &slot_cursors,
        &brick_masks, &brick_voxel_counts, &brick_voxel_ends, &tier_counts, &tier_lists
    }) {
        *finished = torch::Tensor();
    }

    torch::Tensor dual_vertices = torch::empty({N, 3}, float_on_device);
    timer.module_begin();

    // ---- Step 6.1: unconstrained solve, mark the voxels whose solution falls outside ----
    timer.begin();
    torch::Tensor outside = torch::empty({N}, bool_on_device);
    launch_solve_unconstrained(
        stream, N, grid, coords.data_ptr<int>(), voxel_qefs.data_ptr<float>(),
        dual_vertices.data_ptr<float>(), outside.data_ptr<bool>()
    );
    timer.end("6.1 | kernel | solve_unconstrained");

    timer.begin();
    torch::Tensor outside_voxels = torch::nonzero(outside).flatten().contiguous();
    const long long num_outside = outside_voxels.size(0);
    timer.end("6.1 | torch  | collect the voxels to constrain, read back");

    // ---- Step 6.2: constrained solve for the marked voxels ----
    if (num_outside > 0) {
        timer.begin();
        launch_solve_constrained(
            stream, reinterpret_cast<const long long*>(outside_voxels.data_ptr<int64_t>()), num_outside, grid,
            coords.data_ptr<int>(), voxel_qefs.data_ptr<float>(), dual_vertices.data_ptr<float>()
        );
        timer.end("6.2 | kernel | solve_constrained");
    }
    timer.module_end("module | solve");

    timer.print_total();
    return std::make_tuple(coords, dual_vertices, intersected);
}
