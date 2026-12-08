# O-Voxel: A Native 3D Representation

**O-Voxel** is a sparse, voxel-based native 3D representation designed for high-quality 3D generation and reconstruction. Unlike traditional methods that rely on fields (e.g., Occupancy fields, SDFs), O-Voxel utilizes a **Flexible Dual Grid** formulation to robustly represent surfaces with arbitrary topology (including non-manifold and open surfaces) and **volumetric surface properties** such as Physically-Based Rendering (PBR) material attributes.

This library provides an efficient implementation for the instant bidirectional conversion between Meshes and O-Voxels, along with tools for sparse voxel compression, serialization, and rendering.

## CUDA Mesh-to-Flexible-Dual-Grid

This repository adds a CUDA implementation of `mesh_to_flexible_dual_grid`. When the input mesh is on the GPU, the whole conversion runs on the GPU and produces exactly the same voxels and edge flags as the CPU implementation of TRELLIS.2. The dual vertices differ slightly because floating-point numbers are added in a different order (see the correctness table below).

Version 0.0.2 is a new design that gives every thread a similar amount of work. The scan of each triangle is cut into segments of at most 16 grid points, so a large triangle simply gets more threads. The crossings are then grouped by bricks of 8×8×8 voxels, and one thread block adds up each brick in shared memory.

Matching the CPU voxel by voxel needs care with rounding. One important case is the cross product that gives the normal of a triangle. CUDA can fuse a multiply and an add into one FMA instruction, which rounds differently from the CPU. For a nearly degenerate triangle, this can turn a zero normal into a tiny non-zero one, which normalization then blows up to a unit vector. We therefore compile with `--fmad=false`, so multiplications and additions round as on the CPU. The scan uses single precision and switches to double precision only where single precision might pick a different voxel.

![Overview](assets/overview.webp)

## Key Features

- **🧱 Flexible Dual Grid**: A geometry representation that solves a enhanced QEF (Quadratic Error Function) to accurately capture sharp features and open boundaries without requiring watertight meshes.
- **🎨 Volumetric PBR Attributes**: Native support for physically-based rendering properties (Base Color, Metallic, Roughness, Opacity) aligned with the sparse voxel grid.
- **⚡ Instant Bidirectional Conversion**: Rapid `Mesh <-> O-Voxel` conversion without expensive SDF evaluation, flood-filling, or iterative optimization.
- **💾 Efficient Compression**: Supports custom `.vxz` format for compact storage of sparse voxel structures using Z-order/Hilbert curve encoding.
- **🛠️ Production Ready**: Tools to export converted assets directly to `.glb` with UV unwrapping and texture baking.

## CUDA Performance

We compare version 0.0.2 of this repository with version 0.0.1 and with [`yuyujunjun/o-voxel-gpu`](https://github.com/yuyujunjun/o-voxel-gpu), and we use the CPU implementation of TRELLIS.2 as the reference. All numbers come from runs on an NVIDIA GeForce RTX 4090 with PyTorch 2.14.1 and CUDA 13.0. Every method uses a face weight of 1.0, a boundary weight of 0.2 and a regularization weight of 0.01.

- `yuyujunjun`: `yuyujunjun/o-voxel-gpu` at commit `fa9ae23`, called with `return_voxel_only=False`.
- `0.0.1`: this repository at tag `v0.0.1` (commit `e477c69`).
- `0.0.2`: this repository at version 0.0.2.

We use three inputs.

- **Test mesh**: a mesh with 280,333 triangles.
- **`rec_helmet.glb`**: the helmet mesh from `yuyujunjun/o-voxel-gpu`, with 593,452 triangles.
- **Test mesh, subdivided**: the test mesh after the subdivision option of `yuyujunjun/o-voxel-gpu`, which splits large triangles before the conversion. We use its recommended thresholds (about 5 / grid²) and its default of at most 12 rounds, so each grid gets its own mesh with 649,662 / 1,979,660 / 8,270,932 triangles.

In the runtime and memory tables, each cell lists the values on the 256³ / 512³ / 1024³ grids.

**Runtime of one whole call (ms)**

| Input | CPU | yuyujunjun | 0.0.1 | 0.0.2 |
| --- | ---: | ---: | ---: | ---: |
| Test mesh | 841.7 / 4511.4 / 20050.8 | 26.69 / 123.37 / 622.68 | 9.16 / 23.99 / 87.90 | 3.03 / 5.62 / 17.68 |
| `rec_helmet.glb` | 279.7 / 430.7 / 1078.2 | 5.54 / 10.00 / 14.43 | 1.58 / 2.31 / 5.74 | 1.61 / 1.27 / 2.11 |
| Test mesh, subdivided | 1369.2 / 8595.8 / 41081.0 | 14.10 / 66.17 / out of memory | 8.03 / 34.60 / 162.23 | 3.83 / 12.45 / 54.29 |

Each GPU time is the mean of 20 calls after 3 warm-up calls, with the methods run in turn. The CPU time is a single call. For the subdivided test mesh, the subdivision itself takes another 39.6 / 104.5 / 457.4 ms (measured with PyTorch 2.6.0, which has the pytorch3d it needs), and `yuyujunjun` runs out of memory at 1024³ because one call needs more than 60 GB of GPU memory.

**Peak memory of one whole call (MB)**

| Input | CPU | yuyujunjun | 0.0.1 | 0.0.2 |
| --- | ---: | ---: | ---: | ---: |
| Test mesh | 173.7 / 906.3 / 3768.3 | 2164.2 / 2354.5 / 4432.6 (+19.5) | 107.2 / 411.5 / 1818.0 | 104.6 / 403.8 / 1590.4 |
| `rec_helmet.glb` | 80.8 / 114.1 / 258.2 | 2200.8 / 4872.6 / 4883.4 (+41.2) | 86.7 / 129.8 / 370.8 | 62.5 / 87.5 / 207.1 |
| Test mesh, subdivided | 219.1 / 977.8 / 4040.9 | 2217.5 (+45.1) / 16291.6 (+137.5) / out of memory | 148.6 / 642.7 / 2765.0 | 151.8 / 627.5 / 2660.5 |

For the GPU versions this is the peak of the memory allocated through PyTorch, including the input mesh. For the CPU version it is the increase of the resident host memory during the call. `yuyujunjun` also allocates memory outside PyTorch when it sorts, and this amount is given in brackets (for the subdivided test mesh, after each value).

**Correctness against the CPU version on the 512³ grid**

| | CPU (shuffled) vs. CPU | yuyujunjun vs. CPU | 0.0.1 vs. CPU | 0.0.2 vs. CPU |
| --- | ---: | ---: | ---: | ---: |
| **Test mesh** | | | | |
| Voxels compared | 4,689,242 | 4,689,242 | 4,689,242 | 4,689,242 |
| Same voxel set | yes | yes | yes | yes |
| Same flags | yes | yes | yes | yes |
| Vertex distance (10⁻³ voxels) | 2.14 / 1.16 / 2.65 / 9.64 | 6.53 / 6.07 / 12.68 / 113.89 | 5.17 / 3.84 / 5.64 / 111.07 | 4.32 / 3.07 / 5.24 / 80.43 |
| **`rec_helmet.glb`** | | | | |
| Voxels compared | 296,331 | 296,331 | 296,331 | 296,331 |
| Same voxel set | yes | yes | yes | yes |
| Same flags | yes | yes | yes | yes |
| Vertex distance (10⁻³ voxels) | 4.89 / 8.74 / 11.60 / 19.83 | 26.28 / 67.95 / 102.91 / 203.06 | 5.45 / 8.68 / 11.45 / 20.26 | 5.47 / 9.26 / 12.13 / 21.15 |
| **Test mesh, subdivided** | | | | |
| Voxels compared | 4,689,242 | 4,689,242 | 4,689,242 | 4,689,242 |
| Same voxel set | yes | yes | yes | yes |
| Same flags | yes | yes | yes | yes |
| Vertex distance (10⁻³ voxels) | 3.68 / 3.92 / 6.13 / 26.92 | 8.05 / 8.58 / 18.41 / 137.40 | 5.99 / 5.00 / 7.39 / 124.63 | 5.47 / 5.31 / 7.86 / 94.99 |

The vertex distance is the distance between the dual vertex of a voxel and the one of the CPU version, in units of the voxel size. It lists the mean / 90% / 95% / 99% over all voxels. The CPU run with shuffled triangles is a reference for the effect of a different summation order. On the 256³ and 1024³ grids, every method that runs also produces exactly the same voxels and flags as the CPU version.

## Installation

### Install a prebuilt wheel

Prebuilt wheels for many combinations of Python, PyTorch and CUDA are attached to the [releases](https://github.com/quantaji/o-voxel-gpu/releases) and listed on [one page](https://quantaji.github.io/o-voxel-gpu/). A wheel only works with the exact PyTorch and CUDA version it was built for, so the command below reads both from the installed PyTorch and asks pip for that wheel.

```bash
VERSION=0.0.2
TORCH=$(python -c "import torch; print(torch.__version__.split('+')[0] + '.cu' + torch.version.cuda.replace('.', ''))")
pip install "o_voxel==$VERSION+torch$TORCH" -f https://quantaji.github.io/o-voxel-gpu/
```

### Build a CUDA wheel

```bash
./build_wheel_cuda.sh --python 3.8 --torch 2.4.0 --cuda 11.8
```

The wheel is written to:

```text
wheels/
```

The build script uses a public CUDA devel Docker image, copies the repository into the container-local `/tmp` build directory, and writes only the final wheel to `wheels/`. Building `o_voxel._C` does not require `cumesh` or `flex_gemm`. They are only needed by `o_voxel.postprocess` and are listed in the optional dependency group `postprocess` of `pyproject.toml`.

To build the wheels for all supported combinations of Python, PyTorch and CUDA, run:

```bash
./batch_compile_wheels_cuda.sh
```

Install the generated wheel with:

```bash
pip install wheels/o_voxel-*.whl
```

## Quick Start

> See also the [examples](examples) directory for more detailed usage.

### 1. Convert Mesh to O-Voxel [[link]](examples/mesh2ovox.py)
Convert a standard 3D mesh (with textures) into the O-Voxel representation.

```python
asset = trimesh.load("path/to/mesh.glb")

# 1. Geometry Voxelization (Flexible Dual Grid)
# Returns: occupied indices, dual vertices (QEF solution), and edge intersected
mesh = asset.to_mesh()
vertices = torch.from_numpy(mesh.vertices).float()
faces = torch.from_numpy(mesh.faces).long()
# Pass vertices.cuda() and faces.cuda() instead to run the conversion on the GPU
voxel_indices, dual_vertices, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
    vertices, faces,
    grid_size=RES,                              # Resolution
    aabb=[[-0.5,-0.5,-0.5],[0.5,0.5,0.5]],      # Axis-aligned bounding box
    face_weight=1.0,                            # Face term weight in QEF
    boundary_weight=0.2,                        # Boundary term weight in QEF
    regularization_weight=1e-2,                 # Regularization term weight in QEF
    timing=True
)
## sort to ensure align between geometry and material voxelization
vid = o_voxel.serialize.encode_seq(voxel_indices)
mapping = torch.argsort(vid)
voxel_indices = voxel_indices[mapping]
dual_vertices = dual_vertices[mapping]
intersected = intersected[mapping]

# 2. Material Voxelization (Volumetric Attributes)
# Returns: dict containing 'base_color', 'metallic', 'roughness', etc.
voxel_indices_mat, attributes = o_voxel.convert.textured_mesh_to_volumetric_attr(
    asset,
    grid_size=RES,
    aabb=[[-0.5,-0.5,-0.5],[0.5,0.5,0.5]],
    timing=True
)
## sort to ensure align between geometry and material voxelization
vid_mat = o_voxel.serialize.encode_seq(voxel_indices_mat)
mapping_mat = torch.argsort(vid_mat)
attributes = {k: v[mapping_mat] for k, v in attributes.items()}

# Save to compressed .vxz format
## packing
dual_vertices = dual_vertices * RES - voxel_indices
dual_vertices = (torch.clamp(dual_vertices, 0, 1) * 255).type(torch.uint8)
intersected = (intersected[:, 0:1] + 2 * intersected[:, 1:2] + 4 * intersected[:, 2:3]).type(torch.uint8)
attributes['dual_vertices'] = dual_vertices
attributes['intersected'] = intersected
o_voxel.io.write("ovoxel_helmet.vxz", voxel_indices, attributes)
```

### 2. Recover Mesh from O-Voxel [[link]](examples/ovox2mesh.py)
Reconstruct the surface mesh from the sparse voxel data.

```python
# Load data
coords, data = o_voxel.io.read("path/to/ovoxel.vxz")
dual_vertices = data['dual_vertices']
intersected = data['intersected']
base_color = data['base_color']
## ... other attributes omitted for brevity

# Depack
dual_vertices = dual_vertices / 255
intersected = torch.cat([
    intersected % 2,
    intersected // 2 % 2,
    intersected // 4 % 2,
], dim=-1).bool()

# Extract Mesh
# O-Voxel connects dual vertices to form quads, optionally splitting them 
# based on geometric features.
rec_verts, rec_faces = o_voxel.convert.flexible_dual_grid_to_mesh(
    coords.cuda(), 
    dual_vertices.cuda(), 
    intersected.cuda(), 
    split_weight=None, # Auto-split based on min angle if None
    grid_size=RES,
    aabb=[[-0.5,-0.5,-0.5],[0.5,0.5,0.5]],
)
```

### 3. Export to GLB [[link]](examples/ovox2glb.py)
For visualization in standard 3D viewers, you can clean, UV-unwrap, and bake the volumetric attributes into textures.

```python
# Assuming you have the reconstructed verts/faces and volume attributes
mesh = o_voxel.postprocess.to_glb(
    vertices=rec_verts,
    faces=rec_faces,
    attr_volume=attr_tensor, # Concatenated attributes
    coords=coords,
    attr_layout={'base_color': slice(0,3), 'metallic': slice(3,4), ...}, 
    grid_size=RES,
    aabb=[[-0.5,-0.5,-0.5],[0.5,0.5,0.5]],
    decimation_target=100000,
    texture_size=2048,
    verbose=True,
)
mesh.export("rec_helmet.glb")
```

### 4. Voxel Rendering [[link]](examples/render_ovox.py)
Render the voxel representation directly.

```python
# Load data
coords, data = o_voxel.io.read("ovoxel_helmet.vxz")
position = (coords / RES - 0.5).cuda()
base_color = (data['base_color'] / 255).cuda()

# Render
renderer = o_voxel.rasterize.VoxelRenderer(
    rendering_options={"resolution": 512, "ssaa": 2}
)
output = renderer.render(
    position=position,          # Voxel centers
    attrs=base_color,           # Color/Opacity etc.
    voxel_size=1.0/RES,
    extrinsics=extr,
    intrinsics=intr
)
# output.attr contains the rendered image (C, H, W)
```

## API Overview

### `o_voxel.convert`
Core algorithms for the conversion between meshes and O-Voxels.
*   `mesh_to_flexible_dual_grid`: Determines the active sparse voxels and solves the QEF to determine dual vertex positions within voxels based on mesh-voxel grid intersections. It runs on the GPU when `vertices` and `faces` are CUDA tensors, and on the CPU otherwise.
*   `flexible_dual_grid_to_mesh`: Reconnects dual vertices to form a surface.
*   `textured_mesh_to_volumetric_attr`: Samples texture maps into voxel space.

### `o_voxel.io`
Handles sparse voxel file I/O operations.
*   **Formats**: `.npz` (NumPy), `.ply` (Point Cloud), `.vxz` (Custom compressed, recommended).
*   **Functions**: `read()`, `write()`.

### `o_voxel.serialize`
Utilities for spatial hashing and ordering.
*   `encode_seq` / `decode_seq`: Converts 3D coordinates to/from Morton codes (Z-order) or Hilbert curves for efficient storage and processing.

### `o_voxel.rasterize`
*   `VoxelRenderer`: A lightweight renderer for sparse voxel visualization during training.

### `o_voxel.postprocess`
*   `to_glb`: A comprehensive pipeline for mesh cleaning, remeshing, UV unwrapping, and texture baking.
