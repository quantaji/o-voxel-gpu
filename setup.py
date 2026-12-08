from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension, IS_HIP_EXTENSION
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
BUILD_TARGET = os.environ.get("BUILD_TARGET", "auto")

if BUILD_TARGET == "auto":
    if IS_HIP_EXTENSION:
        IS_HIP = True
    else:
        IS_HIP = False
else:
    if BUILD_TARGET == "cuda":
        IS_HIP = False
    elif BUILD_TARGET == "rocm":
        IS_HIP = True

if not IS_HIP:
    cc_flag = []
else:
    archs = os.getenv("GPU_ARCHS", "native").split(";")
    cc_flag = [f"--offload-arch={arch}" for arch in archs]

# Package name, version and dependencies are declared in pyproject.toml.
# This file only says how the C++/CUDA extension o_voxel._C is compiled.
setup(
    ext_modules=[
        CUDAExtension(
            name="o_voxel._C",
            sources=[
                # Hashmap functions
                "src/hash/hash.cu",
                # Convert functions
                "src/convert/flexible_dual_grid.cpp",
                "src/convert/volumetic_attr.cpp",
                # Convert functions, GPU version of mesh_to_flexible_dual_grid
                "src/convert/flexible_dual_grid_gpu.cu",
                "src/convert/intersect_qef_gpu.cu",
                "src/convert/face_qef_gpu.cu",
                "src/convert/boundary_qef_gpu.cu",
                "src/convert/solve_qef_gpu.cu",
                ## Serialization functions
                "src/serialize/api.cu",
                "src/serialize/hilbert.cu",
                "src/serialize/z_order.cu",
                # IO functions
                "src/io/svo.cpp",
                "src/io/filter_parent.cpp",
                "src/io/filter_neighbor.cpp",
                # Rasterization functions
                "src/rasterize/rasterize.cu",

                # main
                "src/ext.cpp",
            ],
            include_dirs=[
                os.path.join(ROOT, "third_party/eigen"),
            ],
            extra_compile_args={
                # No C++ standard is set here: BuildExtension adds the one the installed PyTorch
                # needs (C++17 up to PyTorch 2.11, C++20 from 2.12 on). CUDA 11.8 only accepts up to C++17.
                "cxx": ["-O3"],
                # --fmad=false: never merge a multiply and an add into one fused operation.
                # The GPU version of mesh_to_flexible_dual_grid decides which voxel a point falls
                # into by rounding every operation exactly like the CPU version; a fused operation
                # rounds differently and would move points into other voxels.
                "nvcc": ["-O3", "--fmad=false"] + cc_flag,
            }
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
