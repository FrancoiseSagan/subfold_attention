"""Build script for the SubFold-FP4 SM120 CUDA C++ extension."""

from pathlib import Path

import torch
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parent
CSRC = ROOT / "csrc"
_TORCH_TAG = torch.__version__.replace("+", "_")
BUILD_DIR = ROOT / ("build" if _TORCH_TAG.startswith("2.9.") else f"build_{_TORCH_TAG}")
BUILD_DIR.mkdir(exist_ok=True)


def build_extension(verbose: bool = True):
    sources = [
        str(CSRC / "bindings.cpp"),
        str(CSRC / "subfold_stats.cu"),
        str(CSRC / "subfold_rotate.cu"),
        str(CSRC / "subfold_pack.cu"),
        str(CSRC / "subfold_basis.cu"),
        str(CSRC / "subfold_attn_sm120.cu"),
    ]
    extra_cuda_cflags = [
        "-O3",
        "-std=c++20",
        "-gencode=arch=compute_120a,code=sm_120a",
        "--use_fast_math",
        "--ptxas-options=-v",
        "-lineinfo",
    ]
    extra_cflags = ["-O3", "-std=c++20"]
    return load(
        name="_subfold_sm120_ext",
        sources=sources,
        extra_cflags=extra_cflags,
        extra_cuda_cflags=extra_cuda_cflags,
        build_directory=str(BUILD_DIR),
        verbose=verbose,
    )


if __name__ == "__main__":
    ext = build_extension(verbose=True)
    print("Built extension successfully:", ext.__file__)
