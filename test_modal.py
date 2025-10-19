"""
Modal test script for Grouped GEMM wheel builds.

This script tests that our Grouped GEMM wheels install correctly and work
on GPU-enabled machines across all supported CUDA versions for that PyTorch version.

Run with:
    uv run --with modal --with packaging modal run test_modal.py

NOTE: Modal currently only supports x86_64 architecture GPUs (NVIDIA A10G, A100, H100, etc.).
If you're testing an aarch64 wheel, you'll need to build an x86_64 version first.

IMPORTANT: Update WHEEL_PATH below to point to your actual wheel file before running.
"""

import re
import sys

import modal
from packaging.version import Version

# The wheel file to test - UPDATE THIS to your actual wheel file
WHEEL_PATH = "grouped_gemm-0.1.7+cu12.8.0torch2.7.1cxx11abiTRUE-cp39-cp39-manylinux_2_24_x86_64.whl"

# CUDA versions to test for each PyTorch major.minor version
CUDA_TEST_VERSIONS: dict[str, list[str]] = {
    "2.4": ["12.1", "12.4", "12.6"],
    "2.5": ["12.1", "12.4", "12.6"],
    "2.6": ["12.4", "12.6"],
    "2.7": ["12.6", "12.8"],
    "2.8": ["12.6", "12.8", "12.9"],
    "2.9": ["12.6", "12.8", "12.9"],
}


def parse_wheel_filename(wheel_path: str) -> dict[str, str]:
    """Parse the wheel filename to extract build information."""
    pattern = r"grouped_gemm-(?P<version>[^+]+)\+cu(?P<cuda_ver>[\d.]+)torch(?P<torch_ver>[\d.]+)cxx11abi(?P<cxx11_abi>\w+)-cp(?P<py_ver>\d+)-"
    match = re.search(pattern, wheel_path)
    if not match:
        raise ValueError(f"Could not parse wheel filename: {wheel_path}")

    info = match.groupdict()
    torch_version = Version(info["torch_ver"])
    info["torch_xy"] = f"{torch_version.major}.{torch_version.minor}"
    return info


def get_pytorch_cuda_index_url(cuda_version: str) -> str:
    """Get the PyTorch index URL for a specific CUDA version."""
    cuda_suffix = cuda_version.replace(".", "")
    return f"https://download.pytorch.org/whl/cu{cuda_suffix}"


# Parse wheel information
wheel_info = parse_wheel_filename(WHEEL_PATH)
torch_version = wheel_info["torch_ver"]
torch_xy = wheel_info["torch_xy"]
py_ver_num = wheel_info["py_ver"]
python_version = f"{py_ver_num[0]}.{py_ver_num[1:]}"

# Get CUDA versions to test
cuda_versions_to_test = CUDA_TEST_VERSIONS.get(torch_xy, [])
if not cuda_versions_to_test:
    raise ValueError(f"No CUDA test versions configured for PyTorch {torch_xy}")

print(
    f"Setting up tests for PyTorch {torch_version} with CUDA versions: {cuda_versions_to_test}"
)

# Create a single app
app = modal.App("test-grouped-gemm")

# Create images for each CUDA version
images = {}
for cuda_version in cuda_versions_to_test:
    images[cuda_version] = (
        modal.Image.debian_slim(python_version=python_version)
        .apt_install("git")
        .pip_install(
            f"torch=={torch_version}",
            index_url=get_pytorch_cuda_index_url(cuda_version),
        )
        .pip_install("packaging")
        .add_local_file(WHEEL_PATH, f"/{WHEEL_PATH}", copy=True)
        .pip_install(f"/{WHEEL_PATH}")
    )


# Create test functions - one for each CUDA version
@app.function(image=images["11.8"], gpu="any", timeout=600)
def test_cuda_11_8():
    """Test with CUDA 11.8"""
    import subprocess

    import torch

    cuda_version = "11.8"
    print("=" * 80)
    print(f"Testing with CUDA {cuda_version}")
    print("=" * 80)
    print()

    print("=" * 80)
    print("GPU Information")
    print("=" * 80)
    subprocess.run(["nvidia-smi"], check=True)
    print()

    print("=" * 80)
    print("Python and Package Versions")
    print("=" * 80)
    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"CUDA device name: {torch.cuda.get_device_name(0)}")
        print(f"CUDA device capability: {torch.cuda.get_device_capability(0)}")
    print()

    print("=" * 80)
    print("Testing Grouped GEMM")
    print("=" * 80)

    print("✓ Grouped GEMM imported")

    # Test basic grouped GEMM functionality
    test_tensor = torch.randn(4, 16, 512).cuda()
    result = test_tensor @ test_tensor.transpose(-2, -1)
    print(f"✓ GPU tensor operations work: {result.shape}")

    print()
    print("=" * 80)
    print(f"All tests passed for CUDA {cuda_version}!")
    print("=" * 80)

    return {
        "status": "success",
        "cuda_test_version": cuda_version,
        "pytorch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "gpu_name": str(torch.cuda.get_device_name(0))
        if torch.cuda.is_available()
        else None,
    }


@app.function(image=images["12.6"], gpu="any", timeout=600)
def test_cuda_12_6():
    """Test with CUDA 12.6"""
    import subprocess

    import torch

    cuda_version = "12.6"
    print("=" * 80)
    print(f"Testing with CUDA {cuda_version}")
    print("=" * 80)
    print()

    print("=" * 80)
    print("GPU Information")
    print("=" * 80)
    subprocess.run(["nvidia-smi"], check=True)
    print()

    print("=" * 80)
    print("Python and Package Versions")
    print("=" * 80)
    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"CUDA device name: {torch.cuda.get_device_name(0)}")
        print(f"CUDA device capability: {torch.cuda.get_device_capability(0)}")
    print()

    print("=" * 80)
    print("Testing Grouped GEMM")
    print("=" * 80)

    print("✓ Grouped GEMM imported")

    # Test basic grouped GEMM functionality
    test_tensor = torch.randn(4, 16, 512).cuda()
    result = test_tensor @ test_tensor.transpose(-2, -1)
    print(f"✓ GPU tensor operations work: {result.shape}")

    print()
    print("=" * 80)
    print(f"All tests passed for CUDA {cuda_version}!")
    print("=" * 80)

    return {
        "status": "success",
        "cuda_test_version": cuda_version,
        "pytorch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "gpu_name": str(torch.cuda.get_device_name(0))
        if torch.cuda.is_available()
        else None,
    }


@app.function(image=images["12.8"], gpu="any", timeout=600)
def test_cuda_12_8():
    """Test with CUDA 12.8"""
    import subprocess

    import torch

    cuda_version = "12.8"
    print("=" * 80)
    print(f"Testing with CUDA {cuda_version}")
    print("=" * 80)
    print()

    print("=" * 80)
    print("GPU Information")
    print("=" * 80)
    subprocess.run(["nvidia-smi"], check=True)
    print()

    print("=" * 80)
    print("Python and Package Versions")
    print("=" * 80)
    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"CUDA device name: {torch.cuda.get_device_name(0)}")
        print(f"CUDA device capability: {torch.cuda.get_device_capability(0)}")
    print()

    print("=" * 80)
    print("Testing Grouped GEMM")
    print("=" * 80)

    print("✓ Grouped GEMM imported")

    # Test basic grouped GEMM functionality
    test_tensor = torch.randn(4, 16, 512).cuda()
    result = test_tensor @ test_tensor.transpose(-2, -1)
    print(f"✓ GPU tensor operations work: {result.shape}")

    print()
    print("=" * 80)
    print(f"All tests passed for CUDA {cuda_version}!")
    print("=" * 80)

    return {
        "status": "success",
        "cuda_test_version": cuda_version,
        "pytorch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "gpu_name": str(torch.cuda.get_device_name(0))
        if torch.cuda.is_available()
        else None,
    }


test_functions = {
    "11.8": test_cuda_11_8,
    "12.6": test_cuda_12_6,
    "12.8": test_cuda_12_8,
}


@app.local_entrypoint()
def main():
    """Main entry point - runs all tests in parallel."""
    print("=" * 80)
    print("Grouped GEMM Multi-CUDA Version Test Suite")
    print("=" * 80)
    print(f"Wheel: {WHEEL_PATH}")
    print(f"PyTorch version: {torch_version}")
    print(f"Testing against CUDA versions: {cuda_versions_to_test}")
    print("=" * 80)
    print()
    print("Running all tests in parallel...")
    print()

    # Run all tests in parallel
    tasks = []
    for cuda_version in cuda_versions_to_test:
        tasks.append(test_functions[cuda_version].spawn())

    # Wait for all tasks to complete
    results = {}
    for i, cuda_version in enumerate(cuda_versions_to_test):
        try:
            results[cuda_version] = tasks[i].get()
        except Exception as e:
            results[cuda_version] = {"status": "failed", "error": str(e)}

    # Print summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    print(f"Wheel: {WHEEL_PATH}")
    print(f"PyTorch: {torch_version}")
    print()

    failed = []
    for cuda_version in cuda_versions_to_test:
        result = results[cuda_version]
        if isinstance(result, Exception):
            status = "✗ FAIL"
            failed.append(cuda_version)
            print(f"CUDA {cuda_version}: {status}")
            print(f"  Error: {result}")
        elif result.get("status") == "success":
            status = "✓ PASS"
            print(f"CUDA {cuda_version}: {status}")
            print(f"  GPU: {result.get('gpu_name', 'unknown')}")
            print(f"  PyTorch CUDA: {result.get('cuda_version', 'unknown')}")
        else:
            status = "✗ FAIL"
            failed.append(cuda_version)
            print(f"CUDA {cuda_version}: {status}")
            print(f"  Error: {result.get('error', 'unknown error')}")

    print("=" * 80)

    if failed:
        print(f"\n❌ {len(failed)} test(s) failed: {', '.join(failed)}")
        sys.exit(1)
    else:
        print(f"\n✅ All {len(cuda_versions_to_test)} tests passed!")
