#!/usr/bin/env python3
"""
Test all wheels from a GitHub release using test_modal.py.

This script downloads all wheels from the specified release and runs
test_modal.py for each one. Only x86_64 wheels are tested since Modal
only supports x86_64 architecture GPUs.

Requires:
- GITHUB_TOKEN environment variable set for downloading release assets
- modal CLI installed and authenticated
- gh CLI installed (used for downloading releases)

Run with:
    python test_all_wheels.py
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

# Configuration
REPO = "astral-sh/build-grouped-gemm"
RELEASE_TAG = "v0.3.0-r1"
TEST_SCRIPT = "test_modal.py"

# CUDA versions to test for each PyTorch major.minor version
CUDA_TEST_VERSIONS: dict[str, list[str]] = {
    "2.4": ["12.1", "12.4"],
    "2.5": ["12.1", "12.4"],
    "2.6": ["12.4", "12.6"],
    "2.7": ["12.6", "12.8"],
    "2.8": ["12.6", "12.8", "12.9"],
    "2.9": ["12.6", "12.8", "12.9"],
}


def check_github_token():
    """Check if GITHUB_TOKEN is set."""
    if not os.environ.get("GITHUB_TOKEN"):
        print("ERROR: GITHUB_TOKEN environment variable is not set")
        print("Please set it with: export GITHUB_TOKEN=your_token")
        sys.exit(1)


def check_gh_cli():
    """Check if gh CLI is available."""
    try:
        subprocess.run(["gh", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("ERROR: gh CLI is not installed or not in PATH")
        print("Please install it from: https://cli.github.com/")
        sys.exit(1)


def check_modal_cli():
    """Check if modal CLI is available."""
    try:
        subprocess.run(["modal", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("ERROR: modal CLI is not installed or not in PATH")
        print("Please install it with: pip install modal")
        sys.exit(1)


def get_release_wheels() -> List[str]:
    """Get list of wheel files from the release."""
    print(f"Fetching wheel list from {REPO} release {RELEASE_TAG}...")

    result = subprocess.run(
        [
            "gh",
            "release",
            "view",
            RELEASE_TAG,
            "--repo",
            REPO,
            "--json",
            "assets",
            "--jq",
            '.assets[] | select(.name | endswith(".whl")) | .name',
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    wheels = [
        line.strip() for line in result.stdout.strip().split("\n") if line.strip()
    ]
    print(f"Found {len(wheels)} wheels in release")
    return wheels


def filter_x86_64_wheels(wheels: List[str]) -> List[str]:
    """Filter to only x86_64 wheels since Modal only supports x86_64 GPUs."""
    x86_wheels = [w for w in wheels if "x86_64" in w]
    print(
        f"Filtered to {len(x86_wheels)} x86_64 wheels (Modal only supports x86_64 GPUs)"
    )
    return x86_wheels


def download_wheel(wheel_name: str, output_dir: Path) -> Path:
    """Download a wheel from the release."""
    output_path = output_dir / wheel_name

    if output_path.exists():
        print(f"  Wheel already exists: {wheel_name}")
        return output_path

    print(f"  Downloading {wheel_name}...")
    subprocess.run(
        [
            "gh",
            "release",
            "download",
            RELEASE_TAG,
            "--repo",
            REPO,
            "--pattern",
            wheel_name,
            "--dir",
            str(output_dir),
            "--clobber",
        ],
        check=True,
        capture_output=True,
    )

    return output_path


def parse_wheel_filename(wheel_name: str) -> Dict[str, str]:
    """Parse the wheel filename to extract build information."""
    pattern = r"grouped_gemm-(?P<version>[^+]+)\+cu(?P<cuda_ver>[\d.]+)torch(?P<torch_ver>[\d.]+)cxx11abi(?P<cxx11_abi>\w+)-cp(?P<py_ver>\d+)-"
    match = re.search(pattern, wheel_name)
    if not match:
        raise ValueError(f"Could not parse wheel filename: {wheel_name}")

    info = match.groupdict()
    # Extract torch major.minor version
    torch_parts = info["torch_ver"].split(".")
    info["torch_xy"] = f"{torch_parts[0]}.{torch_parts[1]}"
    return info


def create_test_script_for_wheel(wheel_path: Path, output_script: Path) -> bool:
    """
    Create a modified test script for a specific wheel.
    Returns True if the wheel should be tested, False if it should be skipped.
    """
    wheel_name = wheel_path.name
    wheel_info = parse_wheel_filename(wheel_name)
    torch_xy = wheel_info["torch_xy"]

    # Check if we have CUDA test versions for this PyTorch version
    if torch_xy not in CUDA_TEST_VERSIONS:
        print(f"  ⚠️  Skipping wheel: No CUDA test configuration for PyTorch {torch_xy}")
        return False

    # Read the original test script
    with open(TEST_SCRIPT, "r") as f:
        content = f.read()

    # Replace the WHEEL_PATH
    content = re.sub(r'WHEEL_PATH = ".*?"', f'WHEEL_PATH = "{wheel_name}"', content)

    # Replace the CUDA_TEST_VERSIONS to match only this PyTorch version
    cuda_versions = CUDA_TEST_VERSIONS[torch_xy]
    cuda_dict = f'    "{torch_xy}": {cuda_versions},'
    content = re.sub(
        r"CUDA_TEST_VERSIONS: dict\[str, list\[str\]\] = \{[^}]+\}",
        f"CUDA_TEST_VERSIONS: dict[str, list[str]] = {{\n{cuda_dict}\n}}",
        content,
        flags=re.DOTALL,
    )

    # Write the modified script
    with open(output_script, "w") as f:
        f.write(content)

    return True


def run_test(test_script: Path, wheel_name: str) -> bool:
    """Run the test script and return True if successful."""
    print(f"  Running tests for {wheel_name}...")
    print(f"  Command: modal run {test_script}")

    try:
        # Run modal test
        result = subprocess.run(
            ["modal", "run", str(test_script)],
            cwd=test_script.parent,
            check=True,
            capture_output=False,  # Show output in real-time
        )
        print(f"  ✅ Tests passed for {wheel_name}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"  ❌ Tests failed for {wheel_name}")
        print(f"     Exit code: {e.returncode}")
        return False


def main():
    """Main entry point."""
    print("=" * 80)
    print("Grouped GEMM Release Wheel Test Suite")
    print("=" * 80)
    print(f"Repository: {REPO}")
    print(f"Release: {RELEASE_TAG}")
    print("=" * 80)
    print()

    # Check prerequisites
    check_github_token()
    check_gh_cli()
    check_modal_cli()

    # Get list of wheels
    wheels = get_release_wheels()
    wheels = filter_x86_64_wheels(wheels)

    if not wheels:
        print("ERROR: No x86_64 wheels found in release")
        sys.exit(1)

    print()
    print("=" * 80)
    print(f"Testing {len(wheels)} wheels")
    print("=" * 80)
    print()

    # Create a temporary directory for downloads
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)

        results = {}
        skipped = []

        for i, wheel_name in enumerate(wheels, 1):
            print(f"\n[{i}/{len(wheels)}] Processing {wheel_name}")
            print("-" * 80)

            try:
                # Parse wheel info
                wheel_info = parse_wheel_filename(wheel_name)

                # Download wheel
                wheel_path = download_wheel(wheel_name, tmpdir_path)

                # Create modified test script with a simple name (Modal doesn't allow periods in filenames)
                test_script_path = tmpdir_path / f"test_wheel_{i}.py"
                should_test = create_test_script_for_wheel(wheel_path, test_script_path)

                if not should_test:
                    skipped.append(wheel_name)
                    continue

                # Run the test
                success = run_test(test_script_path, wheel_name)
                results[wheel_name] = success

            except Exception as e:
                print(f"  ❌ Error processing {wheel_name}: {e}")
                results[wheel_name] = False

    # Print summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    print(f"Total wheels: {len(wheels)}")
    print(f"Tested: {len(results)}")
    print(f"Skipped: {len(skipped)}")
    print()

    if skipped:
        print("Skipped wheels:")
        for wheel in skipped:
            print(f"  - {wheel}")
        print()

    if results:
        passed = [w for w, success in results.items() if success]
        failed = [w for w, success in results.items() if not success]

        print(f"Passed: {len(passed)}/{len(results)}")
        if passed:
            for wheel in passed:
                print(f"  ✅ {wheel}")

        print()
        print(f"Failed: {len(failed)}/{len(results)}")
        if failed:
            for wheel in failed:
                print(f"  ❌ {wheel}")

        print("=" * 80)

        if failed:
            print(f"\n❌ {len(failed)} test(s) failed")
            sys.exit(1)
        else:
            print(f"\n✅ All {len(results)} tests passed!")
    else:
        print("⚠️  No wheels were tested")


if __name__ == "__main__":
    main()
