import subprocess
from pathlib import Path

import modal

TEST_DIRECTORY = Path(__file__).parent.resolve()

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(uv_project_dir=str(TEST_DIRECTORY))
    .add_local_file(
        TEST_DIRECTORY / "test_grouped_gemm.py",
        remote_path="/gpu-tests/test_grouped_gemm.py",
    )
)

app = modal.App("astral-build-grouped-gemm-gpu-tests")


@app.function(image=image, gpu="A100", timeout=900)
def test() -> None:
    subprocess.run(
        ["python", "-m", "pytest", "-v", "/gpu-tests/test_grouped_gemm.py"],
        check=True,
    )
