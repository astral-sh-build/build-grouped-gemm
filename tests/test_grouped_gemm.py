import importlib
from importlib.metadata import version

import pytest
import torch


@pytest.fixture(scope="module")
def device() -> torch.device:
    assert torch.cuda.is_available(), "The tests must run on a CUDA GPU"
    device = torch.device("cuda")
    return device


def test_published_cuda_wheel(device: torch.device) -> None:
    assert version("grouped-gemm") == "0.3.0+cu.12.8.torch.2.7"
    assert torch.__version__ == "2.7.1+cu128"
    assert torch.version.cuda == "12.8"
    assert torch.cuda.get_device_name(device)


@pytest.mark.parametrize(
    "module_name", ["grouped_gemm", "grouped_gemm.backend", "grouped_gemm.ops"]
)
def test_native_module(device: torch.device, module_name: str) -> None:
    assert importlib.import_module(module_name) is not None


@pytest.mark.parametrize("transposed", [False, True])
def test_grouped_cuda_matmul(device: torch.device, transposed: bool) -> None:
    from grouped_gemm.ops import gmm

    torch.manual_seed(0)
    inputs = torch.randn(
        (8, 16), device=device, dtype=torch.bfloat16, requires_grad=True
    )
    if transposed:
        weights = torch.randn(
            (2, 8, 16), device=device, dtype=torch.bfloat16, requires_grad=True
        )
        expected = torch.cat([inputs[:5] @ weights[0].t(), inputs[5:] @ weights[1].t()])
    else:
        weights = torch.randn(
            (2, 16, 8), device=device, dtype=torch.bfloat16, requires_grad=True
        )
        expected = torch.cat([inputs[:5] @ weights[0], inputs[5:] @ weights[1]])
    batch_sizes = torch.tensor([5, 3], device=device, dtype=torch.int64)
    actual = gmm(inputs, weights, batch_sizes, trans_b=transposed)
    torch.testing.assert_close(actual, expected, atol=5e-2, rtol=5e-2)
    actual.square().mean().backward()
    assert inputs.grad is not None
    assert weights.grad is not None
