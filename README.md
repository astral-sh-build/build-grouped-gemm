# build-grouped-gemm

Pre-built Linux wheels for [Grouped GEMM](https://github.com/tgale96/grouped_gemm), across
Python, PyTorch, CUDA, and CPU architectures.

## Installation

Following the PyTorch convention, artifacts are published to a separate index for each CUDA
version. Each wheel has a local version suffix that identifies the CUDA and PyTorch versions it
was built against, such as `grouped-gemm==0.3.0+cu.12.8.torch.2.7`, and requires the matching
PyTorch release.

Pre-built wheels are available on [Astral's GPU indexes](https://wheels.astral.sh/index.html).
For example, to install a CUDA 12.8 build:

```console
$ uv add grouped-gemm --index astral-cu128=https://wheels.astral.sh/simple/cu128/
```

This configures the index and uses it as the source for `grouped-gemm`:

```toml
[tool.uv.sources]
grouped-gemm = { index = "astral-cu128" }

[[tool.uv.index]]
name = "astral-cu128"
url = "https://wheels.astral.sh/simple/cu128/"
```

Or, with `uv pip`:

```console
$ uv pip install --index https://wheels.astral.sh/simple/cu128/ grouped-gemm
```

## GPU tests

The `tests/` directory contains a locked uv project that installs the published CUDA 12.8 wheel from the Astral index
alongside its matching CUDA-enabled PyTorch build. Run the tests on a Modal GPU with:

```console
$ modal run tests/modal_app.py
```

Modal installs the locked dependencies in its Linux image and runs the pytest
suite on an NVIDIA A10G. The wheel is not installed on the local machine.

## Supported versions

Wheels are available for the following `grouped-gemm` version:

- [`0.3.0`](https://github.com/astral-sh-build/build-grouped-gemm/releases/tag/v0.3.0-r2)

The latest release, Grouped GEMM 0.3.0, supports the following combinations:

| PyTorch | Python   | `x86_64` CUDA | `aarch64` CUDA |
| ------- | -------- | ------------- | -------------- |
| 2.7.1   | 3.9-3.13 | 12.6, 12.8    | 12.8           |

## License

build-grouped-gemm is licensed under the [Apache License, Version 2.0](LICENSE).

<div align="center">
  <a target="_blank" href="https://astral.sh" style="background:none">
    <img src="https://raw.githubusercontent.com/astral-sh/ruff/main/assets/svg/Astral.svg" alt="Made by Astral">
  </a>
</div>
