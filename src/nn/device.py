"""Choice of the device (CPU or GPU) that runs the networks."""

from __future__ import annotations

import torch


def resolve_device(device: str | torch.device) -> torch.device:
    """Checks a device: ``cpu``, ``cuda``, or ``cuda:N``.

    There is no silent change to the CPU: asking for a GPU that does not exist is an error, so a
    benchmark never reports the times of the CPU as if they were the ones of the GPU.
    """
    try:
        resolved = torch.device(device)
    except RuntimeError:
        resolved = None
    if resolved is None or resolved.type not in ("cpu", "cuda"):
        raise ValueError(f"device must be 'cpu', 'cuda' or 'cuda:N', not {str(device)!r}.")
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"--device {device} was requested, but CUDA is not available.")
        if (resolved.index or 0) >= torch.cuda.device_count():
            raise ValueError(f"{device} does not exist: {torch.cuda.device_count()} GPU(s) visible.")
    return resolved
