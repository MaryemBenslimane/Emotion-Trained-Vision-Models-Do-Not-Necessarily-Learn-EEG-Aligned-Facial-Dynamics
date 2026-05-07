"""Forward-hook utilities for activation extraction.

This repository accompanies an anonymous NeurIPS 2026 submission.

Centralises the small bookkeeping needed to register / remove forward hooks
on every leaf module of a model so that extractors don't each re-implement
the same boilerplate.

Usage
-----
::

    from src.activations.hooks import hook_all_leaves
    activations, handles = hook_all_leaves(model)
    _ = model(x)
    for h in handles: h.remove()
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

# Module types whose activations are captured
HOOK_TYPES = (
    nn.Conv2d,
    nn.BatchNorm2d,
    nn.BatchNorm1d,
    nn.ReLU,
    nn.ReLU6,
    nn.PReLU,
    nn.MaxPool2d,
    nn.AdaptiveAvgPool2d,
    nn.AvgPool2d,
    nn.Linear,
)


def hook_all_leaves(
    model: nn.Module,
    hook_types: tuple = HOOK_TYPES,
) -> Tuple[Dict[str, np.ndarray], List]:
    """Register forward hooks on every leaf module that returns a tensor.

    Only module types in *hook_types* are instrumented; container modules
    (those with children) are skipped to avoid double-counting.

    After a forward pass, ``activations`` will be populated with entries of
    shape ``(batch_size, flattened_units)`` for each captured layer.

    Parameters
    ----------
    model:
        PyTorch model to instrument.
    hook_types:
        Tuple of ``nn.Module`` sub-classes to instrument.

    Returns
    -------
    (activations, handles)
        ``activations``: dictionary populated after each forward pass.
        ``handles``: list of hook handles; call ``h.remove()`` on each to
        clean up.
    """
    activations: Dict[str, np.ndarray] = {}
    handles: List = []

    def make_hook(name: str):
        def _hook(_module, _input, output):
            if torch.is_tensor(output):
                activations[name] = (
                    output.detach().cpu().reshape(output.size(0), -1).numpy()
                )
        return _hook

    for name, mod in model.named_modules():
        if not isinstance(mod, hook_types):
            continue
        # Skip non-leaf modules
        if any(True for _ in mod.children()):
            continue
        handles.append(mod.register_forward_hook(make_hook(name)))

    return activations, handles
