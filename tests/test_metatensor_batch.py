"""Training batches from MONAI augmentations are passed to the model as plain tensors.

MONAI transforms (RandRotate, ...) return MetaTensor. If a MetaTensor reaches the model, every call to the
torch.compile'd HDiT leaf functions is a Dynamo graph break and they run unfused. The trainer converts the
batch with as_tensor(). This test checks that the conversion keeps the values: with torch.compile disabled the
loss and the gradients are identical.

    K_DIFFUSION_USE_COMPILE=0 PYTHONPATH=. python tests/test_metatensor_batch.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("K_DIFFUSION_USE_COMPILE", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from monai.data import MetaTensor

from wavedit import Config
from wavedit.models import build_model
from wavedit.training.trainer import _plain_tensor

IMAGE = 32  # -> 16^3 wavelet latent; patch 8 -> 2x2 token grid

MODEL_CONFIG = {
    "run_name": "metatensor_test",
    "seed": 0,
    "device": "cpu",
    "precision": "fp32",
    "data": {"conditions": {"age": "numeric"}, "image_size": [IMAGE, IMAGE, IMAGE], "num_workers": 0},
    "model": {
        "patch_size": [8, 8],
        "cond_embed_dim": 16,
        "slice_embed_dim": 16,
        "flow": "cfm",
        "morpheus_scale": 1.0,
        "levels": [
            {"depth": 1, "width": 32, "d_ff": 64, "dropout": 0.0, "self_attn": {"type": "global", "d_head": 16}},
            {"depth": 1, "width": 32, "d_ff": 64, "dropout": 0.0, "self_attn": {"type": "spatio-temporal", "d_head": 16}},
        ],
        "mapping": {"depth": 1, "width": 32, "d_ff": 64, "dropout": 0.0},
    },
    "train": {"num_flow_steps_sampling": 4},
}
CONDITION_BUNDLE = dict(
    condition_config={"age": {"type": "numeric"}},
    condition_ranges={"age": {"min": 20.0, "max": 80.0}},
    categorical_maps={},
    null_conditions={"age": 50.0},
)


def build():
    return build_model(Config.from_dict(MODEL_CONFIG), **CONDITION_BUNDLE)


def test_conversion_keeps_values():
    print("[1] MetaTensor -> plain tensor keeps the values ...")
    x = MetaTensor(torch.randn(2, 1, 4, 4, 4))
    y = _plain_tensor(x)
    assert type(y) is torch.Tensor and torch.equal(y, x.as_tensor())
    t = torch.randn(3)
    assert _plain_tensor(t) is t


def test_loss_and_gradients_identical_without_compile():
    print("[2] same loss and identical gradients for a MetaTensor batch and its plain tensor ...")
    g = torch.Generator().manual_seed(7)
    images = torch.randn(2, 1, IMAGE, IMAGE, IMAGE, generator=g)
    conditions = {"age": torch.rand(2, 1, generator=g)}
    results = []
    for inp in (_plain_tensor(MetaTensor(images.clone())), images.clone()):
        torch.manual_seed(0)
        model = build().train()
        torch.manual_seed(3)
        loss = model.loss(inp, conditions, global_step=0)
        loss.backward()
        grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
        results.append((loss.item(), grads))
    assert results[0][0] == results[1][0], results
    assert torch.equal(results[0][1], results[1][1])
    print(f"      loss={results[0][0]:.6f} in both cases; gradients identical")


def main():
    test_conversion_keeps_values()
    test_loss_and_gradients_identical_without_compile()
    print("\nMETATENSOR BATCH TEST PASSED")


if __name__ == "__main__":
    main()
