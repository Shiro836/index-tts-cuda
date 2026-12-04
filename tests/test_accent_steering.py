"""Tests for v3 Perceiver accent vector loading, single/mixed steering, and API parsing."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from api_server_v2 import _parse_accent_strength, _parse_accent_weights
from indextts.infer_vllm_v2 import GptView, MAX_ACCENT_STRENGTH, _load_accent_vectors


def _first_existing(*paths: str) -> str:
    for p in paths:
        if os.path.isdir(p) and os.path.isfile(os.path.join(p, "accent_vectors.npz")):
            return p
    return paths[0]


V3_MODEL_DIR = _first_existing(
    "/home/forsen/repos/index-finetune/vllm_models/lora_v3_step24000",
    "/home/forsen/tts_models/lora_v3_step24000",
)


def _dummy_view(vecs: dict[str, torch.Tensor]) -> GptView:
    v = GptView.__new__(GptView)
    v.name = "adapter"
    v.model = SimpleNamespace()
    v.tokenizer = SimpleNamespace(sp_model=None)
    v.model_dir = "/tmp/dummy"
    v.lang_tag_map = {}
    v.accent_vectors = vecs
    return v


def test_steer_single_and_mixed_never_mutates_cached_latent():
    v_fr = torch.full((1, 32, 1280), 1.0, dtype=torch.float16)
    v_ru = torch.full((1, 32, 1280), 2.0, dtype=torch.float16)
    view = _dummy_view({"fr": v_fr, "ru": v_ru})

    base = torch.zeros((1, 32, 1280), dtype=torch.float16)
    # Zero strength -> exact same tensor
    assert view.steer_cond_latent(base, "fr", accent_strength=0.0) is base

    # Scalar strength
    s1 = view.steer_cond_latent(base, "fr", accent_strength=3.0)
    assert torch.allclose(s1.float(), torch.full_like(s1, 3.0).float())
    assert base.abs().max().item() == 0.0  # cached base untouched

    # Mixed weights: 1.5*fr (1.0) + 1.5*ru (2.0) = 4.5
    s_mix = view.steer_cond_latent(base, "ru", accent_weights={"fr": 1.5, "ru": 1.5})
    assert torch.allclose(s_mix.float(), torch.full_like(s_mix, 4.5).float())

    # Budget capping: sum=9.0 -> scaled by 6/9 = 2/3 -> 3.0*1.0 + 3.0*2.0 = 9.0
    s_cap = view.steer_cond_latent(base, "ru", accent_weights={"fr": 4.5, "ru": 4.5})
    assert torch.allclose(s_cap.float(), torch.full_like(s_cap, 9.0).float(), atol=1e-2)

    # Scalar capping above 6.0 -> clamped at MAX_ACCENT_STRENGTH (6.0)
    s_hi = view.steer_cond_latent(base, "fr", accent_strength=10.0)
    assert torch.allclose(s_hi.float(), torch.full_like(s_hi, MAX_ACCENT_STRENGTH).float())


def test_parse_accent_api_params():
    assert _parse_accent_strength({}) == 0.0
    assert _parse_accent_strength({"accent_strength": 3.0}) == 3.0
    assert _parse_accent_strength({"accent_strength": 9.0}) == 6.0
    with pytest.raises(ValueError):
        _parse_accent_strength({"accent_strength": -1.0})
    with pytest.raises(ValueError):
        _parse_accent_strength({"accent_strength": "high"})

    assert _parse_accent_weights({}) is None
    assert _parse_accent_weights({"accent_weights": {"FR": 1.5, "ru": 1.5}}) == {"fr": 1.5, "ru": 1.5}
    capped = _parse_accent_weights({"accent_weights": {"fr": 6.0, "ru": 6.0}})
    assert capped == pytest.approx({"fr": 3.0, "ru": 3.0})
    with pytest.raises(ValueError):
        _parse_accent_weights({"accent_weights": {"klingon": 1.5}})
    with pytest.raises(ValueError):
        _parse_accent_weights({"accent_weights": {"fr": -1.0}})


@pytest.mark.skipif(
    not os.path.isfile(os.path.join(V3_MODEL_DIR, "accent_vectors.npz")),
    reason="v3 accent_vectors.npz not on disk",
)
def test_load_all_39_v3_accent_vectors():
    vecs = _load_accent_vectors(V3_MODEL_DIR)
    assert len(vecs) == 39
    assert "fr" in vecs and "ru" in vecs and "hi" in vecs and "sv" in vecs
    assert "en" not in vecs and "zh" not in vecs
    for k, t in vecs.items():
        assert t.shape == (1, 32, 1280)
        assert t.dtype == torch.float16
        assert torch.isfinite(t).all(), f"non-finite vector {k}"
