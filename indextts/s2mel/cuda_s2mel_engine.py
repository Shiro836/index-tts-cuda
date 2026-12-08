"""Zero-PyTorch-CUDA Python wrapper for libindextts_s2mel.so.

Supports BOTH:
  1. Unmodified production `s2mel.pth` (13L UViT-DiT + 8L WaveNet + 4L InterpolateRegulator +
     MaskGCT FVQ + folded `gpt_layer` Linear(1280, 1024), N-step CFG `cfg_rate = 0.7`)
  2. Distilled `WarmS2Mel4NFE` (4-step CFG-free `cfg_rate = 0.0`, no `gpt_layer`)

Never initializes `torch.cuda`: all checkpoint reading and weight_norm / gpt_layer folding
runs strictly on CPU, uploading directly to the static-arena Pure-CUDA engine.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np

S2MEL_OK = 0


def _find_library(lib_path: Optional[Union[str, Path]] = None) -> str:
    if lib_path is not None:
        p = Path(lib_path)
        if not p.is_file():
            raise FileNotFoundError(f"libindextts_s2mel.so not found at {p}")
        return str(p)
    env_path = os.environ.get("INDEXTTS_S2MEL_CUDA_SO")
    if env_path and os.path.isfile(env_path):
        return env_path
    here = Path(__file__).resolve().parent
    candidates = [
        here / ".." / ".." / "csrc" / "s2mel_engine" / "libindextts_s2mel.so",
        Path.cwd() / "csrc" / "s2mel_engine" / "libindextts_s2mel.so",
    ]
    for c in candidates:
        c = c.resolve()
        if c.is_file():
            return str(c)
    raise FileNotFoundError(
        "libindextts_s2mel.so not found; build it with csrc/s2mel_engine/build.sh "
        f"(checked {[str(c) for c in candidates]})"
    )


def fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert FP32 array to IEEE BFloat16 stored as contiguous uint16 (RNE rounding)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = (u32 & 0x7FFFFFFF) > 0x7F800000
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf16 = (rounded >> 16).astype(np.uint16)
    if np.any(is_nan):
        bf16 = np.where(is_nan, ((u32 >> 16) | np.uint32(0x0040)).astype(np.uint16), bf16)
    return np.ascontiguousarray(bf16, dtype=np.uint16)


def _tensor_to_numpy_f32(t: Any) -> np.ndarray:
    if isinstance(t, np.ndarray):
        return np.ascontiguousarray(t, dtype=np.float32)
    # PyTorch CPU tensor (avoid importing torch at top level)
    if hasattr(t, "detach"):
        t = t.detach()
        if getattr(t, "is_cuda", False):
            raise RuntimeError("Expected CPU tensor for zero-PyTorch-CUDA weight loading")
        t = t.float().numpy()
        return np.ascontiguousarray(t, dtype=np.float32)
    return np.ascontiguousarray(np.asarray(t, dtype=np.float32))


def _strip_module_prefix(sd: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in sd.items():
        if k.startswith("module."):
            k = k[len("module."):]
        out[k] = v
    return out


def _resolve_weight_norm(sd: Mapping[str, Any], prefix: str) -> np.ndarray:
    """Fold PyTorch weight_norm (weight_g + weight_v, or parametrizations) into plain FP32 weight."""
    w_key = f"{prefix}.weight"
    g_key = f"{prefix}.weight_g"
    v_key = f"{prefix}.weight_v"
    pg_key = f"{prefix}.parametrizations.weight.original0"
    pv_key = f"{prefix}.parametrizations.weight.original1"

    if g_key in sd and v_key in sd:
        g = _tensor_to_numpy_f32(sd[g_key])
        v = _tensor_to_numpy_f32(sd[v_key])
        axes = tuple(range(1, v.ndim))
        norm = np.sqrt(np.sum(v * v, axis=axes, keepdims=True) + 1e-12)
        return np.ascontiguousarray(g * (v / norm), dtype=np.float32)
    if pg_key in sd and pv_key in sd:
        g = _tensor_to_numpy_f32(sd[pg_key])
        v = _tensor_to_numpy_f32(sd[pv_key])
        axes = tuple(range(1, v.ndim))
        norm = np.sqrt(np.sum(v * v, axis=axes, keepdims=True) + 1e-12)
        return np.ascontiguousarray(g * (v / norm), dtype=np.float32)
    if w_key in sd:
        return _tensor_to_numpy_f32(sd[w_key])
    raise KeyError(f"Missing weight / weight_norm keys for prefix '{prefix}'")


def fold_gpt_layer_state_dict(gpt_layer_sd: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Fold Sequential(Linear(1280,256), Linear(256,128), Linear(128,1024)) in FP64 -> Linear(1280,1024)."""
    sd = _strip_module_prefix(gpt_layer_sd)
    if "weight" in sd and "bias" in sd:
        w = _tensor_to_numpy_f32(sd["weight"])
        b = _tensor_to_numpy_f32(sd["bias"])
        if w.shape != (1024, 1280) or b.shape != (1024,):
            raise ValueError(f"Unexpected single gpt_layer shapes: w={w.shape}, b={b.shape}")
        return w, b

    w0 = _tensor_to_numpy_f32(sd["0.weight"]).astype(np.float64)
    b0 = _tensor_to_numpy_f32(sd["0.bias"]).astype(np.float64)
    w1 = _tensor_to_numpy_f32(sd["1.weight"]).astype(np.float64)
    b1 = _tensor_to_numpy_f32(sd["1.bias"]).astype(np.float64)
    w2 = _tensor_to_numpy_f32(sd["2.weight"]).astype(np.float64)
    b2 = _tensor_to_numpy_f32(sd["2.bias"]).astype(np.float64)

    w_eff = (w2 @ (w1 @ w0)).astype(np.float32)
    b_eff = (w2 @ (w1 @ b0 + b1) + b2).astype(np.float32)
    if w_eff.shape != (1024, 1280) or b_eff.shape != (1024,):
        raise ValueError(f"Folded gpt_layer shape mismatch: w={w_eff.shape}, b={b_eff.shape}")
    return np.ascontiguousarray(w_eff), np.ascontiguousarray(b_eff)


def _load_safetensors_cpu(path: Union[str, Path]) -> Dict[str, np.ndarray]:
    path_str = str(path)
    try:
        from safetensors.numpy import load_file as st_load_np
        return st_load_np(path_str)
    except Exception:
        import safetensors.torch
        sd_t = safetensors.torch.load_file(path_str, device="cpu")
        return {k: _tensor_to_numpy_f32(v) for k, v in sd_t.items()}


def _u16_ptr(arr: Optional[np.ndarray]):
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))


def _f32_ptr(arr: Optional[np.ndarray]):
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _i32_ptr(arr: Optional[np.ndarray]):
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _configure_prototypes(lib: ctypes.CDLL) -> None:
    c_vp = ctypes.c_void_p
    c_int = ctypes.c_int
    c_flt = ctypes.c_float
    c_u64 = ctypes.c_uint64
    c_sz = ctypes.c_size_t
    c_u16p = ctypes.POINTER(ctypes.c_uint16)
    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_i32p = ctypes.POINTER(ctypes.c_int32)

    lib.s2mel_engine_create.argtypes = [c_int, c_int, c_int]
    lib.s2mel_engine_create.restype = c_vp

    lib.s2mel_engine_destroy.argtypes = [c_vp]
    lib.s2mel_engine_destroy.restype = None

    lib.s2mel_engine_vram_bytes.argtypes = [c_vp]
    lib.s2mel_engine_vram_bytes.restype = c_sz

    lib.s2mel_engine_vram_breakdown.argtypes = [
        c_vp, ctypes.POINTER(c_sz), ctypes.POINTER(c_sz), ctypes.POINTER(c_sz)
    ]
    lib.s2mel_engine_vram_breakdown.restype = c_int

    lib.s2mel_engine_last_error.argtypes = [c_vp]
    lib.s2mel_engine_last_error.restype = ctypes.c_char_p

    lib.s2mel_engine_set_cuda_graphs.argtypes = [c_vp, c_int]
    lib.s2mel_engine_set_cuda_graphs.restype = None

    lib.s2mel_engine_stream.argtypes = [c_vp]
    lib.s2mel_engine_stream.restype = c_vp

    lib.s2mel_engine_last_mel_device_ptr.argtypes = [c_vp]
    lib.s2mel_engine_last_mel_device_ptr.restype = c_vp

    lib.s2mel_engine_last_mel_frames.argtypes = [c_vp]
    lib.s2mel_engine_last_mel_frames.restype = c_int

    lib.s2mel_engine_set_fvq_lr_io.argtypes = [c_vp] + [c_u16p] * 7 + [c_int]
    lib.s2mel_engine_set_fvq_lr_io.restype = c_int

    lib.s2mel_engine_set_lr_conv_layer.argtypes = [c_vp, c_int] + [c_u16p] * 4 + [c_int]
    lib.s2mel_engine_set_lr_conv_layer.restype = c_int

    lib.s2mel_engine_set_gpt_layer.argtypes = [c_vp, c_u16p, c_u16p, c_int]
    lib.s2mel_engine_set_gpt_layer.restype = c_int

    lib.s2mel_engine_set_dit_io.argtypes = [c_vp] + [c_u16p] * 27 + [c_int]
    lib.s2mel_engine_set_dit_io.restype = c_int

    lib.s2mel_engine_set_dit_layer.argtypes = [c_vp, c_int] + [c_u16p] * 13 + [c_int]
    lib.s2mel_engine_set_dit_layer.restype = c_int

    lib.s2mel_engine_set_wavenet_cond.argtypes = [c_vp, c_u16p, c_u16p, c_int]
    lib.s2mel_engine_set_wavenet_cond.restype = c_int

    lib.s2mel_engine_set_wavenet_layer.argtypes = [c_vp, c_int] + [c_u16p] * 4 + [c_int]
    lib.s2mel_engine_set_wavenet_layer.restype = c_int

    lib.s2mel_engine_compute_prompt_cond.argtypes = [c_vp, c_f32p, c_int, c_int, c_f32p]
    lib.s2mel_engine_compute_prompt_cond.restype = c_int

    lib.s2mel_engine_compute_prompt_cond_from_codes.argtypes = [c_vp, c_i32p, c_int, c_int, c_f32p]
    lib.s2mel_engine_compute_prompt_cond_from_codes.restype = c_int

    lib.s2mel_engine_infer.argtypes = [
        c_vp,
        c_i32p, c_int,
        c_vp, c_int,
        c_f32p, c_f32p, c_int,
        c_f32p,
        c_int, c_int,
        c_flt, c_flt,
        c_u64, c_f32p,
        c_vp, c_int,
        ctypes.POINTER(c_int),
    ]
    lib.s2mel_engine_infer.restype = c_int


class CudaS2MelEngine:
    """Pure C++/CUDA Stage 2 (`s2mel`) acoustic engine with ZERO PyTorch CUDA dependency."""

    def __init__(
        self,
        max_total_frames: int = 2560,
        has_gpt_layer: bool = True,
        enable_cfg: bool = True,
        enable_cuda_graphs: bool = True,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.max_total_frames = int(max_total_frames)
        self.has_gpt_layer = bool(has_gpt_layer)
        self.enable_cfg = bool(enable_cfg)

        self._lib = ctypes.CDLL(_find_library(lib_path))
        _configure_prototypes(self._lib)

        handle = self._lib.s2mel_engine_create(
            self.max_total_frames,
            1 if self.has_gpt_layer else 0,
            1 if self.enable_cfg else 0,
        )
        if not handle:
            raise RuntimeError(
                f"s2mel_engine_create(max_total_frames={max_total_frames}, "
                f"has_gpt_layer={has_gpt_layer}, enable_cfg={enable_cfg}) failed"
            )
        self._handle = handle
        self.set_cuda_graphs(enable_cuda_graphs)

    def _check(self, rc: int, op: str) -> None:
        if rc != S2MEL_OK:
            err_b = self._lib.s2mel_engine_last_error(self._handle) if self._handle else b""
            err_s = err_b.decode("utf-8", errors="replace") if err_b else ""
            raise RuntimeError(f"{op} failed (rc={rc}): {err_s}")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.s2mel_engine_destroy(self._handle)
            self._handle = None

    destroy = close

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "CudaS2MelEngine":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @property
    def vram_bytes(self) -> int:
        return int(self._lib.s2mel_engine_vram_bytes(self._handle))

    @property
    def vram_breakdown(self) -> Dict[str, int]:
        w = ctypes.c_size_t(0)
        s = ctypes.c_size_t(0)
        b = ctypes.c_size_t(0)
        self._check(
            self._lib.s2mel_engine_vram_breakdown(
                self._handle, ctypes.byref(w), ctypes.byref(s), ctypes.byref(b)
            ),
            "s2mel_engine_vram_breakdown",
        )
        return {
            "total_bytes": self.vram_bytes,
            "weights_bytes": w.value,
            "scratch_bytes": s.value,
            "cublas_ws_bytes": b.value,
        }

    @property
    def stream_ptr(self) -> int:
        return int(self._lib.s2mel_engine_stream(self._handle) or 0)

    @property
    def last_mel_device_ptr(self) -> int:
        return int(self._lib.s2mel_engine_last_mel_device_ptr(self._handle) or 0)

    @property
    def last_mel_frames(self) -> int:
        return int(self._lib.s2mel_engine_last_mel_frames(self._handle))

    def set_cuda_graphs(self, enable: bool) -> None:
        self._lib.s2mel_engine_set_cuda_graphs(self._handle, 1 if enable else 0)

    # ------------------------------------------------------------------
    # Weight Loading (100% CPU -> Direct H2D Upload)
    # ------------------------------------------------------------------
    def load_from_state_dicts(
        self,
        estimator_sd: Mapping[str, Any],
        length_regulator_sd: Mapping[str, Any],
        fvq_sd: Mapping[str, Any],
        gpt_layer_sd: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Load weights from raw CPU state_dicts (folding weight_norm & gpt_layer on CPU)."""
        est = _strip_module_prefix(estimator_sd)
        lr = _strip_module_prefix(length_regulator_sd)
        fvq = _strip_module_prefix(fvq_sd)

        # Normalize estimator prefix ("estimator." optional)
        est_pfx = "estimator." if "estimator.cond_projection.weight" in est else ""
        # Normalize FVQ prefix ("quantizer.quantizers.0." or "fvq." or bare)
        if "quantizer.quantizers.0.codebook.weight" in fvq:
            fvq_pfx = "quantizer.quantizers.0."
        elif "fvq.codebook.weight" in fvq:
            fvq_pfx = "fvq."
        else:
            fvq_pfx = ""
        # Normalize length_regulator prefix
        lr_pfx = "length_regulator." if "length_regulator.content_in_proj.weight" in lr else ""

        bf_est = lambda k: fp32_to_bf16_u16(_tensor_to_numpy_f32(est[est_pfx + k]))
        bf_est_wn = lambda p: fp32_to_bf16_u16(_resolve_weight_norm(est, est_pfx + p))
        bf_lr = lambda k: fp32_to_bf16_u16(_tensor_to_numpy_f32(lr[lr_pfx + k]))

        # 1. FVQ + Length Regulator I/O
        cb_w = fp32_to_bf16_u16(_tensor_to_numpy_f32(fvq[fvq_pfx + "codebook.weight"]))
        fvq_out_w = fp32_to_bf16_u16(_resolve_weight_norm(fvq, fvq_pfx + "out_project").reshape(1024, 8))
        fvq_out_b = fp32_to_bf16_u16(_tensor_to_numpy_f32(fvq[fvq_pfx + "out_project.bias"]))
        lr_in_w = bf_lr("content_in_proj.weight")
        lr_in_b = bf_lr("content_in_proj.bias")
        lr_fin_w = bf_lr("model.12.weight").reshape(512, 512)
        lr_fin_b = bf_lr("model.12.bias")

        self._check(
            self._lib.s2mel_engine_set_fvq_lr_io(
                self._handle,
                _u16_ptr(cb_w), _u16_ptr(fvq_out_w), _u16_ptr(fvq_out_b),
                _u16_ptr(lr_in_w), _u16_ptr(lr_in_b),
                _u16_ptr(lr_fin_w), _u16_ptr(lr_fin_b),
                0,
            ),
            "s2mel_engine_set_fvq_lr_io",
        )

        # 2. 4x Length Regulator Conv1d + GroupNorm layers
        for i in range(4):
            ci, gi = i * 3, i * 3 + 1
            cw = bf_lr(f"model.{ci}.weight")
            cb = bf_lr(f"model.{ci}.bias")
            gw = bf_lr(f"model.{gi}.weight")
            gb = bf_lr(f"model.{gi}.bias")
            self._check(
                self._lib.s2mel_engine_set_lr_conv_layer(
                    self._handle, i,
                    _u16_ptr(cw), _u16_ptr(cb), _u16_ptr(gw), _u16_ptr(gb),
                    0,
                ),
                f"s2mel_engine_set_lr_conv_layer({i})",
            )

        # 3. Optional folded gpt_layer
        if self.has_gpt_layer and gpt_layer_sd is not None:
            gw_f32, gb_f32 = fold_gpt_layer_state_dict(gpt_layer_sd)
            gw_u16 = fp32_to_bf16_u16(gw_f32)
            gb_u16 = fp32_to_bf16_u16(gb_f32)
            self._check(
                self._lib.s2mel_engine_set_gpt_layer(
                    self._handle, _u16_ptr(gw_u16), _u16_ptr(gb_u16), 0
                ),
                "s2mel_engine_set_gpt_layer",
            )

        # 4. DiT I/O
        dit_io = [
            bf_est("cond_projection.weight"), bf_est("cond_projection.bias"),
            bf_est("t_embedder.mlp.0.weight"), bf_est("t_embedder.mlp.0.bias"),
            bf_est("t_embedder.mlp.2.weight"), bf_est("t_embedder.mlp.2.bias"),
            bf_est("t_embedder2.mlp.0.weight"), bf_est("t_embedder2.mlp.0.bias"),
            bf_est("t_embedder2.mlp.2.weight"), bf_est("t_embedder2.mlp.2.bias"),
            bf_est("cond_x_merge_linear.weight"), bf_est("cond_x_merge_linear.bias"),
            bf_est("transformer.norm.norm.weight"),
            bf_est("transformer.norm.project_layer.weight"), bf_est("transformer.norm.project_layer.bias"),
            bf_est("skip_linear.weight"), bf_est("skip_linear.bias"),
            bf_est("conv1.weight"), bf_est("conv1.bias"),
            bf_est("res_projection.weight"), bf_est("res_projection.bias"),
            bf_est("final_layer.adaLN_modulation.1.weight"), bf_est("final_layer.adaLN_modulation.1.bias"),
            bf_est_wn("final_layer.linear"), bf_est("final_layer.linear.bias"),
            bf_est("conv2.weight").reshape(80, 512), bf_est("conv2.bias"),
        ]
        self._check(
            self._lib.s2mel_engine_set_dit_io(self._handle, *[_u16_ptr(x) for x in dit_io], 0),
            "s2mel_engine_set_dit_io",
        )

        # 5. 13L DiT Transformer layers
        for i in range(13):
            p = f"transformer.layers.{i}"
            skip_w = bf_est(f"{p}.skip_in_linear.weight") if i > 6 else None
            skip_b = bf_est(f"{p}.skip_in_linear.bias") if i > 6 else None
            arrs = [
                skip_w, skip_b,
                bf_est(f"{p}.attention_norm.norm.weight"),
                bf_est(f"{p}.attention_norm.project_layer.weight"),
                bf_est(f"{p}.attention_norm.project_layer.bias"),
                bf_est(f"{p}.attention.wqkv.weight"),
                bf_est(f"{p}.attention.wo.weight"),
                bf_est(f"{p}.ffn_norm.norm.weight"),
                bf_est(f"{p}.ffn_norm.project_layer.weight"),
                bf_est(f"{p}.ffn_norm.project_layer.bias"),
                bf_est(f"{p}.feed_forward.w1.weight"),
                bf_est(f"{p}.feed_forward.w3.weight"),
                bf_est(f"{p}.feed_forward.w2.weight"),
            ]
            self._check(
                self._lib.s2mel_engine_set_dit_layer(self._handle, i, *[_u16_ptr(x) for x in arrs], 0),
                f"s2mel_engine_set_dit_layer({i})",
            )

        # 6. 8L WaveNet cond + layers
        wn_cond_w = bf_est_wn("wavenet.cond_layer.conv.conv").reshape(8192, 512)
        wn_cond_b = bf_est("wavenet.cond_layer.conv.conv.bias")
        self._check(
            self._lib.s2mel_engine_set_wavenet_cond(
                self._handle, _u16_ptr(wn_cond_w), _u16_ptr(wn_cond_b), 0
            ),
            "s2mel_engine_set_wavenet_cond",
        )
        for i in range(8):
            in_w = bf_est_wn(f"wavenet.in_layers.{i}.conv.conv")
            in_b = bf_est(f"wavenet.in_layers.{i}.conv.conv.bias")
            rs_out = 1024 if i < 7 else 512
            rs_w = bf_est_wn(f"wavenet.res_skip_layers.{i}.conv.conv").reshape(rs_out, 512)
            rs_b = bf_est(f"wavenet.res_skip_layers.{i}.conv.conv.bias")
            self._check(
                self._lib.s2mel_engine_set_wavenet_layer(
                    self._handle, i,
                    _u16_ptr(in_w), _u16_ptr(in_b), _u16_ptr(rs_w), _u16_ptr(rs_b),
                    0,
                ),
                f"s2mel_engine_set_wavenet_layer({i})",
            )

    def load_prod_checkpoint(
        self,
        s2mel_pth: Union[str, Path],
        semantic_codec_safetensors: Union[str, Path],
    ) -> None:
        """Load unmodified production `s2mel.pth` + `semantic_codec/model.safetensors` on CPU."""
        import torch

        s2mel_path = Path(s2mel_pth)
        sc_path = Path(semantic_codec_safetensors)
        if not s2mel_path.is_file():
            raise FileNotFoundError(f"s2mel.pth not found: {s2mel_path}")
        if not sc_path.is_file():
            raise FileNotFoundError(f"semantic_codec safetensors not found: {sc_path}")

        ckpt = torch.load(str(s2mel_path), map_location="cpu", weights_only=False)
        net = ckpt["net"]
        fvq_sd = _load_safetensors_cpu(sc_path)
        gpt_sd = net.get("gpt_layer") if self.has_gpt_layer else None
        self.load_from_state_dicts(
            estimator_sd=net["cfm"],
            length_regulator_sd=net["length_regulator"],
            fvq_sd=fvq_sd,
            gpt_layer_sd=gpt_sd,
        )

    def load_warm_4nfe_checkpoint(
        self,
        warm_ckpt_pt: Union[str, Path],
        base_s2mel_pth: Union[str, Path],
        semantic_codec_safetensors: Union[str, Path],
        use_ema: bool = True,
    ) -> None:
        """Load distilled WarmS2Mel4NFE `best.pt` + base `length_regulator` + `semantic_codec` on CPU."""
        import torch

        warm_path = Path(warm_ckpt_pt)
        base_path = Path(base_s2mel_pth)
        sc_path = Path(semantic_codec_safetensors)
        for label, p in [("WarmS2Mel4NFE", warm_path), ("base s2mel.pth", base_path), ("semantic_codec", sc_path)]:
            if not p.is_file():
                raise FileNotFoundError(f"{label} not found: {p}")

        warm_ckpt = torch.load(str(warm_path), map_location="cpu", weights_only=False)
        est_key = "estimator_ema" if (use_ema and "estimator_ema" in warm_ckpt) else "estimator"
        est_sd = warm_ckpt[est_key]

        base_ckpt = torch.load(str(base_path), map_location="cpu", weights_only=False)
        lr_sd = base_ckpt["net"]["length_regulator"]
        fvq_sd = _load_safetensors_cpu(sc_path)

        self.load_from_state_dicts(
            estimator_sd=est_sd,
            length_regulator_sd=lr_sd,
            fvq_sd=fvq_sd,
            gpt_layer_sd=None,
        )

    @classmethod
    def from_prod_checkpoint(
        cls,
        s2mel_pth: Union[str, Path],
        semantic_codec_safetensors: Union[str, Path],
        max_total_frames: int = 2560,
        has_gpt_layer: bool = True,
        enable_cfg: bool = True,
        enable_cuda_graphs: bool = True,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> "CudaS2MelEngine":
        eng = cls(
            max_total_frames=max_total_frames,
            has_gpt_layer=has_gpt_layer,
            enable_cfg=enable_cfg,
            enable_cuda_graphs=enable_cuda_graphs,
            lib_path=lib_path,
        )
        eng.load_prod_checkpoint(s2mel_pth, semantic_codec_safetensors)
        return eng

    @classmethod
    def from_warm_4nfe_checkpoint(
        cls,
        warm_ckpt_pt: Union[str, Path],
        base_s2mel_pth: Union[str, Path],
        semantic_codec_safetensors: Union[str, Path],
        use_ema: bool = True,
        max_total_frames: int = 2560,
        enable_cfg: bool = False,
        enable_cuda_graphs: bool = True,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> "CudaS2MelEngine":
        eng = cls(
            max_total_frames=max_total_frames,
            has_gpt_layer=False,
            enable_cfg=enable_cfg,
            enable_cuda_graphs=enable_cuda_graphs,
            lib_path=lib_path,
        )
        eng.load_warm_4nfe_checkpoint(warm_ckpt_pt, base_s2mel_pth, semantic_codec_safetensors, use_ema=use_ema)
        return eng

    # ------------------------------------------------------------------
    # Runtime Inference API
    # ------------------------------------------------------------------
    def compute_prompt_cond(self, s_ref: np.ndarray, T_prompt: int) -> np.ndarray:
        """Run InterpolateRegulator on continuous S_ref [T_ref, 1024] -> prompt_cond [T_prompt, 512] FP32."""
        arr = _tensor_to_numpy_f32(s_ref)
        if arr.ndim == 3:
            if arr.shape[0] != 1:
                raise ValueError(f"Expected batch=1 S_ref, got {arr.shape}")
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] != 1024:
            raise ValueError(f"Expected S_ref shape [T_ref, 1024], got {arr.shape}")
        T_ref = int(arr.shape[0])
        T_p = int(T_prompt)
        out = np.empty((T_p, 512), dtype=np.float32)
        self._check(
            self._lib.s2mel_engine_compute_prompt_cond(
                self._handle, _f32_ptr(arr), T_ref, T_p, _f32_ptr(out)
            ),
            "s2mel_engine_compute_prompt_cond",
        )
        return out

    def compute_prompt_cond_from_codes(self, prompt_codes: np.ndarray, T_prompt: int) -> np.ndarray:
        """Run FVQ.vq2emb + InterpolateRegulator on prompt_codes [T_ref] -> prompt_cond [T_prompt, 512] FP32."""
        if hasattr(prompt_codes, "detach"):
            codes = np.ascontiguousarray(prompt_codes.detach().cpu().numpy(), dtype=np.int32).reshape(-1)
        else:
            codes = np.ascontiguousarray(prompt_codes, dtype=np.int32).reshape(-1)
        T_p = int(T_prompt)
        out = np.empty((T_p, 512), dtype=np.float32)
        self._check(
            self._lib.s2mel_engine_compute_prompt_cond_from_codes(
                self._handle, _i32_ptr(codes), len(codes), T_p, _f32_ptr(out)
            ),
            "s2mel_engine_compute_prompt_cond_from_codes",
        )
        return out

    def infer(
        self,
        codes: np.ndarray,
        prompt_cond: np.ndarray,
        ref_mel: np.ndarray,
        style: np.ndarray,
        gpt_latent: Optional[Any] = None,
        gpt_latent_dev_ptr: Optional[int] = None,
        T_gen: int = 0,
        n_steps: int = 18,
        cfg_rate: float = 0.7,
        temperature: float = 1.0,
        seed: int = 42,
        noise: Optional[np.ndarray] = None,
        return_mel: bool = True,
        mel_out_dev_ptr: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        """Run Stage 2 s2mel acoustic flow matching.

        Returns `[80, T_gen]` FP32 NumPy array when `return_mel=True` and `mel_out_dev_ptr is None`,
        else `None` (result remains on device at `self.last_mel_device_ptr` or `mel_out_dev_ptr`).
        """
        if hasattr(codes, "detach"):
            c_i32 = np.ascontiguousarray(codes.detach().cpu().numpy(), dtype=np.int32).reshape(-1)
        else:
            c_i32 = np.ascontiguousarray(codes, dtype=np.int32).reshape(-1)
        T_codes = int(c_i32.shape[0])

        pc_f32 = _tensor_to_numpy_f32(prompt_cond)
        if pc_f32.ndim == 3:
            pc_f32 = pc_f32[0]
        if pc_f32.ndim != 2 or pc_f32.shape[1] != 512:
            raise ValueError(f"Expected prompt_cond [T_prompt, 512], got {pc_f32.shape}")

        rm_f32 = _tensor_to_numpy_f32(ref_mel)
        if rm_f32.ndim == 3:
            rm_f32 = rm_f32[0]
        if rm_f32.ndim != 2 or rm_f32.shape[0] != 80:
            raise ValueError(f"Expected ref_mel [80, T_prompt], got {rm_f32.shape}")

        T_prompt = int(pc_f32.shape[0])
        if rm_f32.shape[1] != T_prompt:
            raise ValueError(
                f"prompt_cond frames ({T_prompt}) != ref_mel frames ({rm_f32.shape[1]})"
            )

        st_f32 = _tensor_to_numpy_f32(style).reshape(-1)
        if st_f32.shape[0] != 192:
            raise ValueError(f"Expected style [192], got {st_f32.shape}")

        # Optional gpt_latent (host ndarray/CPU tensor, CUDA tensor, or raw device pointer)
        lat_ptr = ctypes.c_void_p(0)
        lat_is_dev = 0
        lat_keepalive = None
        if gpt_latent_dev_ptr is not None:
            lat_ptr = ctypes.c_void_p(int(gpt_latent_dev_ptr))
            lat_is_dev = 1
        elif gpt_latent is not None:
            if hasattr(gpt_latent, "is_cuda") and gpt_latent.is_cuda:
                t_lat = gpt_latent.detach().float().contiguous()
                if t_lat.ndim == 3:
                    t_lat = t_lat[0]
                if tuple(t_lat.shape) != (T_codes, 1280):
                    raise ValueError(f"Expected gpt_latent [{T_codes}, 1280], got {tuple(t_lat.shape)}")
                lat_keepalive = t_lat
                lat_ptr = ctypes.c_void_p(int(t_lat.data_ptr()))
                lat_is_dev = 1
            else:
                lat_arr = _tensor_to_numpy_f32(gpt_latent)
                if lat_arr.ndim == 3:
                    lat_arr = lat_arr[0]
                if lat_arr.shape != (T_codes, 1280):
                    raise ValueError(f"Expected gpt_latent [{T_codes}, 1280], got {lat_arr.shape}")
                lat_keepalive = lat_arr
                lat_ptr = ctypes.c_void_p(lat_arr.ctypes.data)
                lat_is_dev = 0

        est_T_gen = int(T_gen) if int(T_gen) > 0 else max(1, int(T_codes * 1.72))

        noise_arr = None
        if noise is not None:
            noise_arr = _tensor_to_numpy_f32(noise)
            if noise_arr.ndim == 3:
                noise_arr = noise_arr[0]
            if noise_arr.shape != (80, T_prompt + est_T_gen):
                raise ValueError(
                    f"Expected noise [80, {T_prompt + est_T_gen}], got {noise_arr.shape}"
                )

        mel_out_arr = None
        if mel_out_dev_ptr is not None:
            mel_ptr = ctypes.c_void_p(int(mel_out_dev_ptr))
            mel_is_dev = 1
        elif return_mel:
            mel_out_arr = np.empty((80, est_T_gen), dtype=np.float32)
            mel_ptr = ctypes.c_void_p(mel_out_arr.ctypes.data)
            mel_is_dev = 0
        else:
            mel_ptr = ctypes.c_void_p(0)
            mel_is_dev = 0

        out_len = ctypes.c_int(0)
        self._check(
            self._lib.s2mel_engine_infer(
                self._handle,
                _i32_ptr(c_i32), T_codes,
                lat_ptr, lat_is_dev,
                _f32_ptr(pc_f32), _f32_ptr(rm_f32), T_prompt,
                _f32_ptr(st_f32),
                int(T_gen), int(n_steps),
                float(cfg_rate), float(temperature),
                int(seed), _f32_ptr(noise_arr),
                mel_ptr, mel_is_dev,
                ctypes.byref(out_len),
            ),
            "s2mel_engine_infer",
        )
        _ = lat_keepalive
        if mel_out_arr is not None:
            return mel_out_arr[:, : out_len.value]
        return None
