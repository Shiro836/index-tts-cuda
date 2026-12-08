"""Pure C++/CUDA w2v-bert-2.0 17-Layer Engine wrapper (zero PyTorch CUDA dependency)."""

from __future__ import annotations

import ctypes
import json
import threading
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np


_DEFAULT_SO_PATH = (
    Path(__file__).resolve().parents[2]
    / "csrc"
    / "w2v_engine"
    / "libindextts_w2v.so"
)


def _load_library(so_path: Path) -> ctypes.CDLL:
    if not so_path.is_file():
        raise FileNotFoundError(
            f"libindextts_w2v.so not found at {so_path}. "
            f"Run csrc/w2v_engine/build.sh first."
        )
    lib = ctypes.CDLL(str(so_path))

    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_size_t = ctypes.c_size_t
    c_char_p = ctypes.c_char_p
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_int8_p = ctypes.POINTER(ctypes.c_int8)
    c_uint16_p = ctypes.POINTER(ctypes.c_uint16)
    c_size_t_p = ctypes.POINTER(ctypes.c_size_t)

    lib.w2v_engine_create.argtypes = [c_int, c_int]
    lib.w2v_engine_create.restype = c_void_p

    lib.w2v_engine_destroy.argtypes = [c_void_p]
    lib.w2v_engine_destroy.restype = None

    lib.w2v_engine_vram_bytes.argtypes = [c_void_p]
    lib.w2v_engine_vram_bytes.restype = c_size_t

    lib.w2v_engine_vram_breakdown.argtypes = [
        c_void_p,
        c_size_t_p,
        c_size_t_p,
        c_size_t_p,
    ]
    lib.w2v_engine_vram_breakdown.restype = c_int

    lib.w2v_engine_last_error.argtypes = [c_void_p]
    lib.w2v_engine_last_error.restype = c_char_p

    lib.w2v_engine_set_feature_projection.argtypes = [
        c_void_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
    ]
    lib.w2v_engine_set_feature_projection.restype = c_int

    lib.w2v_engine_set_layer_ffn.argtypes = [
        c_void_p,
        c_int,
        c_int,
        c_float_p,
        c_float_p,
        c_int8_p,
        c_uint16_p,
        c_float_p,
        c_int8_p,
        c_uint16_p,
        c_float_p,
    ]
    lib.w2v_engine_set_layer_ffn.restype = c_int

    lib.w2v_engine_set_layer_attn.argtypes = [
        c_void_p,
        c_int,
        c_float_p,
        c_float_p,
        c_int8_p,
        c_uint16_p,
        c_float_p,
        c_int8_p,
        c_uint16_p,
        c_float_p,
        c_int8_p,
        c_uint16_p,
        c_float_p,
        c_int8_p,
        c_uint16_p,
        c_float_p,
        c_float_p,
    ]
    lib.w2v_engine_set_layer_attn.restype = c_int

    lib.w2v_engine_set_layer_conv.argtypes = [
        c_void_p,
        c_int,
        c_float_p,
        c_float_p,
        c_int8_p,
        c_uint16_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_int8_p,
        c_uint16_p,
    ]
    lib.w2v_engine_set_layer_conv.restype = c_int

    lib.w2v_engine_set_layer_final_ln.argtypes = [
        c_void_p,
        c_int,
        c_float_p,
        c_float_p,
    ]
    lib.w2v_engine_set_layer_final_ln.restype = c_int

    lib.w2v_engine_set_norm_stats.argtypes = [
        c_void_p,
        c_float_p,
        c_float_p,
    ]
    lib.w2v_engine_set_norm_stats.restype = c_int

    lib.w2v_engine_forward.argtypes = [
        c_void_p,
        c_float_p,
        c_int,
        c_float_p,
        c_int,
    ]
    lib.w2v_engine_forward.restype = c_int

    return lib


def _f32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _i8_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))


def _u16_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))


def _as_f32_contig(arr: np.ndarray, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    if tuple(arr.shape) != expected_shape:
        raise ValueError(
            f"Weight '{name}' shape mismatch: got {tuple(arr.shape)}, expected {expected_shape}"
        )
    return np.ascontiguousarray(arr, dtype=np.float32)


def _quantize_group128_int8(
    arr: np.ndarray, expected_shape: tuple[int, int], name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Group-128 symmetric INT8 quantization with FP16 per-group scales.

    Returns:
        q:         [N, K] contiguous int8 in [-127, 127]
        scale_u16: [N, K // 128] contiguous uint16 (IEEE 754 binary16 view)
    """
    N, K = expected_shape
    if K % 128 != 0:
        raise ValueError(f"Weight '{name}' K={K} must be divisible by 128")
    w = _as_f32_contig(arr, expected_shape, name)
    g = w.reshape(N, K // 128, 128)
    max_abs = np.max(np.abs(g), axis=2)
    scale_f16 = (max_abs / 127.0).astype(np.float16)
    scale_eff = scale_f16.astype(np.float32)
    safe_scale = np.where(scale_eff > 0.0, scale_eff, 1.0)
    q = np.where(
        scale_eff[:, :, None] > 0.0,
        np.clip(np.rint(g / safe_scale[:, :, None]), -127.0, 127.0),
        0.0,
    ).astype(np.int8).reshape(N, K)
    scale_u16 = np.ascontiguousarray(scale_f16).view(np.uint16)
    return np.ascontiguousarray(q, dtype=np.int8), np.ascontiguousarray(scale_u16, dtype=np.uint16)


def _verify_config(cfg: dict, num_layers: int) -> None:
    checks = [
        ("feature_projection_input_dim", 160),
        ("hidden_size", 1024),
        ("intermediate_size", 4096),
        ("num_attention_heads", 16),
        ("conv_depthwise_kernel_size", 31),
        ("position_embeddings_type", "relative_key"),
        ("left_max_position_embeddings", 64),
        ("right_max_position_embeddings", 8),
        ("hidden_act", "swish"),
        ("add_adapter", False),
    ]
    for key, expected in checks:
        got = cfg.get(key)
        if got != expected:
            raise ValueError(
                f"Unsupported w2v-bert-2.0 config '{key}': got {got!r}, expected {expected!r}"
            )
    eps = float(cfg.get("layer_norm_eps", 1e-5))
    if abs(eps - 1e-5) > 1e-9:
        raise ValueError(f"Unsupported layer_norm_eps={eps}, expected 1e-5")
    total_layers = int(cfg.get("num_hidden_layers", 0))
    if not (1 <= num_layers <= total_layers):
        raise ValueError(
            f"Requested num_layers={num_layers} out of range [1, {total_layers}]"
        )


class CudaW2vBertEngine:
    """Pure C++/CUDA w2v-bert-2.0 17-Layer Engine (zero PyTorch CUDA dependency)."""

    def __init__(
        self,
        num_layers: int = 17,
        max_frames: int = 2048,
        so_path: Optional[Union[str, Path]] = None,
    ):
        self._num_layers = int(num_layers)
        self._so_path = Path(so_path) if so_path is not None else _DEFAULT_SO_PATH
        self._lib = _load_library(self._so_path)
        self._lock = threading.Lock()
        self._handle = self._lib.w2v_engine_create(int(max_frames), self._num_layers)
        if not self._handle:
            raise RuntimeError("w2v_engine_create failed")

    def _check_rc(self, rc: int, op: str) -> None:
        if rc != 0:
            err_b = self._lib.w2v_engine_last_error(self._handle)
            err_msg = err_b.decode("utf-8", errors="replace") if err_b else ""
            raise RuntimeError(f"{op} failed (rc={rc}): {err_msg}")

    @classmethod
    def from_pretrained(
        cls,
        w2v_dir: Union[str, Path],
        stats_pt_path: Optional[Union[str, Path]] = None,
        num_layers: int = 17,
        max_frames: int = 2048,
        so_path: Optional[Union[str, Path]] = None,
    ) -> "CudaW2vBertEngine":
        """Load w2v-bert-2.0 weights directly from safetensors on CPU and upload to GPU.

        Does NOT initialize torch.cuda.
        """
        from safetensors import safe_open

        w2v_dir = Path(w2v_dir)
        cfg_path = w2v_dir / "config.json"
        st_path = w2v_dir / "model.safetensors"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing w2v-bert config: {cfg_path}")
        if not st_path.is_file():
            raise FileNotFoundError(f"Missing w2v-bert safetensors: {st_path}")

        with open(cfg_path, "r") as f:
            cfg = json.load(f)
        _verify_config(cfg, int(num_layers))

        eng = cls(num_layers=num_layers, max_frames=max_frames, so_path=so_path)
        try:
            with safe_open(str(st_path), framework="numpy") as sf:
                eng._load_from_safetensors(sf)
            if stats_pt_path is not None:
                eng.load_norm_stats(stats_pt_path)
        except Exception:
            eng.close()
            raise
        return eng

    def _load_from_safetensors(self, sf) -> None:
        # 1. Feature projection (FP32)
        fp_ln_w = _as_f32_contig(
            sf.get_tensor("feature_projection.layer_norm.weight"),
            (160,),
            "feature_projection.layer_norm.weight",
        )
        fp_ln_b = _as_f32_contig(
            sf.get_tensor("feature_projection.layer_norm.bias"),
            (160,),
            "feature_projection.layer_norm.bias",
        )
        fp_proj_w = _as_f32_contig(
            sf.get_tensor("feature_projection.projection.weight"),
            (1024, 160),
            "feature_projection.projection.weight",
        )
        fp_proj_b = _as_f32_contig(
            sf.get_tensor("feature_projection.projection.bias"),
            (1024,),
            "feature_projection.projection.bias",
        )
        rc = self._lib.w2v_engine_set_feature_projection(
            self._handle,
            _f32_ptr(fp_ln_w),
            _f32_ptr(fp_ln_b),
            _f32_ptr(fp_proj_w),
            _f32_ptr(fp_proj_b),
        )
        self._check_rc(rc, "w2v_engine_set_feature_projection")

        # 2. Encoder layers 0 .. num_layers - 1
        for l in range(self._num_layers):
            p = f"encoder.layers.{l}"

            # FFN1 & FFN2
            for ffn_idx, fname in ((0, "ffn1"), (1, "ffn2")):
                ln_w = _as_f32_contig(
                    sf.get_tensor(f"{p}.{fname}_layer_norm.weight"),
                    (1024,),
                    f"{p}.{fname}_layer_norm.weight",
                )
                ln_b = _as_f32_contig(
                    sf.get_tensor(f"{p}.{fname}_layer_norm.bias"),
                    (1024,),
                    f"{p}.{fname}_layer_norm.bias",
                )
                inter_q, inter_s = _quantize_group128_int8(
                    sf.get_tensor(f"{p}.{fname}.intermediate_dense.weight"),
                    (4096, 1024),
                    f"{p}.{fname}.intermediate_dense.weight",
                )
                inter_b = _as_f32_contig(
                    sf.get_tensor(f"{p}.{fname}.intermediate_dense.bias"),
                    (4096,),
                    f"{p}.{fname}.intermediate_dense.bias",
                )
                out_q, out_s = _quantize_group128_int8(
                    sf.get_tensor(f"{p}.{fname}.output_dense.weight"),
                    (1024, 4096),
                    f"{p}.{fname}.output_dense.weight",
                )
                out_b = _as_f32_contig(
                    sf.get_tensor(f"{p}.{fname}.output_dense.bias"),
                    (1024,),
                    f"{p}.{fname}.output_dense.bias",
                )
                rc = self._lib.w2v_engine_set_layer_ffn(
                    self._handle,
                    l,
                    ffn_idx,
                    _f32_ptr(ln_w),
                    _f32_ptr(ln_b),
                    _i8_ptr(inter_q),
                    _u16_ptr(inter_s),
                    _f32_ptr(inter_b),
                    _i8_ptr(out_q),
                    _u16_ptr(out_s),
                    _f32_ptr(out_b),
                )
                self._check_rc(rc, f"w2v_engine_set_layer_ffn(l={l}, {fname})")

            # Self-Attention (relative_key)
            attn_ln_w = _as_f32_contig(
                sf.get_tensor(f"{p}.self_attn_layer_norm.weight"),
                (1024,),
                f"{p}.self_attn_layer_norm.weight",
            )
            attn_ln_b = _as_f32_contig(
                sf.get_tensor(f"{p}.self_attn_layer_norm.bias"),
                (1024,),
                f"{p}.self_attn_layer_norm.bias",
            )
            q_q, q_s = _quantize_group128_int8(
                sf.get_tensor(f"{p}.self_attn.linear_q.weight"),
                (1024, 1024),
                f"{p}.self_attn.linear_q.weight",
            )
            q_b = _as_f32_contig(
                sf.get_tensor(f"{p}.self_attn.linear_q.bias"),
                (1024,),
                f"{p}.self_attn.linear_q.bias",
            )
            k_q, k_s = _quantize_group128_int8(
                sf.get_tensor(f"{p}.self_attn.linear_k.weight"),
                (1024, 1024),
                f"{p}.self_attn.linear_k.weight",
            )
            k_b = _as_f32_contig(
                sf.get_tensor(f"{p}.self_attn.linear_k.bias"),
                (1024,),
                f"{p}.self_attn.linear_k.bias",
            )
            v_q, v_s = _quantize_group128_int8(
                sf.get_tensor(f"{p}.self_attn.linear_v.weight"),
                (1024, 1024),
                f"{p}.self_attn.linear_v.weight",
            )
            v_b = _as_f32_contig(
                sf.get_tensor(f"{p}.self_attn.linear_v.bias"),
                (1024,),
                f"{p}.self_attn.linear_v.bias",
            )
            o_q, o_s = _quantize_group128_int8(
                sf.get_tensor(f"{p}.self_attn.linear_out.weight"),
                (1024, 1024),
                f"{p}.self_attn.linear_out.weight",
            )
            o_b = _as_f32_contig(
                sf.get_tensor(f"{p}.self_attn.linear_out.bias"),
                (1024,),
                f"{p}.self_attn.linear_out.bias",
            )
            dist_emb = _as_f32_contig(
                sf.get_tensor(f"{p}.self_attn.distance_embedding.weight"),
                (73, 64),
                f"{p}.self_attn.distance_embedding.weight",
            )
            rc = self._lib.w2v_engine_set_layer_attn(
                self._handle,
                l,
                _f32_ptr(attn_ln_w),
                _f32_ptr(attn_ln_b),
                _i8_ptr(q_q),
                _u16_ptr(q_s),
                _f32_ptr(q_b),
                _i8_ptr(k_q),
                _u16_ptr(k_s),
                _f32_ptr(k_b),
                _i8_ptr(v_q),
                _u16_ptr(v_s),
                _f32_ptr(v_b),
                _i8_ptr(o_q),
                _u16_ptr(o_s),
                _f32_ptr(o_b),
                _f32_ptr(dist_emb),
            )
            self._check_rc(rc, f"w2v_engine_set_layer_attn(l={l})")

            # Conformer Convolution Module
            conv_ln_w = _as_f32_contig(
                sf.get_tensor(f"{p}.conv_module.layer_norm.weight"),
                (1024,),
                f"{p}.conv_module.layer_norm.weight",
            )
            conv_ln_b = _as_f32_contig(
                sf.get_tensor(f"{p}.conv_module.layer_norm.bias"),
                (1024,),
                f"{p}.conv_module.layer_norm.bias",
            )
            pw1_raw = sf.get_tensor(f"{p}.conv_module.pointwise_conv1.weight")
            if pw1_raw.shape != (2048, 1024, 1):
                raise ValueError(
                    f"{p}.conv_module.pointwise_conv1.weight shape mismatch: {pw1_raw.shape}"
                )
            pw1_q, pw1_s = _quantize_group128_int8(
                pw1_raw[:, :, 0],
                (2048, 1024),
                f"{p}.conv_module.pointwise_conv1.weight",
            )
            dw_raw = sf.get_tensor(f"{p}.conv_module.depthwise_conv.weight")
            if dw_raw.shape != (1024, 1, 31):
                raise ValueError(
                    f"{p}.conv_module.depthwise_conv.weight shape mismatch: {dw_raw.shape}"
                )
            # Transpose [1024, 31] -> [31, 1024] for coalesced channel reads on GPU
            dw_ktc = np.ascontiguousarray(dw_raw[:, 0, :].T, dtype=np.float32)

            dw_ln_w = _as_f32_contig(
                sf.get_tensor(f"{p}.conv_module.depthwise_layer_norm.weight"),
                (1024,),
                f"{p}.conv_module.depthwise_layer_norm.weight",
            )
            dw_ln_b = _as_f32_contig(
                sf.get_tensor(f"{p}.conv_module.depthwise_layer_norm.bias"),
                (1024,),
                f"{p}.conv_module.depthwise_layer_norm.bias",
            )
            pw2_raw = sf.get_tensor(f"{p}.conv_module.pointwise_conv2.weight")
            if pw2_raw.shape != (1024, 1024, 1):
                raise ValueError(
                    f"{p}.conv_module.pointwise_conv2.weight shape mismatch: {pw2_raw.shape}"
                )
            pw2_q, pw2_s = _quantize_group128_int8(
                pw2_raw[:, :, 0],
                (1024, 1024),
                f"{p}.conv_module.pointwise_conv2.weight",
            )
            rc = self._lib.w2v_engine_set_layer_conv(
                self._handle,
                l,
                _f32_ptr(conv_ln_w),
                _f32_ptr(conv_ln_b),
                _i8_ptr(pw1_q),
                _u16_ptr(pw1_s),
                _f32_ptr(dw_ktc),
                _f32_ptr(dw_ln_w),
                _f32_ptr(dw_ln_b),
                _i8_ptr(pw2_q),
                _u16_ptr(pw2_s),
            )
            self._check_rc(rc, f"w2v_engine_set_layer_conv(l={l})")

            # Final LayerNorm
            fln_w = _as_f32_contig(
                sf.get_tensor(f"{p}.final_layer_norm.weight"),
                (1024,),
                f"{p}.final_layer_norm.weight",
            )
            fln_b = _as_f32_contig(
                sf.get_tensor(f"{p}.final_layer_norm.bias"),
                (1024,),
                f"{p}.final_layer_norm.bias",
            )
            rc = self._lib.w2v_engine_set_layer_final_ln(
                self._handle,
                l,
                _f32_ptr(fln_w),
                _f32_ptr(fln_b),
            )
            self._check_rc(rc, f"w2v_engine_set_layer_final_ln(l={l})")

    def load_norm_stats(self, stats_pt_path: Union[str, Path]) -> None:
        """Load semantic_mean & semantic_std = sqrt(var) from wav2vec2bert_stats.pt on CPU."""
        import torch  # CPU-only torch.load; never touches torch.cuda

        stats_pt_path = Path(stats_pt_path)
        if not stats_pt_path.is_file():
            raise FileNotFoundError(f"Missing wav2vec2bert stats file: {stats_pt_path}")
        stats = torch.load(str(stats_pt_path), map_location="cpu", weights_only=True)
        mean_np = _as_f32_contig(
            stats["mean"].detach().float().numpy().reshape(-1),
            (1024,),
            "stats.mean",
        )
        std_np = _as_f32_contig(
            torch.sqrt(stats["var"].detach().float()).numpy().reshape(-1),
            (1024,),
            "stats.std",
        )
        self.set_norm_stats(mean_np, std_np)

    def set_norm_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        mean_c = _as_f32_contig(np.asarray(mean).reshape(-1), (1024,), "mean")
        std_c = _as_f32_contig(np.asarray(std).reshape(-1), (1024,), "std")
        rc = self._lib.w2v_engine_set_norm_stats(
            self._handle,
            _f32_ptr(mean_c),
            _f32_ptr(std_c),
        )
        self._check_rc(rc, "w2v_engine_set_norm_stats")

    @property
    def vram_bytes(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.w2v_engine_vram_bytes(self._handle))

    def vram_breakdown(self) -> Dict[str, int]:
        if not self._handle:
            return {"weights": 0, "scratch": 0, "cublas_ws": 0, "total": 0}
        w = ctypes.c_size_t(0)
        s = ctypes.c_size_t(0)
        c = ctypes.c_size_t(0)
        rc = self._lib.w2v_engine_vram_breakdown(
            self._handle, ctypes.byref(w), ctypes.byref(s), ctypes.byref(c)
        )
        self._check_rc(rc, "w2v_engine_vram_breakdown")
        return {
            "weights": int(w.value),
            "scratch": int(s.value),
            "cublas_ws": int(c.value),
            "total": int(w.value + s.value + c.value),
        }

    def forward_numpy(
        self,
        input_features: np.ndarray,
        apply_norm_stats: bool = True,
    ) -> np.ndarray:
        """Run forward pass on numpy FP32 features [T, 160] or [B, T, 160]."""
        if not self._handle:
            raise RuntimeError("CudaW2vBertEngine is closed")
        arr = np.asarray(input_features, dtype=np.float32)
        if arr.ndim == 2:
            if arr.shape[1] != 160:
                raise ValueError(f"Expected input_features [T, 160], got {arr.shape}")
            x = np.ascontiguousarray(arr, dtype=np.float32)
            T = x.shape[0]
            out = np.empty((T, 1024), dtype=np.float32)
            with self._lock:
                rc = self._lib.w2v_engine_forward(
                    self._handle,
                    _f32_ptr(x),
                    int(T),
                    _f32_ptr(out),
                    1 if apply_norm_stats else 0,
                )
            self._check_rc(rc, "w2v_engine_forward")
            return out
        elif arr.ndim == 3:
            B, T, D = arr.shape
            if D != 160:
                raise ValueError(f"Expected input_features [B, T, 160], got {arr.shape}")
            out = np.empty((B, T, 1024), dtype=np.float32)
            with self._lock:
                for b in range(B):
                    x_b = np.ascontiguousarray(arr[b], dtype=np.float32)
                    rc = self._lib.w2v_engine_forward(
                        self._handle,
                        _f32_ptr(x_b),
                        int(T),
                        _f32_ptr(out[b]),
                        1 if apply_norm_stats else 0,
                    )
                    self._check_rc(rc, "w2v_engine_forward")
            return out
        else:
            raise ValueError(
                f"Expected 2D [T, 160] or 3D [B, T, 160] input_features, got ndim={arr.ndim}"
            )

    def get_emb(
        self,
        input_features,
        attention_mask=None,
        apply_norm_stats: bool = True,
    ):
        """Drop-in replacement for infer_vllm_v2.py::get_emb returning CPU FP32 torch.Tensor [B, T, 1024].

        Does NOT initialize torch.cuda.
        """
        import torch  # CPU-only tensor conversion; never touches torch.cuda

        if isinstance(input_features, np.ndarray):
            arr = input_features
        else:
            # Handle torch.Tensor without calling torch.cuda when already on CPU
            t = input_features.detach()
            if t.device.type != "cpu":
                t = t.cpu()
            arr = t.float().numpy()

        if arr.ndim == 2:
            arr = arr[None, :, :]
        elif arr.ndim != 3:
            raise ValueError(
                f"Expected input_features shape [B, T, 160] or [T, 160], got {arr.shape}"
            )

        B, T, D = arr.shape
        if D != 160:
            raise ValueError(f"Expected feature dim 160, got {D}")

        if attention_mask is not None:
            if isinstance(attention_mask, np.ndarray):
                mask_np = attention_mask
            else:
                m = attention_mask.detach()
                if m.device.type != "cpu":
                    m = m.cpu()
                mask_np = m.numpy()
            if mask_np.ndim == 1:
                mask_np = mask_np[None, :]
            if mask_np.shape != (B, T):
                raise ValueError(
                    f"attention_mask shape mismatch: got {mask_np.shape}, expected {(B, T)}"
                )
            if not np.all(mask_np != 0):
                # Support right-padded masks by running valid prefix per batch item
                out = np.zeros((B, T, 1024), dtype=np.float32)
                for b in range(B):
                    row_m = (mask_np[b] != 0)
                    valid_len = int(np.sum(row_m))
                    if valid_len == 0:
                        continue
                    if not np.all(row_m[:valid_len]):
                        raise ValueError(
                            "CudaW2vBertEngine only supports contiguous prefix attention_mask"
                        )
                    out[b, :valid_len, :] = self.forward_numpy(
                        arr[b, :valid_len, :], apply_norm_stats=apply_norm_stats
                    )
                return torch.from_numpy(out)

        out_np = self.forward_numpy(arr, apply_norm_stats=apply_norm_stats)
        return torch.from_numpy(out_np)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.w2v_engine_destroy(self._handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "CudaW2vBertEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
