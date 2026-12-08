"""Pure C++/CUDA Conformer + Perceiver Conditioning Engine wrapper (zero PyTorch CUDA)."""

from __future__ import annotations

import ctypes
import threading
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import numpy as np


_DEFAULT_SO_PATH = (
    Path(__file__).resolve().parents[2]
    / "csrc"
    / "conformer_engine"
    / "libindextts_conformer.so"
)

CONF_BRANCH_SPK = 0
CONF_BRANCH_EMO = 1


def _load_library(so_path: Path) -> ctypes.CDLL:
    if not so_path.is_file():
        raise FileNotFoundError(
            f"libindextts_conformer.so not found at {so_path}. "
            f"Run csrc/conformer_engine/build.sh first."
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

    lib.conformer_engine_create.argtypes = [c_int]
    lib.conformer_engine_create.restype = c_void_p

    lib.conformer_engine_destroy.argtypes = [c_void_p]
    lib.conformer_engine_destroy.restype = None

    lib.conformer_engine_vram_bytes.argtypes = [c_void_p]
    lib.conformer_engine_vram_bytes.restype = c_size_t

    lib.conformer_engine_vram_breakdown.argtypes = [
        c_void_p,
        c_size_t_p,
        c_size_t_p,
        c_size_t_p,
    ]
    lib.conformer_engine_vram_breakdown.restype = c_int

    lib.conformer_engine_last_error.argtypes = [c_void_p]
    lib.conformer_engine_last_error.restype = c_char_p

    lib.conformer_engine_set_embed.argtypes = [
        c_void_p,
        c_int,
        c_float_p,
        c_float_p,
        c_uint16_p,
        c_int8_p,
        c_uint16_p,
        c_float_p,
        c_uint16_p,
        c_int,
    ]
    lib.conformer_engine_set_embed.restype = c_int

    lib.conformer_engine_set_conformer_layer.argtypes = [
        c_void_p,
        c_int,
        c_int,
        # Self-Attention
        c_float_p, c_float_p,
        c_int8_p, c_uint16_p, c_float_p,
        c_int8_p, c_uint16_p, c_float_p,
        c_int8_p, c_uint16_p, c_float_p,
        c_int8_p, c_uint16_p, c_float_p,
        c_int8_p, c_uint16_p,
        c_float_p, c_float_p,
        # Conv module
        c_float_p, c_float_p,
        c_int8_p, c_uint16_p, c_float_p,
        c_float_p, c_float_p,
        c_float_p, c_float_p,
        c_int8_p, c_uint16_p, c_float_p,
        # FFN
        c_float_p, c_float_p,
        c_int8_p, c_uint16_p, c_float_p,
        c_int8_p, c_uint16_p, c_float_p,
        # Final LN
        c_float_p, c_float_p,
    ]
    lib.conformer_engine_set_conformer_layer.restype = c_int

    lib.conformer_engine_set_after_norm.argtypes = [
        c_void_p,
        c_int,
        c_float_p,
        c_float_p,
    ]
    lib.conformer_engine_set_after_norm.restype = c_int

    lib.conformer_engine_set_perceiver_head.argtypes = [
        c_void_p,
        c_int,
        c_float_p,
        c_int8_p,
        c_uint16_p,
        c_float_p,
        c_float_p,
    ]
    lib.conformer_engine_set_perceiver_head.restype = c_int

    lib.conformer_engine_set_perceiver_layer.argtypes = [
        c_void_p,
        c_int,
        c_int,
        c_int8_p, c_uint16_p,
        c_int8_p, c_uint16_p,
        c_int8_p, c_uint16_p,
        c_int8_p, c_uint16_p, c_float_p,
        c_uint16_p, c_float_p,
    ]
    lib.conformer_engine_set_perceiver_layer.restype = c_int

    lib.conformer_engine_set_emo_proj.argtypes = [
        c_void_p,
        c_float_p,
        c_float_p,
    ]
    lib.conformer_engine_set_emo_proj.restype = c_int

    lib.conformer_engine_forward_spk.argtypes = [
        c_void_p,
        c_float_p,
        c_int,
        c_float_p,
    ]
    lib.conformer_engine_forward_spk.restype = c_int

    lib.conformer_engine_forward_emo.argtypes = [
        c_void_p,
        c_float_p,
        c_int,
        c_float_p,
    ]
    lib.conformer_engine_forward_emo.restype = c_int

    lib.conformer_engine_forward_spk_masked.argtypes = [
        c_void_p,
        c_float_p,
        c_int,
        c_int,
        c_float_p,
    ]
    lib.conformer_engine_forward_spk_masked.restype = c_int

    lib.conformer_engine_forward_emo_masked.argtypes = [
        c_void_p,
        c_float_p,
        c_int,
        c_int,
        c_float_p,
    ]
    lib.conformer_engine_forward_emo_masked.restype = c_int

    return lib


def _f32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _i8_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))


def _u16_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))


def _to_numpy(tensor_or_arr: Any) -> np.ndarray:
    if isinstance(tensor_or_arr, np.ndarray):
        return tensor_or_arr
    # Handle torch.Tensor strictly on CPU without touching torch.cuda
    t = tensor_or_arr.detach()
    if getattr(t, "device", None) is not None and t.device.type != "cpu":
        t = t.cpu()
    return t.float().numpy()


def _as_f32_contig(val: Any, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = _to_numpy(val)
    if tuple(arr.shape) != expected_shape:
        raise ValueError(
            f"Weight '{name}' shape mismatch: got {tuple(arr.shape)}, expected {expected_shape}"
        )
    return np.ascontiguousarray(arr, dtype=np.float32)


def _as_f16_u16_contig(val: Any, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = _as_f32_contig(val, expected_shape, name)
    return np.ascontiguousarray(arr.astype(np.float16)).view(np.uint16)


def _quantize_group128_int8(
    val: Any, expected_shape: tuple[int, int], name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Group-128 symmetric INT8 quantization with FP16 per-group scales."""
    N, K = expected_shape
    if K % 128 != 0:
        raise ValueError(f"Weight '{name}' K={K} must be divisible by 128")
    w = _as_f32_contig(val, expected_shape, name)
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


def _fit_mode2_tucker_group128(
    weight: Any,
    conv_c: int = 512,
    rank_c: int = 128,
    name: str = "embed.out.0.weight",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Mode-2 (conv-channel) Tucker decomposition + Group-128 INT8 quantization on CPU.

    Decomposes W [512, 261632] = [512, 512, 511] via float64 Gram eigendecomposition into:
      - u_c_t_u16: [128, 512] FP16 (as uint16, transposed U_c^T for GPU GEMM)
      - core_q:    [512, 65408] INT8 (Group-128 symmetric)
      - core_s:    [512, 511] FP16 (as uint16)
    """
    W_f32 = _as_f32_contig(weight, (512, 512 * 511), name)
    d_out, in_features = W_f32.shape
    freq_f = in_features // conv_c

    W3 = W_f32.reshape(d_out, conv_c, freq_f)
    # W2: [conv_c, d_out * freq_f]
    W2 = np.ascontiguousarray(W3.transpose(1, 0, 2).reshape(conv_c, d_out * freq_f))

    # Fast float32 BLAS SGEMM for [512, 261632] @ [261632, 512], float64 eigh on tiny [512, 512]
    gram = (W2 @ W2.T).astype(np.float64)
    evals, evecs = np.linalg.eigh(gram)
    order = np.argsort(evals)[::-1]
    U_c_f16 = evecs[:, order[:rank_c]].astype(np.float32).astype(np.float16)
    U_c_eff = U_c_f16.astype(np.float32)  # [512, 128]

    # core[o, r, f] = sum_c W3[o, c, f] * U_c_eff[c, r]
    # Reshape W3 as [d_out, conv_c, freq_f] -> compute via fast matmul per-slice or tensordot
    # W3_of_c: [d_out * freq_f, conv_c] @ U_c_eff [conv_c, rank_c] -> [d_out, freq_f, rank_c] -> transpose(0, 2, 1)
    W_of_c = np.ascontiguousarray(W3.transpose(0, 2, 1).reshape(d_out * freq_f, conv_c))
    core_ofr = (W_of_c @ U_c_eff).reshape(d_out, freq_f, rank_c)
    core = np.ascontiguousarray(core_ofr.transpose(0, 2, 1).reshape(d_out, rank_c * freq_f))

    core_q, core_s = _quantize_group128_int8(core, (d_out, rank_c * freq_f), f"{name}.tucker_core")
    u_c_t_u16 = np.ascontiguousarray(U_c_f16.T).view(np.uint16)  # [128, 512]
    return u_c_t_u16, core_q, core_s


def _verify_gpt_config(gpt_cfg: Mapping[str, Any]) -> None:
    model_dim = int(gpt_cfg.get("model_dim", 1280))
    if model_dim != 1280:
        raise ValueError(f"Unsupported gpt.model_dim={model_dim}, expected 1280")

    c_mod = gpt_cfg.get("condition_module")
    if c_mod is not None:
        expected_c = {
            "output_size": 512,
            "linear_units": 2048,
            "attention_heads": 8,
            "num_blocks": 6,
            "input_layer": "conv2d2",
            "perceiver_mult": 2,
        }
        for k, exp in expected_c.items():
            got = c_mod.get(k)
            if got != exp:
                raise ValueError(
                    f"Unsupported gpt.condition_module.{k}: got {got!r}, expected {exp!r}"
                )

    e_mod = gpt_cfg.get("emo_condition_module")
    if e_mod is not None:
        expected_e = {
            "output_size": 512,
            "linear_units": 1024,
            "attention_heads": 4,
            "num_blocks": 4,
            "input_layer": "conv2d2",
            "perceiver_mult": 2,
        }
        for k, exp in expected_e.items():
            got = e_mod.get(k)
            if got != exp:
                raise ValueError(
                    f"Unsupported gpt.emo_condition_module.{k}: got {got!r}, expected {exp!r}"
                )


def _extract_cond_len(cond_lengths: Any, batch_idx: int, default_T: int) -> int:
    if cond_lengths is None:
        return default_T
    if isinstance(cond_lengths, (int, np.integer)):
        return int(cond_lengths)
    arr = _to_numpy(cond_lengths).reshape(-1)
    if arr.size == 1:
        return int(arr[0])
    if batch_idx < arr.size:
        return int(arr[batch_idx])
    raise ValueError(f"cond_lengths size {arr.size} does not match batch index {batch_idx}")


class CudaConformerEngine:
    """Pure C++/CUDA Conformer + Perceiver Conditioning Engine (zero PyTorch CUDA)."""

    def __init__(
        self,
        max_frames: int = 2048,
        so_path: Optional[Union[str, Path]] = None,
    ):
        self._so_path = Path(so_path) if so_path is not None else _DEFAULT_SO_PATH
        self._lib = _load_library(self._so_path)
        self._lock = threading.Lock()
        self._handle = self._lib.conformer_engine_create(int(max_frames))
        if not self._handle:
            raise RuntimeError("conformer_engine_create failed")

    def _check_rc(self, rc: int, op: str) -> None:
        if rc != 0:
            err_b = self._lib.conformer_engine_last_error(self._handle)
            err_msg = err_b.decode("utf-8", errors="replace") if err_b else ""
            raise RuntimeError(f"{op} failed (rc={rc}): {err_msg}")

    @classmethod
    def from_gpt_checkpoint(
        cls,
        gpt_pth_path: Union[str, Path],
        config_yaml_path: Optional[Union[str, Path]] = None,
        max_frames: int = 2048,
        so_path: Optional[Union[str, Path]] = None,
    ) -> "CudaConformerEngine":
        """Load GPT conditioning weights directly on CPU (map_location='cpu') and upload to GPU.

        Does NOT initialize torch.cuda.
        """
        import torch  # CPU-only torch.load; never touches torch.cuda

        gpt_pth_path = Path(gpt_pth_path)
        if not gpt_pth_path.is_file():
            raise FileNotFoundError(f"Missing GPT checkpoint: {gpt_pth_path}")

        gpt_cfg = None
        if config_yaml_path is not None:
            config_yaml_path = Path(config_yaml_path)
            if not config_yaml_path.is_file():
                raise FileNotFoundError(f"Missing config.yaml: {config_yaml_path}")
            from omegaconf import OmegaConf

            cfg = OmegaConf.load(str(config_yaml_path))
            gpt_cfg = OmegaConf.to_container(cfg.gpt, resolve=True)
            _verify_gpt_config(gpt_cfg)

        ckpt = torch.load(str(gpt_pth_path), map_location="cpu", weights_only=True)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        return cls.from_state_dict(sd, gpt_cfg=None, max_frames=max_frames, so_path=so_path)

    @classmethod
    def from_state_dict(
        cls,
        sd: Mapping[str, Any],
        gpt_cfg: Optional[Mapping[str, Any]] = None,
        max_frames: int = 2048,
        so_path: Optional[Union[str, Path]] = None,
    ) -> "CudaConformerEngine":
        """Build engine from an in-memory CPU state_dict (never initializes torch.cuda)."""
        if gpt_cfg is not None:
            _verify_gpt_config(gpt_cfg)
        eng = cls(max_frames=max_frames, so_path=so_path)
        try:
            eng._load_state_dict(sd)
        except Exception:
            eng.close()
            raise
        return eng

    def _req(self, sd: Mapping[str, Any], key: str) -> Any:
        if key not in sd:
            raise KeyError(f"Missing required checkpoint tensor: '{key}'")
        return sd[key]

    def _load_branch(
        self,
        sd: Mapping[str, Any],
        which: int,
        enc_prefix: str,
        perc_prefix: str,
        num_layers: int,
        heads: int,
        head_dim: int,
        ffn_dim: int,
        perc_dim: int,
        perc_latents: int,
        perc_inner: int,
        perc_ff_inner: int,
    ) -> None:
        # 1. Conv2dSubsampling2 + Mode-2 Tucker (r_c=128) + RelPositionalEncoding
        conv_w = _as_f32_contig(
            self._req(sd, f"{enc_prefix}.embed.conv.0.weight"),
            (512, 1, 3, 3),
            f"{enc_prefix}.embed.conv.0.weight",
        ).reshape(512, 9)
        conv_w = np.ascontiguousarray(conv_w, dtype=np.float32)
        conv_b = _as_f32_contig(
            self._req(sd, f"{enc_prefix}.embed.conv.0.bias"),
            (512,),
            f"{enc_prefix}.embed.conv.0.bias",
        )
        u_c_t_u16, core_q, core_s = _fit_mode2_tucker_group128(
            self._req(sd, f"{enc_prefix}.embed.out.0.weight"),
            conv_c=512,
            rank_c=128,
            name=f"{enc_prefix}.embed.out.0.weight",
        )
        out_b = _as_f32_contig(
            self._req(sd, f"{enc_prefix}.embed.out.0.bias"),
            (512,),
            f"{enc_prefix}.embed.out.0.bias",
        )
        pe_raw = _to_numpy(self._req(sd, f"{enc_prefix}.embed.pos_enc.pe"))
        if pe_raw.ndim != 3 or pe_raw.shape[0] != 1 or pe_raw.shape[2] != 512:
            raise ValueError(
                f"Unexpected {enc_prefix}.embed.pos_enc.pe shape: {pe_raw.shape}"
            )
        pe_len = int(pe_raw.shape[1])
        pe_u16 = np.ascontiguousarray(pe_raw[0].astype(np.float16)).view(np.uint16)

        rc = self._lib.conformer_engine_set_embed(
            self._handle,
            which,
            _f32_ptr(conv_w),
            _f32_ptr(conv_b),
            _u16_ptr(u_c_t_u16),
            _i8_ptr(core_q),
            _u16_ptr(core_s),
            _f32_ptr(out_b),
            _u16_ptr(pe_u16),
            pe_len,
        )
        self._check_rc(rc, f"set_embed({enc_prefix})")

        # 2. Conformer layers
        for l in range(num_layers):
            p = f"{enc_prefix}.encoders.{l}"
            norm_mha_w = _as_f32_contig(self._req(sd, f"{p}.norm_mha.weight"), (512,), f"{p}.norm_mha.weight")
            norm_mha_b = _as_f32_contig(self._req(sd, f"{p}.norm_mha.bias"), (512,), f"{p}.norm_mha.bias")

            q_q, q_s = _quantize_group128_int8(self._req(sd, f"{p}.self_attn.linear_q.weight"), (512, 512), f"{p}.self_attn.linear_q.weight")
            q_b = _as_f32_contig(self._req(sd, f"{p}.self_attn.linear_q.bias"), (512,), f"{p}.self_attn.linear_q.bias")
            k_q, k_s = _quantize_group128_int8(self._req(sd, f"{p}.self_attn.linear_k.weight"), (512, 512), f"{p}.self_attn.linear_k.weight")
            k_b = _as_f32_contig(self._req(sd, f"{p}.self_attn.linear_k.bias"), (512,), f"{p}.self_attn.linear_k.bias")
            v_q, v_s = _quantize_group128_int8(self._req(sd, f"{p}.self_attn.linear_v.weight"), (512, 512), f"{p}.self_attn.linear_v.weight")
            v_b = _as_f32_contig(self._req(sd, f"{p}.self_attn.linear_v.bias"), (512,), f"{p}.self_attn.linear_v.bias")
            out_q, out_s = _quantize_group128_int8(self._req(sd, f"{p}.self_attn.linear_out.weight"), (512, 512), f"{p}.self_attn.linear_out.weight")
            out_b = _as_f32_contig(self._req(sd, f"{p}.self_attn.linear_out.bias"), (512,), f"{p}.self_attn.linear_out.bias")
            pos_q, pos_s = _quantize_group128_int8(self._req(sd, f"{p}.self_attn.linear_pos.weight"), (512, 512), f"{p}.self_attn.linear_pos.weight")
            pos_u = _as_f32_contig(self._req(sd, f"{p}.self_attn.pos_bias_u"), (heads, head_dim), f"{p}.self_attn.pos_bias_u").reshape(512)
            pos_v = _as_f32_contig(self._req(sd, f"{p}.self_attn.pos_bias_v"), (heads, head_dim), f"{p}.self_attn.pos_bias_v").reshape(512)

            norm_conv_w = _as_f32_contig(self._req(sd, f"{p}.norm_conv.weight"), (512,), f"{p}.norm_conv.weight")
            norm_conv_b = _as_f32_contig(self._req(sd, f"{p}.norm_conv.bias"), (512,), f"{p}.norm_conv.bias")

            pw1_raw = _as_f32_contig(self._req(sd, f"{p}.conv_module.pointwise_conv1.weight"), (1024, 512, 1), f"{p}.conv_module.pointwise_conv1.weight")
            pw1_q, pw1_s = _quantize_group128_int8(pw1_raw[:, :, 0], (1024, 512), f"{p}.conv_module.pointwise_conv1.weight")
            pw1_b = _as_f32_contig(self._req(sd, f"{p}.conv_module.pointwise_conv1.bias"), (1024,), f"{p}.conv_module.pointwise_conv1.bias")

            dw_raw = _as_f32_contig(self._req(sd, f"{p}.conv_module.depthwise_conv.weight"), (512, 1, 15), f"{p}.conv_module.depthwise_conv.weight")
            dw_ktc = np.ascontiguousarray(dw_raw[:, 0, :].T, dtype=np.float32)  # [15, 512]
            dw_b = _as_f32_contig(self._req(sd, f"{p}.conv_module.depthwise_conv.bias"), (512,), f"{p}.conv_module.depthwise_conv.bias")

            conv_norm_w = _as_f32_contig(self._req(sd, f"{p}.conv_module.norm.weight"), (512,), f"{p}.conv_module.norm.weight")
            conv_norm_b = _as_f32_contig(self._req(sd, f"{p}.conv_module.norm.bias"), (512,), f"{p}.conv_module.norm.bias")

            pw2_raw = _as_f32_contig(self._req(sd, f"{p}.conv_module.pointwise_conv2.weight"), (512, 512, 1), f"{p}.conv_module.pointwise_conv2.weight")
            pw2_q, pw2_s = _quantize_group128_int8(pw2_raw[:, :, 0], (512, 512), f"{p}.conv_module.pointwise_conv2.weight")
            pw2_b = _as_f32_contig(self._req(sd, f"{p}.conv_module.pointwise_conv2.bias"), (512,), f"{p}.conv_module.pointwise_conv2.bias")

            norm_ff_w = _as_f32_contig(self._req(sd, f"{p}.norm_ff.weight"), (512,), f"{p}.norm_ff.weight")
            norm_ff_b = _as_f32_contig(self._req(sd, f"{p}.norm_ff.bias"), (512,), f"{p}.norm_ff.bias")

            ff1_q, ff1_s = _quantize_group128_int8(self._req(sd, f"{p}.feed_forward.w_1.weight"), (ffn_dim, 512), f"{p}.feed_forward.w_1.weight")
            ff1_b = _as_f32_contig(self._req(sd, f"{p}.feed_forward.w_1.bias"), (ffn_dim,), f"{p}.feed_forward.w_1.bias")
            ff2_q, ff2_s = _quantize_group128_int8(self._req(sd, f"{p}.feed_forward.w_2.weight"), (512, ffn_dim), f"{p}.feed_forward.w_2.weight")
            ff2_b = _as_f32_contig(self._req(sd, f"{p}.feed_forward.w_2.bias"), (512,), f"{p}.feed_forward.w_2.bias")

            norm_final_w = _as_f32_contig(self._req(sd, f"{p}.norm_final.weight"), (512,), f"{p}.norm_final.weight")
            norm_final_b = _as_f32_contig(self._req(sd, f"{p}.norm_final.bias"), (512,), f"{p}.norm_final.bias")

            rc = self._lib.conformer_engine_set_conformer_layer(
                self._handle,
                which,
                l,
                _f32_ptr(norm_mha_w), _f32_ptr(norm_mha_b),
                _i8_ptr(q_q), _u16_ptr(q_s), _f32_ptr(q_b),
                _i8_ptr(k_q), _u16_ptr(k_s), _f32_ptr(k_b),
                _i8_ptr(v_q), _u16_ptr(v_s), _f32_ptr(v_b),
                _i8_ptr(out_q), _u16_ptr(out_s), _f32_ptr(out_b),
                _i8_ptr(pos_q), _u16_ptr(pos_s),
                _f32_ptr(pos_u), _f32_ptr(pos_v),
                _f32_ptr(norm_conv_w), _f32_ptr(norm_conv_b),
                _i8_ptr(pw1_q), _u16_ptr(pw1_s), _f32_ptr(pw1_b),
                _f32_ptr(dw_ktc), _f32_ptr(dw_b),
                _f32_ptr(conv_norm_w), _f32_ptr(conv_norm_b),
                _i8_ptr(pw2_q), _u16_ptr(pw2_s), _f32_ptr(pw2_b),
                _f32_ptr(norm_ff_w), _f32_ptr(norm_ff_b),
                _i8_ptr(ff1_q), _u16_ptr(ff1_s), _f32_ptr(ff1_b),
                _i8_ptr(ff2_q), _u16_ptr(ff2_s), _f32_ptr(ff2_b),
                _f32_ptr(norm_final_w), _f32_ptr(norm_final_b),
            )
            self._check_rc(rc, f"set_conformer_layer({p})")

        # 3. after_norm
        an_w = _as_f32_contig(self._req(sd, f"{enc_prefix}.after_norm.weight"), (512,), f"{enc_prefix}.after_norm.weight")
        an_b = _as_f32_contig(self._req(sd, f"{enc_prefix}.after_norm.bias"), (512,), f"{enc_prefix}.after_norm.bias")
        rc = self._lib.conformer_engine_set_after_norm(
            self._handle, which, _f32_ptr(an_w), _f32_ptr(an_b)
        )
        self._check_rc(rc, f"set_after_norm({enc_prefix})")

        # 4. Perceiver head
        latents = _as_f32_contig(
            self._req(sd, f"{perc_prefix}.latents"),
            (perc_latents, perc_dim),
            f"{perc_prefix}.latents",
        )
        proj_q, proj_s = _quantize_group128_int8(
            self._req(sd, f"{perc_prefix}.proj_context.weight"),
            (perc_dim, 512),
            f"{perc_prefix}.proj_context.weight",
        )
        proj_b = _as_f32_contig(
            self._req(sd, f"{perc_prefix}.proj_context.bias"),
            (perc_dim,),
            f"{perc_prefix}.proj_context.bias",
        )
        norm_gamma = _as_f32_contig(
            self._req(sd, f"{perc_prefix}.norm.gamma"),
            (perc_dim,),
            f"{perc_prefix}.norm.gamma",
        )
        rc = self._lib.conformer_engine_set_perceiver_head(
            self._handle,
            which,
            _f32_ptr(latents),
            _i8_ptr(proj_q),
            _u16_ptr(proj_s),
            _f32_ptr(proj_b),
            _f32_ptr(norm_gamma),
        )
        self._check_rc(rc, f"set_perceiver_head({perc_prefix})")

        # 5. Perceiver layers (0, 1)
        for l in range(2):
            lp = f"{perc_prefix}.layers.{l}"
            to_q_q, to_q_s = _quantize_group128_int8(
                self._req(sd, f"{lp}.0.to_q.weight"), (perc_inner, perc_dim), f"{lp}.0.to_q.weight"
            )
            to_kv_q, to_kv_s = _quantize_group128_int8(
                self._req(sd, f"{lp}.0.to_kv.weight"), (2 * perc_inner, perc_dim), f"{lp}.0.to_kv.weight"
            )
            to_out_q, to_out_s = _quantize_group128_int8(
                self._req(sd, f"{lp}.0.to_out.weight"), (perc_dim, perc_inner), f"{lp}.0.to_out.weight"
            )
            fc1_q, fc1_s = _quantize_group128_int8(
                self._req(sd, f"{lp}.1.0.weight"), (2 * perc_ff_inner, perc_dim), f"{lp}.1.0.weight"
            )
            fc1_b = _as_f32_contig(
                self._req(sd, f"{lp}.1.0.bias"), (2 * perc_ff_inner,), f"{lp}.1.0.bias"
            )
            fc2_u16 = _as_f16_u16_contig(
                self._req(sd, f"{lp}.1.2.weight"), (perc_dim, perc_ff_inner), f"{lp}.1.2.weight"
            )
            fc2_b = _as_f32_contig(
                self._req(sd, f"{lp}.1.2.bias"), (perc_dim,), f"{lp}.1.2.bias"
            )
            rc = self._lib.conformer_engine_set_perceiver_layer(
                self._handle,
                which,
                l,
                _i8_ptr(to_q_q), _u16_ptr(to_q_s),
                _i8_ptr(to_kv_q), _u16_ptr(to_kv_s),
                _i8_ptr(to_out_q), _u16_ptr(to_out_s),
                _i8_ptr(fc1_q), _u16_ptr(fc1_s), _f32_ptr(fc1_b),
                _u16_ptr(fc2_u16), _f32_ptr(fc2_b),
            )
            self._check_rc(rc, f"set_perceiver_layer({lp})")

    def _load_state_dict(self, sd: Mapping[str, Any]) -> None:
        # Speaker branch
        self._load_branch(
            sd=sd,
            which=CONF_BRANCH_SPK,
            enc_prefix="conditioning_encoder",
            perc_prefix="perceiver_encoder",
            num_layers=6,
            heads=8,
            head_dim=64,
            ffn_dim=2048,
            perc_dim=1280,
            perc_latents=32,
            perc_inner=512,
            perc_ff_inner=1706,
        )
        # Emotion branch
        self._load_branch(
            sd=sd,
            which=CONF_BRANCH_EMO,
            enc_prefix="emo_conditioning_encoder",
            perc_prefix="emo_perceiver_encoder",
            num_layers=4,
            heads=4,
            head_dim=128,
            ffn_dim=1024,
            perc_dim=1024,
            perc_latents=1,
            perc_inner=256,
            perc_ff_inner=1365,
        )
        # Fold emovec_layer (1024->1280) + emo_layer (1280->1280) in exact FP64
        w1 = _as_f32_contig(self._req(sd, "emovec_layer.weight"), (1280, 1024), "emovec_layer.weight").astype(np.float64)
        b1 = _as_f32_contig(self._req(sd, "emovec_layer.bias"), (1280,), "emovec_layer.bias").astype(np.float64)
        w2 = _as_f32_contig(self._req(sd, "emo_layer.weight"), (1280, 1280), "emo_layer.weight").astype(np.float64)
        b2 = _as_f32_contig(self._req(sd, "emo_layer.bias"), (1280,), "emo_layer.bias").astype(np.float64)
        w_eff = np.ascontiguousarray((w2 @ w1).astype(np.float32))
        b_eff = np.ascontiguousarray((w2 @ b1 + b2).astype(np.float32))

        rc = self._lib.conformer_engine_set_emo_proj(
            self._handle, _f32_ptr(w_eff), _f32_ptr(b_eff)
        )
        self._check_rc(rc, "set_emo_proj")

    @property
    def vram_bytes(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.conformer_engine_vram_bytes(self._handle))

    def vram_breakdown(self) -> Dict[str, int]:
        if not self._handle:
            return {"weights": 0, "scratch": 0, "cublas_ws": 0, "total": 0}
        w = ctypes.c_size_t(0)
        s = ctypes.c_size_t(0)
        c = ctypes.c_size_t(0)
        rc = self._lib.conformer_engine_vram_breakdown(
            self._handle, ctypes.byref(w), ctypes.byref(s), ctypes.byref(c)
        )
        self._check_rc(rc, "conformer_engine_vram_breakdown")
        return {
            "weights": int(w.value),
            "scratch": int(s.value),
            "cublas_ws": int(c.value),
            "total": int(w.value + s.value + c.value),
        }

    def forward_spk_numpy(
        self,
        spk_cond_emb: np.ndarray,
        cond_lengths: Any = None,
    ) -> np.ndarray:
        """Run speaker conditioning on FP32 numpy array [T, 1024] -> [32, 1280] or [B, T, 1024] -> [B, 32, 1280]."""
        if not self._handle:
            raise RuntimeError("CudaConformerEngine is closed")
        arr = np.asarray(spk_cond_emb, dtype=np.float32)
        if arr.ndim == 2:
            if arr.shape[1] != 1024:
                raise ValueError(f"Expected spk_cond_emb [T, 1024], got {arr.shape}")
            x = np.ascontiguousarray(arr, dtype=np.float32)
            T = int(x.shape[0])
            clen = _extract_cond_len(cond_lengths, 0, T)
            out = np.empty((32, 1280), dtype=np.float32)
            with self._lock:
                if clen >= T or clen <= 0:
                    rc = self._lib.conformer_engine_forward_spk(
                        self._handle, _f32_ptr(x), T, _f32_ptr(out)
                    )
                else:
                    rc = self._lib.conformer_engine_forward_spk_masked(
                        self._handle, _f32_ptr(x), T, clen, _f32_ptr(out)
                    )
            self._check_rc(rc, "conformer_engine_forward_spk")
            return out
        elif arr.ndim == 3:
            B, T, D = arr.shape
            if D != 1024:
                raise ValueError(f"Expected spk_cond_emb [B, T, 1024], got {arr.shape}")
            out = np.empty((B, 32, 1280), dtype=np.float32)
            with self._lock:
                for b in range(B):
                    x_b = np.ascontiguousarray(arr[b], dtype=np.float32)
                    clen = _extract_cond_len(cond_lengths, b, int(T))
                    if clen >= T or clen <= 0:
                        rc = self._lib.conformer_engine_forward_spk(
                            self._handle, _f32_ptr(x_b), int(T), _f32_ptr(out[b])
                        )
                    else:
                        rc = self._lib.conformer_engine_forward_spk_masked(
                            self._handle, _f32_ptr(x_b), int(T), clen, _f32_ptr(out[b])
                        )
                    self._check_rc(rc, "conformer_engine_forward_spk")
            return out
        else:
            raise ValueError(
                f"Expected 2D [T, 1024] or 3D [B, T, 1024] spk_cond_emb, got ndim={arr.ndim}"
            )

    def forward_emo_numpy(
        self,
        spk_cond_emb: np.ndarray,
        cond_lengths: Any = None,
    ) -> np.ndarray:
        """Run emotion conditioning on FP32 numpy array [T, 1024] -> [1280] or [B, T, 1024] -> [B, 1280]."""
        if not self._handle:
            raise RuntimeError("CudaConformerEngine is closed")
        arr = np.asarray(spk_cond_emb, dtype=np.float32)
        if arr.ndim == 2:
            if arr.shape[1] != 1024:
                raise ValueError(f"Expected spk_cond_emb [T, 1024], got {arr.shape}")
            x = np.ascontiguousarray(arr, dtype=np.float32)
            T = int(x.shape[0])
            clen = _extract_cond_len(cond_lengths, 0, T)
            out = np.empty((1280,), dtype=np.float32)
            with self._lock:
                if clen >= T or clen <= 0:
                    rc = self._lib.conformer_engine_forward_emo(
                        self._handle, _f32_ptr(x), T, _f32_ptr(out)
                    )
                else:
                    rc = self._lib.conformer_engine_forward_emo_masked(
                        self._handle, _f32_ptr(x), T, clen, _f32_ptr(out)
                    )
            self._check_rc(rc, "conformer_engine_forward_emo")
            return out
        elif arr.ndim == 3:
            B, T, D = arr.shape
            if D != 1024:
                raise ValueError(f"Expected spk_cond_emb [B, T, 1024], got {arr.shape}")
            out = np.empty((B, 1280), dtype=np.float32)
            with self._lock:
                for b in range(B):
                    x_b = np.ascontiguousarray(arr[b], dtype=np.float32)
                    clen = _extract_cond_len(cond_lengths, b, int(T))
                    if clen >= T or clen <= 0:
                        rc = self._lib.conformer_engine_forward_emo(
                            self._handle, _f32_ptr(x_b), int(T), _f32_ptr(out[b])
                        )
                    else:
                        rc = self._lib.conformer_engine_forward_emo_masked(
                            self._handle, _f32_ptr(x_b), int(T), clen, _f32_ptr(out[b])
                        )
                    self._check_rc(rc, "conformer_engine_forward_emo")
            return out
        else:
            raise ValueError(
                f"Expected 2D [T, 1024] or 3D [B, T, 1024] spk_cond_emb, got ndim={arr.ndim}"
            )

    def get_conditioning(self, spk_cond_emb: Any, cond_lengths: Any = None):
        """Return CPU FP32 torch.Tensor [B, 32, 1280] (or [1, 32, 1280] for 2D input).

        Accepts [T, 1024] or [B, T, 1024] (never initializes torch.cuda).
        """
        import torch  # CPU-only conversion; never touches torch.cuda

        arr = _to_numpy(spk_cond_emb)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        elif arr.ndim != 3:
            raise ValueError(
                f"Expected spk_cond_emb shape [B, T, 1024] or [T, 1024], got {arr.shape}"
            )
        out_np = self.forward_spk_numpy(arr, cond_lengths=cond_lengths)
        return torch.from_numpy(out_np)

    def get_emovec(self, spk_cond_emb: Any, cond_lengths: Any = None):
        """Return CPU FP32 torch.Tensor [B, 1280] (or [1, 1280] for 2D input).

        Accepts [T, 1024] or [B, T, 1024] (never initializes torch.cuda).
        """
        import torch  # CPU-only conversion; never touches torch.cuda

        arr = _to_numpy(spk_cond_emb)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        elif arr.ndim != 3:
            raise ValueError(
                f"Expected spk_cond_emb shape [B, T, 1024] or [T, 1024], got {arr.shape}"
            )
        out_np = self.forward_emo_numpy(arr, cond_lengths=cond_lengths)
        return torch.from_numpy(out_np)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.conformer_engine_destroy(self._handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "CudaConformerEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
