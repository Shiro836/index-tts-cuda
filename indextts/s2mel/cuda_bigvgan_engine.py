"""Pure C++/CUDA BigVGAN-v2 Engine wrapper (zero PyTorch CUDA dependency)."""

from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
from typing import Optional, Union

import numpy as np


_DEFAULT_SO_PATH = (
    Path(__file__).resolve().parents[2]
    / "csrc"
    / "bigvgan_engine"
    / "libindextts_bigvgan.so"
)

_EXPECTED_STAGES = [
    (1536, 768, 8, 4),
    (768, 384, 8, 4),
    (384, 192, 4, 2),
    (192, 96, 4, 2),
    (96, 48, 4, 2),
    (48, 24, 4, 2),
]
_EXPECTED_RB_KERNELS = [3, 7, 11]
_EXPECTED_RB_DILATIONS = [1, 3, 5]


def _load_library(so_path: Path) -> ctypes.CDLL:
    if not so_path.is_file():
        raise FileNotFoundError(
            f"libindextts_bigvgan.so not found at {so_path}. "
            f"Run csrc/bigvgan_engine/build.sh first."
        )
    lib = ctypes.CDLL(str(so_path))

    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_size_t = ctypes.c_size_t
    c_float_p = ctypes.POINTER(ctypes.c_float)

    lib.bigvgan_engine_create.argtypes = [c_int]
    lib.bigvgan_engine_create.restype = c_void_p

    lib.bigvgan_engine_destroy.argtypes = [c_void_p]
    lib.bigvgan_engine_destroy.restype = None

    lib.bigvgan_engine_vram_bytes.argtypes = [c_void_p]
    lib.bigvgan_engine_vram_bytes.restype = c_size_t

    lib.bigvgan_engine_set_filters.argtypes = [c_void_p, c_float_p, c_float_p]
    lib.bigvgan_engine_set_filters.restype = c_int

    lib.bigvgan_engine_set_pre_post.argtypes = [
        c_void_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_int,
    ]
    lib.bigvgan_engine_set_pre_post.restype = c_int

    lib.bigvgan_engine_set_upsample.argtypes = [
        c_void_p,
        c_int,
        c_float_p,
        c_float_p,
        c_int,
    ]
    lib.bigvgan_engine_set_upsample.restype = c_int

    lib.bigvgan_engine_set_resblock_layer.argtypes = [
        c_void_p,
        c_int,
        c_int,
        c_int,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_int,
    ]
    lib.bigvgan_engine_set_resblock_layer.restype = c_int

    lib.bigvgan_engine_forward.argtypes = [
        c_void_p,
        c_void_p,
        c_int,
        c_int,
        c_void_p,
        c_int,
        c_void_p,
    ]
    lib.bigvgan_engine_forward.restype = c_int

    return lib


def kaiser_sinc_filter1d_np(
    cutoff: float = 0.25, half_width: float = 0.3, kernel_size: int = 12
) -> np.ndarray:
    """Exact NumPy equivalent of alias_free_activation.torch.filter.kaiser_sinc_filter1d."""
    even = (kernel_size % 2) == 0
    half_size = kernel_size // 2
    delta_f = 4.0 * half_width
    A = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if A > 50.0:
        beta = 0.1102 * (A - 8.7)
    elif A >= 21.0:
        beta = 0.5842 * (A - 21.0) ** 0.4 + 0.07886 * (A - 21.0)
    else:
        beta = 0.0
    window = np.kaiser(kernel_size, beta).astype(np.float64)
    if even:
        time = np.arange(-half_size, half_size, dtype=np.float64) + 0.5
    else:
        time = np.arange(kernel_size, dtype=np.float64) - half_size
    filt = 2.0 * cutoff * window * np.sinc(2.0 * cutoff * time)
    filt /= filt.sum()
    return np.ascontiguousarray(filt.astype(np.float32))


def _as_f32_contig(arr: np.ndarray, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    if tuple(arr.shape) != expected_shape:
        raise ValueError(f"Weight '{name}' shape mismatch: got {tuple(arr.shape)}, expected {expected_shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _float_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _to_numpy_cpu(t) -> np.ndarray:
    if isinstance(t, np.ndarray):
        return t
    # torch.Tensor on CPU (never touches torch.cuda)
    return t.detach().numpy()


def _fold_weight_norm(sd: dict, prefix: str, expected_shape: tuple[int, ...]) -> np.ndarray:
    w_key = f"{prefix}.weight"
    g_key = f"{prefix}.weight_g"
    v_key = f"{prefix}.weight_v"
    if g_key in sd and v_key in sd:
        g = _to_numpy_cpu(sd[g_key]).astype(np.float64)
        v = _to_numpy_cpu(sd[v_key]).astype(np.float64)
        # PyTorch weight_norm default dim=0 -> norm over all axes except axis 0
        norm = np.sqrt(np.sum(v * v, axis=tuple(range(1, v.ndim)), keepdims=True))
        w = g * (v / norm)
        return _as_f32_contig(w.astype(np.float32), expected_shape, prefix)
    if w_key in sd:
        return _as_f32_contig(_to_numpy_cpu(sd[w_key]), expected_shape, w_key)
    raise KeyError(f"Missing weight_norm or weight keys for '{prefix}'")


def _precompute_snakebeta(sd: dict, act_prefix: str, channels: int) -> tuple[np.ndarray, np.ndarray]:
    alpha_raw = _as_f32_contig(_to_numpy_cpu(sd[f"{act_prefix}.act.alpha"]), (channels,), f"{act_prefix}.act.alpha")
    beta_raw = _as_f32_contig(_to_numpy_cpu(sd[f"{act_prefix}.act.beta"]), (channels,), f"{act_prefix}.act.beta")
    alpha_exp = np.ascontiguousarray(np.exp(alpha_raw.astype(np.float64)).astype(np.float32))
    inv_beta = np.ascontiguousarray((1.0 / (np.exp(beta_raw.astype(np.float64)) + 1e-9)).astype(np.float32))
    return alpha_exp, inv_beta


def _verify_config(cfg: dict) -> None:
    checks = [
        ("num_mels", 80),
        ("upsample_initial_channel", 1536),
        ("upsample_rates", [4, 4, 2, 2, 2, 2]),
        ("upsample_kernel_sizes", [8, 8, 4, 4, 4, 4]),
        ("resblock", "1"),
        ("resblock_kernel_sizes", [3, 7, 11]),
        ("resblock_dilation_sizes", [[1, 3, 5], [1, 3, 5], [1, 3, 5]]),
        ("activation", "snakebeta"),
        ("snake_logscale", True),
        ("use_tanh_at_final", False),
        ("use_bias_at_final", False),
    ]
    for key, expected in checks:
        got = cfg.get(key)
        if got != expected:
            raise ValueError(f"Unsupported BigVGAN config '{key}': got {got!r}, expected {expected!r}")


class CudaBigVGANEngine:
    """Pure C++/CUDA BigVGAN-v2 vocoder engine (no PyTorch CUDA dependency)."""

    def __init__(
        self,
        max_mel_frames: int = 1024,
        so_path: Optional[Union[str, Path]] = None,
    ):
        self._so_path = Path(so_path) if so_path is not None else _DEFAULT_SO_PATH
        self._lib = _load_library(self._so_path)
        self._handle = self._lib.bigvgan_engine_create(int(max_mel_frames))
        if not self._handle:
            raise RuntimeError("bigvgan_engine_create failed")

    @classmethod
    def from_pretrained(
        cls,
        model_dir: Union[str, Path],
        max_mel_frames: int = 1024,
        so_path: Optional[Union[str, Path]] = None,
    ) -> "CudaBigVGANEngine":
        """Load BigVGAN-v2 weights on CPU and upload directly to the CUDA engine.

        Does NOT initialize torch.cuda.
        """
        import torch  # CPU-only torch.load; never touches torch.cuda

        model_dir = Path(model_dir)
        cfg_path = model_dir / "config.json"
        ckpt_path = model_dir / "bigvgan_generator.pt"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing BigVGAN config: {cfg_path}")
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing BigVGAN checkpoint: {ckpt_path}")

        with open(cfg_path, "r") as f:
            cfg = json.load(f)
        _verify_config(cfg)

        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = ckpt["generator"] if isinstance(ckpt, dict) and "generator" in ckpt else ckpt

        eng = cls(max_mel_frames=max_mel_frames, so_path=so_path)
        eng.load_state_dict(sd)
        return eng

    def load_state_dict(self, sd: dict) -> None:
        """Fold weight_norm on CPU and upload all weights & filters to GPU."""
        # 1. Filters
        up_key = "activation_post.upsample.filter"
        dn_key = "activation_post.downsample.lowpass.filter"
        if up_key in sd and dn_key in sd:
            up_f = _as_f32_contig(_to_numpy_cpu(sd[up_key]).reshape(-1), (12,), up_key)
            dn_f = _as_f32_contig(_to_numpy_cpu(sd[dn_key]).reshape(-1), (12,), dn_key)
        else:
            up_f = kaiser_sinc_filter1d_np(0.25, 0.3, 12)
            dn_f = up_f.copy()

        rc = self._lib.bigvgan_engine_set_filters(self._handle, _float_ptr(up_f), _float_ptr(dn_f))
        if rc != 0:
            raise RuntimeError(f"bigvgan_engine_set_filters failed with rc={rc}")

        # 2. conv_pre, activation_post, conv_post
        conv_pre_w = _fold_weight_norm(sd, "conv_pre", (1536, 80, 7))
        conv_pre_b = _as_f32_contig(_to_numpy_cpu(sd["conv_pre.bias"]), (1536,), "conv_pre.bias")
        post_a, post_inv_b = _precompute_snakebeta(sd, "activation_post", 24)
        conv_post_w = _fold_weight_norm(sd, "conv_post", (1, 24, 7))

        rc = self._lib.bigvgan_engine_set_pre_post(
            self._handle,
            _float_ptr(conv_pre_w),
            _float_ptr(conv_pre_b),
            _float_ptr(post_a),
            _float_ptr(post_inv_b),
            _float_ptr(conv_post_w),
            0,
        )
        if rc != 0:
            raise RuntimeError(f"bigvgan_engine_set_pre_post failed with rc={rc}")

        # 3. 6 upsample ConvTranspose1d layers + 18 AMPBlock1 resblocks
        for s, (c_in, c_out, k_up, _u) in enumerate(_EXPECTED_STAGES):
            up_w = _fold_weight_norm(sd, f"ups.{s}.0", (c_in, c_out, k_up))
            up_b = _as_f32_contig(_to_numpy_cpu(sd[f"ups.{s}.0.bias"]), (c_out,), f"ups.{s}.0.bias")
            rc = self._lib.bigvgan_engine_set_upsample(
                self._handle, s, _float_ptr(up_w), _float_ptr(up_b), 0
            )
            if rc != 0:
                raise RuntimeError(f"bigvgan_engine_set_upsample(stage={s}) failed with rc={rc}")

            for b, k_rb in enumerate(_EXPECTED_RB_KERNELS):
                rb_idx = s * 3 + b
                for d_idx in range(3):
                    a1_a, a1_ib = _precompute_snakebeta(
                        sd, f"resblocks.{rb_idx}.activations.{2 * d_idx}", c_out
                    )
                    c1_w = _fold_weight_norm(
                        sd, f"resblocks.{rb_idx}.convs1.{d_idx}", (c_out, c_out, k_rb)
                    )
                    c1_b = _as_f32_contig(
                        _to_numpy_cpu(sd[f"resblocks.{rb_idx}.convs1.{d_idx}.bias"]),
                        (c_out,),
                        f"resblocks.{rb_idx}.convs1.{d_idx}.bias",
                    )

                    a2_a, a2_ib = _precompute_snakebeta(
                        sd, f"resblocks.{rb_idx}.activations.{2 * d_idx + 1}", c_out
                    )
                    c2_w = _fold_weight_norm(
                        sd, f"resblocks.{rb_idx}.convs2.{d_idx}", (c_out, c_out, k_rb)
                    )
                    c2_b = _as_f32_contig(
                        _to_numpy_cpu(sd[f"resblocks.{rb_idx}.convs2.{d_idx}.bias"]),
                        (c_out,),
                        f"resblocks.{rb_idx}.convs2.{d_idx}.bias",
                    )

                    rc = self._lib.bigvgan_engine_set_resblock_layer(
                        self._handle,
                        s,
                        b,
                        d_idx,
                        _float_ptr(a1_a),
                        _float_ptr(a1_ib),
                        _float_ptr(c1_w),
                        _float_ptr(c1_b),
                        _float_ptr(a2_a),
                        _float_ptr(a2_ib),
                        _float_ptr(c2_w),
                        _float_ptr(c2_b),
                        0,
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"bigvgan_engine_set_resblock_layer(s={s}, b={b}, d={d_idx}) failed rc={rc}"
                        )

    @property
    def vram_bytes(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.bigvgan_engine_vram_bytes(self._handle))

    def forward_ptr(
        self,
        mel_ptr: int,
        T_mel: int,
        wav_ptr: int,
        mel_is_device: bool = True,
        wav_is_device: bool = True,
        cuda_stream: int = 0,
    ) -> None:
        """Run BigVGAN-v2 directly on raw host or GPU device pointers (zero-copy capable)."""
        if not self._handle:
            raise RuntimeError("CudaBigVGANEngine has been destroyed")
        rc = self._lib.bigvgan_engine_forward(
            self._handle,
            ctypes.c_void_p(int(mel_ptr)),
            1 if mel_is_device else 0,
            int(T_mel),
            ctypes.c_void_p(int(wav_ptr)),
            1 if wav_is_device else 0,
            ctypes.c_void_p(int(cuda_stream)),
        )
        if rc != 0:
            raise RuntimeError(f"bigvgan_engine_forward failed with rc={rc}")

    def forward_numpy(self, mel: np.ndarray, cuda_stream: int = 0) -> np.ndarray:
        """Run BigVGAN-v2 from a NumPy mel spectrogram [80, T_mel] or [1, 80, T_mel] -> [T_mel * 256]."""
        arr = np.asarray(mel, dtype=np.float32)
        if arr.ndim == 3:
            if arr.shape[0] != 1 or arr.shape[1] != 80:
                raise ValueError(f"Expected mel shape [1, 80, T] or [80, T], got {arr.shape}")
            arr = arr[0]
        elif arr.ndim == 2:
            if arr.shape[0] != 80:
                raise ValueError(f"Expected mel shape [80, T], got {arr.shape}")
        else:
            raise ValueError(f"Expected 2D or 3D mel, got shape {arr.shape}")

        arr = np.ascontiguousarray(arr, dtype=np.float32)
        T_mel = int(arr.shape[1])
        wav = np.empty((T_mel * 256,), dtype=np.float32)
        self.forward_ptr(
            mel_ptr=arr.ctypes.data,
            T_mel=T_mel,
            wav_ptr=wav.ctypes.data,
            mel_is_device=False,
            wav_is_device=False,
            cuda_stream=cuda_stream,
        )
        return wav

    def forward(self, mel, cuda_stream: Optional[int] = None):
        """Run BigVGAN-v2 on either a NumPy array or a PyTorch tensor (CPU or CUDA)."""
        if isinstance(mel, np.ndarray):
            return self.forward_numpy(mel, cuda_stream=0 if cuda_stream is None else int(cuda_stream))

        # PyTorch tensor path
        import torch

        if not isinstance(mel, torch.Tensor):
            raise TypeError(f"Unsupported input type: {type(mel)}")

        orig_ndim = mel.ndim
        if orig_ndim == 3:
            if mel.shape[0] != 1 or mel.shape[1] != 80:
                raise ValueError(f"Expected mel shape [1, 80, T], got {tuple(mel.shape)}")
            mel_2d = mel[0]
        elif orig_ndim == 2:
            if mel.shape[0] != 80:
                raise ValueError(f"Expected mel shape [80, T], got {tuple(mel.shape)}")
            mel_2d = mel
        else:
            raise ValueError(f"Expected 2D or 3D mel tensor, got {tuple(mel.shape)}")

        mel_2d = mel_2d.contiguous().float()
        T_mel = int(mel_2d.shape[1])

        if mel_2d.is_cuda:
            stream = (
                int(torch.cuda.current_stream(mel_2d.device).cuda_stream)
                if cuda_stream is None
                else int(cuda_stream)
            )
            wav_1d = torch.empty((T_mel * 256,), dtype=torch.float32, device=mel_2d.device)
            self.forward_ptr(
                mel_ptr=mel_2d.data_ptr(),
                T_mel=T_mel,
                wav_ptr=wav_1d.data_ptr(),
                mel_is_device=True,
                wav_is_device=True,
                cuda_stream=stream,
            )
            return wav_1d.view(1, 1, -1) if orig_ndim == 3 else wav_1d

        wav_np = self.forward_numpy(
            mel_2d.detach().numpy(),
            cuda_stream=0 if cuda_stream is None else int(cuda_stream),
        )
        wav_t = torch.from_numpy(wav_np)
        return wav_t.view(1, 1, -1) if orig_ndim == 3 else wav_t

    __call__ = forward

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.bigvgan_engine_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
