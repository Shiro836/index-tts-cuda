"""Pure C++/CUDA Reference Auxiliary Engine wrapper (semantic_codec + CAMPPlus).

Zero PyTorch CUDA dependency — loads weights on CPU and executes both models in
libindextts_ref_aux.so using a compact shared scratch arena (<= 110 MiB total VRAM).
"""

from __future__ import annotations

import ctypes
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np


_DEFAULT_SO_PATH = (
    Path(__file__).resolve().parents[2]
    / "csrc"
    / "ref_aux_engine"
    / "libindextts_ref_aux.so"
)


def _load_library(so_path: Path) -> ctypes.CDLL:
    if not so_path.is_file():
        raise FileNotFoundError(
            f"libindextts_ref_aux.so not found at {so_path}. "
            f"Run csrc/ref_aux_engine/build.sh first."
        )
    lib = ctypes.CDLL(str(so_path))

    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_size_t = ctypes.c_size_t
    c_char_p = ctypes.c_char_p
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_int32_p = ctypes.POINTER(ctypes.c_int32)
    c_uint16_p = ctypes.POINTER(ctypes.c_uint16)
    c_size_t_p = ctypes.POINTER(ctypes.c_size_t)

    lib.ref_aux_engine_create.argtypes = [c_int, c_int]
    lib.ref_aux_engine_create.restype = c_void_p

    lib.ref_aux_engine_destroy.argtypes = [c_void_p]
    lib.ref_aux_engine_destroy.restype = None

    lib.ref_aux_engine_vram_bytes.argtypes = [c_void_p]
    lib.ref_aux_engine_vram_bytes.restype = c_size_t

    lib.ref_aux_engine_vram_breakdown.argtypes = [
        c_void_p,
        c_size_t_p,
        c_size_t_p,
        c_size_t_p,
        c_size_t_p,
    ]
    lib.ref_aux_engine_vram_breakdown.restype = c_int

    lib.ref_aux_engine_last_error.argtypes = [c_void_p]
    lib.ref_aux_engine_last_error.restype = c_char_p

    lib.ref_aux_engine_set_sem_io.argtypes = [
        c_void_p,
        c_uint16_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
    ]
    lib.ref_aux_engine_set_sem_io.restype = c_int

    lib.ref_aux_engine_set_sem_block.argtypes = [
        c_void_p,
        c_int,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_uint16_p,
        c_float_p,
        c_uint16_p,
        c_float_p,
        c_float_p,
    ]
    lib.ref_aux_engine_set_sem_block.restype = c_int

    lib.ref_aux_engine_set_camp_fcm_io.argtypes = [
        c_void_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_uint16_p,
        c_float_p,
        c_float_p,
    ]
    lib.ref_aux_engine_set_camp_fcm_io.restype = c_int

    lib.ref_aux_engine_set_camp_fcm_block.argtypes = [
        c_void_p,
        c_int,
        c_int,
        c_uint16_p,
        c_float_p,
        c_float_p,
        c_uint16_p,
        c_float_p,
        c_float_p,
        c_uint16_p,
        c_float_p,
        c_float_p,
    ]
    lib.ref_aux_engine_set_camp_fcm_block.restype = c_int

    lib.ref_aux_engine_set_camp_tdnn.argtypes = [
        c_void_p,
        c_uint16_p,
        c_float_p,
        c_float_p,
    ]
    lib.ref_aux_engine_set_camp_tdnn.restype = c_int

    lib.ref_aux_engine_set_camp_cam_layer.argtypes = [
        c_void_p,
        c_int,
        c_int,
        c_int,
        c_float_p,
        c_float_p,
        c_uint16_p,
        c_float_p,
        c_float_p,
        c_uint16_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
    ]
    lib.ref_aux_engine_set_camp_cam_layer.restype = c_int

    lib.ref_aux_engine_set_camp_transit.argtypes = [
        c_void_p,
        c_int,
        c_int,
        c_int,
        c_float_p,
        c_float_p,
        c_uint16_p,
    ]
    lib.ref_aux_engine_set_camp_transit.restype = c_int

    lib.ref_aux_engine_set_camp_head.argtypes = [
        c_void_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
    ]
    lib.ref_aux_engine_set_camp_head.restype = c_int

    lib.ref_aux_engine_semantic_quantize.argtypes = [
        c_void_p,
        c_float_p,
        c_int,
        c_int32_p,
        c_float_p,
    ]
    lib.ref_aux_engine_semantic_quantize.restype = c_int

    lib.ref_aux_engine_campplus_forward.argtypes = [
        c_void_p,
        c_float_p,
        c_int,
        c_float_p,
    ]
    lib.ref_aux_engine_campplus_forward.restype = c_int

    return lib


def _f32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _i32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _u16_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))


def _check_shape(arr: np.ndarray, expected: Tuple[int, ...], name: str) -> np.ndarray:
    if tuple(arr.shape) != expected:
        raise ValueError(
            f"Weight '{name}' shape mismatch: got {tuple(arr.shape)}, expected {expected}"
        )
    return arr


def _as_f32(arr: np.ndarray, expected: Tuple[int, ...], name: str) -> np.ndarray:
    _check_shape(arr, expected, name)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _as_f16_u16(arr: np.ndarray, expected: Tuple[int, ...], name: str) -> np.ndarray:
    _check_shape(arr, expected, name)
    f16 = np.ascontiguousarray(arr, dtype=np.float16)
    return np.ascontiguousarray(f16.view(np.uint16), dtype=np.uint16)


def _unfold_weight_norm_f64(wg: np.ndarray, wv: np.ndarray, name: str) -> np.ndarray:
    """Exact PyTorch weight_norm(dim=0): w = wg * (wv / ||wv||_2(dim!=0))."""
    wg64 = np.asarray(wg, dtype=np.float64)
    wv64 = np.asarray(wv, dtype=np.float64)
    if wg64.shape[0] != wv64.shape[0]:
        raise ValueError(f"weight_norm '{name}' dim0 mismatch: {wg64.shape} vs {wv64.shape}")
    out_c = wv64.shape[0]
    norm = np.linalg.norm(wv64.reshape(out_c, -1), axis=1).reshape(
        (out_c,) + (1,) * (wv64.ndim - 1)
    )
    return wg64 * (wv64 / norm)


def _extract_bn(
    sd: dict, prefix: str, channels: int, affine: bool = True, eps: float = 1e-5
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute eval-mode BatchNorm scale & shift in FP64 -> FP32."""
    mean_t = sd[f"{prefix}.running_mean"]
    var_t = sd[f"{prefix}.running_var"]
    mean = _check_shape(mean_t.detach().cpu().numpy(), (channels,), f"{prefix}.running_mean").astype(np.float64)
    var = _check_shape(var_t.detach().cpu().numpy(), (channels,), f"{prefix}.running_var").astype(np.float64)
    inv_std = 1.0 / np.sqrt(var + eps)
    if affine:
        gamma = _check_shape(sd[f"{prefix}.weight"].detach().cpu().numpy(), (channels,), f"{prefix}.weight").astype(np.float64)
        beta = _check_shape(sd[f"{prefix}.bias"].detach().cpu().numpy(), (channels,), f"{prefix}.bias").astype(np.float64)
        scale = gamma * inv_std
        shift = beta - mean * scale
    else:
        scale = inv_std
        shift = -mean * inv_std
    return (
        np.ascontiguousarray(scale, dtype=np.float32),
        np.ascontiguousarray(shift, dtype=np.float32),
    )


def _sd_np(sd: dict, key: str) -> np.ndarray:
    if key not in sd:
        raise KeyError(f"Missing CAMPPlus weight key: {key}")
    return sd[key].detach().cpu().numpy()


class CudaRefAuxEngine:
    """Pure C++/CUDA engine combining semantic_codec (RepCodec) + CAMPPlus (DTDNN).

    Zero PyTorch CUDA dependency. Thread-safe via internal lock.
    """

    def __init__(
        self,
        max_sem_frames: int = 2048,
        max_fbank_frames: int = 4096,
        so_path: Optional[Union[str, Path]] = None,
    ):
        self._so_path = Path(so_path) if so_path is not None else _DEFAULT_SO_PATH
        self._lib = _load_library(self._so_path)
        self._lock = threading.Lock()
        self._handle = self._lib.ref_aux_engine_create(
            int(max_sem_frames), int(max_fbank_frames)
        )
        if not self._handle:
            raise RuntimeError("ref_aux_engine_create failed")

    def _check_rc(self, rc: int, op: str) -> None:
        if rc != 0:
            err_b = self._lib.ref_aux_engine_last_error(self._handle)
            err_msg = err_b.decode("utf-8", errors="replace") if err_b else ""
            raise RuntimeError(f"{op} failed (rc={rc}): {err_msg}")

    @classmethod
    def from_pretrained(
        cls,
        semantic_codec_safetensors: Union[str, Path],
        campplus_bin_path: Union[str, Path],
        max_sem_frames: int = 2048,
        max_fbank_frames: int = 4096,
        so_path: Optional[Union[str, Path]] = None,
    ) -> "CudaRefAuxEngine":
        sem_path = Path(semantic_codec_safetensors)
        camp_path = Path(campplus_bin_path)
        if not sem_path.is_file():
            raise FileNotFoundError(f"semantic_codec checkpoint not found: {sem_path}")
        if not camp_path.is_file():
            raise FileNotFoundError(f"CAMPPlus checkpoint not found: {camp_path}")

        eng = cls(
            max_sem_frames=max_sem_frames,
            max_fbank_frames=max_fbank_frames,
            so_path=so_path,
        )
        try:
            eng._load_semantic_codec(sem_path)
            eng._load_campplus(camp_path)
        except Exception:
            eng.close()
            raise
        return eng

    def _load_semantic_codec(self, safetensors_path: Path) -> None:
        from safetensors import safe_open

        with safe_open(str(safetensors_path), framework="numpy") as f:
            keys = set(f.keys())

            def get(k: str) -> np.ndarray:
                if k not in keys:
                    raise KeyError(f"Missing semantic_codec key: {k}")
                return f.get_tensor(k)

            # Embed [384, 1024, 7] -> [7, 384, 1024] FP16
            embed_w_raw = _check_shape(get("encoder.0.embed.weight"), (384, 1024, 7), "encoder.0.embed.weight")
            embed_w_f16 = _as_f16_u16(embed_w_raw.transpose(2, 0, 1), (7, 384, 1024), "embed_w_f16")
            embed_b = _as_f32(get("encoder.0.embed.bias"), (384,), "encoder.0.embed.bias")
            norm_w = _as_f32(get("encoder.0.norm.weight"), (384,), "encoder.0.norm.weight")
            norm_b = _as_f32(get("encoder.0.norm.bias"), (384,), "encoder.0.norm.bias")
            final_norm_w = _as_f32(get("encoder.0.final_layer_norm.weight"), (384,), "encoder.0.final_layer_norm.weight")
            final_norm_b = _as_f32(get("encoder.0.final_layer_norm.bias"), (384,), "encoder.0.final_layer_norm.bias")

            # Fold encoder.1 [1024, 384] + quantizer.in_project [8, 1024, 1] in FP64 -> [8, 384] FP32
            enc1_w = _check_shape(get("encoder.1.weight"), (1024, 384), "encoder.1.weight").astype(np.float64)
            enc1_b = _check_shape(get("encoder.1.bias"), (1024,), "encoder.1.bias").astype(np.float64)
            in_wg = _check_shape(get("quantizer.quantizers.0.in_project.weight_g"), (8, 1, 1), "in_project.weight_g")
            in_wv = _check_shape(get("quantizer.quantizers.0.in_project.weight_v"), (8, 1024, 1), "in_project.weight_v")
            in_b = _check_shape(get("quantizer.quantizers.0.in_project.bias"), (8,), "in_project.bias").astype(np.float64)
            w_in = _unfold_weight_norm_f64(in_wg, in_wv, "in_project").reshape(8, 1024)

            enc1_inproj_w = np.ascontiguousarray(w_in @ enc1_w, dtype=np.float32)
            enc1_inproj_b = np.ascontiguousarray(w_in @ enc1_b + in_b, dtype=np.float32)

            # Codebook [8192, 8] + L2-normalized codebook (eps=1e-12)
            codebook = _as_f32(get("quantizer.quantizers.0.codebook.weight"), (8192, 8), "codebook.weight")
            cb64 = codebook.astype(np.float64)
            cb_norms = np.maximum(np.linalg.norm(cb64, axis=1, keepdims=True), 1e-12)
            cb_norm64 = cb64 / cb_norms
            codebook_norm = np.ascontiguousarray(cb_norm64, dtype=np.float32)
            cb_norm_sq = np.ascontiguousarray(np.sum(cb_norm64 * cb_norm64, axis=1), dtype=np.float32)

            # out_project [1024, 8, 1] weight_norm unfolded -> [1024, 8] FP32
            out_wg = _check_shape(get("quantizer.quantizers.0.out_project.weight_g"), (1024, 1, 1), "out_project.weight_g")
            out_wv = _check_shape(get("quantizer.quantizers.0.out_project.weight_v"), (1024, 8, 1), "out_project.weight_v")
            out_proj_w = np.ascontiguousarray(
                _unfold_weight_norm_f64(out_wg, out_wv, "out_project").reshape(1024, 8),
                dtype=np.float32,
            )
            out_proj_b = _as_f32(get("quantizer.quantizers.0.out_project.bias"), (1024,), "out_project.bias")

            rc = self._lib.ref_aux_engine_set_sem_io(
                self._handle,
                _u16_ptr(embed_w_f16),
                _f32_ptr(embed_b),
                _f32_ptr(norm_w),
                _f32_ptr(norm_b),
                _f32_ptr(final_norm_w),
                _f32_ptr(final_norm_b),
                _f32_ptr(enc1_inproj_w),
                _f32_ptr(enc1_inproj_b),
                _f32_ptr(codebook),
                _f32_ptr(codebook_norm),
                _f32_ptr(cb_norm_sq),
                _f32_ptr(out_proj_w),
                _f32_ptr(out_proj_b),
            )
            self._check_rc(rc, "ref_aux_engine_set_sem_io")

            # 12 ConvNeXt blocks
            for li in range(12):
                p = f"encoder.0.convnext.{li}"
                dw_raw = _check_shape(get(f"{p}.dwconv.weight"), (384, 1, 7), f"{p}.dwconv.weight")
                dw_w = np.ascontiguousarray(dw_raw[:, 0, :].T, dtype=np.float32)  # [7, 384]
                dw_b = _as_f32(get(f"{p}.dwconv.bias"), (384,), f"{p}.dwconv.bias")
                bn_w = _as_f32(get(f"{p}.norm.weight"), (384,), f"{p}.norm.weight")
                bn_b = _as_f32(get(f"{p}.norm.bias"), (384,), f"{p}.norm.bias")
                pw1_w = _as_f16_u16(get(f"{p}.pwconv1.weight"), (2048, 384), f"{p}.pwconv1.weight")
                pw1_b = _as_f32(get(f"{p}.pwconv1.bias"), (2048,), f"{p}.pwconv1.bias")
                pw2_w = _as_f16_u16(get(f"{p}.pwconv2.weight"), (384, 2048), f"{p}.pwconv2.weight")
                pw2_b = _as_f32(get(f"{p}.pwconv2.bias"), (384,), f"{p}.pwconv2.bias")
                gamma = _as_f32(get(f"{p}.gamma"), (384,), f"{p}.gamma")

                rc = self._lib.ref_aux_engine_set_sem_block(
                    self._handle,
                    li,
                    _f32_ptr(dw_w),
                    _f32_ptr(dw_b),
                    _f32_ptr(bn_w),
                    _f32_ptr(bn_b),
                    _u16_ptr(pw1_w),
                    _f32_ptr(pw1_b),
                    _u16_ptr(pw2_w),
                    _f32_ptr(pw2_b),
                    _f32_ptr(gamma),
                )
                self._check_rc(rc, f"ref_aux_engine_set_sem_block({li})")

    def _load_campplus(self, campplus_bin_path: Path) -> None:
        import torch

        # Pure CPU load — never initializes torch.cuda!
        sd = torch.load(str(campplus_bin_path), map_location="cpu", weights_only=True)

        # 1. FCM stem conv1 + bn1 & final conv2 + bn2
        conv1_raw = _check_shape(_sd_np(sd, "head.conv1.weight"), (32, 1, 3, 3), "head.conv1.weight")
        conv1_w = np.ascontiguousarray(conv1_raw.reshape(32, 9), dtype=np.float32)
        bn1_s, bn1_b = _extract_bn(sd, "head.bn1", 32, affine=True)

        conv2_raw = _check_shape(_sd_np(sd, "head.conv2.weight"), (32, 32, 3, 3), "head.conv2.weight")
        conv2_w = _as_f16_u16(conv2_raw.transpose(0, 2, 3, 1).reshape(32, 288), (32, 288), "head.conv2.weight")
        bn2_s, bn2_b = _extract_bn(sd, "head.bn2", 32, affine=True)

        rc = self._lib.ref_aux_engine_set_camp_fcm_io(
            self._handle,
            _f32_ptr(conv1_w),
            _f32_ptr(bn1_s),
            _f32_ptr(bn1_b),
            _u16_ptr(conv2_w),
            _f32_ptr(bn2_s),
            _f32_ptr(bn2_b),
        )
        self._check_rc(rc, "ref_aux_engine_set_camp_fcm_io")

        # 2. FCM 4 BasicResBlocks
        fcm_specs = [
            (0, "head.layer1.0", True),
            (1, "head.layer1.1", False),
            (2, "head.layer2.0", True),
            (3, "head.layer2.1", False),
        ]
        for b_idx, pref, has_sc in fcm_specs:
            c1_raw = _check_shape(_sd_np(sd, f"{pref}.conv1.weight"), (32, 32, 3, 3), f"{pref}.conv1.weight")
            c1_w = _as_f16_u16(c1_raw.transpose(0, 2, 3, 1).reshape(32, 288), (32, 288), f"{pref}.conv1")
            b1_s, b1_b = _extract_bn(sd, f"{pref}.bn1", 32, affine=True)

            c2_raw = _check_shape(_sd_np(sd, f"{pref}.conv2.weight"), (32, 32, 3, 3), f"{pref}.conv2.weight")
            c2_w = _as_f16_u16(c2_raw.transpose(0, 2, 3, 1).reshape(32, 288), (32, 288), f"{pref}.conv2")
            b2_s, b2_b = _extract_bn(sd, f"{pref}.bn2", 32, affine=True)

            if has_sc:
                sc_raw = _check_shape(_sd_np(sd, f"{pref}.shortcut.0.weight"), (32, 32, 1, 1), f"{pref}.shortcut.0")
                sc_w = _as_f16_u16(sc_raw.reshape(32, 32), (32, 32), f"{pref}.shortcut.0")
                sc_s, sc_b = _extract_bn(sd, f"{pref}.shortcut.1", 32, affine=True)
                sc_w_p, sc_s_p, sc_b_p = _u16_ptr(sc_w), _f32_ptr(sc_s), _f32_ptr(sc_b)
            else:
                sc_w_p, sc_s_p, sc_b_p = None, None, None

            rc = self._lib.ref_aux_engine_set_camp_fcm_block(
                self._handle,
                b_idx,
                1 if has_sc else 0,
                _u16_ptr(c1_w),
                _f32_ptr(b1_s),
                _f32_ptr(b1_b),
                _u16_ptr(c2_w),
                _f32_ptr(b2_s),
                _f32_ptr(b2_b),
                sc_w_p,
                sc_s_p,
                sc_b_p,
            )
            self._check_rc(rc, f"ref_aux_engine_set_camp_fcm_block({b_idx})")

        # 3. TDNNLayer (320 -> 128, k=5, s=2, p=2)
        tdnn_raw = _check_shape(_sd_np(sd, "xvector.tdnn.linear.weight"), (128, 320, 5), "xvector.tdnn.linear.weight")
        tdnn_w = _as_f16_u16(tdnn_raw.transpose(0, 2, 1).reshape(128, 1600), (128, 1600), "tdnn_w")
        tdnn_s, tdnn_b = _extract_bn(sd, "xvector.tdnn.nonlinear.batchnorm", 128, affine=True)
        rc = self._lib.ref_aux_engine_set_camp_tdnn(
            self._handle, _u16_ptr(tdnn_w), _f32_ptr(tdnn_s), _f32_ptr(tdnn_b)
        )
        self._check_rc(rc, "ref_aux_engine_set_camp_tdnn")

        # 4. 3x CAMDenseTDNNBlock + 3x TransitLayer
        block_specs = [
            (0, 12, 128, 512, 256),
            (1, 24, 256, 1024, 512),
            (2, 16, 512, 1024, 512),
        ]
        for b_idx, n_layers, in_base, tr_in, tr_out in block_specs:
            b_name = f"xvector.block{b_idx + 1}"
            for li in range(n_layers):
                c_in = in_base + li * 32
                lp = f"{b_name}.tdnnd{li + 1}"
                bn1_s, bn1_b = _extract_bn(sd, f"{lp}.nonlinear1.batchnorm", c_in, affine=True)
                lin1_raw = _check_shape(_sd_np(sd, f"{lp}.linear1.weight"), (128, c_in, 1), f"{lp}.linear1.weight")
                lin1_w = _as_f16_u16(lin1_raw.reshape(128, c_in), (128, c_in), f"{lp}.linear1")
                bn2_s, bn2_b = _extract_bn(sd, f"{lp}.nonlinear2.batchnorm", 128, affine=True)

                loc_raw = _check_shape(_sd_np(sd, f"{lp}.cam_layer.linear_local.weight"), (32, 128, 3), f"{lp}.linear_local")
                loc_w = _as_f16_u16(loc_raw.transpose(0, 2, 1).reshape(32, 384), (32, 384), f"{lp}.local_w")

                cam1_w = _as_f32(_sd_np(sd, f"{lp}.cam_layer.linear1.weight").reshape(64, 128), (64, 128), f"{lp}.cam1_w")
                cam1_b = _as_f32(_sd_np(sd, f"{lp}.cam_layer.linear1.bias"), (64,), f"{lp}.cam1_b")
                cam2_w = _as_f32(_sd_np(sd, f"{lp}.cam_layer.linear2.weight").reshape(32, 64), (32, 64), f"{lp}.cam2_w")
                cam2_b = _as_f32(_sd_np(sd, f"{lp}.cam_layer.linear2.bias"), (32,), f"{lp}.cam2_b")

                rc = self._lib.ref_aux_engine_set_camp_cam_layer(
                    self._handle,
                    b_idx,
                    li,
                    c_in,
                    _f32_ptr(bn1_s),
                    _f32_ptr(bn1_b),
                    _u16_ptr(lin1_w),
                    _f32_ptr(bn2_s),
                    _f32_ptr(bn2_b),
                    _u16_ptr(loc_w),
                    _f32_ptr(cam1_w),
                    _f32_ptr(cam1_b),
                    _f32_ptr(cam2_w),
                    _f32_ptr(cam2_b),
                )
                self._check_rc(rc, f"ref_aux_engine_set_camp_cam_layer({b_idx},{li})")

            tp = f"xvector.transit{b_idx + 1}"
            tr_s, tr_b = _extract_bn(sd, f"{tp}.nonlinear.batchnorm", tr_in, affine=True)
            tr_raw = _check_shape(_sd_np(sd, f"{tp}.linear.weight"), (tr_out, tr_in, 1), f"{tp}.linear.weight")
            tr_w = _as_f16_u16(tr_raw.reshape(tr_out, tr_in), (tr_out, tr_in), f"{tp}.linear")
            rc = self._lib.ref_aux_engine_set_camp_transit(
                self._handle, b_idx, tr_in, tr_out, _f32_ptr(tr_s), _f32_ptr(tr_b), _u16_ptr(tr_w)
            )
            self._check_rc(rc, f"ref_aux_engine_set_camp_transit({b_idx})")

        # 5. Final head: out_nonlinear + StatsPool + DenseLayer (affine=False BN)
        out_s, out_b = _extract_bn(sd, "xvector.out_nonlinear.batchnorm", 512, affine=True)
        dense_w = _as_f32(_sd_np(sd, "xvector.dense.linear.weight").reshape(192, 1024), (192, 1024), "dense.linear.weight")
        dense_s, dense_b = _extract_bn(sd, "xvector.dense.nonlinear.batchnorm", 192, affine=False)
        rc = self._lib.ref_aux_engine_set_camp_head(
            self._handle,
            _f32_ptr(out_s),
            _f32_ptr(out_b),
            _f32_ptr(dense_w),
            _f32_ptr(dense_s),
            _f32_ptr(dense_b),
        )
        self._check_rc(rc, "ref_aux_engine_set_camp_head")

    @property
    def vram_bytes(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.ref_aux_engine_vram_bytes(self._handle))

    def vram_breakdown(self) -> Dict[str, int]:
        if not self._handle:
            return {"sem_weights": 0, "camp_weights": 0, "scratch": 0, "cublas_ws": 0, "total": 0}
        sw = ctypes.c_size_t(0)
        cw = ctypes.c_size_t(0)
        sc = ctypes.c_size_t(0)
        ws = ctypes.c_size_t(0)
        rc = self._lib.ref_aux_engine_vram_breakdown(
            self._handle, ctypes.byref(sw), ctypes.byref(cw), ctypes.byref(sc), ctypes.byref(ws)
        )
        self._check_rc(rc, "ref_aux_engine_vram_breakdown")
        return {
            "sem_weights": int(sw.value),
            "camp_weights": int(cw.value),
            "scratch": int(sc.value),
            "cublas_ws": int(ws.value),
            "total": int(sw.value + cw.value + sc.value + ws.value),
        }

    def semantic_quantize_numpy(self, emb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run semantic_codec.quantize on [T, 1024] FP32 numpy array.

        Returns:
            codes: [T] int32
            s_ref: [T, 1024] float32
        """
        if not self._handle:
            raise RuntimeError("CudaRefAuxEngine is closed")
        x = np.ascontiguousarray(emb, dtype=np.float32)
        if x.ndim == 3:
            if x.shape[0] != 1:
                raise ValueError(f"Expected batch size 1, got shape {x.shape}")
            x = np.ascontiguousarray(x[0], dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 1024:
            raise ValueError(f"Expected emb shape [T, 1024] or [1, T, 1024], got {emb.shape}")

        T = int(x.shape[0])
        out_codes = np.empty((T,), dtype=np.int32)
        out_s_ref = np.empty((T, 1024), dtype=np.float32)

        with self._lock:
            rc = self._lib.ref_aux_engine_semantic_quantize(
                self._handle,
                _f32_ptr(x),
                T,
                _i32_ptr(out_codes),
                _f32_ptr(out_s_ref),
            )
            self._check_rc(rc, "ref_aux_engine_semantic_quantize")

        return out_codes, out_s_ref

    def semantic_quantize(self, spk_cond_emb):
        """Drop-in replacement for semantic_codec.quantize(spk_cond_emb).

        Args:
            spk_cond_emb: torch.Tensor or np.ndarray of shape [1, T, 1024] (or [T, 1024])
        Returns:
            (codes [1, T] torch.int64 CPU, S_ref [1, T, 1024] torch.float32 CPU)
        """
        import torch

        if isinstance(spk_cond_emb, torch.Tensor):
            emb_np = spk_cond_emb.detach().cpu().numpy()
        else:
            emb_np = np.asarray(spk_cond_emb)
        codes_np, s_ref_np = self.semantic_quantize_numpy(emb_np)
        codes_t = torch.from_numpy(codes_np.astype(np.int64)).unsqueeze(0)
        s_ref_t = torch.from_numpy(s_ref_np).unsqueeze(0)
        return codes_t, s_ref_t

    def campplus_forward_numpy(self, fbank: np.ndarray) -> np.ndarray:
        """Run CAMPPlus on [T_fbank, 80] FP32 numpy array.

        Returns:
            style: [192] float32
        """
        if not self._handle:
            raise RuntimeError("CudaRefAuxEngine is closed")
        x = np.ascontiguousarray(fbank, dtype=np.float32)
        if x.ndim == 3:
            if x.shape[0] != 1:
                raise ValueError(f"Expected batch size 1, got shape {x.shape}")
            x = np.ascontiguousarray(x[0], dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 80:
            raise ValueError(f"Expected fbank shape [T, 80] or [1, T, 80], got {fbank.shape}")

        T_fbank = int(x.shape[0])
        out_style = np.empty((192,), dtype=np.float32)

        with self._lock:
            rc = self._lib.ref_aux_engine_campplus_forward(
                self._handle,
                _f32_ptr(x),
                T_fbank,
                _f32_ptr(out_style),
            )
            self._check_rc(rc, "ref_aux_engine_campplus_forward")

        return out_style

    def campplus_forward(self, feat):
        """Drop-in replacement for campplus_model(feat).

        Args:
            feat: torch.Tensor or np.ndarray of shape [1, T_fbank, 80] (or [T_fbank, 80])
        Returns:
            style: [1, 192] torch.float32 CPU
        """
        import torch

        if isinstance(feat, torch.Tensor):
            fbank_np = feat.detach().cpu().numpy()
        else:
            fbank_np = np.asarray(feat)
        style_np = self.campplus_forward_numpy(fbank_np)
        return torch.from_numpy(style_np).unsqueeze(0)

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_handle", None):
                self._lib.ref_aux_engine_destroy(self._handle)
                self._handle = None

    def __enter__(self) -> "CudaRefAuxEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
