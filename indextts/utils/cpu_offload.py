"""Zero-VRAM CPU Offload Suite for IndexTTS-2 auxiliary models.

Provides self-contained CPU offload & compression utilities (0 MiB VRAM, zero
PyTorch CUDA calls) for every non-GPU auxiliary model in the serving pipeline:

1. `truncate_w2v_bert_17l(semantic_model, use_int8=True)`:
   Truncates `Wav2Vec2BertModel` encoder layers to `layers[:17]` (dropping dead
   layers 17..23 -> -169.3M params / -645.7 MiB FP32 while keeping
   `output_hidden_states=True` index `17` intact!), moves to CPU, and optionally
   applies per-channel FBGEMM dynamic INT8 quantization.
2. `strip_semantic_codec_decoder(semantic_codec, use_int8=False)`:
   Drops dead `semantic_codec.decoder` (-22.1M params / -84.3 MiB) and moves
   encoder + quantizer to CPU (bit-exact FP32 `quantize()`).
3. `apply_tucker_cond_cpu(gpt_model, rank=128, use_int8=True)`:
   Moves conditioning encoders & perceivers to CPU; when `CPU_TUCKER_CONFORMER=1`
   (or `enable_tucker=True`), replaces both giant `(512, 261632)` Conv2dSubsampling2
   projections with Mode-2 Tucker (`rank_c=128`) + per-row INT8 + temporal tiling
   (`1,022 MiB -> 64.1 MiB`, peak activation `623 MiB -> 32 MiB`, `cos >= 0.999`).
   When disabled, keeps them in FP32 on CPU for 100% bit-exact reference conditioning.
4. `quantize_guard_or_aligner_cpu(module, use_int8=True)`:
   Moves `CodeAligner` / `CodePhonemeGuard` (wrapper or raw `nn.Module`) to CPU,
   replaces `nn.TransformerEncoder` with quantization-safe `FastTransformerEncoder`,
   and optionally applies per-channel FBGEMM INT8 (~4-8 ms/sentence on CPU, 0 MiB VRAM).
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from indextts.gpt.conformer.embedding import RelPositionalEncoding
from indextts.gpt.conformer.subsampling import BaseSubsampling


# ---------------------------------------------------------------------------
# Portable Per-Channel FBGEMM Dynamic INT8 Linear (zero deprecation warnings)
# ---------------------------------------------------------------------------


def _fbgemm_prepack_per_channel(
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
):
    """Prepack per-row symmetric INT8 weights into PyTorch x86/FBGEMM dynamic GEMM."""
    try:
        if weight_q.device.type != "cpu":
            return None
        zp = torch.zeros(weight_q.shape[0], dtype=torch.int64)
        qw = torch._make_per_channel_quantized_tensor(
            weight_q.contiguous(),
            weight_scale.to(torch.float64).contiguous(),
            zp,
            axis=0,
        )
        b = bias.to(torch.float32).contiguous() if bias is not None else None
        return torch.ops.quantized.linear_prepack(qw, b)
    except Exception:
        return None


class PerChannelDynInt8Linear(nn.Module):
    """CPU per-channel symmetric INT8 linear using native x86/FBGEMM dynamic GEMM.

    Stores plain portable tensors (`weight_q: int8`, `weight_scale: fp32`, optional
    `bias: fp32`) with zero FP32 weight expansion in RAM and clean fallback if FBGEMM
    is unavailable.
    """

    def __init__(self, in_features: int, out_features: int, has_bias: bool = True):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer(
            "weight_q", torch.zeros(out_features, in_features, dtype=torch.int8)
        )
        self.register_buffer("weight_scale", torch.ones(out_features, dtype=torch.float32))
        if has_bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_buffer("bias", None)
        self._packed = None

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "PerChannelDynInt8Linear":
        W = linear.weight.detach().to(device="cpu", dtype=torch.float32)
        b = (
            linear.bias.detach().to(device="cpu", dtype=torch.float32)
            if linear.bias is not None
            else None
        )
        mod = cls(linear.in_features, linear.out_features, has_bias=(b is not None))
        scale = (W.abs().amax(dim=1).clamp(min=1e-8) / 127.0).contiguous()
        wq = torch.round(W / scale[:, None]).clamp(-127, 127).to(torch.int8).contiguous()
        mod.weight_q.copy_(wq)
        mod.weight_scale.copy_(scale)
        if b is not None:
            mod.bias.copy_(b)
        mod.prepare_runtime()
        return mod

    def prepare_runtime(self) -> None:
        self._packed = _fbgemm_prepack_per_channel(
            self.weight_q, self.weight_scale, self.bias
        )

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self.prepare_runtime()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._packed is not None and x.device.type == "cpu":
            return torch.ops.quantized.linear_dynamic(
                x.contiguous(), self._packed, reduce_range=False
            )
        w = self.weight_q.to(dtype=x.dtype) * self.weight_scale[:, None].to(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def quantize_linears_per_channel_int8(
    module: nn.Module,
    skip_prefixes: Sequence[str] = (),
    _prefix: str = "",
) -> nn.Module:
    """In-place replace `nn.Linear` submodules with `PerChannelDynInt8Linear`."""
    for name, child in list(module.named_children()):
        full = f"{_prefix}.{name}" if _prefix else name
        if any(full.startswith(p) for p in skip_prefixes):
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, PerChannelDynInt8Linear.from_linear(child))
        else:
            quantize_linears_per_channel_int8(
                child, skip_prefixes=skip_prefixes, _prefix=full
            )
    return module


def quantize_module_cpu(
    module: nn.Module,
    quantize_mode: str = "per_channel_int8",
    skip_prefixes: Sequence[str] = (),
) -> nn.Module:
    """Quantize a CPU `nn.Module` using `per_channel_int8` (default) or `dynamic_int8`."""
    if quantize_mode == "fp32":
        return module
    if quantize_mode == "per_channel_int8":
        return quantize_linears_per_channel_int8(module, skip_prefixes=skip_prefixes)
    if quantize_mode == "dynamic_int8":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return torch.ao.quantization.quantize_dynamic(
                module, {nn.Linear}, dtype=torch.qint8
            )
    raise ValueError(f"Unsupported quantize_mode={quantize_mode!r}")


# ---------------------------------------------------------------------------
# 1. Truncated w2v-bert-2.0 (layers[:17], dropping dead layers[17..23])
# ---------------------------------------------------------------------------


def truncate_w2v_bert_17l(
    semantic_model: nn.Module,
    use_int8: bool = True,
    keep_layers: int = 17,
    quantize_mode: str = "per_channel_int8",
) -> nn.Module:
    """Truncate `Wav2Vec2BertModel` to `layers[:17]`, move to CPU, and optionally INT8-quantize.

    Because `get_emb()` only reads `output.hidden_states[17]`, layers 17..23 are 100% dead.
    With `keep_layers=17`, `output_hidden_states=True` returns a tuple of length 18 where
    `hidden_states[0]` is encoder input and `hidden_states[17]` is the exact 17th layer output!
    """
    keep_layers = int(keep_layers)
    semantic_model = semantic_model.to(device="cpu", dtype=torch.float32).eval()

    encoder = getattr(semantic_model, "encoder", None)
    if encoder is not None and hasattr(encoder, "layers"):
        if len(encoder.layers) > keep_layers:
            encoder.layers = nn.ModuleList(list(encoder.layers)[:keep_layers])
    if hasattr(semantic_model, "config") and hasattr(semantic_model.config, "num_hidden_layers"):
        semantic_model.config.num_hidden_layers = keep_layers
    if hasattr(semantic_model, "intermediate_ffn"):
        semantic_model.intermediate_ffn = None
    if hasattr(semantic_model, "adapter"):
        semantic_model.adapter = None

    if use_int8:
        semantic_model = quantize_module_cpu(
            semantic_model,
            quantize_mode=quantize_mode,
            skip_prefixes=("feature_projection",),
        )
    semantic_model.eval()
    return semantic_model


# ---------------------------------------------------------------------------
# 2. Encoder-only Semantic Codec (drop dead decoder)
# ---------------------------------------------------------------------------


def strip_semantic_codec_decoder(
    semantic_codec: nn.Module,
    use_int8: bool = False,
    quantize_mode: str = "per_channel_int8",
) -> nn.Module:
    """Drop dead `semantic_codec.decoder` (-22.1M / -84.3 MiB) and move to CPU."""
    if hasattr(semantic_codec, "decoder"):
        semantic_codec.decoder = None
    if hasattr(semantic_codec, "up"):
        semantic_codec.up = None
    semantic_codec = semantic_codec.to(device="cpu", dtype=torch.float32).eval()
    if use_int8 and hasattr(semantic_codec, "encoder") and semantic_codec.encoder is not None:
        quantize_module_cpu(semantic_codec.encoder, quantize_mode=quantize_mode)
    return semantic_codec


# ---------------------------------------------------------------------------
# 3. Mode-2 Tucker (r_c=128) + Per-Row INT8 CPU Conditioning Subsampling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TuckerStats:
    name: str
    orig_shape: Tuple[int, int]
    conv_c: int
    freq_f: int
    rank_c: int
    orig_bytes: int
    compressed_bytes: int
    compression_ratio: float
    explained_energy: float


def fit_mode2_tucker_int8(
    weight: torch.Tensor,
    bias: torch.Tensor,
    conv_c: int = 512,
    rank_c: int = 128,
    name: str = "embed.out.0",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, TuckerStats]:
    """Fit Mode-2 (conv-channel) Tucker decomposition + per-row symmetric INT8 quantization.

    Decomposes `W (D_out, C * F)` via exact float64 Gram eigendecomposition along mode-2 (`C`)
    into `U_c [C, rank_c]` (FP16) and `core [D_out, rank_c * F]` (per-row symmetric INT8).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}")
    d_out, in_features = weight.shape
    if in_features % conv_c != 0:
        raise ValueError(f"in_features={in_features} is not divisible by conv_c={conv_c}")
    freq_f = in_features // conv_c
    if not (1 <= rank_c <= conv_c):
        raise ValueError(f"rank_c={rank_c} must be in [1, {conv_c}]")

    W_f32 = weight.detach().to(device="cpu", dtype=torch.float32)
    b_f32 = bias.detach().to(device="cpu", dtype=torch.float32).contiguous()

    W3 = W_f32.view(d_out, conv_c, freq_f)
    W2 = W3.permute(1, 0, 2).reshape(conv_c, d_out * freq_f)

    gram = W2.double() @ W2.double().T
    evals, evecs = torch.linalg.eigh(gram)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp(min=0.0)
    U_c_f32 = evecs[:, order[:rank_c]].float().contiguous()

    total_energy = float(evals.sum().item())
    kept_energy = float(evals[:rank_c].sum().item())
    explained_energy = kept_energy / max(total_energy, 1e-12)

    U_c_fp16 = U_c_f32.to(torch.float16).contiguous()
    U_c_eff = U_c_fp16.float()

    core = torch.einsum("ocf,cr->orf", W3, U_c_eff).reshape(d_out, rank_c * freq_f).contiguous()
    core_scale = (core.abs().amax(dim=1).clamp(min=1e-8) / 127.0).to(torch.float32).contiguous()
    core_q = torch.round(core / core_scale[:, None]).clamp(-127, 127).to(torch.int8).contiguous()

    orig_bytes = W_f32.numel() * 4
    compressed_bytes = (
        U_c_fp16.numel() * U_c_fp16.element_size()
        + core_q.numel() * core_q.element_size()
        + core_scale.numel() * core_scale.element_size()
    )
    stats = TuckerStats(
        name=name,
        orig_shape=(d_out, in_features),
        conv_c=conv_c,
        freq_f=freq_f,
        rank_c=rank_c,
        orig_bytes=orig_bytes,
        compressed_bytes=compressed_bytes,
        compression_ratio=orig_bytes / max(compressed_bytes, 1),
        explained_energy=explained_energy,
    )
    return U_c_fp16, core_q, core_scale, b_f32, stats


class TiledTuckerConv2dSubsampling2(BaseSubsampling):
    """Drop-in replacement for `Conv2dSubsampling2` using Mode-2 Tucker + per-row INT8
    and temporal tiling over output frames `T'` in blocks of `tile_t` (default 32).
    """

    def __init__(
        self,
        idim: int,
        odim: int,
        rank_c: int = 128,
        tile_t: int = 32,
        dropout_rate: float = 0.0,
        pos_enc_class: Optional[nn.Module] = None,
        use_fbgemm: bool = True,
        dequant_row_chunk: int = 64,
    ):
        super().__init__()
        self.idim = int(idim)
        self.odim = int(odim)
        self.conv_c = int(odim)
        self.freq_f = (self.idim - 1) // 2
        self.rank_c = int(rank_c)
        self.tile_t = int(tile_t)
        self.use_fbgemm = bool(use_fbgemm)
        self.dequant_row_chunk = int(dequant_row_chunk)

        self.conv = nn.Sequential(
            nn.Conv2d(1, self.odim, kernel_size=3, stride=2),
            nn.ReLU(),
        )
        self.pos_enc = (
            pos_enc_class
            if pos_enc_class is not None
            else RelPositionalEncoding(self.odim, dropout_rate)
        )
        self.subsampling_rate = 2
        self.right_context = 2

        self.register_buffer("U_c", torch.zeros(self.odim, self.rank_c, dtype=torch.float16))
        self.register_buffer(
            "core_q", torch.zeros(self.odim, self.rank_c * self.freq_f, dtype=torch.int8)
        )
        self.register_buffer("core_scale", torch.ones(self.odim, dtype=torch.float32))
        self.register_buffer("out_bias", torch.zeros(self.odim, dtype=torch.float32))

        self._fbgemm_packed = None
        self._U_c_f32_T: Optional[torch.Tensor] = None

    def _invalidate_cache(self) -> None:
        self._fbgemm_packed = None
        self._U_c_f32_T = None

    def prepare_runtime(self) -> None:
        self._U_c_f32_T = self.U_c.to(dtype=torch.float32).T.contiguous()
        if self.use_fbgemm and self.core_q.device.type == "cpu":
            self._fbgemm_packed = _fbgemm_prepack_per_channel(
                self.core_q, self.core_scale, self.out_bias
            )
        else:
            self._fbgemm_packed = None

    def load_tucker_factors(
        self,
        U_c: torch.Tensor,
        core_q: torch.Tensor,
        core_scale: torch.Tensor,
        out_bias: torch.Tensor,
    ) -> None:
        self.U_c.copy_(U_c.to(torch.float16))
        self.core_q.copy_(core_q.to(torch.int8))
        self.core_scale.copy_(core_scale.to(torch.float32))
        self.out_bias.copy_(out_bias.to(torch.float32))
        self._invalidate_cache()
        self.prepare_runtime()

    @classmethod
    def from_conv2d_subsampling2(
        cls,
        embed: nn.Module,
        rank_c: int = 128,
        tile_t: int = 32,
        use_fbgemm: bool = True,
        name: str = "embed.out.0",
    ) -> Tuple["TiledTuckerConv2dSubsampling2", TuckerStats]:
        conv_layer: nn.Conv2d = embed.conv[0]
        out_linear: nn.Linear = embed.out[0]
        odim = int(conv_layer.out_channels)
        in_features = int(out_linear.in_features)
        if in_features % odim != 0:
            raise ValueError(
                f"Cannot infer idim from out_linear.in_features={in_features}, odim={odim}"
            )
        freq_f = in_features // odim
        idim = freq_f * 2 + 2  # (1024 - 1) // 2 == 511 -> 511 * 2 + 2 == 1024
        if (idim - 1) // 2 != freq_f:
            idim = freq_f * 2 + 1

        mod = cls(
            idim=idim,
            odim=odim,
            rank_c=rank_c,
            tile_t=tile_t,
            dropout_rate=0.0,
            pos_enc_class=embed.pos_enc.to(device="cpu", dtype=torch.float32),
            use_fbgemm=use_fbgemm,
        )
        mod.conv[0].weight.data.copy_(conv_layer.weight.detach().to(device="cpu", dtype=torch.float32))
        mod.conv[0].bias.data.copy_(conv_layer.bias.detach().to(device="cpu", dtype=torch.float32))
        U_c, core_q, core_scale, b_f32, stats = fit_mode2_tucker_int8(
            out_linear.weight, out_linear.bias, conv_c=odim, rank_c=rank_c, name=name
        )
        mod.load_tucker_factors(U_c, core_q, core_scale, b_f32)
        mod.eval()
        return mod, stats

    def _linear_core(self, h_proj: torch.Tensor) -> torch.Tensor:
        if self._fbgemm_packed is not None and h_proj.device.type == "cpu":
            return torch.ops.quantized.linear_dynamic(
                h_proj.contiguous(), self._fbgemm_packed, reduce_range=False
            )
        outs = []
        chunk = self.dequant_row_chunk
        for i in range(0, self.odim, chunk):
            w_f = (
                self.core_q[i : i + chunk].to(dtype=h_proj.dtype)
                * self.core_scale[i : i + chunk, None].to(dtype=h_proj.dtype)
            )
            b_f = self.out_bias[i : i + chunk].to(dtype=h_proj.dtype)
            outs.append(F.linear(h_proj, w_f, b_f))
        return torch.cat(outs, dim=-1)

    def _project_tile(self, x_tile: torch.Tensor) -> torch.Tensor:
        h = self.conv(x_tile)
        B, C, bt, Fdim = h.shape
        if self._U_c_f32_T is None or self._U_c_f32_T.device != h.device:
            self._U_c_f32_T = self.U_c.to(device=h.device, dtype=h.dtype).T.contiguous()
        U_T = self._U_c_f32_T
        h_proj = (
            torch.matmul(U_T, h.reshape(B, C, bt * Fdim))
            .reshape(B, self.rank_c, bt, Fdim)
            .permute(0, 2, 1, 3)
            .reshape(B, bt, self.rank_c * Fdim)
        )
        del h
        return self._linear_core(h_proj)

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        offset: int | torch.Tensor = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        if T < 3:
            raise ValueError(f"Conv2dSubsampling2 requires T >= 3, got T={T}")
        T_out = (T - 3) // 2 + 1
        tile = self.tile_t if self.tile_t > 0 else T_out

        if T_out <= tile:
            out = self._project_tile(x.unsqueeze(1))
        else:
            out = torch.empty((B, T_out, self.odim), dtype=x.dtype, device=x.device)
            for t0 in range(0, T_out, tile):
                t1 = min(t0 + tile, T_out)
                in_start = 2 * t0
                in_end = 2 * t1 + 1
                x_tile = x[:, in_start:in_end, :].unsqueeze(1)
                out[:, t0:t1, :] = self._project_tile(x_tile)

        out, pos_emb = self.pos_enc(out, offset)
        return out, pos_emb, x_mask[:, :, 2::2]


def apply_tucker_cond_cpu(
    gpt_model: nn.Module,
    rank: int = 128,
    use_int8: bool = True,
    tile_t: int = 32,
    enable_tucker: Optional[bool] = None,
    quantize_body: bool = False,
) -> Dict[str, Any]:
    """Move conditioning encoders/perceivers on `gpt_model` to CPU FP32 and optionally
    compress both `Conv2dSubsampling2` layers with Mode-2 Tucker (`rank_c=128`) + INT8.

    Controlled by `enable_tucker` (defaults to env `CPU_TUCKER_CONFORMER=1`).
    When disabled, leaves conditioning encoders in exact FP32 on CPU (0 MiB VRAM).
    """
    if enable_tucker is None:
        enable_tucker = os.environ.get("CPU_TUCKER_CONFORMER", "0").strip() == "1"

    cond_attr_names = (
        "conditioning_encoder",
        "perceiver_encoder",
        "emo_conditioning_encoder",
        "emo_perceiver_encoder",
        "emovec_layer",
        "emo_layer",
        "cond_mask_pad",
        "emo_cond_mask_pad",
    )
    for attr in cond_attr_names:
        sub = getattr(gpt_model, attr, None)
        if isinstance(sub, nn.Module):
            sub.to(device="cpu", dtype=torch.float32).eval()

    stats: Dict[str, TuckerStats] = {}
    if enable_tucker:
        for enc_name in ("conditioning_encoder", "emo_conditioning_encoder"):
            enc = getattr(gpt_model, enc_name, None)
            if enc is None or not hasattr(enc, "embed"):
                continue
            if isinstance(enc.embed, TiledTuckerConv2dSubsampling2):
                enc.embed.prepare_runtime()
                continue
            if hasattr(enc.embed, "conv") and hasattr(enc.embed, "out"):
                tucker_embed, st = TiledTuckerConv2dSubsampling2.from_conv2d_subsampling2(
                    enc.embed,
                    rank_c=rank,
                    tile_t=tile_t,
                    use_fbgemm=use_int8,
                    name=f"{enc_name}.embed.out.0",
                )
                enc.embed = tucker_embed
                stats[enc_name] = st
            if quantize_body and use_int8:
                quantize_linears_per_channel_int8(enc, skip_prefixes=("embed",))
            enc.eval()

    return {
        "enabled": bool(enable_tucker),
        "rank": int(rank),
        "use_int8": bool(use_int8),
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# 4. Quantization-Safe CPU CodeAligner / CodePhonemeGuard Offload
# ---------------------------------------------------------------------------


class FastTransformerEncoderLayer(nn.Module):
    """Exact drop-in for Pre-LN `nn.TransformerEncoderLayer` (gelu, norm_first=True).

    Uses standard `nn.Linear` for `qkv`, `out_proj`, `linear1`, `linear2` +
    `F.scaled_dot_product_attention` so CPU INT8 quantization avoids PyTorch's
    `_transformer_encoder_layer_fwd` AttributeError and quantizes 100% of linears.
    """

    def __init__(self, d_model: int, n_heads: int, ff: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.dropout_p = float(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, ff)
        self.linear2 = nn.Linear(ff, d_model)
        self.drop = nn.Dropout(dropout)

    @classmethod
    def from_torch_layer(
        cls, src: nn.TransformerEncoderLayer
    ) -> "FastTransformerEncoderLayer":
        d = src.linear1.in_features
        ff = src.linear1.out_features
        nh = src.self_attn.num_heads
        dst = cls(d, nh, ff, dropout=0.0)
        dst.norm1.load_state_dict(src.norm1.state_dict())
        dst.norm2.load_state_dict(src.norm2.state_dict())
        dst.qkv.weight.data.copy_(src.self_attn.in_proj_weight.data)
        dst.qkv.bias.data.copy_(src.self_attn.in_proj_bias.data)
        dst.out_proj.weight.data.copy_(src.self_attn.out_proj.weight.data)
        dst.out_proj.bias.data.copy_(src.self_attn.out_proj.bias.data)
        dst.linear1.load_state_dict(src.linear1.state_dict())
        dst.linear2.load_state_dict(src.linear2.state_dict())
        return dst

    def forward(
        self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.norm1(x)
        B, T, D = h.shape
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = None
        if pad_mask is not None and bool(pad_mask.any()):
            attn_mask = (~pad_mask)[:, None, None, :]

        a = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        a = a.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(self.out_proj(a))

        h2 = self.norm2(x)
        x = x + self.drop(self.linear2(self.drop(F.gelu(self.linear1(h2)))))
        return x


class FastTransformerEncoder(nn.Module):
    def __init__(self, layers: Sequence[FastTransformerEncoderLayer]):
        super().__init__()
        self.layers = nn.ModuleList(list(layers))

    @classmethod
    def from_torch_encoder(cls, enc: nn.TransformerEncoder) -> "FastTransformerEncoder":
        return cls([FastTransformerEncoderLayer.from_torch_layer(l) for l in enc.layers])

    def forward(
        self, x: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, pad_mask=src_key_padding_mask)
        return x


def quantize_guard_or_aligner_cpu(
    module: Any,
    use_int8: bool = True,
    quantize_mode: str = "per_channel_int8",
) -> Any:
    """Keep `CodeAligner` / `CodePhonemeGuard` (wrapper or raw `nn.Module`) on CPU
    with optional per-channel FBGEMM dynamic INT8 quantization (~4-8 ms/sentence, 0 MiB VRAM).
    """
    is_wrapper = (
        (not isinstance(module, nn.Module))
        and hasattr(module, "model")
        and isinstance(module.model, nn.Module)
    )
    target: nn.Module = module.model if is_wrapper else module
    target = target.to(device="cpu", dtype=torch.float32).eval()

    if hasattr(target, "enc") and isinstance(target.enc, nn.TransformerEncoder):
        target.enc = FastTransformerEncoder.from_torch_encoder(target.enc)
        target.eval()

    if use_int8:
        target = quantize_module_cpu(target, quantize_mode=quantize_mode)
        target.eval()

    if is_wrapper:
        module.model = target
        if hasattr(module, "device"):
            module.device = "cpu"
        return module
    return target
