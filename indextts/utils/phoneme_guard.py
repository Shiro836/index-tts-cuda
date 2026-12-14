"""Code-domain universal phonetic slur guard over IndexTTS2 50 Hz semantic codes.

Self-contained copy for serving (no dependency on index-finetune). Decodes IndexTTS2
semantic codes (50 Hz, vocab 8192) into canonical universal IPA frame log-probabilities
(plus optional Stage-2 per-frame slur head probabilities), detects phonetic slur spans
across all 41 languages/scripts/accents/cross-word boundaries via CTC-KWS Viterbi DP,
and surgically bleeps detected spans in the rendered waveform.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CODES = 8192
PAD_CODE = 8192
MASK_CODE = 8193
FRAME_SEC = 0.02

_CONSONANTS = frozenset({
    "p", "b", "t", "d", "k", "g", "q", "C", "J",
    "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "x", "ɣ", "h",
    "m", "n", "ɲ", "ŋ", "l", "r", "w",
})


class _ChannelLayerNorm(nn.Module):
    """Per-position LayerNorm over channel dim of [B, C, L] (100% length/padding invariant)."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class _DilatedDSBlock(nn.Module):
    """Dilated depthwise-separable residual TCN block with zero-masking for variable lengths."""

    def __init__(self, dim: int, kernel_size: int = 5, dilation: int = 1, expansion: int = 2, dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        hid = dim * expansion
        self.dw = nn.Conv1d(dim, dim, kernel_size, padding=pad, dilation=dilation, groups=dim)
        self.pw1 = nn.Conv1d(dim, hid, 1)
        self.norm = _ChannelLayerNorm(hid)
        self.drop = nn.Dropout(dropout)
        self.pw2 = nn.Conv1d(hid, dim, 1)

    def forward(self, x: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
        h = x * keep if keep is not None else x
        h = self.dw(h)
        h = self.pw1(h)
        h = self.norm(h)
        h = F.gelu(h)
        h = self.drop(h)
        h = self.pw2(h)
        out = x + h
        return out * keep if keep is not None else out


def extract_phone_events_np(
    ipa_log_probs: np.ndarray,
    speech_thr: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse 50 Hz IPA log-probs [T, V] (index 0 = blank) into speaking-rate-invariant soft phone events.

    Returns:
      feats  : [K, 2*(V-1) + 3] float32 — per-event [q (V-1), sqrt(q) (V-1), dur_feat, gap_feat, conf]
      spans  : [K, 2] int32 — exact half-open 50 Hz frame ranges [t_start, t_end) for each event
      top_id : [K] int32 — argmax non-blank phone ID (1..V-1) for each event
    """
    T, V = ipa_log_probs.shape
    P = V - 1
    feat_dim = 2 * P + 3
    if T == 0:
        return (
            np.zeros((0, feat_dim), dtype=np.float32),
            np.zeros((0, 2), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )
    probs = np.exp(ipa_log_probs.astype(np.float32))
    speech_p = 1.0 - probs[:, 0]
    non_blank = probs[:, 1:]
    best_p = non_blank.argmax(axis=-1) + 1

    active = speech_p >= speech_thr
    feats_list: list[np.ndarray] = []
    spans_list: list[tuple[int, int]] = []
    top_list: list[int] = []

    i = 0
    prev_end = 0
    while i < T:
        if not active[i]:
            i += 1
            continue
        ph = int(best_p[i])
        j = i + 1
        while j < T and active[j] and int(best_p[j]) == ph:
            j += 1
        w = speech_p[i:j]
        raw = (w[:, None] * non_blank[i:j]).sum(axis=0)
        q = raw / (float(raw.sum()) + 1e-8)
        sqrt_q = np.sqrt(np.clip(q, 0.0, 1.0))
        dur = j - i
        gap = (i - prev_end) if spans_list else 0
        dur_f = math.log1p(min(dur, 25)) / 3.26
        gap_f = math.log1p(min(gap, 50)) / 3.93
        conf_f = float(w.max())

        fvec = np.empty(feat_dim, dtype=np.float32)
        fvec[:P] = q
        fvec[P:2 * P] = sqrt_q
        fvec[2 * P] = dur_f
        fvec[2 * P + 1] = gap_f
        fvec[2 * P + 2] = conf_f

        feats_list.append(fvec)
        spans_list.append((i, j))
        top_list.append(ph)
        prev_end = j
        i = j

    if not feats_list:
        return (
            np.zeros((0, feat_dim), dtype=np.float32),
            np.zeros((0, 2), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )
    return (
        np.stack(feats_list, axis=0),
        np.asarray(spans_list, dtype=np.int32),
        np.asarray(top_list, dtype=np.int32),
    )


class PhoneEventSlurTCN(nn.Module):
    """Multi-scale dilated DS-TCN operating purely on collapsed soft-IPA phone events [B, K, F]."""

    def __init__(
        self,
        ipa_vocab_size: int,
        n_slur_classes: int,
        dim: int = 128,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 2, 1),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ipa_vocab_size = ipa_vocab_size
        self.n_slur_classes = n_slur_classes
        self.in_dim = 2 * (ipa_vocab_size - 1) + 3
        self.in_proj = nn.Conv1d(self.in_dim, dim, 1)
        self.in_norm = _ChannelLayerNorm(dim)
        self.blocks = nn.ModuleList([
            _DilatedDSBlock(dim, kernel_size=kernel_size, dilation=d, expansion=2, dropout=dropout)
            for d in dilations
        ])
        self.out_norm = _ChannelLayerNorm(dim)
        self.out_proj = nn.Conv1d(dim, n_slur_classes, 1)

    def forward(self, event_feats: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        B, K, _ = event_feats.shape
        keep = None
        if lengths is not None:
            keep = (torch.arange(K, device=event_feats.device)[None] < lengths[:, None]).unsqueeze(1).float()
        x = event_feats.float().transpose(1, 2)
        if keep is not None:
            x = x * keep
        x = F.gelu(self.in_norm(self.in_proj(x)))
        if keep is not None:
            x = x * keep
        for blk in self.blocks:
            x = blk(x, keep)
        x = self.out_norm(x)
        return self.out_proj(x).transpose(1, 2)


def project_events_to_frames(
    event_probs: np.ndarray,
    event_spans: np.ndarray,
    T: int,
) -> np.ndarray:
    """Map per-event slur probabilities [K, C] back onto 50 Hz frame grid [T, C]."""
    C = event_probs.shape[1]
    out = np.zeros((T, C), dtype=np.float32)
    K = len(event_spans)
    for k in range(K):
        a, b = int(event_spans[k, 0]), int(event_spans[k, 1])
        out[a:b] = np.maximum(out[a:b], event_probs[k])
        if k + 1 < K:
            nxt_a = int(event_spans[k + 1, 0])
            gap = nxt_a - b
            if 0 < gap <= 12:
                bridge = np.minimum(event_probs[k], event_probs[k + 1])
                out[b:nxt_a] = np.maximum(out[b:nxt_a], bridge)
    return out


def scan_event_spans(
    ev_probs: np.ndarray,
    ev_spans: np.ndarray,
    slur_labels: list[str],
    thr: float = 0.50,
    min_events: int = 3,
    peak_min: float = 0.85,
    min_area: float = 2.2,
    sec_min_events: int = 4,
    sec_peak_min: float = 0.88,
    sec_min_area: float = 2.6,
    max_gap_frames: int = 18,
    merge_gap_sec: float = 0.12,
) -> list[dict]:
    """Surgical event-level span decoder for PhoneEventSlurTCN (zero regexes/fallbacks)."""
    K = ev_probs.shape[0]
    if K == 0:
        return []
    hits: list[dict] = []
    for ci, lbl in enumerate(slur_labels):
        is_core = lbl in ("nword", "fslur")
        me = min_events if is_core else sec_min_events
        pm = peak_min if is_core else sec_peak_min
        ma = min_area if is_core else sec_min_area
        col = ev_probs[:, ci]
        active = col >= thr
        i = 0
        while i < K:
            if not active[i]:
                i += 1
                continue
            j = i + 1
            # Never bridge disconnected events across a real silence gap (> 360 ms).
            while j < K and active[j] and (int(ev_spans[j, 0]) - int(ev_spans[j - 1, 1])) <= max_gap_frames:
                j += 1
            seg = col[i:j]
            peak = float(seg.max())
            area = float(seg.sum())
            if (j - i) >= me and peak >= pm and area >= ma:
                f_start = int(ev_spans[i, 0])
                f_end = int(ev_spans[j - 1, 1])
                hits.append({
                    "start": round(float(f_start) * FRAME_SEC, 3),
                    "end": round(float(f_end) * FRAME_SEC, 3),
                    "label": lbl,
                    "pattern": f"head:{lbl}",
                    "score": round(peak, 4),
                })
            i = j
    return merge_spans(hits, merge_gap_sec=merge_gap_sec)


class CodePhonemeGuardModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
        ff: int = 1536,
        dropout: float = 0.1,
        max_len: int = 2048,
        conv_front: int = 2,
        n_slur_classes: int = 0,
        slur_head_type: str = "mlp",
        tcn_dim: int = 128,
        tcn_kernel: int = 3,
        tcn_dilations: tuple[int, ...] = (1, 2, 2, 1),
        tcn_dropout: float = 0.1,
    ):
        super().__init__()
        self.cfg = dict(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            ff=ff,
            dropout=dropout,
            max_len=max_len,
            conv_front=conv_front,
            n_slur_classes=n_slur_classes,
            slur_head_type=slur_head_type,
            tcn_dim=tcn_dim,
            tcn_kernel=tcn_kernel,
            tcn_dilations=list(tcn_dilations),
            tcn_dropout=tcn_dropout,
        )
        self.frame_sec = FRAME_SEC
        self.slur_head_type = slur_head_type
        self.emb = nn.Embedding(N_CODES + 2, d_model, padding_idx=PAD_CODE)
        self.pos = nn.Embedding(max_len, d_model)
        self.conv = nn.ModuleList([nn.Conv1d(d_model, d_model, 5, padding=2) for _ in range(conv_front)])
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, ff, dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        if n_slur_classes <= 0:
            self.slur_head = None
        elif slur_head_type == "phone_event_tcn":
            self.slur_head = PhoneEventSlurTCN(
                ipa_vocab_size=vocab_size,
                n_slur_classes=n_slur_classes,
                dim=tcn_dim,
                kernel_size=tcn_kernel,
                dilations=tuple(tcn_dilations),
                dropout=tcn_dropout,
            )
        else:
            self.slur_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, n_slur_classes),
            )

    def encode(self, codes: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        B, T = codes.shape
        pos = torch.arange(T, device=codes.device).clamp(max=self.cfg["max_len"] - 1)
        x = self.emb(codes)
        if self.conv:
            keep = (torch.arange(T, device=codes.device)[None] < lengths[:, None]).unsqueeze(1).to(x.dtype)
            h = x.transpose(1, 2)
            for c in self.conv:
                h = h + torch.nn.functional.gelu(c(h * keep))
            x = h.transpose(1, 2)
        x = self.drop(x + self.pos(pos)[None])
        pad_mask = torch.arange(T, device=codes.device)[None] >= lengths[:, None]
        x = self.enc(x, src_key_padding_mask=pad_mask)
        return self.norm(x)

    @torch.no_grad()
    def predict(self, codes: torch.Tensor):
        c = codes.long().unsqueeze(0)
        lengths = torch.tensor([c.shape[1]], device=c.device)
        if c.device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = self.encode(c, lengths)
                ipa_logits = self.head(h)
        else:
            h = self.encode(c, lengths)
            ipa_logits = self.head(h)
        ipa_lp_b = torch.log_softmax(ipa_logits.float(), dim=-1)
        ipa_lp = ipa_lp_b[0]
        if self.slur_head is None:
            slur_p = None
        elif self.slur_head_type == "phone_event_tcn":
            ipa_np = ipa_lp.cpu().numpy()
            ev_f, ev_sp, _ = extract_phone_events_np(ipa_np)
            if len(ev_f) == 0:
                slur_p = torch.zeros((ipa_lp.shape[0], self.slur_head.n_slur_classes), device=ipa_lp.device)
            else:
                ev_t = torch.from_numpy(ev_f).unsqueeze(0).to(ipa_lp.device)
                ev_len = torch.tensor([len(ev_f)], device=ipa_lp.device)
                ev_p = torch.sigmoid(self.slur_head(ev_t, ev_len)[0].float()).cpu().numpy()
                slur_p = torch.from_numpy(project_events_to_frames(ev_p, ev_sp, ipa_lp.shape[0])).to(ipa_lp.device)
        else:
            slur_logits = self.slur_head(h)[0]
            slur_p = torch.sigmoid(slur_logits.float())
        return ipa_lp, slur_p

    @torch.no_grad()
    def predict_events(self, codes: torch.Tensor):
        """For `phone_event_tcn`: returns (ipa_lp_np [T,V], ev_probs_np [K,C], ev_spans_np [K,2])."""
        c = codes.long().unsqueeze(0)
        lengths = torch.tensor([c.shape[1]], device=c.device)
        if c.device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = self.encode(c, lengths)
                ipa_logits = self.head(h)
        else:
            h = self.encode(c, lengths)
            ipa_logits = self.head(h)
        ipa_lp = torch.log_softmax(ipa_logits.float(), dim=-1)[0]
        ipa_np = ipa_lp.cpu().numpy()
        ev_f, ev_sp, _ = extract_phone_events_np(ipa_np)
        if len(ev_f) == 0:
            C = self.slur_head.n_slur_classes if self.slur_head is not None else 0
            return ipa_np, np.zeros((0, C), dtype=np.float32), ev_sp
        ev_t = torch.from_numpy(ev_f).unsqueeze(0).to(ipa_lp.device)
        ev_len = torch.tensor([len(ev_f)], device=ipa_lp.device)
        ev_p = torch.sigmoid(self.slur_head(ev_t, ev_len)[0].float()).cpu().numpy()
        return ipa_np, ev_p, ev_sp


@dataclass(frozen=True)
class PhoneticPattern:
    name: str
    label: str
    slots: tuple[dict[str, float], ...]
    threshold: float
    max_gap: int = 12
    max_span: int = 42
    foreign_penalty: float = 5.0
    gap_allow: frozenset[str] = frozenset()


DEFAULT_PATTERNS: tuple[PhoneticPattern, ...] = (
    PhoneticPattern(
        name="nword_main",
        label="nword",
        slots=(
            {"n": 1.0, "ɲ": 0.95, "ŋ": 0.85},
            {"i": 1.0, "ɪ": 1.0, "e": 1.0, "æ": 0.95, "ə": 0.95, "ɨ": 0.95, "y": 0.8},
            {"g": 1.0, "k": 0.95, "q": 0.9, "ɣ": 0.9, "J": 0.9},
            {"ə": 1.0, "a": 1.0, "e": 0.9, "æ": 0.9, "o": 0.9, "r": 0.9, "ɪ": 0.8, "i": 0.8, "u": 0.7},
        ),
        threshold=0.52,
        max_gap=12,
        max_span=40,
        foreign_penalty=5.0,
    ),
    PhoneticPattern(
        name="nword_open_a",
        label="nword",
        slots=(
            {"n": 1.0, "ɲ": 0.95},
            {"a": 1.0},
            {"g": 1.0, "k": 0.9, "q": 0.85, "ɣ": 0.85},
            {"ə": 1.0, "a": 1.0, "o": 0.85, "e": 0.85, "r": 0.85},
        ),
        threshold=0.62,
        max_gap=11,
        max_span=36,
        foreign_penalty=5.5,
    ),
    PhoneticPattern(
        name="nword_gro",
        label="nword",
        slots=(
            {"n": 1.0, "ɲ": 0.9, "ŋ": 0.8},
            {"i": 1.0, "ɪ": 1.0, "e": 1.0, "ə": 0.9, "o": 0.85},
            {"g": 1.0, "k": 0.9},
            {"r": 1.0},
            {"o": 1.0, "a": 0.9, "ə": 0.85, "u": 0.8},
        ),
        threshold=0.50,
        max_gap=12,
        max_span=45,
        foreign_penalty=5.0,
    ),
    PhoneticPattern(
        name="fslur_full",
        label="fslur",
        slots=(
            {"f": 1.0, "v": 0.5},
            {"æ": 1.0, "a": 1.0, "e": 0.95, "o": 0.95, "ə": 0.95, "u": 0.75},
            {"g": 1.0, "k": 0.95, "q": 0.9, "ɣ": 0.85, "J": 0.85},
            {"ə": 1.0, "ɪ": 0.95, "i": 0.9, "o": 1.0, "a": 0.95, "u": 0.9, "e": 0.9},
            {"t": 1.0, "d": 0.9},
        ),
        threshold=0.50,
        max_gap=13,
        max_span=48,
        foreign_penalty=5.0,
    ),
    PhoneticPattern(
        name="fslur_short",
        label="fslur",
        slots=(
            {"f": 1.0},
            {"æ": 1.0, "a": 1.0},
            {"g": 1.0},
        ),
        threshold=0.72,
        max_gap=10,
        max_span=28,
        foreign_penalty=5.5,
    ),
    PhoneticPattern(
        name="rslur",
        label="rslur",
        slots=(
            {"r": 1.0},
            {"i": 1.0, "ɪ": 1.0, "e": 0.9, "ə": 0.9},
            {"t": 1.0},
            {"a": 1.0, "o": 0.85},
            {"d": 1.0, "r": 0.9},
        ),
        threshold=0.55,
        max_gap=12,
        max_span=48,
        foreign_penalty=5.0,
    ),
    PhoneticPattern(
        name="cslur",
        label="cslur",
        slots=(
            {"C": 1.0, "ʃ": 0.7},
            {"i": 1.0, "ɪ": 1.0},
            {"ŋ": 1.0, "n": 0.9},
            {"k": 1.0, "g": 0.7},
        ),
        threshold=0.60,
        max_gap=10,
        max_span=34,
        foreign_penalty=5.0,
    ),
    PhoneticPattern(
        name="kslur",
        label="kslur",
        slots=(
            {"k": 1.0},
            {"a": 1.0},
            {"i": 1.0, "ɪ": 1.0, "j": 0.9},
            {"k": 1.0},
        ),
        threshold=0.65,
        max_gap=10,
        max_span=34,
        foreign_penalty=5.0,
    ),
    PhoneticPattern(
        name="ru_pidor",
        label="slur_ru",
        slots=(
            {"p": 1.0},
            {"i": 1.0, "ɪ": 1.0},
            {"d": 1.0},
            {"ə": 1.0, "o": 1.0, "a": 0.95},
            {"r": 1.0},
        ),
        threshold=0.58,
        max_gap=12,
        max_span=44,
        foreign_penalty=5.0,
    ),
    PhoneticPattern(
        name="es_maricon",
        label="slur_es",
        slots=(
            {"m": 1.0},
            {"a": 1.0},
            {"r": 1.0},
            {"i": 1.0, "ɪ": 1.0},
            {"k": 1.0},
            {"o": 1.0},
            {"n": 1.0},
        ),
        threshold=0.55,
        max_gap=11,
        max_span=55,
        foreign_penalty=5.0,
    ),
)


SAFETY_NET_PATTERNS: tuple[PhoneticPattern, ...] = (
    PhoneticPattern(
        name="ipa_nword_hard",
        label="nword",
        slots=(
            {"n": 1.0, "ɲ": 0.95},
            {"i": 1.0, "ɪ": 1.0, "e": 0.95, "ɨ": 0.95},
            {"g": 1.0},
            {"ə": 1.0, "a": 1.0, "r": 0.95},
        ),
        threshold=0.78,
        max_gap=14,
        max_span=34,
        foreign_penalty=5.5,
    ),
    PhoneticPattern(
        name="ipa_fslur_hard",
        label="fslur",
        slots=(
            {"f": 1.0},
            {"æ": 1.0, "a": 1.0},
            {"g": 1.0},
            {"ə": 1.0, "ɪ": 0.95, "o": 0.95, "a": 0.95},
            {"t": 1.0, "d": 0.9},
        ),
        threshold=0.72,
        max_gap=14,
        max_span=38,
        foreign_penalty=5.5,
    ),
    PhoneticPattern(
        name="ipa_rslur_hard",
        label="rslur",
        slots=(
            {"r": 1.0},
            {"i": 1.0, "ɪ": 1.0, "e": 0.9, "ə": 0.9},
            {"t": 1.0},
            {"a": 1.0},
            {"d": 1.0, "r": 0.9},
        ),
        threshold=0.68,
        max_gap=14,
        max_span=40,
        foreign_penalty=5.5,
    ),
    PhoneticPattern(
        name="ipa_cslur_hard",
        label="cslur",
        slots=(
            {"C": 1.0},
            {"i": 1.0, "ɪ": 1.0},
            {"ŋ": 1.0, "n": 0.9},
            {"k": 1.0},
        ),
        threshold=0.74,
        max_gap=12,
        max_span=30,
        foreign_penalty=5.5,
    ),
    PhoneticPattern(
        name="ipa_ru_pidor",
        label="slur_ru",
        slots=(
            {"p": 1.0},
            {"i": 1.0, "ɪ": 1.0},
            {"d": 1.0},
            {"ə": 1.0, "o": 1.0, "a": 0.95},
            {"r": 1.0},
        ),
        threshold=0.72,
        max_gap=14,
        max_span=38,
        foreign_penalty=5.5,
    ),
    PhoneticPattern(
        name="ipa_es_maricon",
        label="slur_es",
        slots=(
            {"m": 1.0},
            {"a": 1.0},
            {"r": 1.0},
            {"i": 1.0, "ɪ": 1.0},
            {"k": 1.0},
            {"o": 1.0},
            {"n": 1.0},
        ),
        threshold=0.68,
        max_gap=12,
        max_span=48,
        foreign_penalty=5.5,
    ),
)


def _compiled_slot_weights(pattern: PhoneticPattern, sym2id: dict[str, int], vocab_size: int):
    M = len(pattern.slots)
    W = np.zeros((vocab_size, M), dtype=np.float32)
    forbid = []
    for m, slot in enumerate(pattern.slots):
        for p, w in slot.items():
            if p in sym2id:
                W[sym2id[p], m] = float(w)
    for m in range(1, M):
        allowed = set(pattern.slots[m - 1].keys()) | set(pattern.slots[m].keys()) | set(pattern.gap_allow)
        mask = np.zeros(vocab_size, dtype=np.float32)
        for p in _CONSONANTS:
            if p not in allowed and p in sym2id:
                mask[sym2id[p]] = 1.0
        forbid.append(mask)
    return W, forbid


def merge_spans(hits: list[dict], merge_gap_sec: float = 0.08) -> list[dict]:
    if not hits:
        return []
    hits = sorted(hits, key=lambda h: (h["start"], -h["score"]))
    merged = [dict(hits[0])]
    for h in hits[1:]:
        last = merged[-1]
        if h["start"] <= last["end"] + merge_gap_sec:
            last["end"] = max(last["end"], h["end"])
            if h["score"] > last["score"]:
                last["score"] = h["score"]
                last["label"] = h["label"]
                last["pattern"] = h["pattern"]
        else:
            merged.append(dict(h))
    return merged


class PhoneticScanner:
    def __init__(self, symbols: list[str], patterns: tuple[PhoneticPattern, ...] = DEFAULT_PATTERNS):
        self.symbols = symbols
        self.sym2id = {s: i for i, s in enumerate(symbols)}
        self.vocab_size = len(symbols)
        self.patterns = patterns
        self._compiled = [
            (pat, *_compiled_slot_weights(pat, self.sym2id, self.vocab_size))
            for pat in patterns
        ]

    def scan(
        self,
        ipa_log_probs: np.ndarray,
        slur_probs: np.ndarray | None = None,
        slur_labels: list[str] | None = None,
        slur_threshold: float = 0.60,
        core_min_frames: int = 4,
        core_peak_min: float = 0.88,
        sec_min_frames: int = 5,
        sec_peak_min: float = 0.93,
    ) -> list[dict]:
        T = ipa_log_probs.shape[0]
        if T == 0:
            return []
        probs = np.exp(ipa_log_probs.astype(np.float32))
        raw_hits: list[dict] = []

        for pat, W, forbid_masks in self._compiled:
            M = len(pat.slots)
            if T < M:
                continue
            slot_p = np.clip(probs @ W, 1e-7, 1.0)
            slot_lp = np.log(slot_p)

            forbid_cs = []
            for mask in forbid_masks:
                fp = probs @ mask
                fp = np.where(fp > 0.35, fp, 0.0)
                cs = np.empty(T + 1, dtype=np.float32)
                cs[0] = 0.0
                np.cumsum(fp, out=cs[1:])
                forbid_cs.append(cs)

            NEG = -1e9
            dp = np.full((T, M), NEG, dtype=np.float32)
            start_f = np.zeros((T, M), dtype=np.int32)
            dp[:, 0] = slot_lp[:, 0]
            start_f[:, 0] = np.arange(T, dtype=np.int32)

            for m in range(1, M):
                cs = forbid_cs[m - 1]
                prev_dp = dp[:, m - 1]
                prev_st = start_f[:, m - 1]
                cur_lp = slot_lp[:, m]
                for t in range(m, T):
                    lo = max(m - 1, t - pat.max_gap)
                    pen = pat.foreign_penalty * (cs[t] - cs[lo + 1:t + 1])
                    cand = prev_dp[lo:t] - pen
                    best_off = int(np.argmax(cand))
                    best_val = float(cand[best_off])
                    if best_val > NEG / 2:
                        st = int(prev_st[lo + best_off])
                        if t - st <= pat.max_span:
                            dp[t, m] = best_val + float(cur_lp[t])
                            start_f[t, m] = st

            final_scores = np.exp(dp[:, M - 1] / M)
            cand_frames = np.where(final_scores >= pat.threshold)[0]
            if len(cand_frames) == 0:
                continue
            order = cand_frames[np.argsort(-final_scores[cand_frames])]
            used = np.zeros(T, dtype=bool)
            for t_end in order:
                t_end = int(t_end)
                t_st = int(start_f[t_end, M - 1])
                if used[t_st:t_end + 1].any():
                    continue
                used[max(0, t_st - 2):min(T, t_end + 3)] = True
                raw_hits.append({
                    "start": round(float(t_st) * FRAME_SEC, 3),
                    "end": round(float(t_end + 1) * FRAME_SEC, 3),
                    "label": pat.label,
                    "pattern": pat.name,
                    "score": round(float(final_scores[t_end]), 4),
                })

        if slur_probs is not None and slur_probs.size > 0:
            labels = [str(x) for x in (slur_labels or [f"slur_{i}" for i in range(slur_probs.shape[1])])]
            for ci, lbl in enumerate(labels):
                is_core = lbl in ("nword", "fslur")
                mf = core_min_frames if is_core else sec_min_frames
                pm = core_peak_min if is_core else sec_peak_min
                col = slur_probs[:, ci]
                active = col >= slur_threshold
                i = 0
                while i < T:
                    if not active[i]:
                        i += 1
                        continue
                    j = i
                    while j < T and active[j]:
                        j += 1
                    peak = float(col[i:j].max())
                    if (j - i) >= mf and peak >= pm:
                        raw_hits.append({
                            "start": round(float(i) * FRAME_SEC, 3),
                            "end": round(float(j) * FRAME_SEC, 3),
                            "label": lbl,
                            "pattern": f"head:{lbl}",
                            "score": round(peak, 4),
                        })
                    i = j

        return merge_spans(raw_hits)


def bleep_waveform(
    wav: np.ndarray,
    sr: int,
    spans: list[dict],
    pad_sec: float = 0.04,
    freq_hz: float | None = None,
    fade_sec: float = 0.015,
    gain: float | None = None,
    pcm_scale: float | None = None,
) -> np.ndarray:
    """Replace [start, end] spans in wav (1D or [C, N] float/int16) with a gentle, low-volume bleep."""
    if not spans:
        return wav
    if freq_hz is None:
        freq_hz = float(os.environ.get("PHONEME_GUARD_BLEEP_HZ", "520.0"))
    if gain is None:
        gain = float(os.environ.get("PHONEME_GUARD_BLEEP_GAIN", "0.35"))

    out = wav.copy()
    is_int16 = out.dtype == np.int16
    if pcm_scale is not None:
        scale = float(pcm_scale)
    elif is_int16 or (out.size > 0 and float(np.max(np.abs(out))) > 2.0):
        scale = 32767.0
    else:
        scale = 1.0
    out_f = out.astype(np.float32) / scale

    n_samples = out_f.shape[-1]
    rms = float(np.sqrt(np.mean(out_f ** 2) + 1e-8))
    amp = 0.0 if gain <= 0.0 else float(np.clip(rms * gain, 0.025, 0.08))

    intervals = []
    for sp in spans:
        a = max(0, int(round((sp["start"] - pad_sec) * sr)))
        b = min(n_samples, int(round((sp["end"] + pad_sec) * sr)))
        if b <= a:
            continue
        if intervals and a <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], b))
        else:
            intervals.append((a, b))

    fade_n = max(1, int(round(fade_sec * sr)))
    for a, b in intervals:
        length = b - a
        t = np.arange(length, dtype=np.float32) / sr
        tone = amp * np.sin(2.0 * math.pi * freq_hz * t)
        f = min(fade_n, length // 2)
        if f > 0:
            ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(f, dtype=np.float32) / f))
            tone[:f] *= ramp
            tone[-f:] *= ramp[::-1]
            if out_f.ndim == 1:
                out_f[a:a + f] = out_f[a:a + f] * (1.0 - ramp) + tone[:f]
                out_f[a + f:b - f] = tone[f:length - f]
                out_f[b - f:b] = out_f[b - f:b] * ramp[::-1] + tone[-f:]
            else:
                out_f[:, a:a + f] = out_f[:, a:a + f] * (1.0 - ramp) + tone[:f]
                out_f[:, a + f:b - f] = tone[f:length - f]
                out_f[:, b - f:b] = out_f[:, b - f:b] * ramp[::-1] + tone[-f:]
        else:
            if out_f.ndim == 1:
                out_f[a:b] = tone
            else:
                out_f[:, a:b] = tone

    if is_int16:
        return np.clip(out_f * scale, -32768, 32767).astype(np.int16)
    return (out_f * scale).astype(wav.dtype)


def bleep_tensor(wav: torch.Tensor, sr: int, spans: list[dict], pad_sec: float = 0.04) -> torch.Tensor:
    """Apply bleep_waveform to a torch Tensor [1, N] or [N] and return same dtype/device."""
    if not spans:
        return wav
    arr = wav.detach().cpu().numpy()
    bleeped = bleep_waveform(arr, sr, spans, pad_sec=pad_sec)
    return torch.from_numpy(bleeped).to(device=wav.device, dtype=wav.dtype)


def mark_censored_words(
    words: list[dict],
    spans: list[dict],
    pad_sec: float = 0.0,
    min_overlap_sec: float = 0.025,
) -> list[dict]:
    """Mark every word genuinely overlapping a censored span (>= min_overlap_sec) with censored=True."""
    if not words or not spans:
        return words
    for w in words:
        ws, we = w["start"], w["end"]
        for sp in spans:
            ov = min(we, sp["end"] + pad_sec) - max(ws, sp["start"] - pad_sec)
            if ov >= min_overlap_sec:
                w["censored"] = True
                break
    return words


class CodePhonemeGuard:
    def __init__(self, ckpt_path: str, device: str = "cpu"):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = dict(ck["cfg"])
        cfg.setdefault("n_slur_classes", 0)
        cfg.setdefault("slur_head_type", "mlp")
        self.model = CodePhonemeGuardModel(**cfg)
        self.model.load_state_dict(ck["model"])
        self.model.to(device).eval()
        self.device = device
        self.symbols = ck["symbols"]
        self.slur_labels = [str(x) for x in ck.get("slur_labels", [])]
        self.slur_head_type = str(cfg.get("slur_head_type", "mlp"))

        if self.slur_head_type == "phone_event_tcn":
            gcfg = ck.get("gate_cfg") or {}
            self.ev_thr = float(os.environ.get("PHONEME_GUARD_THR", str(gcfg.get("thr", 0.50))))
            self.ev_min_events = int(os.environ.get("PHONEME_GUARD_MIN_EVENTS", str(gcfg.get("min_events", 3))))
            self.ev_peak_min = float(os.environ.get("PHONEME_GUARD_PEAK", str(gcfg.get("peak_min", 0.85))))
            self.ev_min_area = float(os.environ.get("PHONEME_GUARD_MIN_AREA", str(gcfg.get("min_area", 2.2))))
            self.ev_sec_min_events = int(os.environ.get("PHONEME_GUARD_SEC_MIN_EVENTS", str(gcfg.get("sec_min_events", 4))))
            self.ev_sec_peak_min = float(os.environ.get("PHONEME_GUARD_SEC_PEAK", str(gcfg.get("sec_peak_min", 0.88))))
            self.ev_sec_min_area = float(os.environ.get("PHONEME_GUARD_SEC_MIN_AREA", str(gcfg.get("sec_min_area", 2.6))))
            self.scanner = None
        else:
            self.slur_threshold = float(os.environ.get("PHONEME_GUARD_THR", "0.60"))
            self.core_min_frames = int(os.environ.get("PHONEME_GUARD_MIN_FRAMES", "4"))
            self.core_peak_min = float(os.environ.get("PHONEME_GUARD_PEAK", "0.88"))
            self.sec_min_frames = int(os.environ.get("PHONEME_GUARD_SEC_MIN_FRAMES", "5"))
            self.sec_peak_min = float(os.environ.get("PHONEME_GUARD_SEC_PEAK", "0.93"))
            pats = SAFETY_NET_PATTERNS if self.model.slur_head is not None else DEFAULT_PATTERNS
            self.scanner = PhoneticScanner(symbols=self.symbols, patterns=pats)

    def check(self, codes) -> list[dict]:
        """Scan 1-D semantic codes (50 Hz) -> list of censored spans in local seconds."""
        arr = np.asarray(codes, dtype=np.int64)
        if arr.size == 0:
            return []
        t = torch.from_numpy(arr).to(self.device)
        if self.slur_head_type == "phone_event_tcn":
            _, ev_p, ev_sp = self.model.predict_events(t)
            return scan_event_spans(
                ev_p,
                ev_sp,
                self.slur_labels,
                thr=self.ev_thr,
                min_events=self.ev_min_events,
                peak_min=self.ev_peak_min,
                min_area=self.ev_min_area,
                sec_min_events=self.ev_sec_min_events,
                sec_peak_min=self.ev_sec_peak_min,
                sec_min_area=self.ev_sec_min_area,
            )
        ipa_lp, slur_p = self.model.predict(t)
        ipa_np = ipa_lp.cpu().numpy()
        slur_np = slur_p.cpu().numpy() if slur_p is not None else None
        return self.scanner.scan(
            ipa_np,
            slur_np,
            self.slur_labels,
            slur_threshold=self.slur_threshold,
            core_min_frames=self.core_min_frames,
            core_peak_min=self.core_peak_min,
            sec_min_frames=self.sec_min_frames,
            sec_peak_min=self.sec_peak_min,
        )
