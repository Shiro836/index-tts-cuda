import asyncio
import json
import os
import random
import re
import threading
import time
import traceback
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import List
import uuid

import librosa
import numpy as np
import torch
import torchaudio
# from torch.nn.utils.rnn import pad_sequence
from omegaconf import OmegaConf
from tqdm import tqdm
from transformers import SeamlessM4TFeatureExtractor
from transformers import AutoTokenizer
from modelscope import AutoModelForCausalLM
import safetensors
from loguru import logger

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from indextts.BigVGAN.models import BigVGAN as Generator
from indextts.gpt.model_vllm_v2 import UnifiedVoice
from indextts.utils.checkpoint import load_checkpoint
from indextts.utils.feature_extractors import MelSpectrogramFeatures
from indextts.utils.maskgct_utils import build_semantic_model, build_semantic_codec
from indextts.utils.front import TextNormalizer, TextTokenizer

from indextts.s2mel.modules.commons import load_checkpoint2, MyModel
from indextts.s2mel.modules.bigvgan import bigvgan
from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus
from indextts.s2mel.modules.audio import mel_spectrogram

import torch.nn.functional as F

from vllm import SamplingParams, TokensPrompt
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM


def _half_with_fp32_layernorm(model):
    """Convert model to FP16 but keep LayerNorm in FP32 for numerical stability."""
    model.half()
    for module in model.modules():
        if isinstance(module, (torch.nn.LayerNorm, torch.nn.GroupNorm)):
            module.float()
            module.register_forward_pre_hook(
                lambda mod, inp: tuple(x.float() if isinstance(x, torch.Tensor) and x.is_floating_point() else x for x in inp)
            )
            module.register_forward_hook(
                lambda mod, inp, out: out.half() if isinstance(out, torch.Tensor) and out.is_floating_point() else out
            )
    return model


# The pristine base gpt.pth and the LoRA-merged one differ in EXACTLY these direct
# children (verified tensor-by-tensor: the 96 gpt.h.* Conv1D tensors,
# text_embedding.weight and text_head.{weight,bias}); every other child is
# bit-identical, so the base view borrows the adapter view's modules instead of
# keeping a second copy resident. See docs/ROUTING.md §1.
VIEW_PRIVATE_CHILDREN = ("gpt", "text_embedding", "text_head")

# A "word" for routing purposes: any run of unicode letters (no digits/underscore).
_ALPHA_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def _extract_lang_tags(tokenizer):
    """Scan a TextTokenizer's SentencePiece model for <|lang:xx|> CONTROL pieces."""
    sp = getattr(tokenizer, "sp_model", None)
    if sp is None:
        return {}
    tags = {}
    for idx in range(sp.GetPieceSize()):
        piece = sp.IdToPiece(idx)
        if piece.startswith("<|lang:") and piece.endswith("|>") and sp.IsControl(idx):
            code = piece[len("<|lang:"):-len("|>")].lower()
            tags[code] = idx
    return tags


def _load_accent_vectors(model_dir):
    """Load optional per-language Perceiver cond ([32, 1280]) and emo ([1280]) accent vectors."""
    if not model_dir:
        return {}, {}
    path = os.path.join(model_dir, "accent_vectors.npz")
    if not os.path.isfile(path):
        return {}, {}
    import numpy as np
    cond_vecs = {}
    emo_vecs = {}
    with np.load(path) as data:
        for key in data.files:
            arr = data[key]
            lk = key.strip().lower()
            if lk.startswith("emo_"):
                if arr.shape != (1280,):
                    raise ValueError(f"accent_vectors.npz[{key!r}]: expected (1280,), got {arr.shape}")
                emo_vecs[lk[4:]] = torch.from_numpy(arr.copy()).to(torch.float16).unsqueeze(0)
            else:
                if arr.shape != (32, 1280):
                    raise ValueError(f"accent_vectors.npz[{key!r}]: expected (32, 1280), got {arr.shape}")
                cond_vecs[lk] = torch.from_numpy(arr.copy()).to(torch.float16).unsqueeze(0)
    return cond_vecs, emo_vecs


MAX_ACCENT_STRENGTH = 6.0
# Scale factor for explicit emotion vectors ({angry}/{sad}/...) under accent steering:
# 1 + 0.08 * total_accent_weight -> 1.24x at 2x accent (3.0), 1.48x at 3x/mixed (6.0).
ACCENT_EXPLICIT_EMO_BOOST = 0.08


class GptView:
    """One routing target: a torch UnifiedVoice (which owns its own vLLM engine and
    sampling params) plus the tokenizer of the model dir it was built from.

    A view is threaded through the call chain rather than swapped onto IndexTTS2
    attributes per request: mel_workers > 1 runs _sentence_to_wav concurrently for
    different requests, so any per-request attribute swap would race.
    """

    def __init__(self, name, model, tokenizer, model_dir):
        self.name = name
        self.model = model
        self.tokenizer = tokenizer
        self.model_dir = model_dir
        self.lang_tag_map = _extract_lang_tags(tokenizer)
        if self.lang_tag_map:
            logger.info(
                f">> [{name}] detected {len(self.lang_tag_map)} <|lang:xx|> control tags "
                f"(ids {min(self.lang_tag_map.values())}..{max(self.lang_tag_map.values())})"
            )
        self.accent_vectors, self.accent_emo_vectors = _load_accent_vectors(model_dir)
        if self.accent_vectors:
            logger.info(
                f">> [{name}] loaded {len(self.accent_vectors)} cond + "
                f"{len(self.accent_emo_vectors)} emo accent vectors from {model_dir}"
            )

    def lang_tag_id(self, lang):
        """Return the <|lang:xx|> CONTROL token id for `lang`, or None if absent."""
        if not lang or not self.lang_tag_map:
            return None
        key = str(lang).strip().lower().replace("_", "-")
        if key == "sv-se":
            key = "sv"
        return self.lang_tag_map.get(key)

    def _effective_accent_weights(self, lang, accent_strength=0.0, accent_weights=None):
        """Resolve capped {code: weight} dict for this view's available accent vectors."""
        if not self.accent_vectors:
            return {}
        eff = {}
        if accent_weights:
            for k, w in accent_weights.items():
                w = float(w)
                if w <= 0.0:
                    continue
                ck = str(k).strip().lower().replace("_", "-")
                if ck == "sv-se":
                    ck = "sv"
                if ck in self.accent_vectors:
                    eff[ck] = eff.get(ck, 0.0) + w
        elif accent_strength and float(accent_strength) > 0.0 and lang:
            ck = str(lang).strip().lower().replace("_", "-")
            if ck == "sv-se":
                ck = "sv"
            if ck in self.accent_vectors:
                eff[ck] = float(accent_strength)
        if not eff:
            return {}
        total = sum(eff.values())
        if total > MAX_ACCENT_STRENGTH:
            scale = MAX_ACCENT_STRENGTH / total
            eff = {ck: w * scale for ck, w in eff.items()}
        return eff

    def steer_cond_latent(self, cond_latent, lang, accent_strength=0.0, accent_weights=None):
        """Return a newly-allocated accent-steered cond_latent (never mutates cached input)."""
        eff = self._effective_accent_weights(lang, accent_strength, accent_weights)
        if not eff:
            return cond_latent
        delta = None
        for ck, w in eff.items():
            term = self.accent_vectors[ck].float() * w
            delta = term if delta is None else (delta + term)
        return cond_latent + delta.to(device=cond_latent.device, dtype=cond_latent.dtype)

    def steer_emovec(self, base_emovec, lang, accent_strength=0.0, accent_weights=None,
                     emovec_mat=None, emo_weight_sum=None):
        """Compute per-sentence emovec with accent steering and explicit-emotion boost.

        - Explicit emotion (emovec_mat is not None): boost explicit emotion weights by
          1 + 0.08 * total_accent_weight (1.24x at 3.0, 1.48x at 6.0) so heavy accents
          don't dilute {angry}/{sad}/{happy}.
        - Neutral speech (emovec_mat is None): add linear sum of accent emo_vectors so
          accented speech gets extra native intonation/prosody.
        """
        eff = self._effective_accent_weights(lang, accent_strength, accent_weights)
        if emovec_mat is not None:
            total_w = sum(eff.values()) if eff else 0.0
            boost = 1.0 + ACCENT_EXPLICIT_EMO_BOOST * total_w
            w_sum = float(emo_weight_sum) * boost
            return (boost * emovec_mat).to(device=base_emovec.device, dtype=base_emovec.dtype) + (1.0 - w_sum) * base_emovec
        if not eff or not self.accent_emo_vectors:
            return base_emovec
        delta = None
        for ck, w in eff.items():
            ev = self.accent_emo_vectors.get(ck)
            if ev is not None:
                term = ev.float() * w
                delta = term if delta is None else (delta + term)
        if delta is None:
            return base_emovec
        return base_emovec + delta.to(device=base_emovec.device, dtype=base_emovec.dtype)

    def __repr__(self):
        return f"GptView(name={self.name!r}, model_dir={self.model_dir!r})"


def share_view_submodules(borrower, owner, private_children=VIEW_PRIVATE_CHILDREN):
    """Point every direct child of `borrower` at `owner`'s module, except the ones
    that actually differ between the two checkpoints. Returns (shared, kept) names."""
    borrower_children = dict(borrower.named_children())
    owner_children = dict(owner.named_children())
    if set(borrower_children) != set(owner_children):
        raise AssertionError(
            "view child-module sets differ; sharing would be unsound: "
            f"borrower-only={sorted(set(borrower_children) - set(owner_children))}, "
            f"owner-only={sorted(set(owner_children) - set(borrower_children))}"
        )
    unknown = [n for n in private_children if n not in borrower_children]
    if unknown:
        raise AssertionError(f"private children not present on the view: {unknown}")

    shared, kept = [], []
    for name in borrower_children:
        if name in private_children:
            kept.append(name)
        else:
            setattr(borrower, name, owner_children[name])
            shared.append(name)
    for name in shared:
        assert getattr(borrower, name) is owner_children[name]
    for name in kept:
        assert getattr(borrower, name) is not owner_children[name]
    return shared, kept


def build_gpt_view(name, model_dir, vllm_engine=None, cfg=None, normalizer=None, share_from=None):
    """Build one UnifiedVoice view on CPU: config + checkpoint + that dir's bpe model.

    Deliberately independent of vLLM (`vllm_engine=None` is a valid, engine-less view)
    so the view/sharing logic is testable without booting an engine.
    """
    cfg = cfg if cfg is not None else OmegaConf.load(os.path.join(model_dir, "config.yaml"))
    model = UnifiedVoice(vllm_engine, **cfg.gpt)
    gpt_path = os.path.join(model_dir, cfg.gpt_checkpoint)
    load_checkpoint(model, gpt_path)
    logger.info(f">> [{name}] GPT weights restored from: {gpt_path} "
                f"(number_text_tokens={cfg.gpt.number_text_tokens})")

    if share_from is not None:
        shared, kept = share_view_submodules(model, share_from.model)
        logger.info(f">> [{name}] shares {len(shared)} children with [{share_from.name}]: {shared}")
        logger.info(f">> [{name}] keeps its own: {kept}")

    bpe_path = os.path.join(model_dir, "bpe.model")
    tokenizer = TextTokenizer(bpe_path, normalizer)
    logger.info(f">> [{name}] bpe model loaded from: {bpe_path}")
    return GptView(name, model, tokenizer, model_dir)


def _build_gpt_engine(model_dir, gpu_memory_utilization, kv_cache_memory_bytes=None,
                      disable_log_stats=False, enable_lora=False, max_lora_rank=128):
    vllm_dir = os.path.join(model_dir, "gpt")
    engine_kwargs = dict(
        model=vllm_dir,
        tensor_parallel_size=1,
        dtype="auto",
        gpu_memory_utilization=gpu_memory_utilization,
        # prompts carry unique per-request conditioning embeds, so block-level
        # prefix caching can never hit; it only adds mm-hashing overhead
        enable_prefix_caching=False,
        max_num_seqs=16,
        # vLLM >= 0.11 rejects multimodal *embedding* inputs (our conditioning
        # prompt) unless explicitly enabled
        enable_mm_embeds=True,
        # every request's embeds are unique; caching processed mm items only
        # burns CPU RAM on dead entries
        mm_processor_cache_gb=0,
    )
    if kv_cache_memory_bytes:
        engine_kwargs["kv_cache_memory_bytes"] = int(kv_cache_memory_bytes)
    if enable_lora:
        # One engine for both views, the adapter applied per request (STATE.md
        # §15-J). lora_target_modules turns "matched but could not be wrapped"
        # from a warning into a ValueError, so a silently-dropped module set
        # fails the boot instead of degrading audio.
        engine_kwargs["enable_lora"] = True
        engine_kwargs["max_loras"] = 1
        engine_kwargs["max_lora_rank"] = int(max_lora_rank)
        engine_kwargs["lora_target_modules"] = ["c_attn", "c_proj", "c_fc"]
    if disable_log_stats:
        # every new Prometheus stat logger unregisters the collectors of the
        # engines built before it, so only the first engine reports metrics
        engine_kwargs["disable_log_stats"] = True
    try:
        from vllm.config import CompilationConfig
        from vllm.config.compilation import CUDAGraphMode
        # decode batch is tiny (concurrent sentences); capturing graphs up to
        # the default 256 wastes several hundred MB of VRAM.
        # FULL_AND_PIECEWISE captures whole decode steps as single CUDA graphs —
        # this 340M model is kernel-launch-bound at bs=1, so eliminating per-step
        # launches is the main remaining decode speedup (costs a bit more VRAM,
        # numerically identical).
        engine_kwargs["compilation_config"] = CompilationConfig(
            cudagraph_capture_sizes=[1, 2, 4, 8, 16],
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        )
        # overlap CPU scheduling of step N+1 with GPU execution of step N
        engine_kwargs["async_scheduling"] = True
    except Exception:
        logger.warning(">> CompilationConfig unavailable; using default cudagraph capture sizes")
    return AsyncLLM.from_engine_args(AsyncEngineArgs(**engine_kwargs))


class IndexTTS2:
    def __init__(
        self, model_dir="checkpoints", is_fp16=False, device=None, use_cuda_kernel=None, gpu_memory_utilization=0.25, qwenemo_gpu_memory_utilization=0.10, offload_device=None,
        kv_cache_memory_bytes=None, qwen_emo_mode="lazy", ref_device=None, ref_cache_size=8, mel_workers=1,
        base_model_dir=None, adapter_model_dir=None, lid_model_path=None,
        base_kv_cache_memory_bytes=None, adapter_kv_cache_memory_bytes=None,
        single_engine_lora=False, lora_peft_dir=None,
        code_aligner_path=None, code_aligner_threads=8,
        phoneme_guard_path=None, phoneme_guard_device=None,
    ):
        """
        Args:
            cfg_path (str): path to the config file.
            model_dir (str): path to the model directory. Single-engine (back-compat)
                mode; ignored when base_model_dir/adapter_model_dir are both given.
            base_model_dir (str): pristine base model dir (en/zh view). Dual mode needs
                this AND adapter_model_dir; see docs/ROUTING.md.
            adapter_model_dir (str): LoRA-merged model dir (the 16 new languages).
            lid_model_path (str): GlotLID model.bin, required in dual mode.
            base_kv_cache_memory_bytes / adapter_kv_cache_memory_bytes (int): per-engine
                KV budgets in dual mode (the adapter engine is the busy path and should
                get the bigger one). Fall back to kv_cache_memory_bytes when unset.
            is_fp16 (bool): whether to use fp16.
            device (str): device to use (e.g., 'cuda:0', 'cpu'). If None, it will be set automatically based on the availability of CUDA or MPS.
            use_cuda_kernel (None | bool): whether to use BigVGan custom fused activation CUDA kernel, only for CUDA device.
            kv_cache_memory_bytes (int): explicit KV-cache budget for the GPT vLLM engine. Overrides
                gpu_memory_utilization, making the allocation independent of what else is resident on
                the GPU at startup (avoids boot-order races between services).
            qwen_emo_mode (str): "lazy" (default) builds the Qwen emotion engine on first emo-text
                request, "eager" builds it at startup, "disabled" never builds it.
            ref_device (str): device for the reference-audio-only models (w2v-bert, campplus).
                E.g. "cpu" keeps ~2.5GB off the GPU; with the reference cache the forward only
                runs once per new speaker.
            ref_cache_size (int): number of reference audio files whose conditioning is kept cached.
            mel_workers (int): threads running the synchronous GPU tail of a sentence
                (GPT forward, s2mel, BigVGAN) and reference computation. Even 1 keeps the
                event loop responsive (the GIL is released during CUDA ops); more workers
                let concurrent requests overlap kernel-launch overhead, but all threads
                share the default CUDA stream (kernels still serialize) and activation
                VRAM grows per concurrent worker — measure before raising.
        """
        # Full-CUDA 3-stage mode (zero PyTorch CUDA when GPT + s2mel + BigVGAN are all pure CUDA
        # and auxiliary encoders are offloaded to CPU). Every knob stays individually env-gated for
        # instant rollback.
        _full_cuda_env = os.environ.get("FULL_CUDA", "0").strip().lower() in ("1", "true", "yes", "on")
        self.gpt_engine_mode = os.environ.get(
            "GPT_ENGINE", "cuda" if _full_cuda_env else "vllm"
        ).strip().lower()
        if self.gpt_engine_mode not in ("vllm", "cuda"):
            raise ValueError(f"Unsupported GPT_ENGINE={self.gpt_engine_mode!r}; expected 'vllm' or 'cuda'")

        self.s2mel_engine_mode = os.environ.get(
            "S2MEL_ENGINE", "cuda" if _full_cuda_env else "torch"
        ).strip().lower()
        if self.s2mel_engine_mode not in ("torch", "cuda"):
            raise ValueError(f"Unsupported S2MEL_ENGINE={self.s2mel_engine_mode!r}; expected 'torch' or 'cuda'")

        self.vocoder_engine_mode = os.environ.get(
            "VOCODER_ENGINE", "cuda" if _full_cuda_env else "torch"
        ).strip().lower()
        if self.vocoder_engine_mode not in ("torch", "cuda"):
            raise ValueError(f"Unsupported VOCODER_ENGINE={self.vocoder_engine_mode!r}; expected 'torch' or 'cuda'")

        self.w2v_engine_mode = os.environ.get(
            "W2V_ENGINE", "cuda" if _full_cuda_env else "torch"
        ).strip().lower()
        if self.w2v_engine_mode not in ("torch", "cpu", "cuda"):
            raise ValueError(f"Unsupported W2V_ENGINE={self.w2v_engine_mode!r}; expected 'torch', 'cpu', or 'cuda'")

        self.conformer_engine_mode = os.environ.get(
            "CONFORMER_ENGINE", "cuda" if _full_cuda_env else "torch"
        ).strip().lower()
        if self.conformer_engine_mode not in ("torch", "cpu", "cuda"):
            raise ValueError(f"Unsupported CONFORMER_ENGINE={self.conformer_engine_mode!r}; expected 'torch', 'cpu', or 'cuda'")

        self.ref_aux_engine_mode = os.environ.get(
            "REF_AUX_ENGINE", "cuda" if _full_cuda_env else "torch"
        ).strip().lower()
        if self.ref_aux_engine_mode not in ("torch", "cpu", "cuda"):
            raise ValueError(f"Unsupported REF_AUX_ENGINE={self.ref_aux_engine_mode!r}; expected 'torch', 'cpu', or 'cuda'")

        self.cpu_offload_enabled = os.environ.get(
            "CPU_OFFLOAD", "1" if _full_cuda_env else "0"
        ).strip().lower() in ("1", "true", "yes", "on")
        self.cpu_offload_int8 = os.environ.get("CPU_OFFLOAD_INT8", "1").strip().lower() in ("1", "true", "yes", "on")
        self.cpu_tucker_conformer = os.environ.get("CPU_TUCKER_CONFORMER", "0").strip().lower() in ("1", "true", "yes", "on")

        self.s2mel_mode = os.environ.get("S2MEL_MODE", "cfg").strip().lower()
        if self.s2mel_mode not in ("cfg", "warm4nfe"):
            raise ValueError(f"Unsupported S2MEL_MODE={self.s2mel_mode!r}; expected 'cfg' or 'warm4nfe'")

        self.full_cuda = (
            self.gpt_engine_mode == "cuda"
            and self.s2mel_engine_mode == "cuda"
            and self.vocoder_engine_mode == "cuda"
            and self.cpu_offload_enabled
            and qwen_emo_mode == "disabled"
        )
        # When every neural stage runs in our pure C++/CUDA libraries and all auxiliaries
        # live on CPU, PyTorch never initializes CUDA (eliminating ~4+ GiB context/allocator overhead).
        self.no_torch_cuda = self.full_cuda

        if self.no_torch_cuda:
            self.device = "cpu"
            self.is_fp16 = False
            self.use_cuda_kernel = False
            logger.info(">> Full-CUDA 3-stage mode active (zero PyTorch CUDA; all 3 neural stages in C++/CUDA)")
        elif device is not None:
            self.device = device
            self.is_fp16 = False if device == "cpu" else is_fp16
            self.use_cuda_kernel = use_cuda_kernel is not None and use_cuda_kernel and device.startswith("cuda")
        elif torch.cuda.is_available():
            self.device = "cuda:0"
            self.is_fp16 = is_fp16
            self.use_cuda_kernel = use_cuda_kernel is None or use_cuda_kernel
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
            self.is_fp16 = False # Use float16 on MPS is overhead than float32
            self.use_cuda_kernel = False
        else:
            self.device = "cpu"
            self.is_fp16 = False
            self.use_cuda_kernel = False
            logger.info(">> Be patient, it may take a while to run in CPU mode.")

        if not self.no_torch_cuda and os.environ.get("TTS_TF32") == "1" and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            logger.info(">> TF32 enabled for FP32 matmul/cuDNN (TTS_TF32=1; s2mel/BigVGAN remain FP32)")

        self._use_streams = (
            not self.no_torch_cuda
            and os.environ.get("TTS_STREAMS") == "1"
            and torch.cuda.is_available()
        )
        self._thread_local = threading.local()
        # Serialize concurrent s2mel+BigVGAN tails so sentence 0 gets full SM throughput for TTFA
        # while still overlapping freely with CudaGptEngine decode and CPU code_aligner.
        self._s2mel_lock = threading.Lock()

        if self.no_torch_cuda:
            self.gpt_device = "cpu"
            self.device = "cpu"
        elif offload_device:
            self.gpt_device = self.device
            self.device = offload_device
        else:
            self.gpt_device = self.device

        if bool(base_model_dir) != bool(adapter_model_dir):
            raise ValueError(
                "dual-engine routing needs BOTH base_model_dir and adapter_model_dir; "
                f"got base_model_dir={base_model_dir!r}, adapter_model_dir={adapter_model_dir!r}"
            )
        self.dual_mode = bool(base_model_dir and adapter_model_dir)
        # every non-GPT asset (s2mel, bigvgan, w2v-bert, emo matrices) is identical
        # between the two dirs; the adapter dir is the primary in dual mode.
        primary_dir = adapter_model_dir if self.dual_mode else model_dir

        # built before the engines so a missing/broken LID model fails in a second
        # instead of after two engine boots. All of it is CPU-only.
        self.router = None
        self._route = None
        self._sanitize = None
        self._lang_hint = None
        self._re_non_latin = None
        if self.dual_mode:
            if not lid_model_path:
                raise ValueError("dual-engine routing requires lid_model_path (GlotLID model.bin)")
            # imported here, not at module scope: single-engine deployments must keep
            # importing this module without the router / multilingual front-end present
            from indextts import lang_router as _lang_router
            from indextts.text_frontend_serve import sanitize as _sanitize
            from indextts.text_frontend_serve import tokenizer_language_hint as _lang_hint
            self.router = _lang_router.LangRouter(lid_model_path)
            self._route = getattr(self.router, "route", None) or _lang_router.route
            self._re_non_latin = getattr(_lang_router, "RE_NON_LATIN_SCRIPT", None)
            self._sanitize = _sanitize
            self._lang_hint = _lang_hint
            logger.info(f">> language router ready (GlotLID: {lid_model_path})")

        # Prepend <|lang:xx|> CONTROL token on adapter view when present in bpe.model.
        # "auto" (default) enables automatically for v3 (39 tags) and stays off for v1/v2 (0 tags).
        _lt_env = os.environ.get("ADAPTER_LANG_TAG", "auto").strip().lower()
        self.use_lang_tag = _lt_env not in ("0", "false", "off", "no")

        cfg_path = os.path.join(primary_dir, "config.yaml")
        self.cfg = OmegaConf.load(cfg_path)
        self.model_dir = primary_dir
        self.dtype = torch.float16 if self.is_fp16 else None
        self.stop_mel_token = self.cfg.gpt.stop_mel_token

        # Both engines are built here, back to back, before ANYTHING in this process
        # touches CUDA: vLLM's _maybe_force_spawn falls back to the (much slower)
        # spawn start method once the parent holds a CUDA context, and QwenEmotion
        # must not be mutating CUDA_VISIBLE_DEVICES while they boot.
        self.cuda_gpt_engine = None
        self.cuda_s2mel_engine = None
        self.cuda_bigvgan_engine = None
        self.cuda_w2v_engine = None
        self.cuda_conformer_engine = None
        self.cuda_ref_aux_engine = None

        self.single_engine_lora = bool(single_engine_lora)
        self.lora_peft_dir = lora_peft_dir
        if self.gpt_engine_mode == "cuda":
            from indextts.gpt.cuda_gpt_engine import CudaGptEngine
            max_batch = int(os.environ.get("GPT_CUDA_MAX_BATCH", "4"))
            max_seq = int(os.environ.get("GPT_CUDA_MAX_SEQ", "1818"))
            gpt_quant = os.environ.get("GPT_QUANT", "fp16").strip().lower()
            model_dirs = {0: base_model_dir, 1: adapter_model_dir} if self.dual_mode else {0: primary_dir}
            self.cuda_gpt_engine = CudaGptEngine(
                model_dirs,
                max_batch=max_batch,
                max_seq_len=max_seq,
                device=self.gpt_device,
                no_torch_cuda=self.no_torch_cuda,
                quant=gpt_quant,
            )
            adapter_engine = None
            base_engine = None
        else:
            if self.single_engine_lora and not self.dual_mode:
                raise ValueError("single_engine_lora requires dual (routed) mode")
            if self.single_engine_lora and not self.lora_peft_dir:
                # Without the adapter the 16 routed languages would silently run pure
                # base weights — a broken product that boots fine. Fail loudly instead.
                raise ValueError("single_engine_lora requires lora_peft_dir")
            if self.dual_mode and self.single_engine_lora:
                # Production config (user decision, STATE.md §15-J measurements): ONE
                # engine on the pristine base weights, LoRA-enabled. Adapter-view
                # requests carry a LoRARequest; base-view requests carry none and see
                # the untouched base weights (measured: +57 ms/clip EN, +658 ms/clip
                # adapter langs at bs=1, saves 1.7 GiB + unifies the KV pool).
                # The torch-side views stay two independent UnifiedVoice objects.
                peft_rank = 128
                peft_cfg_path = os.path.join(str(self.lora_peft_dir), "adapter_config.json")
                if os.path.isfile(peft_cfg_path):
                    with open(peft_cfg_path, "r", encoding="utf-8") as _f:
                        peft_rank = max(128, int(json.load(_f).get("r", 128)))
                base_engine = _build_gpt_engine(
                    base_model_dir, gpu_memory_utilization,
                    (base_kv_cache_memory_bytes or 0) + (adapter_kv_cache_memory_bytes or 0)
                    or kv_cache_memory_bytes,
                    enable_lora=True,
                    max_lora_rank=peft_rank,
                )
                adapter_engine = base_engine
            elif self.dual_mode:
                adapter_engine = _build_gpt_engine(
                    adapter_model_dir, gpu_memory_utilization,
                    adapter_kv_cache_memory_bytes or kv_cache_memory_bytes,
                )
                base_engine = _build_gpt_engine(
                    base_model_dir, gpu_memory_utilization,
                    base_kv_cache_memory_bytes or kv_cache_memory_bytes,
                    disable_log_stats=True,
                )
            else:
                adapter_engine = _build_gpt_engine(primary_dir, gpu_memory_utilization, kv_cache_memory_bytes)
                base_engine = None

        self.qwen_emo = None
        self.qwen_emo_mode = qwen_emo_mode
        self._qwen_emo_dir = os.path.join(self.model_dir, self.cfg.qwen_emo_path)
        self._qwen_emo_gpu_memory_utilization = qwenemo_gpu_memory_utilization
        self._qwen_emo_lock = asyncio.Lock()
        if qwen_emo_mode == "eager":
            self.qwen_emo = QwenEmotion(
                self._qwen_emo_dir,
                gpu_memory_utilization=qwenemo_gpu_memory_utilization,
            )

        self.normalizer = TextNormalizer()
        self.normalizer.load()
        logger.info(">> TextNormalizer loaded")

        primary_view = build_gpt_view(
            "adapter" if self.dual_mode else "single", primary_dir,
            vllm_engine=adapter_engine, cfg=self.cfg, normalizer=self.normalizer,
        )
        if self.cuda_gpt_engine is not None:
            # Drop the duplicate 1.9 GiB FP32 PyTorch GPT-2 body before .to(device);
            # CudaGptEngine serves both inference_speech and forward().
            primary_view.model.gpt = torch.nn.Identity()
            primary_view.model.cuda_engine = self.cuda_gpt_engine
            primary_view.model.cuda_model_id = 1 if self.dual_mode else 0
        if self.conformer_engine_mode == "cuda":
            from indextts.gpt.cuda_conformer_engine import CudaConformerEngine
            conf_max_frames = int(os.environ.get("CONFORMER_CUDA_MAX_FRAMES", "2048"))
            self.cuda_conformer_engine = CudaConformerEngine.from_state_dict(
                primary_view.model.state_dict(),
                gpt_cfg=OmegaConf.to_container(self.cfg.gpt, resolve=True),
                max_frames=conf_max_frames,
            )
            # Free ~1.3 GB of host RAM: CudaConformerEngine now owns speaker+emotion conditioning on GPU.
            primary_view.model.conditioning_encoder = torch.nn.Identity()
            primary_view.model.perceiver_encoder = torch.nn.Identity()
            primary_view.model.emo_conditioning_encoder = torch.nn.Identity()
            primary_view.model.emo_perceiver_encoder = torch.nn.Identity()
            logger.info(
                f">> CudaConformerEngine ready (6L spk + 4L emo + Perceivers, Tucker-r128 G128-INT8, "
                f"zero PyTorch CUDA, VRAM={self.cuda_conformer_engine.vram_bytes / (1024*1024):.1f} MiB)"
            )
        elif self.cpu_offload_enabled:
            from indextts.utils.cpu_offload import apply_tucker_cond_cpu
            apply_tucker_cond_cpu(
                primary_view.model,
                rank=int(os.environ.get("CPU_TUCKER_RANK", "128")),
                use_int8=self.cpu_offload_int8,
                enable_tucker=self.cpu_tucker_conformer,
            )
        gpt_aux_device = "cpu" if self.no_torch_cuda else self.gpt_device
        self.gpt = primary_view.model.to(gpt_aux_device)
        self.gpt_path = os.path.join(primary_dir, self.cfg.gpt_checkpoint)
        if self.is_fp16 and not self.no_torch_cuda:
            _half_with_fp32_layernorm(self.gpt)
        self.gpt.eval()

        self.views = {primary_view.name: primary_view}
        self._default_view = primary_view
        if self.dual_mode:
            base_view = build_gpt_view(
                "base", base_model_dir, vllm_engine=base_engine,
                normalizer=self.normalizer, share_from=primary_view,
            )
            if self.cuda_gpt_engine is not None:
                base_view.model.gpt = torch.nn.Identity()
                base_view.model.cuda_engine = self.cuda_gpt_engine
                base_view.model.cuda_model_id = 0
            # only the children the base checkpoint actually owns need a device copy;
            # the rest ARE the adapter view's tensors, already moved and halved above,
            # and re-running the fp16 conversion over them would register the LayerNorm
            # casting hooks a second time.
            for child_name in VIEW_PRIVATE_CHILDREN:
                child = getattr(base_view.model, child_name).to(gpt_aux_device)
                if self.is_fp16 and not self.no_torch_cuda:
                    _half_with_fp32_layernorm(child)
            base_view.model.eval()
            self.views["base"] = base_view

        if self.single_engine_lora and self.cuda_gpt_engine is None:
            from vllm.lora.request import LoRARequest
            primary_view.model.lora_request = LoRARequest(
                "adapter", 1, str(self.lora_peft_dir))
            logger.info(f">> [adapter] per-request LoRA attached: {self.lora_peft_dir}")

        # tokenizer/bpe_path stay pointed at the primary view for back-compat; in dual
        # mode that is the adapter (superset) tokenizer, which is what sentence
        # splitting must use.
        self.bpe_path = os.path.join(primary_dir, "bpe.model")
        self.tokenizer = primary_view.tokenizer

        if self.use_cuda_kernel and self.vocoder_engine_mode == "torch":
            # preload the CUDA kernel for BigVGAN
            try:
                # Preload the same loader the s2mel vocoder uses. The sibling
                # indextts.BigVGAN copy is a separate build and shadows the
                # extension name at runtime.
                from indextts.s2mel.modules.bigvgan.alias_free_activation.cuda import load

                anti_alias_activation_cuda = load.load()
                logger.info(f">> Preload custom CUDA kernel for BigVGAN {anti_alias_activation_cuda}")
            except Exception as ex:
                traceback.print_exc()
                logger.info(">> Failed to load custom CUDA kernel for BigVGAN. Falling back to torch.")
                self.use_cuda_kernel = False

        self.extract_features = SeamlessM4TFeatureExtractor.from_pretrained(
            # "facebook/w2v-bert-2.0"
            os.path.join(self.model_dir, "w2v-bert-2.0")
        )
        if self.w2v_engine_mode == "cuda":
            from indextts.s2mel.cuda_w2v_engine import CudaW2vBertEngine
            w2v_max_frames = int(os.environ.get("W2V_CUDA_MAX_FRAMES", "2048"))
            self.cuda_w2v_engine = CudaW2vBertEngine.from_pretrained(
                os.path.join(self.model_dir, "w2v-bert-2.0"),
                stats_pt_path=os.path.join(self.model_dir, self.cfg.w2v_stat),
                num_layers=17,
                max_frames=w2v_max_frames,
            )
            self.semantic_model = None
            self.semantic_mean = None
            self.semantic_std = None
            self.ref_device = "cpu" if (self.cpu_offload_enabled or self.no_torch_cuda) else (ref_device or self.device)
            logger.info(
                f">> CudaW2vBertEngine ready (17L G128-INT8, zero PyTorch CUDA, "
                f"VRAM={self.cuda_w2v_engine.vram_bytes / (1024*1024):.1f} MiB)"
            )
        else:
            self.semantic_model, self.semantic_mean, self.semantic_std = build_semantic_model(
                os.path.join(self.model_dir, self.cfg.w2v_stat),
                os.path.join(self.model_dir, "w2v-bert-2.0")
            )
            if self.w2v_engine_mode == "cpu" or self.cpu_offload_enabled or self.no_torch_cuda:
                from indextts.utils.cpu_offload import truncate_w2v_bert_17l
                self.ref_device = "cpu"
                self.semantic_model = truncate_w2v_bert_17l(
                    self.semantic_model, use_int8=self.cpu_offload_int8
                )
                self.semantic_mean = self.semantic_mean.to("cpu", dtype=torch.float32)
                self.semantic_std = self.semantic_std.to("cpu", dtype=torch.float32)
                logger.info(
                    f">> semantic_model offloaded to CPU (17L truncated, int8={self.cpu_offload_int8}, 0 MiB VRAM)"
                )
            else:
                self.ref_device = ref_device or self.device
                self.semantic_model = self.semantic_model.to(self.ref_device)
                if self.is_fp16:
                    _half_with_fp32_layernorm(self.semantic_model)
                self.semantic_model.eval()
                self.semantic_mean = self.semantic_mean.to(self.ref_device)
                self.semantic_std = self.semantic_std.to(self.ref_device)

        semantic_code_ckpt = os.path.join(self.model_dir, "semantic_codec/model.safetensors")
        campplus_ckpt_path = os.path.join(self.model_dir, "campplus/campplus_cn_common.bin")
        if self.ref_aux_engine_mode == "cuda":
            from indextts.s2mel.cuda_ref_aux_engine import CudaRefAuxEngine
            self.cuda_ref_aux_engine = CudaRefAuxEngine.from_pretrained(
                semantic_code_ckpt,
                campplus_ckpt_path,
                max_sem_frames=int(os.environ.get("REF_AUX_MAX_SEM_FRAMES", "2048")),
                max_fbank_frames=int(os.environ.get("REF_AUX_MAX_FBANK_FRAMES", "4096")),
            )
            self.semantic_codec = None
            logger.info(
                f">> CudaRefAuxEngine ready (RepCodec 12L+FVQ + CAMPPlus DTDNN, zero PyTorch CUDA, "
                f"VRAM={self.cuda_ref_aux_engine.vram_bytes / (1024*1024):.1f} MiB)"
            )
        else:
            semantic_codec = build_semantic_codec(self.cfg.semantic_codec)
            safetensors.torch.load_model(semantic_codec, semantic_code_ckpt)
            if self.ref_aux_engine_mode == "cpu" or self.cpu_offload_enabled or self.no_torch_cuda:
                from indextts.utils.cpu_offload import strip_semantic_codec_decoder
                self.semantic_codec = strip_semantic_codec_decoder(semantic_codec)
                logger.info(
                    f">> semantic_codec offloaded to CPU (dead decoder stripped, 0 MiB VRAM): {semantic_code_ckpt}"
                )
            else:
                self.semantic_codec = semantic_codec.to(self.device)
                if self.is_fp16:
                    _half_with_fp32_layernorm(self.semantic_codec)
                self.semantic_codec.eval()
                logger.info('>> semantic_codec weights restored from: {}'.format(semantic_code_ckpt))

        s2mel_path = os.path.join(self.model_dir, self.cfg.s2mel_checkpoint)
        self._s2mel_bf16 = False
        if self.s2mel_engine_mode == "cuda":
            from indextts.s2mel.cuda_s2mel_engine import CudaS2MelEngine
            s2mel_max_frames = int(os.environ.get("S2MEL_CUDA_MAX_FRAMES", "4096"))
            use_graphs = os.environ.get("S2MEL_CUDA_GRAPHS", "1").strip().lower() not in ("0", "false", "off")
            if self.s2mel_mode == "warm4nfe":
                warm_ckpt = os.environ.get("S2MEL_WARM_CKPT", "").strip()
                if not warm_ckpt or not os.path.isfile(warm_ckpt):
                    raise FileNotFoundError(
                        f"S2MEL_MODE=warm4nfe requires S2MEL_WARM_CKPT pointing to best.pt (got {warm_ckpt!r})"
                    )
                self.cuda_s2mel_engine = CudaS2MelEngine.from_warm_4nfe_checkpoint(
                    warm_ckpt_pt=warm_ckpt,
                    base_s2mel_pth=s2mel_path,
                    semantic_codec_safetensors=semantic_code_ckpt,
                    max_total_frames=s2mel_max_frames,
                    enable_cfg=False,
                    enable_cuda_graphs=use_graphs,
                )
            else:
                self.cuda_s2mel_engine = CudaS2MelEngine.from_prod_checkpoint(
                    s2mel_pth=s2mel_path,
                    semantic_codec_safetensors=semantic_code_ckpt,
                    max_total_frames=s2mel_max_frames,
                    enable_cfg=True,
                    enable_cuda_graphs=use_graphs,
                )
            self.s2mel = None
            logger.info(
                f">> CudaS2MelEngine ready (mode={self.s2mel_mode}, has_gpt_layer={self.cuda_s2mel_engine.has_gpt_layer}, "
                f"enable_cfg={self.cuda_s2mel_engine.enable_cfg}, VRAM={self.cuda_s2mel_engine.vram_bytes / (1024*1024):.1f} MiB)"
            )
        else:
            s2mel = MyModel(self.cfg.s2mel, use_gpt_latent=True)
            s2mel, _, _, _ = load_checkpoint2(
                s2mel,
                None,
                s2mel_path,
                load_only_params=True,
                ignore_modules=[],
                is_distributed=False,
            )
            self.s2mel = s2mel.to(self.device)
            if self.is_fp16:
                _half_with_fp32_layernorm(self.s2mel)
            self._s2mel_bf16 = os.environ.get("S2MEL_BF16") == "1" and not self.is_fp16
            if self._s2mel_bf16:
                # Force FP32 Tensor Core accumulation so BF16 hits the full-rate bf16/f32 path without reduced-precision drift.
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
                self.s2mel.models['cfm'] = self.s2mel.models['cfm'].to(torch.bfloat16)
                est = self.s2mel.models['cfm'].estimator
                for te_name in ("t_embedder", "t_embedder2"):
                    te = getattr(est, te_name, None)
                    if te is not None and hasattr(te, "freqs"):
                        te.freqs = te.freqs.float()
                logger.info(">> s2mel CFM enabled in BF16->FP32 (S2MEL_BF16=1; BigVGAN/conformer/semantic_codec remain FP32/TF32)")
            # real upper bound is prompt_condition + 1.72 * codes ≈ 2.4k positions at the
            # 120-token sentence cap; 8192 wasted a few hundred MB of preallocated cache
            self.s2mel.models['cfm'].estimator.setup_caches(max_batch_size=1, max_seq_length=4096)
            if os.environ.get("S2MEL_OPT") == "1":
                removed = self.s2mel.models['cfm'].enable_fast_path()
                logger.info(f">> s2mel fast path enabled (S2MEL_OPT=1, removed {removed} weight_norms)")
            if os.environ.get("S2MEL_COMPILE") == "1":
                self.s2mel.models['cfm'].enable_torch_compile()
                logger.info(">> s2mel estimator compiled (S2MEL_COMPILE=1)")
            self.s2mel.eval()
            logger.info(f">> s2mel weights restored from: {s2mel_path}")

        # load campplus_model (skipped when CudaRefAuxEngine already owns it on GPU)
        if self.cuda_ref_aux_engine is not None:
            self.campplus_model = None
        else:
            campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
            campplus_model.load_state_dict(torch.load(campplus_ckpt_path, map_location="cpu"))
            self.campplus_model = campplus_model.to(self.ref_device)
            if self.is_fp16 and self.ref_device != "cpu":
                _half_with_fp32_layernorm(self.campplus_model)
            self.campplus_model.eval()
            logger.info(f">> campplus_model weights restored from: {campplus_ckpt_path} ({self.ref_device})")

        bigvgan_name = self.cfg.vocoder.name
        bigvgan_dir = os.path.join(self.model_dir, "bigvgan")
        if self.vocoder_engine_mode == "cuda":
            from indextts.s2mel.cuda_bigvgan_engine import CudaBigVGANEngine
            bigvgan_max_frames = int(os.environ.get("BIGVGAN_CUDA_MAX_FRAMES", "1024"))
            self.cuda_bigvgan_engine = CudaBigVGANEngine.from_pretrained(
                bigvgan_dir, max_mel_frames=bigvgan_max_frames
            )
            self.bigvgan = None
            logger.info(
                f">> CudaBigVGANEngine ready ({bigvgan_name}, "
                f"VRAM={self.cuda_bigvgan_engine.vram_bytes / (1024*1024):.1f} MiB)"
            )
        else:
            self.bigvgan = bigvgan.BigVGAN.from_pretrained(
                bigvgan_dir,
                use_cuda_kernel=os.environ.get("BIGVGAN_CUDA_KERNEL") == "1",
            )
            self.bigvgan = self.bigvgan.to(self.device)
            self.bigvgan.remove_weight_norm()
            if self.is_fp16:
                _half_with_fp32_layernorm(self.bigvgan)
            self.bigvgan.eval()
            logger.info(f">> bigvgan weights restored from: {bigvgan_name}")

        emo_matrix = torch.load(os.path.join(self.model_dir, self.cfg.emo_matrix), map_location="cpu")
        self.emo_matrix = emo_matrix.to(self.device)
        self.emo_num = list(self.cfg.emo_num)

        spk_matrix = torch.load(os.path.join(self.model_dir, self.cfg.spk_matrix), map_location="cpu")
        self.spk_matrix = spk_matrix.to(self.device)

        self.emo_matrix = torch.split(self.emo_matrix, self.emo_num)
        self.spk_matrix = torch.split(self.spk_matrix, self.emo_num)

        mel_fn_args = {
            "n_fft": self.cfg.s2mel['preprocess_params']['spect_params']['n_fft'],
            "win_size": self.cfg.s2mel['preprocess_params']['spect_params']['win_length'],
            "hop_size": self.cfg.s2mel['preprocess_params']['spect_params']['hop_length'],
            "num_mels": self.cfg.s2mel['preprocess_params']['spect_params']['n_mels'],
            "sampling_rate": self.cfg.s2mel["preprocess_params"]["sr"],
            "fmin": self.cfg.s2mel['preprocess_params']['spect_params'].get('fmin', 0),
            "fmax": None if self.cfg.s2mel['preprocess_params']['spect_params'].get('fmax', "None") == "None" else 8000,
            "center": False
        }
        self.mel_fn = lambda x: mel_spectrogram(x, **mel_fn_args)

        # LRU cache of everything derived from a reference wav (w2v-bert embedding,
        # s2mel prompt condition, campplus style, GPT conditioning latent). All of it
        # is a pure function of the audio file, so it only needs to be computed once
        # per speaker instead of on every request.
        self._ref_cache = OrderedDict()
        self._ref_cache_size = ref_cache_size

        # the synchronous GPU sections (sentence tail, reference computation) run
        # here instead of on the event loop, which otherwise freezes every
        # concurrent request's stream for the duration of an s2mel/vocoder pass
        self._mel_executor = ThreadPoolExecutor(max_workers=max(1, mel_workers), thread_name_prefix="mel")

        # Optional code-domain CTC aligner (indextts/utils/code_aligner.py, STATE §16): word
        # timings from the GPT's semantic codes, on CPU, emitted as segment["words"] in the
        # StyleTTS2 shape ({"word","start","end"}, absolute seconds) so the API can skip the
        # external audio aligner. Runs concurrently with s2mel/vocoder of the same sentence.
        self.code_aligner = None
        if code_aligner_path:
            from indextts.utils.code_aligner import CodeAligner
            if code_aligner_threads:
                # process-wide intra-op thread count; the knee on serv2's EPYC 7K62 is 8
                # (p50 70 ms / p99 208 ms per sentence, STATE §16-K), 16+ buys ~15% more
                torch.set_num_threads(int(code_aligner_threads))
            self.code_aligner = CodeAligner(code_aligner_path, "cpu")
            if self.cpu_offload_enabled and self.cpu_offload_int8:
                from indextts.utils.cpu_offload import quantize_guard_or_aligner_cpu
                quantize_guard_or_aligner_cpu(self.code_aligner, use_int8=True)
            self._align_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="align")
            logger.info(
                f">> code aligner loaded from: {code_aligner_path} "
                f"(CPU, int8={self.cpu_offload_enabled and self.cpu_offload_int8}, {torch.get_num_threads()} threads)"
            )

        self.phoneme_guard = None
        if phoneme_guard_path:
            from indextts.utils.phoneme_guard import CodePhonemeGuard
            if self.cpu_offload_enabled or self.no_torch_cuda:
                guard_dev = "cpu"
            else:
                guard_dev = phoneme_guard_device or (self.device if torch.cuda.is_available() else "cpu")
            self.phoneme_guard = CodePhonemeGuard(phoneme_guard_path, guard_dev)
            if (self.cpu_offload_enabled or self.no_torch_cuda) and self.cpu_offload_int8:
                from indextts.utils.cpu_offload import quantize_guard_or_aligner_cpu
                quantize_guard_or_aligner_cpu(self.phoneme_guard, use_int8=True)
            self._guard_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="guard")
            logger.info(
                f">> phoneme guard loaded from: {phoneme_guard_path} "
                f"({guard_dev}, int8={(self.cpu_offload_enabled or self.no_torch_cuda) and self.cpu_offload_int8})"
            )
        self._ref_inflight = {}

    def view_for_lang(self, lang):
        """Map a decided language to the view that must synthesize it."""
        if not self.dual_mode:
            return self._default_view
        return self.views[self._route(lang)]

    def engine_status(self):
        """Per-engine health, for /health."""
        status = {}
        if self.cuda_gpt_engine is not None:
            running = self.cuda_gpt_engine._handle is not None
            vram_mib = round(self.cuda_gpt_engine.vram_bytes / (1024 * 1024), 1)
            for name, view in self.views.items():
                status[name] = {
                    "running": running,
                    "errored": False,
                    "backend": "cuda",
                    "vram_mib": vram_mib,
                    "model_dir": view.model_dir,
                    "vocab_size": view.tokenizer.vocab_size,
                    "lang_tags": len(view.lang_tag_map),
                    "accent_vectors": len(view.accent_vectors),
                    "accent_emo_vectors": len(view.accent_emo_vectors),
                }
        else:
            for name, view in self.views.items():
                engine = view.model.llm
                try:
                    status[name] = {"running": bool(engine.is_running), "errored": bool(engine.errored)}
                except Exception as ex:
                    status[name] = {"running": None, "errored": None, "error": str(ex)}
                status[name]["model_dir"] = view.model_dir
                status[name]["vocab_size"] = view.tokenizer.vocab_size
                status[name]["lang_tags"] = len(view.lang_tag_map)
                status[name]["accent_vectors"] = len(view.accent_vectors)
                status[name]["accent_emo_vectors"] = len(view.accent_emo_vectors)
        if self.qwen_emo is not None:
            engine = self.qwen_emo.model
            try:
                status["qwen_emo"] = {"running": bool(engine.is_running), "errored": bool(engine.errored)}
            except Exception as ex:
                status["qwen_emo"] = {"running": None, "errored": None, "error": str(ex)}
        gpt_vram_mib = round(self.cuda_gpt_engine.vram_bytes / (1024 * 1024), 1) if self.cuda_gpt_engine is not None else 0.0
        s2mel_vram_mib = round(self.cuda_s2mel_engine.vram_bytes / (1024 * 1024), 1) if self.cuda_s2mel_engine is not None else 0.0
        vocoder_vram_mib = round(self.cuda_bigvgan_engine.vram_bytes / (1024 * 1024), 1) if self.cuda_bigvgan_engine is not None else 0.0
        w2v_vram_mib = round(self.cuda_w2v_engine.vram_bytes / (1024 * 1024), 1) if self.cuda_w2v_engine is not None else 0.0
        conformer_vram_mib = round(self.cuda_conformer_engine.vram_bytes / (1024 * 1024), 1) if self.cuda_conformer_engine is not None else 0.0
        ref_aux_vram_mib = round(self.cuda_ref_aux_engine.vram_bytes / (1024 * 1024), 1) if self.cuda_ref_aux_engine is not None else 0.0
        return {
            "mode": "dual" if self.dual_mode else "single",
            "gpt_engine": self.gpt_engine_mode,
            "gpt_quant": self.cuda_gpt_engine.quant if self.cuda_gpt_engine is not None else None,
            "s2mel_engine": self.s2mel_engine_mode,
            "s2mel_mode": self.s2mel_mode if self.cuda_s2mel_engine is not None else "torch",
            "vocoder_engine": self.vocoder_engine_mode,
            "w2v_engine": self.w2v_engine_mode,
            "conformer_engine": self.conformer_engine_mode,
            "ref_aux_engine": self.ref_aux_engine_mode,
            "cpu_offload": self.cpu_offload_enabled,
            "full_cuda": self.full_cuda,
            "no_torch_cuda": self.no_torch_cuda,
            "vram_mib": {
                "gpt": gpt_vram_mib,
                "s2mel": s2mel_vram_mib,
                "vocoder": vocoder_vram_mib,
                "w2v": w2v_vram_mib,
                "conformer": conformer_vram_mib,
                "ref_aux": ref_aux_vram_mib,
                "total_engines": round(
                    gpt_vram_mib + s2mel_vram_mib + vocoder_vram_mib
                    + w2v_vram_mib + conformer_vram_mib + ref_aux_vram_mib, 1
                ),
            },
            "phoneme_guard": self.phoneme_guard is not None,
            "engines": status,
        }

    def shutdown(self):
        """Stop every EngineCore subprocess or in-process CUDA engine."""
        if self.cuda_gpt_engine is not None:
            try:
                self.cuda_gpt_engine.shutdown()
                logger.info(">> shut down CudaGptEngine")
            except Exception:
                logger.exception(">> failed to shut down CudaGptEngine")
        if self.cuda_s2mel_engine is not None:
            try:
                self.cuda_s2mel_engine.close()
                logger.info(">> shut down CudaS2MelEngine")
            except Exception:
                logger.exception(">> failed to shut down CudaS2MelEngine")
        if self.cuda_bigvgan_engine is not None:
            try:
                self.cuda_bigvgan_engine.close()
                logger.info(">> shut down CudaBigVGANEngine")
            except Exception:
                logger.exception(">> failed to shut down CudaBigVGANEngine")
        if self.cuda_w2v_engine is not None:
            try:
                self.cuda_w2v_engine.close()
                logger.info(">> shut down CudaW2vBertEngine")
            except Exception:
                logger.exception(">> failed to shut down CudaW2vBertEngine")
        if self.cuda_conformer_engine is not None:
            try:
                self.cuda_conformer_engine.close()
                logger.info(">> shut down CudaConformerEngine")
            except Exception:
                logger.exception(">> failed to shut down CudaConformerEngine")
        if self.cuda_ref_aux_engine is not None:
            try:
                self.cuda_ref_aux_engine.close()
                logger.info(">> shut down CudaRefAuxEngine")
            except Exception:
                logger.exception(">> failed to shut down CudaRefAuxEngine")
        engines = [(name, view.model.llm) for name, view in self.views.items()]
        if self.qwen_emo is not None:
            engines.append(("qwen_emo", self.qwen_emo.model))
        seen = set()
        for name, engine in engines:
            if engine is None or id(engine) in seen:
                continue
            seen.add(id(engine))
            try:
                engine.shutdown()
                logger.info(f">> shut down {name} engine")
            except Exception:
                logger.exception(f">> failed to shut down {name} engine")
        self._mel_executor.shutdown(wait=False)

    async def _ensure_qwen_emo(self):
        if self.qwen_emo is not None:
            return self.qwen_emo
        if self.qwen_emo_mode == "disabled":
            raise RuntimeError(
                "emo_text mode requested but the Qwen emotion engine is disabled "
                "(qwen_emo_mode='disabled'); pass an explicit emotion vector instead"
            )
        async with self._qwen_emo_lock:
            if self.qwen_emo is None:
                logger.info(">> lazily initializing Qwen emotion engine (first emo-text request)...")
                stt = time.perf_counter()
                self.qwen_emo = QwenEmotion(
                    self._qwen_emo_dir,
                    gpu_memory_utilization=self._qwen_emo_gpu_memory_utilization,
                )
                logger.info(f">> Qwen emotion engine ready in {time.perf_counter() - stt:.1f}s")
        return self.qwen_emo

    @torch.no_grad()
    def get_emb(self, input_features, attention_mask):
        if self.cuda_w2v_engine is not None:
            feat = self.cuda_w2v_engine.get_emb(input_features, attention_mask)
            if self.dtype is not None:
                feat = feat.to(self.dtype)
            return feat
        vq_emb = self.semantic_model(
            input_features=input_features,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        feat = vq_emb.hidden_states[17]  # (B, T, C)
        feat = (feat - self.semantic_mean) / self.semantic_std
        if self.dtype is not None:
            feat = feat.to(self.dtype)
        return feat

    @staticmethod
    def _ref_cache_key(audio_path):
        st = os.stat(audio_path)
        return (os.path.abspath(audio_path), st.st_mtime_ns, st.st_size)

    @torch.no_grad()
    def _compute_ref(self, audio_path):
        """Compute all conditioning derived from a reference wav (the per-speaker,
        per-request-invariant part of the old infer() preamble)."""
        try:
            import soundfile as sf
            audio_np, sr = sf.read(audio_path, dtype="float32", always_2d=False)
            if audio_np.ndim > 1:
                audio_np = audio_np.mean(axis=1)
        except Exception:
            audio_np, sr = librosa.load(audio_path, sr=None, mono=True)
        audio = torch.from_numpy(np.ascontiguousarray(audio_np, dtype=np.float32)).unsqueeze(0)
        audio_22k = audio if sr == 22050 else torchaudio.transforms.Resample(sr, 22050)(audio)
        audio_16k = audio if sr == 16000 else torchaudio.transforms.Resample(sr, 16000)(audio)

        inputs = self.extract_features(audio_16k, sampling_rate=16000, return_tensors="pt")
        input_features = inputs["input_features"].to(self.ref_device)
        attention_mask = inputs["attention_mask"].to(self.ref_device)
        spk_cond_emb = self.get_emb(input_features, attention_mask).to(self.device)
        spk_cond_emb_gpt = spk_cond_emb.to(self.gpt_device)

        if self.cuda_ref_aux_engine is not None:
            _, S_ref = self.cuda_ref_aux_engine.semantic_quantize(spk_cond_emb)
            S_ref = S_ref.to(self.device)
        else:
            _, S_ref = self.semantic_codec.quantize(spk_cond_emb)
        ref_mel = self.mel_fn(audio_22k.to(self.device).float())
        if self.dtype is not None:
            ref_mel = ref_mel.to(self.dtype)
        ref_target_lengths = torch.LongTensor([ref_mel.size(2)]).to(ref_mel.device)
        feat = torchaudio.compliance.kaldi.fbank(audio_16k.to(self.ref_device),
                                                 num_mel_bins=80,
                                                 dither=0,
                                                 sample_frequency=16000)
        feat = feat - feat.mean(dim=0, keepdim=True)
        if self.dtype is not None:
            feat = feat.to(self.dtype)
        if self.cuda_ref_aux_engine is not None:
            style = self.cuda_ref_aux_engine.campplus_forward(feat.unsqueeze(0)).to(self.device)
        else:
            style = self.campplus_model(feat.unsqueeze(0)).to(self.device)

        if self.cuda_s2mel_engine is not None:
            with self._s2mel_lock:
                prompt_cond_np = self.cuda_s2mel_engine.compute_prompt_cond(
                    S_ref, int(ref_target_lengths.item())
                )
            prompt_condition = torch.from_numpy(prompt_cond_np).unsqueeze(0)
        else:
            prompt_condition = self.s2mel.models['length_regulator'](S_ref,
                                                                     ylens=ref_target_lengths,
                                                                     n_quantizers=3,
                                                                     f0=None)[0]

        # GPT conditioning latent + base emotion vector (pure function of reference wav).
        # Length semantics (shape[-1]) intentionally match the original call sites.
        cond_lengths_gpt = torch.tensor([spk_cond_emb.shape[-1]], device=self.gpt_device)
        if self.cuda_conformer_engine is not None:
            cond_latent = self.cuda_conformer_engine.get_conditioning(
                spk_cond_emb_gpt, cond_lengths=cond_lengths_gpt
            ).to(self.gpt_device)
            emovec = self.cuda_conformer_engine.get_emovec(
                spk_cond_emb_gpt, cond_lengths=cond_lengths_gpt
            ).to(self.gpt_device)
        else:
            cond_latent = self.gpt.get_conditioning(spk_cond_emb_gpt.transpose(1, 2), cond_lengths_gpt)
            emovec = self.gpt.get_emovec(spk_cond_emb_gpt, cond_lengths_gpt)

        return {
            "spk_cond_emb": spk_cond_emb,
            "spk_cond_emb_gpt": spk_cond_emb_gpt,
            "prompt_condition": prompt_condition,
            "ref_mel": ref_mel,
            "style": style,
            "cond_latent": cond_latent,
            "emovec": emovec,
        }

    async def _get_ref(self, audio_path):
        key = self._ref_cache_key(audio_path)
        entry = self._ref_cache.get(key)
        if entry is not None:
            self._ref_cache.move_to_end(key)
            return entry

        # concurrent misses for the same voice compute once; the rest await the
        # same future instead of duplicating ~0.3s of GPU work per request
        fut = self._ref_inflight.get(key)
        if fut is not None:
            return await fut

        stt = time.perf_counter()
        fut = asyncio.get_running_loop().run_in_executor(self._mel_executor, self._compute_ref, audio_path)
        self._ref_inflight[key] = fut
        try:
            entry = await fut
        finally:
            self._ref_inflight.pop(key, None)

        self._ref_cache[key] = entry
        while len(self._ref_cache) > self._ref_cache_size:
            self._ref_cache.popitem(last=False)
        logger.info(f">> reference cache miss for {audio_path} (computed in {time.perf_counter() - stt:.2f}s)")
        return entry

    def insert_interval_silence(self, wavs, sampling_rate=22050, interval_silence=200):
        """
        Insert silences between sentences.
        wavs: List[torch.tensor]
        """

        if not wavs or interval_silence <= 0:
            return wavs

        # get channel_size
        channel_size = wavs[0].size(0)
        # get silence tensor
        sil_dur = int(sampling_rate * interval_silence / 1000.0)
        sil_tensor = torch.zeros(channel_size, sil_dur)

        wavs_list = []
        for i, wav in enumerate(wavs):
            wavs_list.append(wav)
            if i < len(wavs) - 1:
                wavs_list.append(sil_tensor)

        return wavs_list
    
    def _trim_codes(self, codes):
        """[1,T] GPT output (GPU) -> 1-D int32 numpy without the stop token."""
        c = codes[0]
        hit = (c == self.stop_mel_token).nonzero(as_tuple=False)
        if len(hit):
            c = c[: int(hit[0])]
        return c.detach().cpu().numpy().astype("int32")

    def _align_codes(self, codes_np, text, offset_sec):
        """Word timings for one sentence, absolute seconds (offset_sec = sentence start)."""
        words = self.code_aligner.align(codes_np, text)
        return [{"word": w["word"], "start": round(offset_sec + w["start"], 3),
                 "end": round(offset_sec + w["end"], 3), "aligned": w["aligned"]} for w in words]

    def _get_worker_stream(self):
        if not self._use_streams:
            return None
        stream = getattr(self._thread_local, "cuda_stream", None)
        if stream is None:
            stream = torch.cuda.Stream(device=self.device)
            self._thread_local.cuda_stream = stream
        return stream

    def _sentence_to_wav(self, gpt_model, codes, text_tokens, speech_conditioning_latent,
                         spk_cond_emb, emo_cond_emb_gpt, cond_lengths, emo_cond_lengths,
                         emovec, prompt_condition, ref_mel, style, verbose=False):
        """GPU tail of one sentence: GPT forward, s2mel diffusion, BigVGAN.

        gpt_model is the DECIDED VIEW's UnifiedVoice, not self.gpt: this forward runs
        the 24-layer GPT2 body and the text embedding — exactly the modules the LoRA
        changed — so an en/zh sentence must go through the base view here or its
        s2mel latent is adapter-weighted (docs/ROUTING.md §1).

        Returns (wav_cpu, gpt_forward_dt, s2mel_dt, bigvgan_dt).
        """
        worker_stream = self._get_worker_stream()
        if worker_stream is not None:
            # Ensure producer tensors created on the default stream are visible
            worker_stream.wait_stream(torch.cuda.default_stream(self.device))
            ctx = torch.cuda.stream(worker_stream)
        else:
            from contextlib import nullcontext
            ctx = nullcontext()

        with torch.no_grad(), ctx:
            code_lens = []
            for code in codes:
                if self.stop_mel_token not in code:
                    code_len = len(code)
                else:
                    len_ = (code == self.stop_mel_token).nonzero(as_tuple=False)[0] + 1
                    code_len = len_ - 1
                code_lens.append(code_len)
            codes = codes[:, :code_len]
            code_lens = torch.LongTensor(code_lens)
            code_lens = code_lens.to(self.device)
            if verbose:
                print(codes, type(codes))
                print(f"fix codes shape: {codes.shape}, codes type: {codes.dtype}")
                print(f"code len: {code_lens}")

            m_start_time = time.perf_counter()
            if self.cuda_s2mel_engine is not None and not self.cuda_s2mel_engine.has_gpt_layer:
                latent = None
                gpt_forward_dt = 0.0
            else:
                use_speed = torch.zeros(spk_cond_emb.size(0)).to(self.gpt_device).long()
                latent = gpt_model(
                    speech_conditioning_latent,
                    text_tokens,
                    torch.tensor([text_tokens.shape[-1]], device=self.gpt_device),
                    codes,
                    torch.tensor([codes.shape[-1]], device=self.gpt_device),
                    emo_cond_emb_gpt,
                    cond_mel_lengths=cond_lengths,
                    emo_cond_mel_lengths=emo_cond_lengths,
                    emo_vec=emovec,
                    use_speed=use_speed,
                )
                gpt_forward_dt = time.perf_counter() - m_start_time

            if self.cuda_s2mel_engine is not None:
                with self._s2mel_lock:
                    m_start_time = time.perf_counter()
                    default_steps = "4" if self.s2mel_mode == "warm4nfe" else "18"
                    default_cfg = "0.0" if self.s2mel_mode == "warm4nfe" else "0.7"
                    diffusion_steps = int(os.environ.get("S2MEL_STEPS", default_steps))
                    inference_cfg_rate = float(os.environ.get("S2MEL_CFG_RATE", default_cfg))
                    s2mel_seed_env = os.environ.get("S2MEL_SEED")
                    seed = int(s2mel_seed_env) if s2mel_seed_env is not None else random.getrandbits(64)
                    T_gen = max(1, int(code_len * 1.72))

                    if self.cuda_bigvgan_engine is not None:
                        # Zero-copy GPU handoff: s2mel keeps [80, T_gen] FP32 mel on GPU and
                        # BigVGAN-v2 consumes it directly on the same CUDA stream.
                        self.cuda_s2mel_engine.infer(
                            codes=codes[0],
                            prompt_cond=prompt_condition,
                            ref_mel=ref_mel,
                            style=style,
                            gpt_latent=latent,
                            T_gen=T_gen,
                            n_steps=diffusion_steps,
                            cfg_rate=inference_cfg_rate,
                            seed=seed,
                            return_mel=False,
                        )
                        s2mel_dt = time.perf_counter() - m_start_time

                        mel_dev_ptr = self.cuda_s2mel_engine.last_mel_device_ptr
                        mel_frames = self.cuda_s2mel_engine.last_mel_frames
                        m_start_time = time.perf_counter()
                        wav_np = np.empty((mel_frames * 256,), dtype=np.float32)
                        self.cuda_bigvgan_engine.forward_ptr(
                            mel_ptr=mel_dev_ptr,
                            T_mel=mel_frames,
                            wav_ptr=wav_np.ctypes.data,
                            mel_is_device=True,
                            wav_is_device=False,
                            cuda_stream=self.cuda_s2mel_engine.stream_ptr,
                        )
                        bigvgan_dt = time.perf_counter() - m_start_time
                        wav = torch.from_numpy(wav_np).unsqueeze(0)
                    else:
                        mel_np = self.cuda_s2mel_engine.infer(
                            codes=codes[0],
                            prompt_cond=prompt_condition,
                            ref_mel=ref_mel,
                            style=style,
                            gpt_latent=latent,
                            T_gen=T_gen,
                            n_steps=diffusion_steps,
                            cfg_rate=inference_cfg_rate,
                            seed=seed,
                            return_mel=True,
                        )
                        s2mel_dt = time.perf_counter() - m_start_time

                        vc_target = torch.from_numpy(mel_np).unsqueeze(0).to(self.device)
                        m_start_time = time.perf_counter()
                        wav = self.bigvgan(vc_target).squeeze().unsqueeze(0)
                        bigvgan_dt = time.perf_counter() - m_start_time
                        wav = wav.squeeze(1)

                    wav = torch.clamp(32767.0 * wav, -32767.0, 32767.0)
                    if verbose:
                        print(f"wav shape: {wav.shape}", "min:", wav.min(), "max:", wav.max())
                    wav = wav.cpu()
            else:
                latent = latent.to(self.device)
                codes = codes.to(self.device)

                dev_type = self.device.split(":")[0] if isinstance(self.device, str) else self.device.type
                with self._s2mel_lock, torch.amp.autocast(dev_type, enabled=self.dtype is not None, dtype=self.dtype):
                    m_start_time = time.perf_counter()
                    diffusion_steps = int(os.environ.get("S2MEL_STEPS", "25"))
                    inference_cfg_rate = float(os.environ.get("S2MEL_CFG_RATE", "0.7"))
                    latent = self.s2mel.models['gpt_layer'](latent)
                    S_infer = self.semantic_codec.quantizer.vq2emb(codes.unsqueeze(1))
                    S_infer = S_infer.transpose(1, 2)
                    S_infer = S_infer + latent
                    target_lengths = (code_lens * 1.72).long()

                    cond = self.s2mel.models['length_regulator'](S_infer,
                                                                 ylens=target_lengths,
                                                                 n_quantizers=3,
                                                                 f0=None)[0]
                    cat_condition = torch.cat([prompt_condition, cond], dim=1)
                    if self._s2mel_bf16:
                        with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                            vc_target = self.s2mel.models['cfm'].inference(
                                cat_condition,
                                torch.LongTensor([cat_condition.size(1)]).to(cond.device),
                                ref_mel, style, None, diffusion_steps,
                                inference_cfg_rate=inference_cfg_rate,
                            )
                        vc_target = vc_target.float()
                    else:
                        vc_target = self.s2mel.models['cfm'].inference(
                            cat_condition,
                            torch.LongTensor([cat_condition.size(1)]).to(cond.device),
                            ref_mel, style, None, diffusion_steps,
                            inference_cfg_rate=inference_cfg_rate,
                        )
                    vc_target = vc_target[:, :, ref_mel.size(-1):]
                    s2mel_dt = time.perf_counter() - m_start_time

                    m_start_time = time.perf_counter()
                    if self.cuda_bigvgan_engine is not None:
                        wav = self.cuda_bigvgan_engine(vc_target).squeeze().unsqueeze(0)
                    else:
                        wav = self.bigvgan(vc_target).squeeze().unsqueeze(0)
                    bigvgan_dt = time.perf_counter() - m_start_time
                    wav = wav.squeeze(1)

                    wav = torch.clamp(32767 * wav, -32767.0, 32767.0)
                    if verbose:
                        print(f"wav shape: {wav.shape}", "min:", wav.min(), "max:", wav.max())
                    wav = wav.cpu()

        return wav, gpt_forward_dt, s2mel_dt, bigvgan_dt

    def validate_request(self, text, language=None, max_text_tokens_per_sentence=120,
                         max_total_chars=None):
        """Run the input guards (docs/ROUTING.md §5) without touching the GPU, so the
        HTTP layer can answer 400 before it commits to a streaming response. Raises
        ValueError; infer_stream re-checks the same conditions on its own."""
        if text is None or not text.strip():
            raise ValueError("text is empty")
        if max_total_chars and len(text) > max_total_chars:
            raise ValueError(f"text too long: {len(text)} characters (max {max_total_chars})")
        if not self._plan_sentences(text, language, max_text_tokens_per_sentence):
            raise ValueError("no speakable content")

    def _fit_text_budget(self, view, orig_text, token_ids, max_text_tokens_per_sentence, reserve_tokens=0):
        """Cut (text, token_ids) down to pieces the GPT can actually embed.

        Chunk lengths are measured on un-normalized text, but synthesis encodes
        after language-specific normalization, which can multiply the count
        ("_" verbalizes to "underscore" in en: 390 chars -> 1560 tokens). Past
        max_text_tokens the text position embedding gathers past the end of its
        table, and that device-side assert poisons the CUDA context for the rest
        of the process's life — every later request fails while /health still
        answers 200. So the budget is enforced here, not warned about.
        """
        budget = getattr(view.model, "max_text_tokens", None)
        if budget is not None:
            budget = max(1, int(budget) - int(reserve_tokens))
        if not budget or len(token_ids) <= budget:
            return [(orig_text, token_ids)]

        step = max(1, min(int(max_text_tokens_per_sentence), int(budget)))
        logger.warning(
            f">> [{view.name}] chunk encodes to {len(token_ids)} tokens, over the "
            f"{budget}-token GPT budget; re-splitting into {step}-token pieces: {orig_text!r}"
        )
        pieces = []
        for j in range(0, len(token_ids), step):
            frag = token_ids[j:j + step]
            # a token slice has no original substring, so display text degrades to
            # the decoded (normalized) form, as in split_text_with_originals
            pieces.append((view.tokenizer.decode(frag).strip() or orig_text, frag))
        return pieces

    def _plan_sentences(self, text, language, max_text_tokens_per_sentence):
        """Split `text` and decide a language, a view and token ids for every chunk.

        Returns a list of {"text", "language", "view", "token_ids"}. Wordless chunks
        (punctuation/emoji) are NOT dropped — vocalizing them is a product feature —
        they ride the forced/dominant language, else the base view.
        """
        forced = None
        if language is not None:
            forced = language.strip().lower() or None
            if forced == "auto":
                forced = None

        if not self.dual_mode:
            # back-compat: one split over the whole text, no routing, no sanitizing,
            # the split's own tokens — byte-for-byte the pre-routing path
            view = self._default_view
            plans = []
            for orig_text, sent_tokens in self.tokenizer.split_text_with_originals(
                    text, max_text_tokens_per_sentence):
                if forced is None:
                    token_ids = view.tokenizer.convert_tokens_to_ids(sent_tokens)
                else:
                    token_ids = view.tokenizer.encode(orig_text, language=forced, out_type=int)
                if token_ids:
                    for chunk_text, chunk_ids in self._fit_text_budget(
                            view, orig_text, token_ids, max_text_tokens_per_sentence):
                        plans.append({"text": chunk_text, "language": forced, "view": view,
                                      "token_ids": chunk_ids})
            return plans

        # Language is decided on real sentences, before any chunk merging:
        # split_text_with_originals glues short neighbours together, and a merged
        # "Hello there. Привет!" would get ONE routing decision for two languages.
        # Consecutive same-language sentences are re-joined into a block so the
        # splitter can still merge them — just never across a language boundary.
        sentences = self.tokenizer._split_original_sentences(text) or [text]

        # Two passes: sentences with >= 3 alphabetic words are decided first and the
        # first decision becomes the message dominant; shorter fragments then INHERIT
        # it instead of self-detecting. Short fragments are where detection fails in
        # practice — the sentence splitter cuts at abbreviation periods, so an EN
        # message yields name-only shards ("Okonkwo and Dr.") that no detector can
        # place, and one-word shouts ("STOP!") carry no signal at all.
        decisions = [None] * len(sentences)
        dominant = None
        for i, sentence in enumerate(sentences):
            has_non_latin = bool(self._re_non_latin and self._re_non_latin.search(sentence))
            if len(_ALPHA_WORD_RE.findall(sentence)) >= 3 or has_non_latin:
                lang = self.router.decide(sentence, forced=forced, message_dominant=dominant)
                decisions[i] = lang
                if dominant is None and lang is not None:
                    dominant = lang
        for i, sentence in enumerate(sentences):
            if decisions[i] is None:
                decisions[i] = self.router.decide(
                    sentence, forced=forced or dominant, message_dominant=dominant)

        blocks = []
        for sentence, lang in zip(sentences, decisions):
            if lang is None:
                # Wordless input (punctuation/emoji) is a FEATURE in this product —
                # viewers send "?!?!" to make the character vocalize (the webui even has
                # a stress-test button for it). No language → the base view, like any
                # pre-routing request. User decision 2026-07-31: never drop these.
                lang = forced or dominant or "en"
            if dominant is None:
                dominant = lang
            if blocks and blocks[-1][0] == lang:
                blocks[-1][1].append(sentence)
            else:
                blocks.append((lang, [sentence]))

        plans = []
        for lang, sentences in blocks:
            view = self.view_for_lang(lang)
            hint = self._lang_hint(lang)
            # splitting runs on the adapter (superset vocab) tokenizer for every view:
            # it only needs token counts and punctuation pieces
            pairs = self.tokenizer.split_text_with_originals(
                " ".join(sentences), max_text_tokens_per_sentence)
            for orig_text, _sent_tokens in pairs:
                sent_text = self._sanitize(orig_text, lang)
                if not sent_text or not sent_text.strip():
                    logger.info(f">> dropping chunk emptied by sanitize ({lang}): {orig_text!r}")
                    continue
                token_ids = view.tokenizer.encode(sent_text, language=hint, out_type=int)
                if not token_ids:
                    logger.info(f">> dropping chunk with no tokens ({lang}): {orig_text!r}")
                    continue
                if len(token_ids) > max_text_tokens_per_sentence:
                    # chunk lengths were measured on the adapter tokenizer; the base one
                    # can be less compact for the same text.
                    logger.warning(
                        f">> [{view.name}] chunk is {len(token_ids)} tokens, over the "
                        f"{max_text_tokens_per_sentence} split budget: {orig_text!r}"
                    )
                tag_id = view.lang_tag_id(lang) if getattr(self, "use_lang_tag", True) else None
                reserve = 1 if tag_id is not None else 0
                for chunk_text, chunk_ids in self._fit_text_budget(
                        view, orig_text, token_ids, max_text_tokens_per_sentence, reserve_tokens=reserve):
                    if tag_id is not None:
                        chunk_ids = [tag_id] + list(chunk_ids)
                    plans.append({"text": chunk_text, "language": lang, "view": view,
                                  "token_ids": chunk_ids})
        return plans

    async def infer_stream(self, spk_audio_prompt, text,
              emo_audio_prompt=None, emo_alpha=1.0,
              emo_vector=None,
              use_emo_text=False, emo_text=None, use_random=False, interval_silence=200,
              verbose=False, max_text_tokens_per_sentence=120, language=None,
              max_total_chars=None, accent_strength=0.0, accent_weights=None, **generation_kwargs):
        """Async generator yielding one finished sentence chunk at a time:

            (segment, sampling_rate, chunk)

        - segment: {"text", "language", "start", "end"} — positions in the
          concatenated stream; start/end bound the speech itself, excluding the
          inter-sentence silence that is appended to every non-final chunk.
        - chunk: float tensor [1, N] scaled to ±32767; concatenating all
          chunks reproduces exactly what infer() returns.

        language: None/"auto" auto-detects per sentence (dual mode only); a
        two-letter code forces every sentence. In single-engine mode it is only
        used as the text front-end's normalization hint.

        First chunk is ready after one sentence is synthesized, while the
        remaining sentences keep decoding in vLLM concurrently.
        """
        logger.info(">> start inference...")
        start_time = time.perf_counter()

        if text is None or not text.strip():
            raise ValueError("text is empty")
        if max_total_chars and len(text) > max_total_chars:
            raise ValueError(
                f"text too long: {len(text)} characters (max {max_total_chars})"
            )

        if use_emo_text:
            emo_audio_prompt = None
            emo_alpha = 1.0
            # assert emo_audio_prompt is None
            # assert emo_alpha == 1.0
            if emo_text is None:
                emo_text = text
            qwen_emo = await self._ensure_qwen_emo()
            emo_dict, content = await qwen_emo.inference(emo_text)
            # logger.info(emo_dict)
            emo_vector = list(emo_dict.values())

        if emo_vector is not None:
            emo_audio_prompt = None
            emo_alpha = 1.0
            # assert emo_audio_prompt is None
            # assert emo_alpha == 1.0

        if emo_audio_prompt is None:
            emo_audio_prompt = spk_audio_prompt
            emo_alpha = 1.0
            # assert emo_alpha == 1.0

        spk_ref = await self._get_ref(spk_audio_prompt)
        spk_cond_emb = spk_ref["spk_cond_emb"]
        spk_cond_emb_gpt = spk_ref["spk_cond_emb_gpt"]
        prompt_condition = spk_ref["prompt_condition"]
        ref_mel = spk_ref["ref_mel"]
        style = spk_ref["style"]

        if emo_vector is not None:
            weight_vector = torch.tensor(emo_vector).to(self.device)
            if use_random:
                random_index = [random.randint(0, x - 1) for x in self.emo_num]
            else:
                random_index = [find_most_similar_cosine(style, tmp) for tmp in self.spk_matrix]

            emo_matrix = [tmp[index].unsqueeze(0) for index, tmp in zip(random_index, self.emo_matrix)]
            emo_matrix = torch.cat(emo_matrix, 0)
            emovec_mat = weight_vector.unsqueeze(1) * emo_matrix
            emovec_mat = torch.sum(emovec_mat, 0)
            emovec_mat = emovec_mat.unsqueeze(0)

        # the emo reference defaults to the speaker wav, in which case the speaker
        # entry is reused instead of running w2v-bert a second time on the same audio
        emo_ref = spk_ref if emo_audio_prompt == spk_audio_prompt else await self._get_ref(emo_audio_prompt)
        emo_cond_emb = emo_ref["spk_cond_emb"]
        emo_cond_emb_gpt = emo_ref["spk_cond_emb_gpt"]

        # If caller supplied accent_weights without forcing language, route to the strongest
        # weighted adapter language so steering runs on the LoRA adapter view (never base).
        if language is None and accent_weights:
            adapter_view = self.views.get("adapter")
            if adapter_view is not None and adapter_view.accent_vectors:
                best = max(
                    ((k, float(w)) for k, w in accent_weights.items() if float(w) > 0 and k in adapter_view.accent_vectors),
                    key=lambda kv: kv[1],
                    default=None,
                )
                if best is not None:
                    language = best[0]

        sent_plans = self._plan_sentences(text, language, max_text_tokens_per_sentence)
        if not sent_plans:
            raise ValueError("no speakable content")
        if verbose:
            print("sentences count:", len(sent_plans))
            print("max_text_tokens_per_sentence:", max_text_tokens_per_sentence)
            for plan in sent_plans:
                print(f"[{plan['language']}/{plan['view'].name}] {plan['text']}")

        sampling_rate = 22050

        gpt_gen_time = 0
        gpt_forward_time = 0
        s2mel_time = 0
        bigvgan_time = 0

        # request-invariant conditioning, hoisted out of the sentence loop
        # (reuses cached per-reference emovec instead of running Conformer+Perceiver twice/req)
        cond_lengths = torch.tensor([spk_cond_emb.shape[-1]], device=self.gpt_device)
        emo_cond_lengths = torch.tensor([emo_cond_emb.shape[-1]], device=self.gpt_device)
        with torch.no_grad():
            if emo_ref is spk_ref:
                base_emovec = spk_ref["emovec"]
            else:
                base_emovec = spk_ref["emovec"] + emo_alpha * (emo_ref["emovec"] - spk_ref["emovec"])

            emo_mat_gpt = emovec_mat.to(self.gpt_device) if emo_vector is not None else None
            emo_w_sum = float(torch.sum(weight_vector).item()) if emo_vector is not None else None

            sent_emovecs = [
                plan["view"].steer_emovec(
                    base_emovec,
                    plan["language"],
                    accent_strength=accent_strength,
                    accent_weights=accent_weights,
                    emovec_mat=emo_mat_gpt,
                    emo_weight_sum=emo_w_sum,
                )
                for plan in sent_plans
            ]

        # launch every sentence's GPT decode at once — sentences are conditioned
        # only on the reference audio, not on each other, and vLLM batches the
        # concurrent requests. s2mel/vocoder for finished sentences then overlaps
        # with the decodes still in flight.
        sent_text_tokens = [
            torch.tensor(plan["token_ids"], dtype=torch.int32, device=self.gpt_device).unsqueeze(0)
            for plan in sent_plans
        ]

        # each view's UnifiedVoice carries its own vLLM engine and sampling params,
        # so dispatching on the view is all the routing the decode needs
        gen_tasks = [
            asyncio.create_task(plan["view"].model.inference_speech(
                spk_cond_emb_gpt,
                text_tokens,
                emo_cond_emb_gpt,
                cond_lengths=cond_lengths,
                emo_cond_lengths=emo_cond_lengths,
                emo_vec=plan_emovec,
                speech_conditioning_latent=plan["view"].steer_cond_latent(
                    spk_ref["cond_latent"],
                    plan["language"],
                    accent_strength=accent_strength,
                    accent_weights=accent_weights,
                ),
            ))
            for plan, text_tokens, plan_emovec in zip(sent_plans, sent_text_tokens, sent_emovecs)
        ]

        sil_samples = int(sampling_rate * interval_silence / 1000.0) if interval_silence > 0 else 0
        sil_tensor = torch.zeros(1, sil_samples)
        cursor = 0
        total_audio_samples = 0
        loop = asyncio.get_running_loop()

        async def _finish_sentence(plan, text_tokens, plan_emovec, gen_task):
            m_start_time = time.perf_counter()
            codes, speech_conditioning_latent = await gen_task
            gen_dt = time.perf_counter() - m_start_time

            align_fut = None
            guard_fut = None
            codes_np = None
            if self.code_aligner is not None or self.phoneme_guard is not None:
                codes_np = self._trim_codes(codes)
            if self.code_aligner is not None:
                align_fut = loop.run_in_executor(
                    self._align_executor, self.code_aligner.align, codes_np, plan["text"])
            if self.phoneme_guard is not None:
                guard_fut = loop.run_in_executor(
                    self._guard_executor, self.phoneme_guard.check, codes_np)

            wav, fwd_dt, mel_dt, voc_dt = await loop.run_in_executor(
                self._mel_executor,
                self._sentence_to_wav,
                plan["view"].model,
                codes, text_tokens, speech_conditioning_latent,
                spk_cond_emb, emo_cond_emb_gpt, cond_lengths, emo_cond_lengths,
                plan_emovec, prompt_condition, ref_mel, style, verbose,
            )
            raw_words = None
            if align_fut is not None:
                try:
                    raw_words = await align_fut
                except Exception as ex:  # never fail synthesis over timings
                    logger.warning(f">> code aligner failed on {plan['text']!r}: {ex}")
            censored_spans = []
            if guard_fut is not None:
                censored_spans = await guard_fut
                if censored_spans:
                    from indextts.utils.phoneme_guard import bleep_tensor
                    wav = bleep_tensor(wav, sampling_rate, censored_spans)
                    logger.info(
                        f">> phoneme guard censored {len(censored_spans)} span(s) in "
                        f"[{plan['language']}] {plan['text']!r}: {censored_spans}"
                    )
            return wav, raw_words, codes_np, censored_spans, gen_dt, fwd_dt, mel_dt, voc_dt

        # Pipeline sentence tails concurrently while still yielding strictly in sentence order
        sent_tasks = [
            asyncio.create_task(_finish_sentence(plan, text_tokens, plan_emovec, gen_task))
            for plan, text_tokens, plan_emovec, gen_task in zip(sent_plans, sent_text_tokens, sent_emovecs, gen_tasks)
        ]

        try:
            for sent_idx, (plan, sent_task) in enumerate(zip(sent_plans, sent_tasks)):
                wav, raw_words, codes_np, censored_spans, gen_dt, fwd_dt, mel_dt, voc_dt = await sent_task
                gpt_gen_time += gen_dt
                gpt_forward_time += fwd_dt
                s2mel_time += mel_dt
                bigvgan_time += voc_dt

                n = wav.shape[-1]
                offset_sec = cursor / sampling_rate
                segment = {
                    "text": plan["text"],
                    "language": plan["language"],
                    "start": round(offset_sec, 3),
                    "end": round((cursor + n) / sampling_rate, 3),
                }
                shifted_spans = [
                    {
                        **sp,
                        "start": round(offset_sec + sp["start"], 3),
                        "end": round(offset_sec + sp["end"], 3),
                    }
                    for sp in censored_spans
                ]
                if shifted_spans:
                    segment["censored_spans"] = shifted_spans
                if raw_words is not None:
                    words_out = [
                        {"word": w["word"], "start": round(offset_sec + w["start"], 3),
                         "end": round(offset_sec + w["end"], 3), "aligned": w["aligned"]}
                        for w in raw_words
                    ]
                    if shifted_spans:
                        from indextts.utils.phoneme_guard import mark_censored_words
                        mark_censored_words(words_out, shifted_spans)
                    segment["words"] = words_out
                    # private: lets infer() re-align the whole text when the sentence split
                    # broke a whitespace word; stripped before any response is built
                    segment["_codes"] = codes_np
                elif codes_np is not None:
                    segment["_codes"] = codes_np
                is_last = sent_idx == len(sent_tasks) - 1
                chunk = wav if (is_last or sil_samples == 0) else torch.cat([wav, sil_tensor], dim=1)
                cursor += chunk.shape[-1]
                total_audio_samples += chunk.shape[-1]

                yield segment, sampling_rate, chunk
        except BaseException:
            # also covers GeneratorExit when the consumer disconnects mid-stream:
            # abort the decodes still running in vLLM
            for task in sent_tasks:
                task.cancel()
            for task in gen_tasks:
                task.cancel()
            raise
        end_time = time.perf_counter()

        wav_length = total_audio_samples / sampling_rate
        logger.info(f">> gpt_gen_time: {gpt_gen_time:.2f} seconds")
        logger.info(f">> gpt_forward_time: {gpt_forward_time:.2f} seconds")
        logger.info(f">> s2mel_time: {s2mel_time:.2f} seconds")
        logger.info(f">> bigvgan_time: {bigvgan_time:.2f} seconds")
        logger.info(f">> Total inference time: {end_time - start_time:.2f} seconds")
        logger.info(f">> Generated audio length: {wav_length:.2f} seconds")
        logger.info(f">> RTF: {(end_time - start_time) / wav_length:.4f}")

    def _finalize_words(self, text, segments, sampling_rate):
        """Batch mode: if the per-sentence words do not reproduce the message's whitespace
        words (the splitter cut inside an over-long token), align the WHOLE text over the
        concatenated codes and map frames back through the per-sentence offsets — the same
        fallback the API performs with the audio aligner. Also strips the private codes."""
        codes = [seg.pop("_codes", None) for seg in segments]
        if self.code_aligner is None or not segments or any(c is None for c in codes):
            return
        if not all("words" in seg for seg in segments):
            return
        if [w for seg in segments for w in seg["text"].split()] == text.split():
            return
        import numpy as np
        bounds = np.cumsum([0] + [len(c) for c in codes])

        def to_t(sec):
            f = int(round(sec / 0.02))
            i = max(0, min(int(np.searchsorted(bounds, f, side="right") - 1), len(codes) - 1))
            return round(segments[i]["start"] + (f - bounds[i]) * 0.02, 3)

        try:
            words = self.code_aligner.align(np.concatenate(codes), text)
        except Exception as ex:
            logger.warning(f">> whole-text code alignment failed: {ex}")
            return
        for seg in segments:
            seg.pop("words", None)
        # hang every word on the first segment; the API flattens segments anyway
        words_out = [{"word": w["word"], "start": to_t(w["start"]), "end": to_t(w["end"]),
                      "aligned": w["aligned"]} for w in words]
        all_censored = [sp for seg in segments for sp in seg.get("censored_spans", [])]
        if all_censored:
            from indextts.utils.phoneme_guard import mark_censored_words
            mark_censored_words(words_out, all_censored)
        segments[0]["words"] = words_out
        segments[0]["words_cover_whole_text"] = True

    async def infer(self, spk_audio_prompt, text, output_path,
              emo_audio_prompt=None, emo_alpha=1.0,
              emo_vector=None,
              use_emo_text=False, emo_text=None, use_random=False, interval_silence=200,
              verbose=False, max_text_tokens_per_sentence=120, language=None,
              max_total_chars=None, return_segments=False,
              accent_strength=0.0, accent_weights=None, **generation_kwargs):
        wavs = []
        segments = []
        sampling_rate = 22050

        async for segment, sampling_rate, chunk in self.infer_stream(
            spk_audio_prompt, text,
            emo_audio_prompt=emo_audio_prompt, emo_alpha=emo_alpha,
            emo_vector=emo_vector,
            use_emo_text=use_emo_text, emo_text=emo_text, use_random=use_random,
            interval_silence=interval_silence,
            verbose=verbose, max_text_tokens_per_sentence=max_text_tokens_per_sentence,
            language=language, max_total_chars=max_total_chars,
            accent_strength=accent_strength, accent_weights=accent_weights,
            **generation_kwargs,
        ):
            segments.append(segment)
            wavs.append(chunk)

        wav = torch.cat(wavs, dim=1)
        self._finalize_words(text, segments, sampling_rate)

        # save audio
        wav = wav.cpu()  # to cpu
        if output_path:
            # 直接保存音频到指定路径中
            if os.path.isfile(output_path):
                os.remove(output_path)
                logger.info(f">> remove old wav file: {output_path}")
            if os.path.dirname(output_path) != "":
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
            torchaudio.save(output_path, wav.type(torch.int16), sampling_rate)
            logger.info(f">> wav file saved to: {output_path}")
            return output_path
        else:
            # 返回以符合Gradio的格式要求
            wav_data = wav.type(torch.int16)
            wav_data = wav_data.numpy().T
            if return_segments:
                return (sampling_rate, wav_data, segments)
            return (sampling_rate, wav_data)


def find_most_similar_cosine(query_vector, matrix):
    query_vector = query_vector.float()
    matrix = matrix.float()

    similarities = F.cosine_similarity(query_vector, matrix, dim=1)
    most_similar_index = torch.argmax(similarities)
    return most_similar_index

class QwenEmotion:
    def __init__(self, model_dir, gpu_memory_utilization=0.1, device_id=None):
        self.model_dir = model_dir
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)

        env_backup = os.environ.get("CUDA_VISIBLE_DEVICES")
        if device_id is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)

        engine_args = AsyncEngineArgs(
            model=model_dir,
            tensor_parallel_size=1,
            dtype="auto",
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=2048,
        )
        self.model = AsyncLLM.from_engine_args(engine_args)

        if device_id is not None:
            if env_backup is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = env_backup
            else:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)

        self.prompt = "文本情感分类"
        self.convert_dict = {
            "愤怒": "angry",
            "高兴": "happy",
            "恐惧": "fear",
            "反感": "hate",
            "悲伤": "sad",
            "低落": "low",
            "惊讶": "surprise",
            "自然": "neutral",
        }
        self.backup_dict = {"happy": 0, "angry": 0, "sad": 0, "fear": 0, "hate": 0, "low": 0, "surprise": 0,
                            "neutral": 1.0}
        self.max_score = 1.2
        self.min_score = 0.0

    def convert(self, content):
        content = content.replace("\n", " ")
        content = content.replace(" ", "")
        content = content.replace("{", "")
        content = content.replace("}", "")
        content = content.replace('"', "")
        parts = content.strip().split(',')
        # print(parts)
        parts_dict = {}
        desired_order = ["高兴", "愤怒", "悲伤", "恐惧", "反感", "低落", "惊讶", "自然"]
        for part in parts:
            key_value = part.strip().split(':')
            if len(key_value) == 2:
                parts_dict[key_value[0].strip()] = part
        # 按照期望顺序重新排列
        ordered_parts = [parts_dict[key] for key in desired_order if key in parts_dict]
        parts = ordered_parts
        if len(parts) != len(self.convert_dict):
            return self.backup_dict

        emotion_dict = {}
        for part in parts:
            key_value = part.strip().split(':')
            if len(key_value) == 2:
                try:
                    key = self.convert_dict[key_value[0].strip()]
                    value = float(key_value[1].strip())
                    value = max(self.min_score, min(self.max_score, value))
                    emotion_dict[key] = value
                except Exception:
                    continue

        for key in self.backup_dict:
            if key not in emotion_dict:
                emotion_dict[key] = 0.0

        if sum(emotion_dict.values()) <= 0:
            return self.backup_dict

        return emotion_dict

    async def inference(self, text_input):
        messages = [
            {"role": "system", "content": f"{self.prompt}"},
            {"role": "user", "content": f"{text_input}"}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        model_inputs = self.tokenizer(text)["input_ids"]
        # model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        # conduct text completion
        # generated_ids = self.model.generate(
        #     **model_inputs,
        #     max_new_tokens=32768,
        #     pad_token_id=self.tokenizer.eos_token_id
        # )
        # output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

        
        sampling_params = SamplingParams(
            max_tokens=2048,  # 32768
        )
        tokens_prompt = TokensPrompt(prompt_token_ids=model_inputs)
        output_generator = self.model.generate(tokens_prompt, sampling_params=sampling_params, request_id=uuid.uuid4().hex)
        async for output in output_generator:
            pass
        output_ids = output.outputs[0].token_ids[:-2]

        # parsing thinking content
        try:
            # rindex finding 151668 (</think>)
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
        emotion_dict = self.convert(content)
        return emotion_dict, content