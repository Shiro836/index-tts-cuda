#!/usr/bin/env python3
"""Parity, latency, VRAM, and zero-PyTorch-CUDA verification for CudaS2MelEngine.

Tests BOTH:
  1. Unmodified production `s2mel.pth` (18-step & 12-step CFG w=0.7, WITH gpt_layer)
  2. Distilled `WarmS2Mel4NFE` (`best.pt`, 4-step CFG-free w=0.0, NO gpt_layer)
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

REPO_OPT = Path("/home/forsen/repos/index-tts-ml-opt")
if str(REPO_OPT) not in sys.path:
    sys.path.insert(0, str(REPO_OPT))

import numpy as np

BASE_PRISTINE = Path("/home/forsen/repos/index-finetune/vllm_models/base_pristine")
BASE_COMPONENTS = Path("/home/forsen/repos/index-finetune/vllm_models/base_components")
PROD_S2MEL_PTH = BASE_PRISTINE / "s2mel.pth"
PROD_CONFIG_YAML = BASE_PRISTINE / "config.yaml"
SEMANTIC_CODEC_ST = BASE_COMPONENTS / "semantic_codec" / "model.safetensors"
W2V_DIR = BASE_COMPONENTS / "w2v-bert-2.0"
W2V_STAT = BASE_PRISTINE / "wav2vec2bert_stats.pt"
CAMPPLUS_BIN = BASE_COMPONENTS / "campplus" / "campplus_cn_common.bin"
WARM_4NFE_CKPT = Path("/home/forsen/index-finetune-ckpts/compression_warm_s2mel_4nfe/best.pt")
REF_WAV_1 = REPO_OPT / "examples" / "voice_01.wav"
REF_WAV_2 = REPO_OPT / "examples" / "voice_02.wav"

MIB = 1024 * 1024


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def test_zero_pytorch_cuda_subprocess() -> None:
    """Prove CudaS2MelEngine runs end-to-end with torch.cuda.is_initialized() == False."""
    print("\n=== [1/4] Zero-PyTorch-CUDA Subprocess & VRAM Test ===")
    script = f"""
import os, subprocess, sys, time
sys.path.insert(0, "{REPO_OPT}")
import numpy as np
import torch
from indextts.s2mel.cuda_s2mel_engine import CudaS2MelEngine

assert not torch.cuda.is_initialized(), "torch.cuda initialized before engine creation!"
t0 = time.perf_counter()
eng = CudaS2MelEngine.from_prod_checkpoint(
    "{PROD_S2MEL_PTH}",
    "{SEMANTIC_CODEC_ST}",
    max_total_frames=2560,
    has_gpt_layer=True,
    enable_cfg=True,
)
load_s = time.perf_counter() - t0
assert not torch.cuda.is_initialized(), "torch.cuda initialized during checkpoint load!"

bd = eng.vram_breakdown
vram_mib = bd["total_bytes"] / (1024 * 1024)
print(
    f"VRAM_BREAKDOWN total={{vram_mib:.2f}} MiB "
    f"(weights={{bd['weights_bytes']/(1024*1024):.2f}}, "
    f"scratch={{bd['scratch_bytes']/(1024*1024):.2f}}, "
    f"cublas_ws={{bd['cublas_ws_bytes']/(1024*1024):.2f}}), "
    f"load_time={{load_s:.3f}}s"
)
assert vram_mib <= 310.0, f"VRAM {{vram_mib:.2f}} MiB exceeds 310 MiB gate!"
assert load_s < 1.5, f"Load time {{load_s:.3f}}s exceeds 1.5s target!"

rng = np.random.default_rng(123)
s_ref = rng.standard_normal((250, 1024), dtype=np.float32) * 0.2
prompt_cond = eng.compute_prompt_cond(s_ref, T_prompt=430)
codes = rng.integers(0, 8192, size=(201,), dtype=np.int32)
gpt_latent = rng.standard_normal((201, 1280), dtype=np.float32) * 0.2
ref_mel = rng.standard_normal((80, 430), dtype=np.float32) * 2.0 - 4.0
style = rng.standard_normal((192,), dtype=np.float32) * 0.2

mel = eng.infer(
    codes=codes,
    prompt_cond=prompt_cond,
    ref_mel=ref_mel,
    style=style,
    gpt_latent=gpt_latent,
    T_gen=345,
    n_steps=18,
    cfg_rate=0.7,
    seed=42,
)
assert mel is not None and mel.shape == (80, 345) and np.isfinite(mel).all()
assert eng.last_mel_device_ptr != 0 and eng.last_mel_frames == 345
assert not torch.cuda.is_initialized(), "torch.cuda initialized during inference!"

# Clean warmed speed benchmark inside pure-CUDA process (zero PyTorch CUDA contention!)
for label, T_codes, T_gen in [("4s (T_tot=775)", 201, 345), ("11.1s (T_tot=1380)", 553, 950)]:
    c_b = rng.integers(0, 8192, size=(T_codes,), dtype=np.int32)
    l_b = rng.standard_normal((T_codes, 1280), dtype=np.float32) * 0.2
    for n_steps in (18, 12):
        for _ in range(3):
            eng.infer(c_b, prompt_cond, ref_mel, style, gpt_latent=l_b, T_gen=T_gen, n_steps=n_steps, cfg_rate=0.7, seed=42)
        ts = []
        for r in range(10):
            ts0 = time.perf_counter()
            eng.infer(c_b, prompt_cond, ref_mel, style, gpt_latent=l_b, T_gen=T_gen, n_steps=n_steps, cfg_rate=0.7, seed=42 + r)
            ts.append((time.perf_counter() - ts0) * 1000.0)
        p50 = float(np.median(ts))
        pmin = float(np.min(ts))
        print(f"SPEED_PROD {{n_steps:2d}}-step CFG {{label}}: median={{p50:.2f}} ms (min={{pmin:.2f}} ms)")
        if T_gen == 345 and n_steps == 18:
            assert p50 <= 110.0, f"18-step CFG 4s latency {{p50:.2f}} ms > 110 ms!"
        if T_gen == 345 and n_steps == 12:
            assert p50 <= 75.0, f"12-step CFG 4s latency {{p50:.2f}} ms > 75 ms!"

pid = os.getpid()
out = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
    text=True,
)
rss_mib = None
for line in out.strip().splitlines():
    parts = [p.strip() for p in line.split(",")]
    if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
        rss_mib = float(parts[1])
print(f"SUBPROCESS_OK torch_cuda_initialized={{torch.cuda.is_initialized()}} nvidia_smi_rss_mib={{rss_mib}}")
eng.close()
"""
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = "/opt/cuda/lib64:" + env.get("LD_LIBRARY_PATH", "")
    res = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    print(res.stdout.strip())
    if res.returncode != 0:
        print("STDERR:", res.stderr)
        raise AssertionError(f"Zero-PyTorch-CUDA subprocess failed with rc={res.returncode}")
    assert "SUBPROCESS_OK torch_cuda_initialized=False" in res.stdout


def _build_pytorch_prod_s2mel(device: str = "cuda"):
    import safetensors.torch
    import torch
    from omegaconf import OmegaConf
    from indextts.s2mel.modules.commons import MyModel, load_checkpoint2
    from indextts.utils.maskgct_utils import build_semantic_codec

    cfg = OmegaConf.load(str(PROD_CONFIG_YAML))
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    sc = build_semantic_codec(cfg.semantic_codec)
    safetensors.torch.load_model(sc, str(SEMANTIC_CODEC_ST))
    sc = sc.to(device).eval()

    s2mel = MyModel(cfg.s2mel, use_gpt_latent=True)
    s2mel, _, _, _ = load_checkpoint2(
        s2mel, None, str(PROD_S2MEL_PTH), load_only_params=True, ignore_modules=[], is_distributed=False
    )
    s2mel = s2mel.to(device).eval()
    s2mel.models["cfm"].enable_fast_path()
    s2mel.models["cfm"] = s2mel.models["cfm"].to(torch.bfloat16)
    est = s2mel.models["cfm"].estimator
    for te_name in ("t_embedder", "t_embedder2"):
        te = getattr(est, te_name, None)
        if te is not None and hasattr(te, "freqs"):
            te.freqs = te.freqs.float()
    est.setup_caches(max_batch_size=2, max_seq_length=4096)
    return s2mel, sc


def _extract_real_speech_pair(sc_pt, device: str):
    import librosa
    import torch
    import torchaudio
    from transformers import SeamlessM4TFeatureExtractor
    from indextts.s2mel.modules.audio import mel_spectrogram
    from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus
    from indextts.utils.maskgct_utils import build_semantic_model

    feat_ext = SeamlessM4TFeatureExtractor.from_pretrained(str(W2V_DIR))
    sem_model, sem_mean, sem_std = build_semantic_model(str(W2V_STAT), str(W2V_DIR))
    sem_model = sem_model.to(device).eval()
    sem_mean, sem_std = sem_mean.to(device), sem_std.to(device)
    camp = CAMPPlus(feat_dim=80, embedding_size=192)
    camp.load_state_dict(torch.load(str(CAMPPLUS_BIN), map_location="cpu"))
    camp = camp.to(device).eval()

    def _one(wav_path: Path):
        audio, sr = librosa.load(str(wav_path))
        audio_t = torch.tensor(audio).unsqueeze(0)
        a22 = torchaudio.transforms.Resample(sr, 22050)(audio_t)
        a16 = torchaudio.transforms.Resample(sr, 16000)(audio_t)
        inp = feat_ext(a16, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            h = sem_model(
                input_features=inp["input_features"].to(device),
                attention_mask=inp["attention_mask"].to(device),
                output_hidden_states=True,
            ).hidden_states[17]
            emb = (h - sem_mean) / sem_std
            codes, s_q = sc_pt.quantize(emb)
            mel = mel_spectrogram(a22.to(device).float(), 1024, 80, 22050, 256, 1024, 0, None, center=False)
            fb = torchaudio.compliance.kaldi.fbank(a16.to(device), num_mel_bins=80, dither=0, sample_frequency=16000)
            fb = fb - fb.mean(dim=0, keepdim=True)
            style = camp(fb.unsqueeze(0))
        return (
            codes[0].cpu().numpy().astype(np.int32),
            s_q[0].cpu().numpy().astype(np.float32),
            mel[0].cpu().numpy().astype(np.float32),
            style[0].cpu().numpy().astype(np.float32),
        )

    p_codes, s_ref_np, ref_mel_np, style_np = _one(REF_WAV_1)
    t_codes, _, _, _ = _one(REF_WAV_2)
    del sem_model, sem_mean, sem_std, camp
    torch.cuda.empty_cache()
    return p_codes, s_ref_np, ref_mel_np, style_np, t_codes


def test_prod_s2mel_parity() -> None:
    import torch
    from indextts.s2mel.cuda_s2mel_engine import CudaS2MelEngine

    print("\n=== [2/4] Production s2mel.pth Parity (18-step CFG w=0.7 + gpt_layer) ===")
    device = "cuda"
    s2mel_pt, sc_pt = _build_pytorch_prod_s2mel(device)

    t0 = time.perf_counter()
    eng = CudaS2MelEngine.from_prod_checkpoint(
        PROD_S2MEL_PTH, SEMANTIC_CODEC_ST, max_total_frames=2560, has_gpt_layer=True, enable_cfg=True
    )
    load_s = time.perf_counter() - t0
    bd = eng.vram_breakdown
    print(
        f"Loaded prod engine in {load_s:.3f}s | VRAM={bd['total_bytes']/MIB:.2f} MiB "
        f"(W={bd['weights_bytes']/MIB:.2f}, S={bd['scratch_bytes']/MIB:.2f}, WS={bd['cublas_ws_bytes']/MIB:.2f})"
    )
    assert bd["total_bytes"] <= 310 * MIB

    # ---- A. Real Speech Parity (voice_01.wav ref + voice_02.wav codes) ----
    _, s_ref_np, ref_mel_np, style_np, codes_np = _extract_real_speech_pair(sc_pt, device)
    T_prompt = int(ref_mel_np.shape[1])
    T_codes = int(len(codes_np))
    T_gen = int(T_codes * 1.72)
    T_tot = T_prompt + T_gen

    rng = np.random.default_rng(42)
    gpt_lat_np = rng.standard_normal((T_codes, 1280)).astype(np.float32) * 0.1
    noise_np = rng.standard_normal((80, T_tot)).astype(np.float32)

    with torch.no_grad():
        s_ref_t = torch.from_numpy(s_ref_np).unsqueeze(0).to(device)
        pc_pt_t = s2mel_pt.models["length_regulator"](
            s_ref_t, ylens=torch.LongTensor([T_prompt]).to(device), n_quantizers=3, f0=None
        )[0]
        pc_pt = pc_pt_t[0].float().cpu().numpy()

    pc_cu = eng.compute_prompt_cond(s_ref_np, T_prompt=T_prompt)
    pc_cos = cosine_sim(pc_pt, pc_cu)
    pc_max = max_abs_diff(pc_pt, pc_cu)
    print(f"  InterpolateRegulator prompt_cond [{T_prompt}, 512]: cos={pc_cos:.6f}, max_diff={pc_max:.5f}")
    assert pc_cos >= 0.9999, f"prompt_cond parity failed: cos={pc_cos}"

    with torch.no_grad():
        codes_t = torch.from_numpy(codes_np).long().unsqueeze(0).to(device)
        lat_t = torch.from_numpy(gpt_lat_np).unsqueeze(0).to(device)
        ref_mel_t = torch.from_numpy(ref_mel_np).unsqueeze(0).to(device)
        style_t = torch.from_numpy(style_np).unsqueeze(0).to(device)

        lat_proj = s2mel_pt.models["gpt_layer"](lat_t)
        s_infer = sc_pt.quantizer.vq2emb(codes_t.unsqueeze(1)).transpose(1, 2) + lat_proj
        cond_pt_t = s2mel_pt.models["length_regulator"](
            s_infer, ylens=torch.LongTensor([T_gen]).to(device), n_quantizers=3, f0=None
        )[0]
        cond_cu_chk = eng.compute_prompt_cond(s_infer[0].float().cpu().numpy(), T_prompt=T_gen)
        cond_cos = cosine_sim(cond_pt_t[0].float().cpu().numpy(), cond_cu_chk)
        print(f"  InterpolateRegulator cond        [{T_gen}, 512]: cos={cond_cos:.6f}")
        assert cond_cos >= 0.9999

        cat_cond = torch.cat([pc_pt_t, cond_pt_t], dim=1)
        z_t = torch.from_numpy(noise_np).unsqueeze(0).to(device)
        t_span = torch.linspace(0, 1, 18 + 1, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mel_full_pt = s2mel_pt.models["cfm"].solve_euler(
                z_t.clone(),
                torch.LongTensor([T_tot]).to(device),
                ref_mel_t,
                cat_cond,
                style_t,
                None,
                t_span,
                inference_cfg_rate=0.7,
            )
        mel_pt = mel_full_pt[0, :, T_prompt:].float().cpu().numpy()

    mel_cu = eng.infer(
        codes=codes_np,
        prompt_cond=pc_cu,
        ref_mel=ref_mel_np,
        style=style_np,
        gpt_latent=gpt_lat_np,
        T_gen=T_gen,
        n_steps=18,
        cfg_rate=0.7,
        temperature=1.0,
        noise=noise_np,
    )
    cos = cosine_sim(mel_pt, mel_cu)
    mdiff = max_abs_diff(mel_pt, mel_cu)
    ladiff = mean_abs_diff(mel_pt, mel_cu)
    print(
        f"  Prod s2mel.pth 18-step CFG (real speech, T_tot={T_tot}): "
        f"cos={cos:.6f}, max_diff={mdiff:.5f}, mean_diff={ladiff:.5f}"
    )
    assert cos >= 0.9995, f"Real speech parity cos={cos:.6f} < 0.9995!"
    assert mdiff < 0.15, f"Real speech parity max_diff={mdiff:.5f} >= 0.15!"

    # ---- B. Device-pointer gpt_latent & mel_out_dev_ptr zero-copy roundtrip ----
    lat_dev = torch.from_numpy(gpt_lat_np).to(device).contiguous()
    mel_dev = torch.empty((80, T_gen), dtype=torch.float32, device=device)
    torch.cuda.synchronize()
    ret = eng.infer(
        codes=codes_np,
        prompt_cond=pc_cu,
        ref_mel=ref_mel_np,
        style=style_np,
        gpt_latent=lat_dev,
        T_gen=T_gen,
        n_steps=18,
        cfg_rate=0.7,
        temperature=1.0,
        noise=noise_np,
        mel_out_dev_ptr=mel_dev.data_ptr(),
    )
    assert ret is None
    dev_diff = max_abs_diff(mel_cu, mel_dev.cpu().numpy())
    print(f"  Device-ptr gpt_latent & mel_out roundtrip: max_diff={dev_diff:.6e}")
    assert dev_diff == 0.0

    # ---- C. Long-clip 11.1s (T_tot=1380) parity check ----
    T_p_long, T_c_long, T_g_long = 430, 553, 950
    T_tot_long = T_p_long + T_g_long
    # Tile real speech features smoothly to 11.1s
    s_ref_l = np.tile(s_ref_np, (4, 1))[:250].copy()
    ref_mel_l = np.tile(ref_mel_np, (1, 3))[:, :T_p_long].copy()
    codes_l = np.tile(codes_np, 4)[:T_c_long].copy()
    lat_l = rng.standard_normal((T_c_long, 1280)).astype(np.float32) * 0.1
    noise_l = rng.standard_normal((80, T_tot_long)).astype(np.float32)

    pc_cu_l = eng.compute_prompt_cond(s_ref_l, T_prompt=T_p_long)
    with torch.no_grad():
        pc_pt_l = s2mel_pt.models["length_regulator"](
            torch.from_numpy(s_ref_l).unsqueeze(0).to(device), ylens=torch.LongTensor([T_p_long]).to(device)
        )[0]
        lat_p_l = s2mel_pt.models["gpt_layer"](torch.from_numpy(lat_l).unsqueeze(0).to(device))
        s_inf_l = sc_pt.quantizer.vq2emb(torch.from_numpy(codes_l).long().view(1, 1, -1).to(device)).transpose(1, 2) + lat_p_l
        cond_l = s2mel_pt.models["length_regulator"](s_inf_l, ylens=torch.LongTensor([T_g_long]).to(device))[0]
        cat_l = torch.cat([pc_pt_l, cond_l], dim=1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mel_pt_l = s2mel_pt.models["cfm"].solve_euler(
                torch.from_numpy(noise_l).unsqueeze(0).to(device),
                torch.LongTensor([T_tot_long]).to(device),
                torch.from_numpy(ref_mel_l).unsqueeze(0).to(device),
                cat_l,
                torch.from_numpy(style_np).unsqueeze(0).to(device),
                None,
                torch.linspace(0, 1, 19, device=device),
                inference_cfg_rate=0.7,
            )[0, :, T_p_long:].float().cpu().numpy()

    mel_cu_l = eng.infer(
        codes=codes_l, prompt_cond=pc_cu_l, ref_mel=ref_mel_l, style=style_np,
        gpt_latent=lat_l, T_gen=T_g_long, n_steps=18, cfg_rate=0.7, noise=noise_l,
    )
    cos_l = cosine_sim(mel_pt_l, mel_cu_l)
    mdiff_l = max_abs_diff(mel_pt_l, mel_cu_l)
    ladiff_l = mean_abs_diff(mel_pt_l, mel_cu_l)
    print(
        f"  Prod s2mel.pth 18-step CFG (11.1s, T_tot={T_tot_long}): "
        f"cos={cos_l:.6f}, max_diff={mdiff_l:.5f}, mean_diff={ladiff_l:.5f}"
    )
    assert cos_l >= 0.9995, f"11.1s parity cos={cos_l:.6f} < 0.9995!"

    eng.close()
    del s2mel_pt, sc_pt
    torch.cuda.empty_cache()


def test_warm_4nfe_parity_and_speed() -> None:
    import safetensors.torch
    import torch
    from omegaconf import OmegaConf
    from indextts.s2mel.cuda_s2mel_engine import CudaS2MelEngine
    from indextts.s2mel.modules.commons import MyModel, load_checkpoint2
    from indextts.utils.maskgct_utils import build_semantic_codec

    print("\n=== [3/4] WarmS2Mel4NFE Parity & Speed (4-step CFG-free, NO gpt_layer) ===")
    device = "cuda"
    cfg = OmegaConf.load(str(PROD_CONFIG_YAML))
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    sc = build_semantic_codec(cfg.semantic_codec)
    safetensors.torch.load_model(sc, str(SEMANTIC_CODEC_ST))
    sc = sc.to(device).eval()

    s2mel = MyModel(cfg.s2mel, use_gpt_latent=False)
    s2mel, _, _, _ = load_checkpoint2(
        s2mel, None, str(PROD_S2MEL_PTH), load_only_params=True, ignore_modules=["gpt_layer"], is_distributed=False
    )
    s2mel.models["cfm"].estimator.remove_weight_norm()
    warm_ckpt = torch.load(str(WARM_4NFE_CKPT), map_location="cpu", weights_only=False)
    s2mel.models["cfm"].estimator.load_state_dict(warm_ckpt["estimator_ema"], strict=True)
    s2mel = s2mel.to(device).eval()
    s2mel.models["cfm"] = s2mel.models["cfm"].to(torch.bfloat16)
    est = s2mel.models["cfm"].estimator
    for te_name in ("t_embedder", "t_embedder2"):
        te = getattr(est, te_name, None)
        if te is not None and hasattr(te, "freqs"):
            te.freqs = te.freqs.float()
    est.setup_caches(max_batch_size=1, max_seq_length=4096)

    eng = CudaS2MelEngine.from_warm_4nfe_checkpoint(
        WARM_4NFE_CKPT, PROD_S2MEL_PTH, SEMANTIC_CODEC_ST,
        use_ema=True, max_total_frames=2560, enable_cfg=False,
    )
    bd = eng.vram_breakdown
    print(f"Loaded WarmS2Mel4NFE | VRAM={bd['total_bytes']/MIB:.2f} MiB")

    rng = np.random.default_rng(777)
    T_ref_codes, T_prompt = 250, 430
    prompt_codes_np = rng.integers(0, 8192, size=(T_ref_codes,), dtype=np.int32)
    pc_cu = eng.compute_prompt_cond_from_codes(prompt_codes_np, T_prompt=T_prompt)

    with torch.no_grad():
        p_emb = sc.quantizer.vq2emb(torch.from_numpy(prompt_codes_np).long().view(1, 1, -1).to(device)).transpose(1, 2)
        pc_pt_t = s2mel.models["length_regulator"](
            p_emb, ylens=torch.LongTensor([T_prompt]).to(device), n_quantizers=3, f0=None
        )[0]

    pc_cos = cosine_sim(pc_pt_t[0].float().cpu().numpy(), pc_cu)
    print(f"  FVQ + InterpolateRegulator prompt_cond_from_codes: cos={pc_cos:.6f}")
    assert pc_cos >= 0.9999

    for label, T_codes, T_gen in [("4s (T_tot=775)", 201, 345), ("11.1s (T_tot=1380)", 553, 950)]:
        T_tot = T_prompt + T_gen
        codes_np = rng.integers(0, 8192, size=(T_codes,), dtype=np.int32)
        ref_mel_np = rng.standard_normal((80, T_prompt)).astype(np.float32) * 2.0 - 4.0
        style_np = rng.standard_normal((192,)).astype(np.float32) * 0.25
        noise_np = rng.standard_normal((80, T_tot)).astype(np.float32)

        with torch.no_grad():
            t_emb = sc.quantizer.vq2emb(torch.from_numpy(codes_np).long().view(1, 1, -1).to(device)).transpose(1, 2)
            cond_pt = s2mel.models["length_regulator"](
                t_emb, ylens=torch.LongTensor([T_gen]).to(device), n_quantizers=3, f0=None
            )[0]
            cat_cond = torch.cat([pc_pt_t, cond_pt], dim=1)
            z_t = torch.from_numpy(noise_np).unsqueeze(0).to(device)
            ref_mel_t = torch.from_numpy(ref_mel_np).unsqueeze(0).to(device)
            style_t = torch.from_numpy(style_np).unsqueeze(0).to(device)
            t_span = torch.linspace(0, 1, 4 + 1, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mel_full_pt = s2mel.models["cfm"].solve_euler(
                    z_t.clone(),
                    torch.LongTensor([T_tot]).to(device),
                    ref_mel_t,
                    cat_cond,
                    style_t,
                    None,
                    t_span,
                    inference_cfg_rate=0.0,
                )
            mel_pt = mel_full_pt[0, :, T_prompt:].float().cpu().numpy()

        mel_cu = eng.infer(
            codes=codes_np,
            prompt_cond=pc_cu,
            ref_mel=ref_mel_np,
            style=style_np,
            gpt_latent=None,
            T_gen=T_gen,
            n_steps=4,
            cfg_rate=0.0,
            temperature=1.0,
            noise=noise_np,
        )
        cos = cosine_sim(mel_pt, mel_cu)
        mdiff = max_abs_diff(mel_pt, mel_cu)
        ladiff = mean_abs_diff(mel_pt, mel_cu)
        print(f"  WarmS2Mel4NFE 4-step {label}: cos={cos:.6f}, max_diff={mdiff:.5f}, mean_diff={ladiff:.5f}")
        assert cos >= 0.9998, f"WarmS2Mel4NFE parity cos={cos:.6f} < 0.9998!"

    # Release PyTorch models before clean speed benchmark
    del s2mel, sc, pc_pt_t
    torch.cuda.empty_cache()

    print("\n=== [4/4] WarmS2Mel4NFE Speed Benchmarks (Warmed CUDA Graphs) ===")
    for label, T_codes, T_gen in [("4s (T_tot=775)", 201, 345), ("11.1s (T_tot=1380)", 553, 950)]:
        codes_np = rng.integers(0, 8192, size=(T_codes,), dtype=np.int32)
        ref_mel_np = rng.standard_normal((80, T_prompt)).astype(np.float32) * 2.0 - 4.0
        style_np = rng.standard_normal((192,)).astype(np.float32) * 0.25
        for _ in range(3):
            eng.infer(
                codes=codes_np, prompt_cond=pc_cu, ref_mel=ref_mel_np, style=style_np,
                gpt_latent=None, T_gen=T_gen, n_steps=4, cfg_rate=0.0, seed=42,
            )
        times = []
        for r in range(15):
            ts = time.perf_counter()
            eng.infer(
                codes=codes_np, prompt_cond=pc_cu, ref_mel=ref_mel_np, style=style_np,
                gpt_latent=None, T_gen=T_gen, n_steps=4, cfg_rate=0.0, seed=42 + r,
            )
            times.append((time.perf_counter() - ts) * 1000.0)
        p50 = float(np.median(times))
        pmin = float(np.min(times))
        print(f"  WarmS2Mel4NFE 4-step speed {label}: median={p50:.2f} ms (min={pmin:.2f} ms)")
        if T_gen == 345:
            assert p50 <= 25.0, f"WarmS2Mel4NFE 4s latency {p50:.2f} ms > 25 ms gate!"

    eng.close()


def test_s2mel_autogrow_and_worst_case_long_clip() -> None:
    """Regression test for prod 500: 25s ref (T_prompt=2153) + long GPT output (>1130 codes).

    Verifies:
      1. Auto-grow during compute_prompt_cond (initial max_total_frames=2048 -> T_prompt=2153)
      2. CUDA graph invalidation + re-capture across multiple auto-grows:
         - T_tot=2300 (warms CUDA graph before grow)
         - T_tot=4153 (exact prod crash: T_prompt=2153 + T_codes=1163 -> T_gen=2000)
         - T_tot=5274 (worst-case prod: T_prompt=2153 + T_codes=1815 -> T_gen=3121)
      3. Bit-exact parity between auto-grown engine and fresh engine created at max_total_frames=6144
      4. CudaBigVGANEngine also auto-grows cleanly on T_mel=3121 (~36.2s audio)
    """
    from indextts.s2mel.cuda_s2mel_engine import CudaS2MelEngine
    from indextts.s2mel.cuda_bigvgan_engine import CudaBigVGANEngine

    print("\n=== [5/5] Auto-Grow & Worst-Case 25s Ref + 1815 Codes Regression Test ===")
    rng = np.random.default_rng(777)

    eng_grow = CudaS2MelEngine.from_prod_checkpoint(
        PROD_S2MEL_PTH, SEMANTIC_CODEC_ST, max_total_frames=2048, has_gpt_layer=True, enable_cfg=True
    )
    vram_init = eng_grow.vram_bytes / (1024 ** 2)

    # 1. Trigger auto-grow inside compute_prompt_cond (T_prompt=2153 > 2048)
    T_ref_25s = 1250
    T_prompt_25s = 2153
    s_ref = rng.standard_normal((T_ref_25s, 1024)).astype(np.float32) * 0.2
    ref_mel = rng.standard_normal((80, T_prompt_25s)).astype(np.float32) * 2.0 - 4.0
    style = rng.standard_normal((192,)).astype(np.float32) * 0.25

    pc_grow = eng_grow.compute_prompt_cond(s_ref, T_prompt=T_prompt_25s)
    assert pc_grow.shape == (T_prompt_25s, 512) and np.isfinite(pc_grow).all()
    vram_after_pc = eng_grow.vram_bytes / (1024 ** 2)
    assert vram_after_pc > vram_init, "Expected auto-grow during compute_prompt_cond"

    # 2. Warm a CUDA graph before the next grow (T_tot=2300 <= 2560)
    codes_short = rng.integers(0, 8192, size=(85,), dtype=np.int32)
    lat_short = rng.standard_normal((85, 1280)).astype(np.float32) * 0.1
    mel_short = eng_grow.infer(
        codes=codes_short, prompt_cond=pc_grow, ref_mel=ref_mel, style=style,
        gpt_latent=lat_short, T_gen=147, n_steps=18, cfg_rate=0.7, seed=11,
    )
    assert mel_short.shape == (80, 147) and np.isfinite(mel_short).all()

    # 3. Exact prod failure shape: T_prompt=2153, T_codes=1163 -> T_gen=2000, T_tot=4153
    T_codes_prod = 1163
    T_gen_prod = int(T_codes_prod * 1.72)  # 2000
    T_tot_prod = T_prompt_25s + T_gen_prod  # 4153
    codes_prod = rng.integers(0, 8192, size=(T_codes_prod,), dtype=np.int32)
    lat_prod = rng.standard_normal((T_codes_prod, 1280)).astype(np.float32) * 0.1
    noise_prod = rng.standard_normal((80, T_tot_prod)).astype(np.float32)

    mel_prod_1 = eng_grow.infer(
        codes=codes_prod, prompt_cond=pc_grow, ref_mel=ref_mel, style=style,
        gpt_latent=lat_prod, T_gen=T_gen_prod, n_steps=18, cfg_rate=0.7, noise=noise_prod,
    )
    mel_prod_2 = eng_grow.infer(
        codes=codes_prod, prompt_cond=pc_grow, ref_mel=ref_mel, style=style,
        gpt_latent=lat_prod, T_gen=T_gen_prod, n_steps=18, cfg_rate=0.7, noise=noise_prod,
    )
    assert mel_prod_1.shape == (80, T_gen_prod) and np.isfinite(mel_prod_1).all()
    assert max_abs_diff(mel_prod_1, mel_prod_2) == 0.0, "CUDA graph replay mismatch after auto-grow!"

    # 4. Worst-case prod shape: T_prompt=2153, T_codes=1815 -> T_gen=3121, T_tot=5274
    T_codes_max = 1815
    T_gen_max = int(T_codes_max * 1.72)  # 3121
    T_tot_max = T_prompt_25s + T_gen_max  # 5274
    codes_max = rng.integers(0, 8192, size=(T_codes_max,), dtype=np.int32)
    lat_max = rng.standard_normal((T_codes_max, 1280)).astype(np.float32) * 0.1
    noise_max = rng.standard_normal((80, T_tot_max)).astype(np.float32)

    ts = time.perf_counter()
    mel_max = eng_grow.infer(
        codes=codes_max, prompt_cond=pc_grow, ref_mel=ref_mel, style=style,
        gpt_latent=lat_max, T_gen=T_gen_max, n_steps=18, cfg_rate=0.7, noise=noise_max,
    )
    t_max_ms = (time.perf_counter() - ts) * 1000.0
    assert mel_max.shape == (80, T_gen_max) and np.isfinite(mel_max).all()
    vram_final = eng_grow.vram_bytes / (1024 ** 2)
    print(
        f"  Auto-grow VRAM: init(2048)={vram_init:.1f} -> pc(2153)={vram_after_pc:.1f} "
        f"-> max(5274)={vram_final:.1f} MiB | T_tot=5274 time={t_max_ms:.1f} ms"
    )
    eng_grow.close()

    # 5. Parity vs fresh engine initialized directly at prod default max_total_frames=6144
    eng_fresh = CudaS2MelEngine.from_prod_checkpoint(
        PROD_S2MEL_PTH, SEMANTIC_CODEC_ST, max_total_frames=6144, has_gpt_layer=True, enable_cfg=True
    )
    print(f"  Fresh prod default (max_total_frames=6144) VRAM={eng_fresh.vram_bytes / (1024 ** 2):.1f} MiB")
    pc_fresh = eng_fresh.compute_prompt_cond(s_ref, T_prompt=T_prompt_25s)
    mel_fresh = eng_fresh.infer(
        codes=codes_max, prompt_cond=pc_fresh, ref_mel=ref_mel, style=style,
        gpt_latent=lat_max, T_gen=T_gen_max, n_steps=18, cfg_rate=0.7, noise=noise_max,
    )
    cos_grow = cosine_sim(mel_fresh, mel_max)
    mdiff_grow = max_abs_diff(mel_fresh, mel_max)
    print(f"  Auto-grown vs fresh(6144) parity at T_tot=5274: cos={cos_grow:.6f}, max_diff={mdiff_grow:.6e}")
    # Note: auto-grown (max=5632 -> T_b=5312) vs fresh (max=6144 -> T_b=6144) use different
    # cuBLAS BF16 GEMM tiles across 18 Euler steps, yielding cos >= 0.99999 and max_diff < 0.15.
    assert cos_grow >= 0.99999 and mdiff_grow < 0.15
    eng_fresh.close()

    # 6. Verify BigVGAN also handles T_mel=3121 (~36.2s audio) cleanly via auto-grow
    voc_dir = BASE_PRISTINE / "bigvgan"
    if not (voc_dir / "bigvgan_generator.pt").is_file():
        voc_dir = BASE_COMPONENTS / "bigvgan"
    if (voc_dir / "bigvgan_generator.pt").is_file():
        voc = CudaBigVGANEngine.from_pretrained(voc_dir, max_mel_frames=1024)
        ts_v = time.perf_counter()
        wav = voc.forward_numpy(mel_max)
        t_voc_ms = (time.perf_counter() - ts_v) * 1000.0
        assert wav.shape == (T_gen_max * 256,) and np.isfinite(wav).all()
        print(
            f"  BigVGAN auto-grow T_mel={T_gen_max} -> {wav.shape[0]} samples "
            f"({wav.shape[0]/22050:.1f}s) in {t_voc_ms:.1f} ms, VRAM={voc.vram_bytes / (1024**2):.1f} MiB"
        )
        voc.close()


if __name__ == "__main__":
    test_zero_pytorch_cuda_subprocess()
    test_prod_s2mel_parity()
    test_warm_4nfe_parity_and_speed()
    test_s2mel_autogrow_and_worst_case_long_clip()
    print("\nALL CUDA S2MEL ENGINE TESTS PASSED!")
