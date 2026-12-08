"""Tests & benchmarks for Pure C++/CUDA Reference Auxiliary Engine (semantic_codec + CAMPPlus)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

W2V_DIR = Path("/home/forsen/repos/index-finetune/vllm_models/base_components/w2v-bert-2.0")
STATS_PT = Path("/home/forsen/repos/index-finetune/vllm_models/base_pristine/wav2vec2bert_stats.pt")
CFG_YAML = Path("/home/forsen/repos/index-finetune/vllm_models/base_pristine/config.yaml")
SEMANTIC_CODEC_ST = Path(
    "/home/forsen/repos/index-finetune/vllm_models/base_components/semantic_codec/model.safetensors"
)
CAMPPLUS_BIN = Path(
    "/home/forsen/repos/index-finetune/vllm_models/base_components/campplus/campplus_cn_common.bin"
)
DREAMYBULL_WAV = Path("/home/forsen/repos/index-finetune/eval/refs_prod_wav/dreamybull.wav")
T800_WAV = Path("/home/forsen/repos/index-finetune/eval_out/ab_prod_vs_ultra/unseen_refs/t800.wav")


def _cosine_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    p = pred.astype(np.float64)
    r = ref.astype(np.float64)
    assert p.shape == r.shape, f"Shape mismatch: {p.shape} vs {r.shape}"
    pf = p.ravel()
    rf = r.ravel()
    diff = pf - rf
    cos = float(np.dot(pf, rf) / (np.linalg.norm(pf) * np.linalg.norm(rf) + 1e-12))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mad = float(np.max(np.abs(diff)))
    return {"cos": cos, "rmse": rmse, "mad": mad}


def _load_real_audio_inputs(wav_path: Path, max_sec: float | None = None):
    """Load 16kHz audio and extract both w2v input_features and kaldi 80-dim fbank."""
    import librosa
    import torch
    import torchaudio
    from transformers import SeamlessM4TFeatureExtractor

    audio, _ = librosa.load(str(wav_path), sr=16000)
    if max_sec is not None:
        audio = audio[: int(round(max_sec * 16000))]
    audio_t = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)

    extractor = SeamlessM4TFeatureExtractor.from_pretrained(str(W2V_DIR))
    inputs = extractor(audio_t, sampling_rate=16000, return_tensors="pt")

    feat = torchaudio.compliance.kaldi.fbank(
        audio_t, num_mel_bins=80, dither=0, sample_frequency=16000
    )
    feat = feat - feat.mean(dim=0, keepdim=True)
    return inputs["input_features"].float(), inputs["attention_mask"], feat.unsqueeze(0).float()


def test_zero_pytorch_cuda_subprocess_and_vram():
    """Verify CudaRefAuxEngine initializes ZERO PyTorch CUDA context and stays <= 110 MiB VRAM."""
    code = f"""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, {str(REPO_ROOT)!r})
import torch
from indextts.s2mel.cuda_ref_aux_engine import CudaRefAuxEngine

assert not torch.cuda.is_initialized(), "torch.cuda was already initialized before engine creation"
eng = CudaRefAuxEngine.from_pretrained(
    {str(SEMANTIC_CODEC_ST)!r},
    {str(CAMPPLUS_BIN)!r},
    max_sem_frames=2048,
    max_fbank_frames=4096,
)
bd = eng.vram_breakdown()
vram_bytes = eng.vram_bytes
vram_mib = vram_bytes / (1024.0 * 1024.0)

rng = np.random.default_rng(123)
emb = torch.from_numpy(rng.normal(0.0, 1.0, size=(1, 1249, 1024)).astype(np.float32))
codes, s_ref = eng.semantic_quantize(emb)
assert codes.device.type == "cpu" and codes.dtype == torch.int64 and tuple(codes.shape) == (1, 1249)
assert s_ref.device.type == "cpu" and s_ref.dtype == torch.float32 and tuple(s_ref.shape) == (1, 1249, 1024)
assert torch.isfinite(s_ref).all()

fbank = torch.from_numpy(rng.normal(0.0, 1.0, size=(1, 2498, 80)).astype(np.float32))
style = eng.campplus_forward(fbank)
assert style.device.type == "cpu" and style.dtype == torch.float32 and tuple(style.shape) == (1, 192)
assert torch.isfinite(style).all()

assert not torch.cuda.is_initialized(), "torch.cuda must remain uninitialized after forward!"

pid = os.getpid()
out = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
    text=True,
)
rss_mib = None
for line in out.strip().splitlines():
    parts = [p.strip() for p in line.split(",")]
    if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
        rss_mib = int(parts[1])
        break

print(
    f"ZERO_TORCH_CUDA_OK vram_bytes={{vram_bytes}} vram_mib={{vram_mib:.2f}} "
    f"(sem_w={{bd['sem_weights']/1048576:.2f}} camp_w={{bd['camp_weights']/1048576:.2f}} "
    f"scratch={{bd['scratch']/1048576:.2f}} cublas_ws={{bd['cublas_ws']/1048576:.2f}}) "
    f"nvidia_smi_rss_mib={{rss_mib}}"
)
eng.close()
assert vram_mib <= 110.0, f"Engine VRAM {{vram_mib:.2f}} MiB exceeded 110 MiB budget!"
"""
    env = os.environ.copy()
    ld = env.get("LD_LIBRARY_PATH", "")
    if "/opt/cuda/lib64" not in ld:
        env["LD_LIBRARY_PATH"] = f"/opt/cuda/lib64:{ld}" if ld else "/opt/cuda/lib64"

    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    print("\n" + proc.stdout.strip())
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stdout}\n{proc.stderr}"
    assert "ZERO_TORCH_CUDA_OK" in proc.stdout


def test_parity_edge_cases_autogrow_and_latency():
    """Full FP32 PyTorch parity, edge cases, auto-grow, and warmed RTX 5090 latency gates."""
    import safetensors.torch
    import torch
    from omegaconf import OmegaConf
    from transformers import Wav2Vec2BertModel

    from indextts.s2mel.cuda_ref_aux_engine import CudaRefAuxEngine
    from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus
    from indextts.utils.cpu_offload import strip_semantic_codec_decoder, truncate_w2v_bert_17l
    from indextts.utils.maskgct_utils import build_semantic_codec

    # 1. Load reference PyTorch models (CPU FP32 ground truth)
    cfg = OmegaConf.load(str(CFG_YAML))
    pt_sem = build_semantic_codec(cfg.semantic_codec)
    safetensors.torch.load_model(pt_sem, str(SEMANTIC_CODEC_ST))
    pt_sem = strip_semantic_codec_decoder(pt_sem, use_int8=False)
    pt_sem.eval()

    pt_camp = CAMPPlus(feat_dim=80, embedding_size=192)
    pt_camp.load_state_dict(
        torch.load(str(CAMPPLUS_BIN), map_location="cpu", weights_only=True), strict=True
    )
    pt_camp.eval()

    # Load w2v-bert-2.0 on GPU FP32 just to extract authentic real-speech spk_cond_emb inputs quickly
    w2v_gpu = Wav2Vec2BertModel.from_pretrained(str(W2V_DIR))
    w2v_gpu = truncate_w2v_bert_17l(w2v_gpu, use_int8=False, keep_layers=17).cuda().eval()
    stats = torch.load(str(STATS_PT), map_location="cpu", weights_only=True)
    sem_mean = stats["mean"].float().cuda()
    sem_std = torch.sqrt(stats["var"].float()).cuda()

    @torch.no_grad()
    def extract_spk_emb(input_features: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = w2v_gpu(
            input_features=input_features.cuda(),
            attention_mask=attention_mask.cuda(),
            output_hidden_states=True,
        )
        feat = (out.hidden_states[17] - sem_mean) / sem_std
        return feat.cpu().float()

    # Extract real inputs for 25s dreamybull, 15s t800, 3s short clip
    db_w2v, db_mask, db_fbank = _load_real_audio_inputs(DREAMYBULL_WAV)
    t8_w2v, t8_mask, t8_fbank = _load_real_audio_inputs(T800_WAV)
    sh_w2v, sh_mask, sh_fbank = _load_real_audio_inputs(DREAMYBULL_WAV, max_sec=3.0)

    db_emb = extract_spk_emb(db_w2v, db_mask)
    t8_emb = extract_spk_emb(t8_w2v, t8_mask)
    sh_emb = extract_spk_emb(sh_w2v, sh_mask)

    del w2v_gpu, sem_mean, sem_std
    torch.cuda.empty_cache()

    print(
        f"\n[Real Inputs] dreamybull: emb={tuple(db_emb.shape)} fbank={tuple(db_fbank.shape)} | "
        f"t800: emb={tuple(t8_emb.shape)} fbank={tuple(t8_fbank.shape)} | "
        f"short3s: emb={tuple(sh_emb.shape)} fbank={tuple(sh_fbank.shape)}"
    )

    # 2. Create CudaRefAuxEngine
    eng = CudaRefAuxEngine.from_pretrained(
        SEMANTIC_CODEC_ST, CAMPPLUS_BIN, max_sem_frames=2048, max_fbank_frames=4096
    )
    bd = eng.vram_breakdown()
    vram_mib = eng.vram_bytes / (1024.0 * 1024.0)
    print(
        f"[Engine VRAM] {eng.vram_bytes} B ({vram_mib:.2f} MiB) | "
        f"sem_w={bd['sem_weights']/1048576:.2f} MiB, camp_w={bd['camp_weights']/1048576:.2f} MiB, "
        f"scratch={bd['scratch']/1048576:.2f} MiB, cublas_ws={bd['cublas_ws']/1048576:.2f} MiB"
    )
    assert vram_mib <= 110.0

    # 3. Parity on real audio clips (semantic_codec + CAMPPlus)
    real_cases = [
        ("short_3s", sh_emb, sh_fbank),
        ("t800_15s", t8_emb, t8_fbank),
        ("dreamybull_25s", db_emb, db_fbank),
    ]
    for name, emb, fbank in real_cases:
        with torch.no_grad():
            ref_codes, ref_s = pt_sem.quantize(emb)
            ref_style = pt_camp(fbank)

        out_codes, out_s = eng.semantic_quantize(emb)
        out_style = eng.campplus_forward(fbank)

        code_match = float((out_codes == ref_codes).float().mean().item())
        s_met = _cosine_metrics(out_s.numpy(), ref_s.numpy())
        c_met = _cosine_metrics(out_style.numpy(), ref_style.numpy())

        print(
            f"[Real {name:14s}] "
            f"sem(T={emb.shape[1]:4d}): S_ref cos={s_met['cos']:.6f} rmse={s_met['rmse']:.5f} "
            f"code_match={code_match * 100:.2f}% | "
            f"camp(Tf={fbank.shape[1]:4d}): style cos={c_met['cos']:.6f} rmse={c_met['rmse']:.5f} mad={c_met['mad']:.5f}"
        )
        assert s_met["cos"] >= 0.9990, f"{name} S_ref cos={s_met['cos']:.6f} < 0.9990"
        assert code_match >= 0.98, f"{name} code_match={code_match:.4f} < 0.98"
        assert c_met["cos"] >= 0.9995, f"{name} CAMPPlus cos={c_met['cos']:.6f} < 0.9995"

    # 4. Edge cases (short T, tile boundaries, segment pooling boundaries, FCM chunk boundaries)
    for t_sem in [1, 7, 1025]:
        e_sub = db_emb[:, :t_sem, :].contiguous()
        with torch.no_grad():
            rc, rs = pt_sem.quantize(e_sub)
        oc, os_ = eng.semantic_quantize(e_sub)
        cm = float((oc == rc).float().mean().item())
        sm = _cosine_metrics(os_.numpy(), rs.numpy())
        print(f"[Edge sem T={t_sem:4d}] S_ref cos={sm['cos']:.6f} code_match={cm * 100:.2f}%")
        assert sm["cos"] >= 0.9990
        assert cm >= 0.98 or t_sem <= 7

    for t_fb in [10, 200, 201, 1025]:
        fb_sub = db_fbank[:, :t_fb, :].contiguous()
        with torch.no_grad():
            rst = pt_camp(fb_sub)
        ost = eng.campplus_forward(fb_sub)
        cm = _cosine_metrics(ost.numpy(), rst.numpy())
        print(f"[Edge camp Tf={t_fb:4d}] style cos={cm['cos']:.6f} rmse={cm['rmse']:.5f}")
        assert cm["cos"] >= 0.9995

    # 5. Auto-grow tests (T_sem = 2300 > 2048, T_fbank = 4600 > 4096)
    reps_s = (2300 + db_emb.shape[1] - 1) // db_emb.shape[1]
    grow_emb = db_emb.repeat(1, reps_s, 1)[:, :2300, :].contiguous()
    with torch.no_grad():
        rc_g, rs_g = pt_sem.quantize(grow_emb)
    oc_g, os_g = eng.semantic_quantize(grow_emb)
    sm_g = _cosine_metrics(os_g.numpy(), rs_g.numpy())
    cm_g = float((oc_g == rc_g).float().mean().item())
    print(
        f"[Auto-grow sem T=2300] S_ref cos={sm_g['cos']:.6f} code_match={cm_g * 100:.2f}% "
        f"vram={eng.vram_bytes / 1048576:.2f} MiB"
    )
    assert sm_g["cos"] >= 0.9990 and cm_g >= 0.98

    reps_f = (4600 + db_fbank.shape[1] - 1) // db_fbank.shape[1]
    grow_fb = db_fbank.repeat(1, reps_f, 1)[:, :4600, :].contiguous()
    with torch.no_grad():
        rst_g = pt_camp(grow_fb)
    ost_g = eng.campplus_forward(grow_fb)
    camp_g = _cosine_metrics(ost_g.numpy(), rst_g.numpy())
    print(
        f"[Auto-grow camp Tf=4600] style cos={camp_g['cos']:.6f} "
        f"vram={eng.vram_bytes / 1048576:.2f} MiB"
    )
    assert camp_g["cos"] >= 0.9995

    # Recreate engine at default capacities for clean latency benchmark
    eng.close()
    eng = CudaRefAuxEngine.from_pretrained(
        SEMANTIC_CODEC_ST, CAMPPLUS_BIN, max_sem_frames=2048, max_fbank_frames=4096
    )

    # 6. Warmed Latency Benchmarks on RTX 5090 (H2H including H2D + compute + D2H)
    print("\n[Warmed Latency Benchmark on RTX 5090 (H2H including H2D + compute + D2H)]")
    for name, emb, fbank in real_cases:
        emb_np = np.ascontiguousarray(emb[0].numpy(), dtype=np.float32)
        fb_np = np.ascontiguousarray(fbank[0].numpy(), dtype=np.float32)

        # Warmup
        for _ in range(5):
            _ = eng.semantic_quantize_numpy(emb_np)
            _ = eng.campplus_forward_numpy(fb_np)

        sem_times = []
        for _ in range(30):
            t0 = time.perf_counter()
            _ = eng.semantic_quantize_numpy(emb_np)
            sem_times.append((time.perf_counter() - t0) * 1000.0)

        camp_times = []
        for _ in range(30):
            t0 = time.perf_counter()
            _ = eng.campplus_forward_numpy(fb_np)
            camp_times.append((time.perf_counter() - t0) * 1000.0)

        sem_med = float(np.median(sem_times))
        sem_p95 = float(np.percentile(sem_times, 95))
        camp_med = float(np.median(camp_times))
        camp_p95 = float(np.percentile(camp_times, 95))
        comb_med = sem_med + camp_med

        # Single CPU FP32 reference timing
        with torch.no_grad():
            t0 = time.perf_counter()
            _ = pt_sem.quantize(emb)
            cpu_sem_ms = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            _ = pt_camp(fbank)
            cpu_camp_ms = (time.perf_counter() - t0) * 1000.0
        cpu_comb_ms = cpu_sem_ms + cpu_camp_ms

        print(
            f"  {name:14s} (T={emb_np.shape[0]:4d}, Tf={fb_np.shape[0]:4d}): "
            f"sem={sem_med:5.2f} ms (p95={sem_p95:5.2f}) | "
            f"camp={camp_med:5.2f} ms (p95={camp_p95:5.2f}) | "
            f"combined={comb_med:5.2f} ms | "
            f"CPU FP32={cpu_comb_ms:6.1f} ms (sem={cpu_sem_ms:5.1f} camp={cpu_camp_ms:5.1f}) | "
            f"speedup={cpu_comb_ms / comb_med:5.1f}x"
        )

        if name == "dreamybull_25s":
            assert sem_med <= 6.0, f"dreamybull semantic_codec {sem_med:.2f} ms > 6.0 ms gate!"
            assert camp_med <= 6.0, f"dreamybull CAMPPlus {camp_med:.2f} ms > 6.0 ms gate!"
            assert comb_med <= 12.0, f"dreamybull combined {comb_med:.2f} ms > 12.0 ms gate!"

    eng.close()


if __name__ == "__main__":
    test_zero_pytorch_cuda_subprocess_and_vram()
    test_parity_edge_cases_autogrow_and_latency()
    print("\nALL REF AUX ENGINE TESTS PASSED!")
