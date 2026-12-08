"""Tests & benchmarks for Pure C++/CUDA w2v-bert-2.0 17-Layer Engine (CudaW2vBertEngine)."""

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
DREAMYBULL_WAV = Path("/home/forsen/repos/index-finetune/eval/refs_prod_wav/dreamybull.wav")
T800_WAV = Path("/home/forsen/repos/index-finetune/eval_out/ab_prod_vs_ultra/unseen_refs/t800.wav")


def _extract_w2v_features(wav_path: Path):
    """Extract SeamlessM4TFeatureExtractor [1, T, 160] FP32 features from a real wav file (CPU only)."""
    import librosa
    import torch
    from transformers import SeamlessM4TFeatureExtractor

    audio, _ = librosa.load(str(wav_path), sr=16000)
    audio_t = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
    extractor = SeamlessM4TFeatureExtractor.from_pretrained(str(W2V_DIR))
    inputs = extractor(audio_t, sampling_rate=16000, return_tensors="pt")
    return inputs["input_features"].float(), inputs["attention_mask"]


def _emb_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    p = pred.astype(np.float64)
    r = ref.astype(np.float64)
    assert p.shape == r.shape, f"Shape mismatch: {p.shape} vs {r.shape}"
    p_flat = p.ravel()
    r_flat = r.ravel()
    diff = p_flat - r_flat
    cos_global = float(
        np.dot(p_flat, r_flat) / (np.linalg.norm(p_flat) * np.linalg.norm(r_flat) + 1e-12)
    )
    # Per-frame cosine over last dim (1024)
    p2 = p.reshape(-1, p.shape[-1])
    r2 = r.reshape(-1, r.shape[-1])
    frame_cos = np.sum(p2 * r2, axis=1) / (
        np.linalg.norm(p2, axis=1) * np.linalg.norm(r2, axis=1) + 1e-12
    )
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mad = float(np.max(np.abs(diff)))
    return {
        "cos_global": cos_global,
        "cos_frame_mean": float(np.mean(frame_cos)),
        "cos_frame_min": float(np.min(frame_cos)),
        "rmse": rmse,
        "mad": mad,
    }


def test_zero_pytorch_cuda_subprocess_and_vram():
    """Verify CudaW2vBertEngine initializes ZERO PyTorch CUDA context and stays <= 460 MiB VRAM."""
    code = f"""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, {str(REPO_ROOT)!r})
import torch
from indextts.s2mel.cuda_w2v_engine import CudaW2vBertEngine

assert not torch.cuda.is_initialized(), "torch.cuda was already initialized before engine creation"
eng = CudaW2vBertEngine.from_pretrained(
    {str(W2V_DIR)!r},
    {str(STATS_PT)!r},
    num_layers=17,
    max_frames=2048,
)
bd = eng.vram_breakdown()
vram_bytes = eng.vram_bytes
vram_mib = vram_bytes / (1024.0 * 1024.0)

rng = np.random.default_rng(42)
feats = torch.from_numpy(rng.normal(0.0, 1.0, size=(1, 1250, 160)).astype(np.float32))
mask = torch.ones((1, 1250), dtype=torch.long)
emb = eng.get_emb(feats, mask)
assert emb.device.type == "cpu"
assert emb.dtype == torch.float32
assert tuple(emb.shape) == (1, 1250, 1024)
assert torch.isfinite(emb).all()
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
    f"(weights={{bd['weights']/1048576:.2f}} scratch={{bd['scratch']/1048576:.2f}} "
    f"cublas_ws={{bd['cublas_ws']/1048576:.2f}}) nvidia_smi_rss_mib={{rss_mib}}"
)
eng.close()
assert vram_mib <= 460.0, f"Engine VRAM {{vram_mib:.2f}} MiB exceeded 460 MiB budget!"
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


def test_parity_codec_agreement_autogrow_and_latency():
    """Full parity vs FP32 PyTorch w2v-bert-2.0, semantic_codec agreement, auto-grow, and latency."""
    import safetensors.torch
    import torch
    from omegaconf import OmegaConf
    from transformers import Wav2Vec2BertModel

    from indextts.s2mel.cuda_w2v_engine import CudaW2vBertEngine
    from indextts.utils.cpu_offload import strip_semantic_codec_decoder, truncate_w2v_bert_17l
    from indextts.utils.maskgct_utils import build_semantic_codec

    # 1. Load FP32 PyTorch 17L reference model (CPU FP32 for exact ground truth, and GPU for fast checks)
    pt_model_cpu = Wav2Vec2BertModel.from_pretrained(str(W2V_DIR))
    pt_model_cpu = truncate_w2v_bert_17l(pt_model_cpu, use_int8=False, keep_layers=17)
    stats = torch.load(str(STATS_PT), map_location="cpu", weights_only=True)
    sem_mean = stats["mean"].float()
    sem_std = torch.sqrt(stats["var"].float())

    # Move a copy to GPU FP32 for fast ground-truth generation on all edge cases & long clips
    pt_model_gpu = Wav2Vec2BertModel.from_pretrained(str(W2V_DIR))
    pt_model_gpu = truncate_w2v_bert_17l(pt_model_gpu, use_int8=False, keep_layers=17).cuda().eval()
    sem_mean_gpu = sem_mean.cuda()
    sem_std_gpu = sem_std.cuda()

    @torch.no_grad()
    def pt_ref_emb(input_features: torch.Tensor, attention_mask=None, apply_norm: bool = True) -> torch.Tensor:
        out = pt_model_gpu(
            input_features=input_features.cuda(),
            attention_mask=attention_mask.cuda() if attention_mask is not None else None,
            output_hidden_states=True,
        )
        feat = out.hidden_states[17]
        if apply_norm:
            feat = (feat - sem_mean_gpu) / sem_std_gpu
        return feat.cpu()

    # Load semantic_codec (CPU FP32) for downstream quantization check
    cfg = OmegaConf.load(str(CFG_YAML))
    semantic_codec = build_semantic_codec(cfg.semantic_codec)
    safetensors.torch.load_model(semantic_codec, str(SEMANTIC_CODEC_ST))
    semantic_codec = strip_semantic_codec_decoder(semantic_codec, use_int8=False)

    # 2. Load CudaW2vBertEngine
    eng = CudaW2vBertEngine.from_pretrained(
        W2V_DIR, STATS_PT, num_layers=17, max_frames=2048
    )
    bd = eng.vram_breakdown()
    vram_mib = eng.vram_bytes / (1024.0 * 1024.0)
    print(
        f"\n[Engine VRAM] {eng.vram_bytes} bytes ({vram_mib:.2f} MiB) | "
        f"weights={bd['weights']/1048576:.2f} MiB, "
        f"scratch={bd['scratch']/1048576:.2f} MiB, "
        f"cublas_ws={bd['cublas_ws']/1048576:.2f} MiB"
    )
    assert vram_mib <= 460.0

    # 3. Extract real audio features
    db_feats, db_mask = _extract_w2v_features(DREAMYBULL_WAV)
    t8_feats, t8_mask = _extract_w2v_features(T800_WAV)
    short_feats = db_feats[:, :150, :].contiguous()
    short_mask = db_mask[:, :150].contiguous()
    print(
        f"[Real Features] dreamybull={tuple(db_feats.shape)} "
        f"t800={tuple(t8_feats.shape)} short3s={tuple(short_feats.shape)}"
    )

    # 4. Edge-case lengths (T < 31 causal conv, T < 32 attn tile, T > 64 rel-key clip)
    edge_cases = [
        ("T=1", db_feats[:, :1, :].contiguous(), db_mask[:, :1].contiguous()),
        ("T=7", db_feats[:, :7, :].contiguous(), db_mask[:, :7].contiguous()),
        ("T=33", db_feats[:, :33, :].contiguous(), db_mask[:, :33].contiguous()),
        ("T=65", t8_feats[:, :65, :].contiguous(), t8_mask[:, :65].contiguous()),
    ]
    for ename, f_edge, m_edge in edge_cases:
        ref = pt_ref_emb(f_edge, m_edge, apply_norm=True)
        out = eng.get_emb(f_edge, m_edge, apply_norm_stats=True)
        met = _emb_metrics(out.numpy(), ref.numpy())
        print(
            f"[Edge {ename:4s}] cos={met['cos_global']:.6f} "
            f"(frame_mean={met['cos_frame_mean']:.6f} min={met['cos_frame_min']:.6f}) "
            f"rmse={met['rmse']:.5f} mad={met['mad']:.4f}"
        )
        assert torch.isfinite(out).all()
        assert met["cos_global"] >= 0.9990, f"Edge {ename} cos={met['cos_global']:.6f} < 0.9990"

    # 5. Raw hidden_states[17] check (apply_norm_stats=False)
    ref_raw = pt_ref_emb(short_feats, short_mask, apply_norm=False)
    out_raw = eng.get_emb(short_feats, short_mask, apply_norm_stats=False)
    met_raw = _emb_metrics(out_raw.numpy(), ref_raw.numpy())
    print(
        f"[Raw h17 T=150] cos={met_raw['cos_global']:.6f} "
        f"rmse={met_raw['rmse']:.5f} mad={met_raw['mad']:.4f}"
    )
    assert met_raw["cos_global"] >= 0.9990

    # 6. Real audio parity + downstream semantic_codec.quantize() agreement
    real_cases = [
        ("short_3s", short_feats, short_mask, 0.980, 0.85),
        ("t800_15s", t8_feats, t8_mask, 0.985, 0.90),
        ("dreamybull_25s", db_feats, db_mask, 0.985, 0.90),
    ]
    for name, feats, mask, min_q_cos, min_code_match in real_cases:
        ref = pt_ref_emb(feats, mask, apply_norm=True)
        out = eng.get_emb(feats, mask, apply_norm_stats=True)
        met = _emb_metrics(out.numpy(), ref.numpy())

        with torch.no_grad():
            ref_codes, ref_q = semantic_codec.quantize(ref)
            out_codes, out_q = semantic_codec.quantize(out)
            ref_pre_vq = semantic_codec.encoder(ref.transpose(1, 2))
            out_pre_vq = semantic_codec.encoder(out.transpose(1, 2))
        code_match = float((ref_codes == out_codes).float().mean().item())
        q_met = _emb_metrics(out_q.numpy(), ref_q.numpy())
        pre_vq_met = _emb_metrics(out_pre_vq.numpy(), ref_pre_vq.numpy())

        print(
            f"[Real {name:14s} T={feats.shape[1]:4d}] "
            f"emb_cos={met['cos_global']:.6f} (frame_mean={met['cos_frame_mean']:.6f}) "
            f"rmse={met['rmse']:.5f} | "
            f"pre_vq_cos={pre_vq_met['cos_global']:.6f} "
            f"code_match={code_match * 100:.2f}% codec_q_cos={q_met['cos_global']:.6f}"
        )
        assert met["cos_global"] >= 0.9990, f"{name} emb_cos={met['cos_global']:.6f} < 0.9990"
        assert pre_vq_met["cos_global"] >= 0.9980, (
            f"{name} pre_vq_cos={pre_vq_met['cos_global']:.6f} < 0.9980"
        )
        assert code_match >= min_code_match, (
            f"{name} code_match={code_match:.4f} < {min_code_match}"
        )
        assert q_met["cos_global"] >= min_q_cos, (
            f"{name} codec_q_cos={q_met['cos_global']:.6f} < {min_q_cos}"
        )

    # 7. Auto-grow test (T = 2200 > max_frames = 2048)
    reps = (2200 + db_feats.shape[1] - 1) // db_feats.shape[1]
    grow_feats = db_feats.repeat(1, reps, 1)[:, :2200, :].contiguous()
    grow_mask = torch.ones((1, 2200), dtype=torch.long)
    ref_grow = pt_ref_emb(grow_feats, grow_mask, apply_norm=True)
    out_grow = eng.get_emb(grow_feats, grow_mask, apply_norm_stats=True)
    met_grow = _emb_metrics(out_grow.numpy(), ref_grow.numpy())
    print(
        f"[Auto-grow T=2200] cos={met_grow['cos_global']:.6f} "
        f"new_vram={eng.vram_bytes / (1024.0**2):.2f} MiB"
    )
    assert met_grow["cos_global"] >= 0.9990

    # Recreate engine at default max_frames=2048 for clean latency benchmark
    eng.close()
    eng = CudaW2vBertEngine.from_pretrained(
        W2V_DIR, STATS_PT, num_layers=17, max_frames=2048
    )

    # 8. Warmed Latency Benchmarks on RTX 5090
    print("\n[Warmed Latency Benchmark on RTX 5090 (H2H including H2D + compute + D2H)]")
    bench_cases = [
        ("short_3s", short_feats, 10.0),
        ("t800_15s", t8_feats, 25.0),
        ("dreamybull_25s", db_feats, 45.0),
    ]
    for name, feats, gate_ms in bench_cases:
        feats_np = np.ascontiguousarray(feats[0].numpy(), dtype=np.float32)
        T = feats_np.shape[0]
        # Warmup
        for _ in range(5):
            _ = eng.forward_numpy(feats_np, apply_norm_stats=True)

        times_ms = []
        for _ in range(20):
            t0 = time.perf_counter()
            _ = eng.forward_numpy(feats_np, apply_norm_stats=True)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        med_ms = float(np.median(times_ms))
        p95_ms = float(np.percentile(times_ms, 95))

        # Single CPU FP32 reference timing for comparison
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = pt_model_cpu(input_features=feats, output_hidden_states=True).hidden_states[17]
        cpu_ms = (time.perf_counter() - t0) * 1000.0

        print(
            f"  {name:14s} (T={T:4d}): CudaW2v median={med_ms:6.2f} ms (p95={p95_ms:6.2f} ms) "
            f"| gate <= {gate_ms:4.1f} ms | CPU FP32 17L={cpu_ms:7.1f} ms "
            f"| speedup={cpu_ms / med_ms:5.1f}x"
        )
        assert med_ms <= gate_ms, f"{name} latency {med_ms:.2f} ms exceeded gate {gate_ms:.1f} ms!"

    eng.close()
    del pt_model_gpu
    torch.cuda.empty_cache()


if __name__ == "__main__":
    test_zero_pytorch_cuda_subprocess_and_vram()
    test_parity_codec_agreement_autogrow_and_latency()
    print("\nALL W2V-BERT ENGINE TESTS PASSED!")
