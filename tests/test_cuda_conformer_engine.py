"""Tests & benchmarks for Pure C++/CUDA Conformer + Perceiver Conditioning Engine."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GPT_PTH = Path("/home/forsen/repos/index-finetune/vllm_models/base_pristine/gpt.pth")
CFG_YAML = Path("/home/forsen/repos/index-finetune/vllm_models/base_pristine/config.yaml")
W2V_DIR = Path("/home/forsen/repos/index-finetune/vllm_models/base_components/w2v-bert-2.0")
STATS_PT = Path("/home/forsen/repos/index-finetune/vllm_models/base_pristine/wav2vec2bert_stats.pt")
DREAMYBULL_WAV = Path("/home/forsen/repos/index-finetune/eval/refs_prod_wav/dreamybull.wav")
T800_WAV = Path("/home/forsen/repos/index-finetune/eval_out/ab_prod_vs_ultra/unseen_refs/t800.wav")


def _extract_real_w2v_embs() -> dict[str, "torch.Tensor"]:
    """Extract real normalized w2v-bert-2.0 embeddings [1, T, 1024] for dreamybull, t800, and 3s clip."""
    import librosa
    import torch
    from transformers import SeamlessM4TFeatureExtractor

    from indextts.s2mel.cuda_w2v_engine import CudaW2vBertEngine

    extractor = SeamlessM4TFeatureExtractor.from_pretrained(str(W2V_DIR))
    w2v = CudaW2vBertEngine.from_pretrained(W2V_DIR, STATS_PT, num_layers=17, max_frames=2048)
    out = {}
    try:
        for name, wav_path in (("dreamybull_25s", DREAMYBULL_WAV), ("t800_15s", T800_WAV)):
            audio, _ = librosa.load(str(wav_path), sr=16000)
            inp = extractor(
                torch.tensor(audio, dtype=torch.float32).unsqueeze(0),
                sampling_rate=16000,
                return_tensors="pt",
            )
            emb = w2v.get_emb(inp["input_features"].float(), inp["attention_mask"])
            out[name] = emb.contiguous()
    finally:
        w2v.close()
    out["short_3s"] = out["dreamybull_25s"][:, :150, :].contiguous()
    return out


def _metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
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


def _build_pt_reference(device: str = "cpu"):
    """Build exact FP32 PyTorch UnifiedVoice conditioning reference (same methods as model_vllm_v2.py)."""
    import torch
    import torch.nn as nn
    from omegaconf import OmegaConf

    from indextts.gpt.conformer_encoder import ConformerEncoder
    from indextts.gpt.perceiver import PerceiverResampler

    cfg = OmegaConf.load(str(CFG_YAML))
    c_cfg = dict(cfg.gpt.condition_module)
    e_cfg = dict(cfg.gpt.emo_condition_module)
    model_dim = int(cfg.gpt.model_dim)

    class _RefUnifiedVoiceCond(nn.Module):
        def __init__(self):
            super().__init__()
            self.cond_mask_pad = nn.ConstantPad1d((32, 0), True)
            self.emo_cond_mask_pad = nn.ConstantPad1d((1, 0), True)
            self.conditioning_encoder = ConformerEncoder(
                input_size=1024,
                output_size=c_cfg["output_size"],
                linear_units=c_cfg["linear_units"],
                attention_heads=c_cfg["attention_heads"],
                num_blocks=c_cfg["num_blocks"],
                input_layer=c_cfg["input_layer"],
            )
            self.perceiver_encoder = PerceiverResampler(
                model_dim,
                dim_context=c_cfg["output_size"],
                ff_mult=c_cfg["perceiver_mult"],
                heads=c_cfg["attention_heads"],
                num_latents=32,
            )
            self.emo_conditioning_encoder = ConformerEncoder(
                input_size=1024,
                output_size=e_cfg["output_size"],
                linear_units=e_cfg["linear_units"],
                attention_heads=e_cfg["attention_heads"],
                num_blocks=e_cfg["num_blocks"],
                input_layer=e_cfg["input_layer"],
            )
            self.emo_perceiver_encoder = PerceiverResampler(
                1024,
                dim_context=e_cfg["output_size"],
                ff_mult=e_cfg["perceiver_mult"],
                heads=e_cfg["attention_heads"],
                num_latents=1,
            )
            self.emovec_layer = nn.Linear(1024, model_dim)
            self.emo_layer = nn.Linear(model_dim, model_dim)

        def get_conditioning(self, speech_conditioning_input, cond_mel_lengths=None):
            h, mask = self.conditioning_encoder(
                speech_conditioning_input.transpose(1, 2), cond_mel_lengths
            )
            conds_mask = self.cond_mask_pad(mask.squeeze(1))
            return self.perceiver_encoder(h, conds_mask)

        def get_emo_conditioning(self, speech_conditioning_input, cond_mel_lengths=None):
            h, mask = self.emo_conditioning_encoder(
                speech_conditioning_input.transpose(1, 2), cond_mel_lengths
            )
            conds_mask = self.emo_cond_mask_pad(mask.squeeze(1))
            return self.emo_perceiver_encoder(h, conds_mask).squeeze(1)

        def get_emovec(self, emo_speech_conditioning_latent, emo_cond_lengths):
            emo_vec_syn_ori = self.get_emo_conditioning(
                emo_speech_conditioning_latent.transpose(1, 2), emo_cond_lengths
            )
            emo_vec_syn = self.emovec_layer(emo_vec_syn_ori)
            return self.emo_layer(emo_vec_syn)

    ref = _RefUnifiedVoiceCond()
    ckpt = torch.load(str(GPT_PTH), map_location="cpu", weights_only=True)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    prefixes = (
        "conditioning_encoder.",
        "perceiver_encoder.",
        "emo_conditioning_encoder.",
        "emo_perceiver_encoder.",
        "emovec_layer.",
        "emo_layer.",
    )
    sub_sd = {k: v.float() for k, v in sd.items() if k.startswith(prefixes)}
    ref.load_state_dict(sub_sd, strict=True)
    ref.to(device=device, dtype=torch.float32).eval()
    return ref


def test_zero_pytorch_cuda_subprocess_and_vram():
    """Verify CudaConformerEngine initializes ZERO PyTorch CUDA context and stays <= 240 MiB VRAM."""
    code = f"""
import os, subprocess, sys, time
import numpy as np
sys.path.insert(0, {str(REPO_ROOT)!r})
import torch
from indextts.gpt.cuda_conformer_engine import CudaConformerEngine

assert not torch.cuda.is_initialized(), "torch.cuda was already initialized before engine creation"
t0 = time.perf_counter()
eng = CudaConformerEngine.from_gpt_checkpoint(
    {str(GPT_PTH)!r},
    {str(CFG_YAML)!r},
    max_frames=2048,
)
load_s = time.perf_counter() - t0
bd = eng.vram_breakdown()
vram_bytes = eng.vram_bytes
vram_mib = vram_bytes / (1024.0 * 1024.0)

rng = np.random.default_rng(7)
emb = torch.from_numpy(rng.normal(0.0, 1.0, size=(1, 1249, 1024)).astype(np.float32))
cond = eng.get_conditioning(emb)
emov = eng.get_emovec(emb)

assert cond.device.type == "cpu" and cond.dtype == torch.float32
assert emov.device.type == "cpu" and emov.dtype == torch.float32
assert tuple(cond.shape) == (1, 32, 1280)
assert tuple(emov.shape) == (1, 1280)
assert torch.isfinite(cond).all()
assert torch.isfinite(emov).all()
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
    f"ZERO_TORCH_CUDA_OK load={{load_s:.2f}}s vram_bytes={{vram_bytes}} vram_mib={{vram_mib:.2f}} "
    f"(weights={{bd['weights']/1048576:.2f}} scratch={{bd['scratch']/1048576:.2f}} "
    f"cublas_ws={{bd['cublas_ws']/1048576:.2f}}) nvidia_smi_rss_mib={{rss_mib}}"
)
eng.close()
assert vram_mib <= 240.0, f"Engine VRAM {{vram_mib:.2f}} MiB exceeded 240 MiB budget!"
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


def test_parity_edge_cases_autogrow_threads_and_latency():
    """Full parity vs FP32 PyTorch UnifiedVoice, edge cases, masked cond_len, auto-grow, thread safety, and latency."""
    import torch

    from indextts.gpt.cuda_conformer_engine import CudaConformerEngine

    # 1. Extract real w2v-bert embeddings first
    real_embs = _extract_real_w2v_embs()
    print(
        "\n[Real w2v-bert Embeddings] "
        + " ".join(f"{k}={tuple(v.shape)}" for k, v in real_embs.items())
    )

    # 2. Load PyTorch FP32 reference (GPU for fast ground truth + CPU copy for reference latency)
    pt_ref_gpu = _build_pt_reference(device="cuda")
    pt_ref_cpu = _build_pt_reference(device="cpu")

    @torch.no_grad()
    def run_pt_ref(emb_cpu: torch.Tensor, cond_len: int | None = None):
        T = emb_cpu.shape[1]
        clen = T if cond_len is None else int(cond_len)
        x = emb_cpu.cuda()
        lens = torch.tensor([clen], dtype=torch.long, device="cuda")
        # Exact UnifiedVoice call semantics (model_vllm_v2.py lines 207-220, 330-335)
        cond = pt_ref_gpu.get_conditioning(x.transpose(1, 2), lens).cpu()
        emov = pt_ref_gpu.get_emovec(x, lens).cpu()
        return cond, emov

    # 3. Load CudaConformerEngine
    t0 = time.perf_counter()
    eng = CudaConformerEngine.from_gpt_checkpoint(GPT_PTH, CFG_YAML, max_frames=2048)
    load_s = time.perf_counter() - t0
    bd = eng.vram_breakdown()
    vram_mib = eng.vram_bytes / (1024.0 * 1024.0)
    print(
        f"[Engine VRAM] load={load_s:.2f}s | {eng.vram_bytes} bytes ({vram_mib:.2f} MiB) | "
        f"weights={bd['weights']/1048576:.2f} MiB, "
        f"scratch={bd['scratch']/1048576:.2f} MiB, "
        f"cublas_ws={bd['cublas_ws']/1048576:.2f} MiB"
    )
    assert vram_mib <= 240.0, f"VRAM {vram_mib:.2f} MiB > 240 MiB"

    # 4. Real audio parity (3s, 15s, 25s unmasked, and 25s masked cond_len=1024 as in infer_vllm_v2.py)
    real_cases = [
        ("short_3s", real_embs["short_3s"], None),
        ("t800_15s", real_embs["t800_15s"], None),
        ("dreamybull_25s", real_embs["dreamybull_25s"], None),
        ("dreamybull_25s_len1024", real_embs["dreamybull_25s"], 1024),
    ]
    for name, emb, clen in real_cases:
        ref_cond, ref_emo = run_pt_ref(emb, cond_len=clen)
        out_cond = eng.get_conditioning(emb, cond_lengths=clen)
        out_emo = eng.get_emovec(emb, cond_lengths=clen)

        mc = _metrics(out_cond.numpy(), ref_cond.numpy())
        me = _metrics(out_emo.numpy(), ref_emo.numpy())
        print(
            f"[Real {name:22s} T={emb.shape[1]:4d} clen={str(clen):4s}] "
            f"cond_cos={mc['cos']:.6f} (rmse={mc['rmse']:.5f} mad={mc['mad']:.4f}) | "
            f"emo_cos={me['cos']:.6f} (rmse={me['rmse']:.5f} mad={me['mad']:.4f})"
        )
        assert torch.isfinite(out_cond).all() and torch.isfinite(out_emo).all()
        assert mc["cos"] >= 0.9990, f"{name} cond_cos={mc['cos']:.6f} < 0.9990"
        assert me["cos"] >= 0.9990, f"{name} emo_cos={me['cos']:.6f} < 0.9990"

    # 5. Edge-case lengths (T_sub=1, crossing INNER_T=16, crossing OUTER_T=64)
    db = real_embs["dreamybull_25s"]
    for T_edge in (3, 4, 35, 131):
        e_in = db[:, :T_edge, :].contiguous()
        ref_cond, ref_emo = run_pt_ref(e_in)
        out_cond = eng.get_conditioning(e_in)
        out_emo = eng.get_emovec(e_in)
        mc = _metrics(out_cond.numpy(), ref_cond.numpy())
        me = _metrics(out_emo.numpy(), ref_emo.numpy())
        print(
            f"[Edge T={T_edge:4d} (T_sub={(T_edge-3)//2+1:3d})] "
            f"cond_cos={mc['cos']:.6f} | emo_cos={me['cos']:.6f}"
        )
        assert mc["cos"] >= 0.9990, f"Edge T={T_edge} cond_cos={mc['cos']:.6f} < 0.9990"
        assert me["cos"] >= 0.9990, f"Edge T={T_edge} emo_cos={me['cos']:.6f} < 0.9990"

    # 6. Auto-grow test (T = 2200 > max_frames = 2048)
    reps = (2200 + db.shape[1] - 1) // db.shape[1]
    grow_in = db.repeat(1, reps, 1)[:, :2200, :].contiguous()
    ref_cond_g, ref_emo_g = run_pt_ref(grow_in)
    out_cond_g = eng.get_conditioning(grow_in)
    out_emo_g = eng.get_emovec(grow_in)
    mcg = _metrics(out_cond_g.numpy(), ref_cond_g.numpy())
    meg = _metrics(out_emo_g.numpy(), ref_emo_g.numpy())
    print(
        f"[Auto-grow T=2200] cond_cos={mcg['cos']:.6f} | emo_cos={meg['cos']:.6f} | "
        f"new_vram={eng.vram_bytes / 1048576:.2f} MiB"
    )
    assert mcg["cos"] >= 0.9990 and meg["cos"] >= 0.9990

    # 7. Thread-safety check (4 threads racing spk & emo)
    ref_c_t8, ref_e_t8 = run_pt_ref(real_embs["t800_15s"])
    errors = []

    def worker(idx: int):
        try:
            for _ in range(3):
                c = eng.get_conditioning(real_embs["t800_15s"])
                e = eng.get_emovec(real_embs["t800_15s"])
                assert _metrics(c.numpy(), ref_c_t8.numpy())["cos"] >= 0.9990
                assert _metrics(e.numpy(), ref_e_t8.numpy())["cos"] >= 0.9990
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"Thread safety errors: {errors}"
    print("[Thread safety] 4 concurrent threads x 3 iters OK")

    # Recreate engine at default max_frames=2048 for clean latency benchmark
    eng.close()
    eng = CudaConformerEngine.from_gpt_checkpoint(GPT_PTH, CFG_YAML, max_frames=2048)

    # 8. Warmed Latency Benchmarks on RTX 5090 (H2H including H2D + compute + D2H)
    print("\n[Warmed Latency Benchmark on RTX 5090 (H2H: H2D + compute + D2H)]")
    bench_cases = [
        ("short_3s", real_embs["short_3s"], 8.0),
        ("t800_15s", real_embs["t800_15s"], 14.0),
        ("dreamybull_25s", real_embs["dreamybull_25s"], 18.0),
    ]
    for name, emb, gate_ms in bench_cases:
        emb_np = np.ascontiguousarray(emb[0].numpy(), dtype=np.float32)
        T = emb_np.shape[0]
        # Warmup
        for _ in range(5):
            _ = eng.forward_spk_numpy(emb_np)
            _ = eng.forward_emo_numpy(emb_np)

        spk_ms, emo_ms, comb_ms = [], [], []
        for _ in range(25):
            t0 = time.perf_counter()
            _ = eng.forward_spk_numpy(emb_np)
            t1 = time.perf_counter()
            _ = eng.forward_emo_numpy(emb_np)
            t2 = time.perf_counter()
            spk_ms.append((t1 - t0) * 1000.0)
            emo_ms.append((t2 - t1) * 1000.0)
            comb_ms.append((t2 - t0) * 1000.0)

        med_spk = float(np.median(spk_ms))
        med_emo = float(np.median(emo_ms))
        med_comb = float(np.median(comb_ms))
        p95_comb = float(np.percentile(comb_ms, 95))

        # Single CPU FP32 reference timing
        lens_cpu = torch.tensor([T], dtype=torch.long)
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = pt_ref_cpu.get_conditioning(emb.transpose(1, 2), lens_cpu)
            _ = pt_ref_cpu.get_emovec(emb, lens_cpu)
        cpu_ms = (time.perf_counter() - t0) * 1000.0

        print(
            f"  {name:14s} (T={T:4d}): spk={med_spk:5.2f} ms + emo={med_emo:5.2f} ms = "
            f"combined={med_comb:5.2f} ms (p95={p95_comb:5.2f} ms) | gate <= {gate_ms:4.1f} ms | "
            f"CPU FP32={cpu_ms:7.1f} ms | speedup={cpu_ms / med_comb:6.1f}x"
        )
        assert med_comb <= gate_ms, f"{name} combined latency {med_comb:.2f} ms > {gate_ms:.1f} ms!"

    eng.close()
    del pt_ref_gpu, pt_ref_cpu
    torch.cuda.empty_cache()


if __name__ == "__main__":
    test_zero_pytorch_cuda_subprocess_and_vram()
    test_parity_edge_cases_autogrow_threads_and_latency()
    print("\nALL CONFORMER + PERCEIVER ENGINE TESTS PASSED!")
