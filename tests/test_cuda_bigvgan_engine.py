"""Tests & benchmarks for Pure C++/CUDA BigVGAN-v2 Engine (CudaBigVGANEngine)."""

from __future__ import annotations

import json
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

BIGVGAN_DIR = Path("/home/forsen/repos/index-finetune/vllm_models/base_components/bigvgan")
REAL_WAV_PATH = Path("/home/forsen/repos/index-finetune/eval_out/ab_prod_vs_ultra/unseen_refs/t800.wav")


def _waveform_metrics(pred: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    p = pred.astype(np.float64).ravel()
    r = ref.astype(np.float64).ravel()
    assert p.shape == r.shape, f"Shape mismatch: {p.shape} vs {r.shape}"
    diff = p - r
    cos = float(np.dot(p, r) / (np.linalg.norm(p) * np.linalg.norm(r) + 1e-12))
    snr = float(10.0 * np.log10((np.sum(r * r) + 1e-12) / (np.sum(diff * diff) + 1e-12)))
    mad = float(np.max(np.abs(diff)))
    return cos, snr, mad


def _make_synthetic_mel(T_mel: int, seed: int = 1234) -> np.ndarray:
    """Create a realistic synthetic log-mel spectrogram [80, T_mel] (smooth formant + harmonic envelope)."""
    rng = np.random.default_rng(seed + T_mel)
    # Smooth frequency profile (speech-like spectral tilt from -2 at low mels to -9 at high mels)
    freq_tilt = np.linspace(-2.0, -9.5, 80, dtype=np.float32)[:, None]
    t = np.linspace(0.0, max(1.0, T_mel / 86.0), T_mel, dtype=np.float32)[None, :]
    f_idx = np.linspace(0.0, 1.0, 80, dtype=np.float32)[:, None]
    # Modulated formant ridges + smooth random trajectory
    formants = (
        2.2 * np.exp(-((f_idx - (0.18 + 0.05 * np.sin(2.5 * t))) ** 2) / 0.008)
        + 1.8 * np.exp(-((f_idx - (0.42 + 0.08 * np.cos(1.7 * t))) ** 2) / 0.012)
        + 1.2 * np.exp(-((f_idx - (0.70 + 0.06 * np.sin(3.1 * t))) ** 2) / 0.015)
    ).astype(np.float32)
    raw_noise = rng.normal(0.0, 0.8, size=(80, T_mel)).astype(np.float32)
    # 5-tap smoothing along time when T_mel >= 5
    if T_mel >= 5:
        kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
        smooth_noise = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 1, raw_noise)
    else:
        smooth_noise = raw_noise * 0.4
    mel = np.clip(freq_tilt + formants + smooth_noise, -11.5, 0.5)
    return np.ascontiguousarray(mel, dtype=np.float32)


def _extract_real_mel(T_target: int) -> np.ndarray:
    """Extract real 22.05kHz 80-band log-mel from t800.wav (tiling cleanly if longer)."""
    import librosa
    import soundfile as sf
    import torch
    from indextts.s2mel.modules.audio import mel_spectrogram

    wav, sr = sf.read(str(REAL_WAV_PATH))
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    if sr != 22050:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=22050)
    wav_t = torch.from_numpy(wav).unsqueeze(0)
    mel = mel_spectrogram(wav_t, 1024, 80, 22050, 256, 1024, 0, None, center=False)[0].numpy()
    if mel.shape[1] < T_target:
        reps = (T_target + mel.shape[1] - 1) // mel.shape[1]
        mel = np.tile(mel, (1, reps))
    return np.ascontiguousarray(mel[:, :T_target], dtype=np.float32)


def test_zero_pytorch_cuda_subprocess_and_vram():
    """Verify CudaBigVGANEngine initializes ZERO PyTorch CUDA context and stays <= 360 MiB VRAM."""
    code = f"""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, {str(REPO_ROOT)!r})
import torch
from indextts.s2mel.cuda_bigvgan_engine import CudaBigVGANEngine

assert not torch.cuda.is_initialized(), "torch.cuda was already initialized before engine creation"
eng = CudaBigVGANEngine.from_pretrained({str(BIGVGAN_DIR)!r}, max_mel_frames=1024)
vram_bytes = eng.vram_bytes
vram_mib = vram_bytes / (1024.0 * 1024.0)

rng = np.random.default_rng(42)
mel = rng.uniform(-10.0, 0.0, size=(80, 345)).astype(np.float32)
wav = eng.forward_numpy(mel)
assert wav.shape == (345 * 256,)
assert np.all(np.isfinite(wav))
assert wav.min() >= -1.0 and wav.max() <= 1.0
assert not torch.cuda.is_initialized(), "torch.cuda must remain uninitialized!"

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

print(f"ZERO_TORCH_CUDA_OK vram_bytes={{vram_bytes}} vram_mib={{vram_mib:.2f}} nvidia_smi_rss_mib={{rss_mib}}")
eng.close()
assert vram_mib <= 360.0, f"Engine VRAM {{vram_mib:.2f}} MiB exceeded 360 MiB budget!"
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
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stdout}\n{proc.stderr}"
    assert "ZERO_TORCH_CUDA_OK" in proc.stdout


def test_parity_synthetic_real_and_latency():
    """Full parity against PyTorch FP32 BigVGAN + device-ptr check + auto-grow + latency benchmark."""
    import torch
    from indextts.s2mel.cuda_bigvgan_engine import CudaBigVGANEngine
    from indextts.s2mel.modules.bigvgan.bigvgan import BigVGAN
    from indextts.s2mel.modules.bigvgan.env import AttrDict

    with open(BIGVGAN_DIR / "config.json") as f:
        h = AttrDict(json.load(f))

    pt_model = BigVGAN(h, use_cuda_kernel=False)
    sd = torch.load(BIGVGAN_DIR / "bigvgan_generator.pt", map_location="cpu", weights_only=False)["generator"]
    pt_model.load_state_dict(sd)
    pt_model.remove_weight_norm()
    pt_model.eval().cuda()

    eng = CudaBigVGANEngine.from_pretrained(BIGVGAN_DIR, max_mel_frames=1024)
    vram_mib = eng.vram_bytes / (1024.0 * 1024.0)
    print(f"\n[Engine VRAM] {eng.vram_bytes} bytes ({vram_mib:.2f} MiB)")
    assert vram_mib <= 360.0

    # 1. Edge cases (tiny T_mel) + standard lengths on synthetic mels
    for T_mel in [1, 7, 86, 345, 700, 956]:
        mel_np = _make_synthetic_mel(T_mel, seed=1234)
        mel_t = torch.from_numpy(mel_np).unsqueeze(0).cuda()
        with torch.no_grad():
            ref = pt_model(mel_t).squeeze().cpu().numpy()
        out_host = eng.forward_numpy(mel_np)
        cos, snr, mad = _waveform_metrics(out_host, ref)
        print(f"[Synthetic T={T_mel:4d}] cos={cos:.6f} SNR={snr:.2f} dB max_abs_diff={mad:.5f}")
        assert np.all(np.isfinite(out_host))
        assert out_host.min() >= -1.0 and out_host.max() <= 1.0
        assert cos >= 0.9995, f"Synthetic T={T_mel} cos={cos:.6f} < 0.9995"
        assert snr >= 35.0, f"Synthetic T={T_mel} SNR={snr:.2f} < 35 dB"
        assert mad < 0.02, f"Synthetic T={T_mel} max_abs_diff={mad:.5f} >= 0.02"

    # 2. Real TTS audio mel parity across 1s / 4s / 8.1s / 11.1s
    real_mels = {}
    for T_mel in [86, 345, 700, 956]:
        mel_np = _extract_real_mel(T_mel)
        real_mels[T_mel] = mel_np
        mel_t = torch.from_numpy(mel_np).unsqueeze(0).cuda()
        with torch.no_grad():
            ref = pt_model(mel_t).squeeze().cpu().numpy()
        out_host = eng.forward_numpy(mel_np)
        out_dev = eng.forward(mel_t).squeeze().cpu().numpy()
        # Verify zero-copy GPU pointer path matches host path bit-for-bit
        assert np.array_equal(out_host, out_dev), f"Host vs Device path mismatch at T={T_mel}"
        cos, snr, mad = _waveform_metrics(out_host, ref)
        dur_s = T_mel * 256 / 22050.0
        print(f"[Real t800 T={T_mel:4d} ({dur_s:4.1f}s)] cos={cos:.6f} SNR={snr:.2f} dB max_abs_diff={mad:.5f}")
        assert cos >= 0.9995, f"Real T={T_mel} cos={cos:.6f} < 0.9995"
        assert snr >= 35.0, f"Real T={T_mel} SNR={snr:.2f} < 35 dB"
        assert mad < 0.02, f"Real T={T_mel} max_abs_diff={mad:.5f} >= 0.02"

    # 3. Also compare against PyTorch BigVGAN(use_cuda_kernel=True) if compatible with this GPU
    try:
        pt_cuda = BigVGAN(h, use_cuda_kernel=True)
        pt_cuda.load_state_dict(sd)
        pt_cuda.remove_weight_norm()
        pt_cuda.eval().cuda()
        mel_t = torch.from_numpy(real_mels[345]).unsqueeze(0).cuda()
        with torch.no_grad():
            ref_cuda = pt_cuda(mel_t).squeeze().cpu().numpy()
        out_345 = eng.forward_numpy(real_mels[345])
        cos, snr, mad = _waveform_metrics(out_345, ref_cuda)
        print(f"[Real t800 vs PT use_cuda_kernel=True T=345] cos={cos:.6f} SNR={snr:.2f} dB max_abs_diff={mad:.5f}")
        del pt_cuda
        torch.cuda.empty_cache()
    except Exception as e:
        first_line = str(e).splitlines()[0] if str(e) else repr(e)
        print(f"[INFO] Skipped PyTorch use_cuda_kernel=True check ({first_line})")

    # 4. Warmed Latency Benchmark (CUDA events, GPU-to-GPU and Host-to-Host)
    print("\n[Latency Benchmark on RTX 5090]")
    for T_mel, max_ms_gate in [(86, None), (345, 18.0), (700, None), (956, 40.0)]:
        mel_np = real_mels[T_mel]
        mel_t = torch.from_numpy(mel_np).unsqueeze(0).cuda()
        dur_s = T_mel * 256 / 22050.0

        # Warmup
        for _ in range(5):
            _ = eng.forward(mel_t)
            with torch.no_grad():
                _ = pt_model(mel_t)
        torch.cuda.synchronize()

        n_iters = 20
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)

        # CudaBigVGANEngine GPU-to-GPU (median per-call CUDA event latency)
        d2d_times = []
        for _ in range(n_iters):
            ev_start.record()
            _ = eng.forward(mel_t)
            ev_end.record()
            torch.cuda.synchronize()
            d2d_times.append(ev_start.elapsed_time(ev_end))
        cuda_d2d_ms = float(np.median(d2d_times))

        # CudaBigVGANEngine Host-to-Host (median wall time including H2D + D2H)
        h2h_times = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            _ = eng.forward_numpy(mel_np)
            h2h_times.append((time.perf_counter() - t0) * 1000.0)
        cuda_h2h_ms = float(np.median(h2h_times))

        # PyTorch FP32 BigVGAN (median per-call CUDA event latency)
        pt_times = []
        for _ in range(n_iters):
            ev_start.record()
            with torch.no_grad():
                _ = pt_model(mel_t)
            ev_end.record()
            torch.cuda.synchronize()
            pt_times.append(ev_start.elapsed_time(ev_end))
        pt_ms = float(np.median(pt_times))

        print(
            f"  T={T_mel:4d} ({dur_s:4.1f}s): "
            f"CudaEngine D2D={cuda_d2d_ms:6.2f} ms | H2H={cuda_h2h_ms:6.2f} ms | "
            f"PyTorch FP32={pt_ms:6.2f} ms | speedup={pt_ms / cuda_d2d_ms:.2f}x"
        )
        if max_ms_gate is not None:
            assert cuda_d2d_ms <= max_ms_gate, f"T={T_mel} D2D {cuda_d2d_ms:.2f} ms > {max_ms_gate} ms"
            assert cuda_h2h_ms <= max_ms_gate, f"T={T_mel} H2H {cuda_h2h_ms:.2f} ms > {max_ms_gate} ms"

    # 5. Auto-grow check (T_mel > max_mel_frames=1024)
    mel_grow = _extract_real_mel(1100)
    mel_grow_t = torch.from_numpy(mel_grow).unsqueeze(0).cuda()
    with torch.no_grad():
        ref_grow = pt_model(mel_grow_t).squeeze().cpu().numpy()
    out_grow = eng.forward_numpy(mel_grow)
    cos, snr, mad = _waveform_metrics(out_grow, ref_grow)
    print(f"[Auto-grow T=1100] cos={cos:.6f} SNR={snr:.2f} dB max_abs_diff={mad:.5f}, new_vram={eng.vram_bytes / (1024**2):.2f} MiB")
    assert cos >= 0.9995 and snr >= 35.0 and mad < 0.02

    eng.close()


if __name__ == "__main__":
    test_zero_pytorch_cuda_subprocess_and_vram()
    test_parity_synthetic_real_and_latency()
    print("\nALL BIGVGAN ENGINE TESTS PASSED!")
