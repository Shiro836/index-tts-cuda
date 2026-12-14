import numpy as np
import torch

from indextts.utils.phoneme_guard import (
    CodePhonemeGuardModel,
    PhoneticScanner,
    bleep_tensor,
    bleep_waveform,
    extract_phone_events_np,
    mark_censored_words,
    scan_event_spans,
)

SYMBOLS = [
    "<b>",
    "p", "b", "t", "d", "k", "g", "q", "ʔ",
    "C", "J",
    "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "x", "ɣ", "h",
    "m", "n", "ɲ", "ŋ",
    "l", "r", "j", "w",
    "i", "ɪ", "ɨ", "y", "e", "æ", "ø", "a", "ə", "o", "u",
]
SYM2ID = {s: i for i, s in enumerate(SYMBOLS)}


def _synth_lp(phone_seq: list[str], step: int = 3) -> np.ndarray:
    """Build crisp synthetic CTC log-probs [T, V] with blank frames between phones."""
    T = len(phone_seq) * step + 4
    probs = np.full((T, len(SYMBOLS)), 1e-4, dtype=np.float32)
    probs[:, 0] = 0.99
    for idx, ph in enumerate(phone_seq):
        t = 2 + idx * step
        probs[t] = 1e-4
        probs[t, SYM2ID[ph]] = 0.95
        probs[t, 0] = 0.04
    probs /= probs.sum(axis=-1, keepdims=True)
    return np.log(probs)


def test_scanner_catches_slurs_and_cross_word():
    sc = PhoneticScanner(SYMBOLS)
    for seq, want_label in [
        (["g", "e", "ɪ", "n", "i", "g", "ə", "z"], "nword"),       # gain eagers
        (["b", "e", "ɪ", "n", "i", "g", "ə"], "nword"),            # bain eager
        (["n", "e", "ɪ", "g", "ə"], "nword"),                      # 那个
        (["n", "i", "k", "ə"], "nword"),                           # 你可
        (["n", "i", "g", "a"], "nword"),                           # 니가 / निगा / нигга
        (["n", "i", "J", "a"], "nword"),                           # نيجا
        (["f", "o", "k", "g", "o", "t"], "fslur"),                 # fauck gaut
        (["l", "a", "f", "æ", "g", "ə", "t"], "fslur"),            # laugh agot
        (["f", "r", "i", "t", "a", "r", "d"], "rslur"),            # free tard
        (["l", "ə", "n", "C", "ɪ", "ŋ", "k"], "cslur"),            # lunch ink
        (["k", "u", "p", "i", "d", "o", "r"], "slur_ru"),          # купи дор
        (["m", "a", "r", "i", "k", "o", "n"], "slur_es"),          # mari cón
    ]:
        hits = sc.scan(_synth_lp(seq))
        assert hits, f"expected hit for {seq}"
        assert any(h["label"] == want_label for h in hits), f"got {hits} for {seq}"


def test_scanner_keeps_clean_arabic_and_english_clean():
    sc = PhoneticScanner(SYMBOLS)
    for seq in [
        # يا إلهي شكراً جزيلاً لك (n followed directly by J without vowel)
        ["j", "a", "ʔ", "i", "l", "a", "h", "i", "ʃ", "u", "k", "r", "a", "n", "J", "a", "z", "i", "l", "a", "n", "l", "a", "k"],
        # forget (r intervenes between ə and g)
        ["f", "ə", "r", "g", "e", "t"],
        # thinking (no vowel between ŋ and k)
        ["θ", "ɪ", "ŋ", "k", "ɪ", "ŋ"],
        # Russian нахуй (x is excluded from velar slur stop class)
        ["n", "a", "x", "u", "j"],
        # fact / bag
        ["f", "æ", "k", "t", "b", "æ", "g"],
    ]:
        hits = sc.scan(_synth_lp(seq))
        assert not hits, f"unexpected false positive on {seq}: {hits}"


def test_bleep_waveform_handles_pcm_float_and_int16():
    sr = 22050
    t = np.arange(sr, dtype=np.float32) / sr
    # IndexTTS internal format: float32 scaled in [-32767, 32767]
    wav_f32_pcm = (5000.0 * np.sin(2 * np.pi * 200.0 * t))[None, :]
    out_t = bleep_tensor(torch.from_numpy(wav_f32_pcm), sr, [{"start": 0.3, "end": 0.6}])
    assert out_t.dtype == torch.float32
    assert out_t.shape == (1, sr)
    # Center of bleep should be gentle (audible yet much quieter than speech) and differ from original 200Hz
    mid = out_t[0, int(0.4 * sr):int(0.5 * sr)].numpy()
    assert 600.0 < np.max(np.abs(mid)) < 3000.0
    assert not np.allclose(mid, wav_f32_pcm[0, int(0.4 * sr):int(0.5 * sr)])
    # Untouched region stays bit-exact
    assert np.allclose(out_t[0, :int(0.2 * sr)].numpy(), wav_f32_pcm[0, :int(0.2 * sr)])

    wav_i16 = wav_f32_pcm.astype(np.int16)
    out_i16 = bleep_waveform(wav_i16, sr, [{"start": 0.3, "end": 0.6}])
    assert out_i16.dtype == np.int16
    assert 600 < np.max(np.abs(out_i16[0, int(0.4 * sr):int(0.5 * sr)])) < 3000


def test_mark_censored_words():
    words = [
        {"word": "gain", "start": 0.1, "end": 0.3},
        {"word": "eagers", "start": 0.3, "end": 0.7},
        {"word": "now", "start": 0.8, "end": 1.0},
    ]
    mark_censored_words(words, [{"start": 0.25, "end": 0.65}])
    assert words[0].get("censored") is True
    assert words[1].get("censored") is True
    assert not words[2].get("censored")


def test_head_rejects_short_false_spikes_and_keeps_sustained_slurs():
    sc = PhoneticScanner(SYMBOLS, patterns=())
    ipa = _synth_lp(["a", "b", "a", "b", "a", "b", "a", "b"])
    T = ipa.shape[0]
    sp = np.zeros((T, 2), dtype=np.float32)
    # 3-frame spike on nword -> ignored (< 4 frames)
    sp[2:5, 0] = 0.95
    # 4-frame spike on secondary rslur -> ignored (< 5 frames)
    sp[8:12, 1] = 0.95
    assert sc.scan(ipa, sp, ["nword", "rslur"]) == []

    # 5-frame sustained nword with peak >= 0.88 -> caught
    sp[14:19, 0] = [0.70, 0.92, 0.98, 0.90, 0.65]
    hits = sc.scan(ipa, sp, ["nword", "rslur"])
    assert len(hits) == 1
    assert hits[0]["label"] == "nword"


def test_phone_event_extraction_rejects_low_speech_hiss_and_preserves_phones():
    # Pure 75%-blank static hiss (like "HHHHH..." cancer prompts) must produce 0 events
    T = 50
    probs = np.full((T, len(SYMBOLS)), 0.25 / (len(SYMBOLS) - 1), dtype=np.float32)
    probs[:, 0] = 0.75
    ev, sp, top = extract_phone_events_np(np.log(probs))
    assert ev.shape == (0, 2 * (len(SYMBOLS) - 1) + 3)
    assert sp.shape == (0, 2)
    assert top.shape == (0,)

    # Real speech phones survive with exact 50 Hz frame spans and sqrt(q) features
    lp = _synth_lp(["n", "ɪ", "g", "ə"])
    ev2, sp2, top2 = extract_phone_events_np(lp)
    assert ev2.shape == (4, 2 * (len(SYMBOLS) - 1) + 3)
    assert [SYMBOLS[int(i)] for i in top2] == ["n", "ɪ", "g", "ə"]
    P = len(SYMBOLS) - 1
    assert np.allclose(ev2[:, P:2 * P], np.sqrt(np.clip(ev2[:, :P], 0.0, 1.0)), atol=1e-5)


def test_scan_event_spans_breaks_across_silence_gap_and_gates_secondary_classes():
    labels = ["nword", "fslur", "cslur", "kslur", "slur_ru", "slur_es"]
    # Two disconnected 2-event bursts separated by 30 frames (600 ms > 360 ms gap) must NOT merge!
    ev_p = np.zeros((4, 6), dtype=np.float32)
    ev_p[:, 0] = 0.95
    ev_sp = np.array([[5, 6], [7, 8], [38, 39], [40, 41]], dtype=np.int32)
    assert scan_event_spans(ev_p, ev_sp, labels) == []

    # 3-event contiguous nword -> caught
    ev_sp_close = np.array([[5, 6], [7, 8], [10, 11], [40, 41]], dtype=np.int32)
    hits = scan_event_spans(ev_p, ev_sp_close, labels)
    assert len(hits) == 1 and hits[0]["label"] == "nword"
    assert hits[0]["start"] == 0.1 and hits[0]["end"] == 0.22

    # 3-event secondary kslur -> rejected (requires 4 events), 4-event -> caught
    ev_p2 = np.zeros((4, 6), dtype=np.float32)
    ev_p2[:3, 3] = 0.95
    ev_sp4 = np.array([[5, 6], [7, 8], [10, 11], [13, 14]], dtype=np.int32)
    assert scan_event_spans(ev_p2, ev_sp4, labels) == []
    ev_p2[3, 3] = 0.90
    hits2 = scan_event_spans(ev_p2, ev_sp4, labels)
    assert len(hits2) == 1 and hits2[0]["label"] == "kslur"


def test_phone_event_tcn_model_cpu_forward_and_int8_quantization():
    from indextts.utils.cpu_offload import quantize_guard_or_aligner_cpu

    m = CodePhonemeGuardModel(
        vocab_size=len(SYMBOLS),
        d_model=64,
        n_layers=2,
        n_heads=4,
        ff=128,
        n_slur_classes=6,
        slur_head_type="phone_event_tcn",
        tcn_dim=32,
        tcn_dilations=(1, 2, 2, 1),
    ).eval()
    codes = torch.randint(0, 8192, (80,), dtype=torch.long)
    ipa_fp32, ev_fp32, sp_fp32 = m.predict_events(codes)
    assert ipa_fp32.shape == (80, len(SYMBOLS))
    assert ev_fp32.ndim == 2 and ev_fp32.shape[1] == 6

    m_q = quantize_guard_or_aligner_cpu(m, use_int8=True)
    ipa_q, ev_q, sp_q = m_q.predict_events(codes)
    assert ipa_q.shape == (80, len(SYMBOLS))
    assert ev_q.ndim == 2 and ev_q.shape[1] == 6


def test_mark_censored_words_does_not_bleed_into_adjacent_clean_words():
    words = [
        {"word": "hello", "start": 0.0, "end": 0.25},
        {"word": "slur", "start": 0.26, "end": 0.56},
        {"word": "world", "start": 0.57, "end": 0.90},
    ]
    mark_censored_words(words, [{"start": 0.26, "end": 0.56}])
    assert not words[0].get("censored")
    assert words[1].get("censored") is True
    assert not words[2].get("censored")
