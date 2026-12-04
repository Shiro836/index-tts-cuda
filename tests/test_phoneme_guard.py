import numpy as np
import torch

from indextts.utils.phoneme_guard import (
    PhoneticScanner,
    bleep_tensor,
    bleep_waveform,
    mark_censored_words,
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
