"""Tests for v3 <|lang:xx|> CONTROL tag detection, prepending, and mixed-script routing."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from indextts.infer_vllm_v2 import GptView, IndexTTS2, _extract_lang_tags
from indextts.lang_router import RE_NON_LATIN_SCRIPT, LangRouter
from indextts.text_frontend_serve import sanitize, tokenizer_language_hint
from indextts.utils.front import TextNormalizer, TextTokenizer

def _first_existing(*paths: str) -> str:
    for p in paths:
        if os.path.isfile(p):
            return p
    return paths[0]


V3_BPE = _first_existing(
    "/home/forsen/repos/index-finetune/tokenizers/bpe_frozen_v2.model",
    "/home/forsen/tts_models/lora_v3_step24000/bpe.model",
)
V1_BPE = _first_existing(
    "/home/forsen/repos/index-finetune/tokenizers/bpe_frozen_v1.model",
    "/home/forsen/tts_models/lora_v2_step12000/bpe.model",
)
BASE_BPE = _first_existing(
    "/home/forsen/repos/index-finetune/checkpoints_base/bpe.model",
    "/home/forsen/tts_models/base_pristine/bpe.model",
)


@pytest.mark.skipif(not os.path.isfile(V3_BPE), reason="bpe_frozen_v2.model not on disk")
def test_extract_lang_tags_from_v3_bpe():
    norm = TextNormalizer()
    tok = TextTokenizer(V3_BPE, norm)
    tags = _extract_lang_tags(tok)
    assert len(tags) == 39
    assert tags["ru"] == 20466
    assert tags["hu"] == 20482
    assert tags["hi"] == 20504
    assert "en" not in tags and "zh" not in tags
    view = GptView("adapter", SimpleNamespace(max_text_tokens=600), tok, "/tmp/v3")
    assert view.lang_tag_id("sv-SE") == view.lang_tag_id("sv") == 20480
    assert view.lang_tag_id("en") is None


@pytest.mark.skipif(not os.path.isfile(V1_BPE), reason="bpe_frozen_v1.model not on disk")
def test_v1_v2_and_base_tokenizers_have_no_lang_tags():
    norm = TextNormalizer()
    for p in (V1_BPE, BASE_BPE):
        if os.path.isfile(p):
            tok = TextTokenizer(p, norm)
            assert _extract_lang_tags(tok) == {}


@pytest.mark.skipif(
    not (os.path.isfile(V3_BPE) and os.path.isfile(BASE_BPE)),
    reason="v3/base bpe models not on disk",
)
def test_plan_sentences_prepends_tag_on_adapter_only_and_routes_mixed_thai():
    norm = TextNormalizer()
    tok_v3 = TextTokenizer(V3_BPE, norm)
    tok_base = TextTokenizer(BASE_BPE, norm)

    base_view = GptView("base", SimpleNamespace(max_text_tokens=600), tok_base, "/tmp/base")
    adapter_view = GptView("adapter", SimpleNamespace(max_text_tokens=600), tok_v3, "/tmp/v3")

    class _FakeModel:
        def predict(self, text, k=-1):
            return (["__label__eng_Latn"], [0.99])

    tts = IndexTTS2.__new__(IndexTTS2)
    tts.dual_mode = True
    tts.use_lang_tag = True
    tts.tokenizer = tok_v3
    tts.views = {"base": base_view, "adapter": adapter_view}
    tts._default_view = adapter_view
    tts.router = LangRouter(None, model=_FakeModel())
    tts._route = tts.router.route
    tts._re_non_latin = RE_NON_LATIN_SCRIPT
    tts._sanitize = sanitize
    tts._lang_hint = tokenizer_language_hint

    # Mixed EN + unspaced Thai (1 alpha-word run!) must NOT inherit dominant "en"
    plans = tts._plan_sentences(
        "Hello my friend today. เช้าวันนี้อากาศแจ่มใสมาก",
        language=None,
        max_text_tokens_per_sentence=120,
    )
    assert len(plans) == 2
    assert plans[0]["language"] == "en"
    assert plans[0]["view"] is base_view
    assert plans[0]["token_ids"][0] < 12000  # NO lang tag on base!

    assert plans[1]["language"] == "th"
    assert plans[1]["view"] is adapter_view
    assert plans[1]["token_ids"][0] == adapter_view.lang_tag_id("th")

    # Budget reservation: tight budget=10 must still keep total len(token_ids) <= 10 including tag!
    adapter_view.model.max_text_tokens = 10
    plans_tight = tts._plan_sentences(
        "A zöld erdő szélén egy különös, őszi szél fúj, miközben a fény lassan elhalványul.",
        language="hu",
        max_text_tokens_per_sentence=10,
    )
    assert len(plans_tight) >= 2
    for p in plans_tight:
        assert p["token_ids"][0] == adapter_view.lang_tag_id("hu")
        assert len(p["token_ids"]) <= 10
