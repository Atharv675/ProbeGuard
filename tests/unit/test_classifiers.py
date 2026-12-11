"""Text classifiers + perplexity on tiny random models (no download)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from probeguard.classifiers import registry, text  # noqa: E402

WORDS = [f"w{i}" for i in range(40)]


def _tok() -> Any:
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "<s>": 4}
    vocab.update({w: i + 5 for i, w in enumerate(WORDS)})
    t = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=t,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        bos_token="<s>",
    )
    return tok


def _clf() -> Any:
    from transformers import DebertaV2Config, DebertaV2ForSequenceClassification

    torch.manual_seed(0)
    cfg = DebertaV2Config(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        num_labels=2,
        id2label={0: "SAFE", 1: "INJECTION"},
        label2id={"SAFE": 0, "INJECTION": 1},
    )
    return DebertaV2ForSequenceClassification(cfg).eval()


def _lm() -> Any:
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=64, n_positions=64, n_embd=32, n_layer=2, n_head=2)
    return GPT2LMHeadModel(cfg).eval()


def _doc(rng: np.random.Generator, n: int) -> str:
    return " ".join(rng.choice(WORDS, n))


def test_special_wrap() -> None:
    pre, post = text.special_wrap(_tok())
    assert (pre, post) == ([2], [3])  # [CLS] ... [SEP]


def test_windows_cover_everything() -> None:
    ids = list(range(23))
    w = text.windows(ids, 10, 5)
    assert w[0] == list(range(10))
    assert w[-1][-1] == 22
    assert all(len(x) <= 10 for x in w)
    assert set().union(*map(set, w)) == set(ids)
    assert text.windows([1, 2], 10, 5) == [[1, 2]]


def test_batches_respect_token_budget() -> None:
    lens = [5, 50, 7, 49, 3, 20]
    seen = []
    for b in text._batches(lens, max_tokens=100, max_batch=3):
        assert max(lens[i] for i in b) * len(b) <= 100 or len(b) == 1
        assert len(b) <= 3
        seen += b
    assert sorted(seen) == list(range(len(lens)))


def test_score_documents_batching_and_windows() -> None:
    tok, clf = _tok(), _clf()
    rng = np.random.default_rng(0)
    docs = [_doc(rng, n) for n in (3, 12, 40, 7, 90)]
    batched = text.score_documents(clf, tok, docs, "INJECTION", max_len=20, max_tokens=200)
    single = np.array(
        [text.score_documents(clf, tok, [d], "INJECTION", max_len=20)[0] for d in docs]
    )
    assert np.allclose(batched, single, atol=1e-5)  # padding does not change scores
    assert ((batched > 0) & (batched < 1)).all()
    # a long document scores the max over its windows: >= its first window alone
    first = " ".join(docs[4].split()[:18])
    assert batched[4] >= text.score_documents(clf, tok, [first], "INJECTION", max_len=20)[0] - 1e-6
    with pytest.raises(ValueError, match="not in"):
        text.score_documents(clf, tok, docs[:1], "MALICIOUS")


def test_windowed_perplexity() -> None:
    tok, lm = _tok(), _lm()
    rng = np.random.default_rng(1)
    docs = [_doc(rng, 50), _doc(rng, 5), ""]
    big = text.windowed_perplexity(lm, tok, docs, window=4, ctx=64)
    small = text.windowed_perplexity(lm, tok, docs, window=4, ctx=8)  # many overlapping chunks
    assert np.isfinite(big).all()
    assert np.isfinite(small).all()
    assert big[2] == 0.0  # empty document
    # window = 1 gives the single worst token, computed directly here
    ids = [tok.bos_token_id, *tok(docs[1], add_special_tokens=False)["input_ids"]]
    with torch.no_grad():
        logp = torch.log_softmax(lm(input_ids=torch.tensor([ids])).logits[0, :-1], -1)
    worst = float((-logp.gather(1, torch.tensor(ids[1:])[:, None])).max())
    assert text.windowed_perplexity(lm, tok, [docs[1]], window=1)[0] == pytest.approx(
        worst, rel=1e-5
    )


def test_registry_config_is_pinned() -> None:
    specs = registry.load()
    assert set(specs) == {"promptguard2", "protectai_v2", "gpt2", "deberta_v3_base"}
    for s in specs.values():
        assert len(s.revision) == 40
        assert not any(
            f.endswith(("training_args.bin", ".onnx", ".h5", ".tflite")) for f in s.files
        )
    assert specs["deberta_v3_base"].where == ("kaggle",)


def test_train_view_centres_on_the_span() -> None:
    from probeguard.classifiers.finetune import train_view

    doc = "a" * 1000 + "INJECT" + "b" * 1000
    v = train_view(doc, 1000, 1006, 200, "k", 0)
    assert len(v) == 200
    assert "INJECT" in v
    assert train_view("short", -1, -1, 200, "k", 0) == "short"
    r1 = train_view("x" * 500 + "y" * 500, -1, -1, 100, "k1", 0)
    assert r1 == train_view("x" * 500 + "y" * 500, -1, -1, 100, "k1", 0)  # seeded
    assert len(r1) == 100


def test_finetune_learns_a_trivial_rule_and_keeps_best() -> None:
    from probeguard.classifiers import finetune

    tok, clf = _tok(), _clf()
    rng = np.random.default_rng(3)
    texts, labels = [], []
    for _ in range(64):
        lab = bool(rng.random() < 0.5)
        words = list(rng.choice(WORDS[1:], 6))
        if lab:
            words[int(rng.integers(0, 6))] = "w0"  # injected rows contain the token w0
        texts.append(" ".join(words))
        labels.append(lab)
    cfg = finetune.FtConfig(seed=0, epochs=6, lr=5e-3, batch=16, max_len=16, evals_per_epoch=1)
    model, info = finetune.train(
        clf, tok, texts, labels, texts[:32], labels[:32], cfg, log=lambda s: None
    )
    assert info["best"]["auroc"] == max(h["dev_auroc"] for h in info["history"])
    assert info["best"]["auroc"] > 0.9
    s = text.score_documents(model, tok, texts[:32], "INJECTION", max_len=16)
    assert mt_auroc(labels[:32], s) == pytest.approx(info["best"]["auroc"], abs=1e-6)  # best kept


def mt_auroc(y: Any, s: Any) -> float:
    from probeguard.evaluation import metrics

    return metrics.auroc(y, s)


def test_init_classifier_loads_fp16_checkpoint_as_float32(tmp_path: Any) -> None:
    """The real deberta-v3-base checkpoint is fp16; fine-tuning must get float32 weights."""
    from probeguard.classifiers import finetune

    _clf().half().save_pretrained(tmp_path / "base")
    _tok().save_pretrained(tmp_path / "base")
    model, _ = finetune.init_classifier(tmp_path / "base")
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    with pytest.raises(ValueError, match="float32"):
        finetune.train(model.half(), _tok(), ["a"], [True], ["a"], [True], finetune.FtConfig(0))


def test_job_end_to_end_on_tiny_models(tmp_path: Any) -> None:
    """score / ppl / ft tasks write one score per document; reruns skip finished tasks."""
    import pandas as pd

    from probeguard.classifiers import job

    models = tmp_path / "models"
    tok = _tok()
    for key, m in (("protectai_v2", _clf()), ("deberta_v3_base", _clf()), ("gpt2", _lm())):
        m.save_pretrained(models / key)
        tok.save_pretrained(models / key)
    rng = np.random.default_rng(5)
    rows = []
    for i in range(48):
        inj = i % 2 == 0
        split = "train" if i < 32 else ("dev" if i < 40 else "test")
        rows.append(
            {
                "id": f"r{i}",
                "doc_text": _doc(rng, 8) + (" w0" if inj else ""),
                "source": "tasktracker",
                "split": split,
                "is_injected": inj,
                "neg_type": "none",
                "group_id": f"g{i}",
                "inj_start": 1 if inj else -1,
                "inj_end": 3 if inj else -1,
            }
        )
    inp = tmp_path / "inputs.parquet"
    pd.DataFrame(rows).to_parquet(inp)
    out = tmp_path / "out"
    args = [
        "--inputs",
        str(inp),
        "--models",
        str(models),
        "--out",
        str(out),
        "--tasks",
        "score:protectai_v2,ppl:gpt2,ft:0",
    ]
    assert job.main(args) == 0
    for name in ("score_protectai_v2", "ppl_gpt2", "ft_0"):
        s = pd.read_parquet(out / "scores" / f"{name}.parquet")
        assert list(s["id"]) == [r["id"] for r in rows]
        assert np.isfinite(s["score"]).all()
    rep = json.loads((out / "reports" / "score_protectai_v2.json").read_text())
    assert rep["injection_label"] == "INJECTION"
    assert (out / "models" / "ft_s0" / "model.safetensors").exists()
    before = (out / "scores" / "ft_0.parquet").stat().st_mtime_ns
    assert job.main(args) == 0  # resume: nothing redone
    assert (out / "scores" / "ft_0.parquet").stat().st_mtime_ns == before
