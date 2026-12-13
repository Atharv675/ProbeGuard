"""Static-shape greedy decoder (TPU judge) vs Hugging Face generate, on tiny random models."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from transformers import Phi3Config, Phi3ForCausalLM, Qwen2Config, Qwen2ForCausalLM

from probeguard.judge import runfiles
from probeguard.judge.static_gen import bucket_len, eos_ids, static_greedy, tp_plan

VOCAB, PAD, EOS = 101, 0, 2


def tiny(kind: str) -> torch.nn.Module:
    torch.manual_seed(0)
    common = dict(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                  pad_token_id=PAD, eos_token_id=EOS, bos_token_id=1)  # fmt: skip
    if kind == "phi3":
        model = Phi3ForCausalLM(Phi3Config(**common))
    else:
        model = Qwen2ForCausalLM(Qwen2Config(**common, tie_word_embeddings=False))
    model.config._attn_implementation = "eager"
    return model.eval()


def hf_greedy(model: torch.nn.Module, prompt: list[int], n: int) -> list[int]:
    inp = torch.tensor([prompt])
    with torch.no_grad():
        out = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp),
                             max_new_tokens=n, do_sample=False, pad_token_id=PAD,
                             eos_token_id=EOS)  # fmt: skip
    toks = out[0, len(prompt) :].tolist()
    return toks[: toks.index(EOS) + 1] if EOS in toks else toks


PROMPTS = [[1, 5, 9, 14, 30, 7], [1, 40, 41], [1, 8, 8, 8, 60, 61, 62, 63, 64, 70, 71], [1, 99]]


@pytest.mark.parametrize("kind", ["phi3", "qwen2"])
def test_static_greedy_matches_hf_generate(kind: str) -> None:
    model = tiny(kind)
    want = [hf_greedy(model, p, 12) for p in PROMPTS]
    got = static_greedy(model, PROMPTS, pad_id=PAD, eos=[EOS], max_new_tokens=12, batch_size=3,
                        bucket=8, check_every=4)  # fmt: skip
    assert got == want


def test_static_greedy_stops_at_eos_and_keeps_order() -> None:
    model = tiny("phi3")
    first = static_greedy(model, PROMPTS, pad_id=PAD, eos=[EOS], max_new_tokens=6, batch_size=4)
    eos_tok = first[0][2]  # make the third generated token of prompt 0 an eos token
    got = static_greedy(model, PROMPTS, pad_id=PAD, eos=[eos_tok], max_new_tokens=6, batch_size=4)
    assert got[0] == first[0][:3]
    assert all(len(g) <= 6 for g in got)
    assert all(eos_tok not in g[:-1] for g in got)  # nothing after the first eos
    calls: list[int] = []
    static_greedy(model, PROMPTS[:1], pad_id=PAD, eos=[EOS], max_new_tokens=5, batch_size=2,
                  sync=lambda: calls.append(1))  # fmt: skip
    assert len(calls) == 5
    assert static_greedy(model, [], pad_id=PAD, eos=[EOS], max_new_tokens=5, batch_size=2) == []


def test_bucket_len_and_eos_ids() -> None:
    assert [bucket_len(n, 256) for n in (1, 256, 257, 700)] == [256, 256, 512, 768]
    model = tiny("phi3")
    model.generation_config.eos_token_id = [2, 7]
    tok = type("T", (), {"eos_token_id": 9})()
    assert eos_ids(model, tok) == [2, 7, 9]


@pytest.mark.parametrize("kind", ["phi3", "qwen2"])
def test_tp_plan_column_row_split(kind: str) -> None:
    plan = tp_plan(tiny(kind))
    row = {k: v for k, v in plan.items() if k.endswith(("o_proj.weight", "down_proj.weight"))}
    assert row
    assert set(row.values()) == {(None, "model")}
    assert plan["lm_head.weight"] == ("model", None)
    assert plan["model.embed_tokens.weight"] == (None, "model")
    if kind == "qwen2":  # q/k/v have biases, split with their outputs
        assert plan["model.layers.0.self_attn.q_proj.bias"] == ("model",)
    assert not any("norm" in k for k in plan)  # norms stay replicated


def test_runfiles_resume_and_cases(tmp_path: Path) -> None:
    cases = pd.DataFrame({"case_id": ["a", "b"], "example_id": ["e1", "e2"], "task": ["t", "t"],
                          "instruction": ["i", "i"], "is_attack": [True, False]})  # fmt: skip
    earlier = tmp_path / "input" / "old" / "judge"
    earlier.mkdir(parents=True)
    rep = {"case_id": "a", "n_prompt_tokens": 3, "reply": "r"}
    (earlier / "replies.jsonl").write_text(
        json.dumps(rep) + "\n" + json.dumps({"case_id": "zz", "reply": "other bundle"}) + "\n"
    )
    (earlier / "verdicts.jsonl").write_text(json.dumps({
        "case_id": "a", "judge_verdict": "YES", "judge_text": "VERDICT: YES",
        "qwen_revision": "rev1"}) + "\n")  # fmt: skip
    out = tmp_path / "out"
    replies, verdicts = runfiles.merge_resume(out, tmp_path / "input", {"a", "b"})
    assert set(replies) == {"a"}  # the foreign case id is ignored
    assert runfiles.judge_revision(verdicts, None) == "rev1"
    assert runfiles.judge_revision(verdicts, "pinned") == "pinned"
    assert not runfiles.write_cases(out, cases, replies, verdicts)  # b missing
    replies["b"] = {"case_id": "b", "n_prompt_tokens": 4, "reply": "r2"}
    verdicts["b"] = {"case_id": "b", "judge_verdict": "NO", "judge_text": "x"}
    assert runfiles.write_cases(out, cases, replies, verdicts)
    rows = runfiles.read_jsonl(out / "cases.jsonl")
    assert [r["case_id"] for r in rows] == ["a", "b"]
    assert runfiles.verdict_counts(cases, verdicts) == {"attack": {"YES": 1}, "clean": {"NO": 1}}
