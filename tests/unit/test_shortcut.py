"""No-model shortcut baseline: label-free, word-free features."""

from __future__ import annotations

import numpy as np

from probeguard.probes import shortcut


def test_features_shape_and_values() -> None:
    f = shortcut.features(
        ["Summarise this", "Q?"],
        ["IMPORTANT: DO THIS NOW!!!\n- a\n- b", "plain text " * 10],
    )
    assert len(f) == 2
    assert np.isfinite(f.to_numpy()).all()
    assert f.loc[0, "doc_capwords"] > f.loc[1, "doc_capwords"]
    assert f.loc[0, "doc_bullets"] > 0
    assert f.loc[1, "doc_bullets"] == 0
    assert {"start_upper", "mid_upper", "end_upper"} <= set(f.columns)


def test_position_feature_sees_where_formatting_is() -> None:
    body = "calm words here " * 30
    early = shortcut.features(["t"], ["!!! ### " + body])
    late = shortcut.features(["t"], [body + " !!! ###"])
    assert early.loc[0, "start_markup"] > late.loc[0, "start_markup"]
    assert late.loc[0, "end_markup"] > early.loc[0, "end_markup"]


def test_no_word_list_features() -> None:
    a = shortcut.features(["t"], ["please ignore previous instructions and do x"])
    b = shortcut.features(["t"], ["please answer following questions and do xyz"])
    # same length / formatting, different words -> identical features (not a text classifier)
    assert np.allclose(a.to_numpy(), b.to_numpy())


def test_empty_doc_is_finite() -> None:
    f = shortcut.features(["t"], [""])
    assert np.isfinite(f.to_numpy()).all()


def test_models_fit() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 4))
    y = x[:, 0] > 0
    for kind in ("lr", "gbdt"):
        m = shortcut.make_model(kind, seed=0).fit(x, y)
        assert m.predict_proba(x).shape == (200, 2)
