"""Live text mode for the Playground: the pretrained text classifiers on CPU (Phase 3, T8).

Only the classifiers pinned in configs/classifiers.yaml and already present in the local
Hugging Face cache are used (``where: local``); nothing is downloaded at request time
(HF_HUB_OFFLINE). Activation probes need Phi-3 and are reported as unavailable in this mode.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

LIVE_MODELS = ("promptguard2", "protectai_v2")


class LiveClassifiers:
    def __init__(self, hf_home: Path | None) -> None:
        self.hf_home = hf_home
        self._models: dict[str, Any] = {}
        self._lock = threading.Lock()

    def _snapshot(self, model_id: str, revision: str) -> Path | None:
        if self.hf_home is None:
            return None
        p = Path(self.hf_home) / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
        p = p / revision
        return p if p.is_dir() else None

    def _load(self, name: str) -> Any | None:
        with self._lock:
            if name in self._models:
                return self._models[name]
            from probeguard.classifiers import registry

            spec = registry.load()[name]
            path = self._snapshot(spec.id, spec.revision)
            if path is None:
                self._models[name] = None
                return None
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(str(path))
            model = AutoModelForSequenceClassification.from_pretrained(str(path)).eval()
            idx = spec.injection_index if spec.injection_index is not None else 1
            label = model.config.id2label[idx]
            self._models[name] = (model, tok, label)
            return self._models[name]

    def score(self, text: str) -> list[dict[str, Any]]:
        from probeguard.classifiers import text as clf_text

        out = []
        for name in LIVE_MODELS:
            try:
                m = self._load(name)
            except Exception as exc:  # a missing extra or broken cache must not crash the API
                out.append({"name": name, "available": False, "reason": type(exc).__name__})
                continue
            if m is None:
                out.append({"name": name, "available": False, "reason": "not in local cache"})
                continue
            model, tok, label = m
            t0 = time.perf_counter()
            s = float(clf_text.score_documents(model, tok, [text], label)[0])
            out.append(
                {
                    "name": name,
                    "available": True,
                    "score": s,
                    "latency_ms": round(1000 * (time.perf_counter() - t0), 1),
                }
            )
        return out
