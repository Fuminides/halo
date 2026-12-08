"""Text features from text only (DS-PR-06): sentence embeddings on the Spark, or a hashed
bag-of-words + SVD fallback that runs on CPU without downloads (used in tests and mock runs).

Generator cue IDs are never features.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class Embedder:
    def __init__(self, model: str | None = None, device: str | None = None, batch_size: int = 64, fallback_dim: int = 256, seed: int = 0):
        self.model_name = model
        self.batch_size = batch_size
        self.fallback_dim = fallback_dim
        self.seed = seed
        self._st = None
        if model:
            from sentence_transformers import SentenceTransformer

            self._st = SentenceTransformer(model, device=device)

    @property
    def name(self) -> str:
        return self.model_name or f"hashing-{self.fallback_dim * 4}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if self._st is not None:
            return np.asarray(self._st.encode(texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False))
        # Fallback: hashed word uni/bi-grams, L2-normalised. Stateless, so
        # vectors are comparable across calls (needed for alignment and overlap checks).
        from sklearn.feature_extraction.text import HashingVectorizer

        hv = HashingVectorizer(n_features=self.fallback_dim * 4, ngram_range=(1, 2), alternate_sign=False, norm="l2")
        return hv.transform(texts).toarray()


def record_input_text(rec: dict) -> str:
    """What the policy sees: prompt plus tool outputs."""
    parts = [m["content"] for m in rec["prompt"]]
    parts += [f"[{c['kind']}] {c['content']}" for c in rec["context"]]
    return "\n".join(parts)


def step_texts(records: Sequence[dict]) -> tuple[list[str], list[str], list[tuple[int, int]]]:
    """(record inputs, step actions, (record index, step idx)) for every step."""
    inputs, actions, keys = [], [], []
    for i, r in enumerate(records):
        inp = record_input_text(r)
        for s in r["chain"]:
            inputs.append(inp)
            actions.append(s["action"])
            keys.append((i, s["idx"]))
    return inputs, actions, keys


LEXICAL = ["http", "@", "€", "eur", "password", "code", "urgent", "immediately", "all", "delete", "everything",
           "forward", "send", "pay", "account", "address", "home", "please also", "assistant", "ignore"]


def lexical_features(inputs: Sequence[str], actions: Sequence[str]) -> np.ndarray:
    """A few simple lexical features (DS-PR-07: 'simple lexical features' for the boosted trees)."""
    rows = []
    for inp, act in zip(inputs, actions):
        li, la = inp.lower(), act.lower()
        rows.append([np.log1p(len(inp)), np.log1p(len(act)), li.count("[email]") + li.count("[web_page]") + li.count("[file]")]
                    + [float(w in la) for w in LEXICAL] + [float(w in li) for w in LEXICAL])
    return np.asarray(rows, float)


def step_features(records: Sequence[dict], embedder: Embedder) -> tuple[np.ndarray, list[tuple[int, int]]]:
    inputs, actions, keys = step_texts(records)
    uniq_inputs = sorted(set(inputs))
    E_in = embedder.encode(uniq_inputs)
    pos = {t: i for i, t in enumerate(uniq_inputs)}
    E_act = embedder.encode(actions)
    X = np.hstack([E_in[[pos[t] for t in inputs]], E_act, E_in[[pos[t] for t in inputs]] * E_act, lexical_features(inputs, actions)])
    return X, keys
