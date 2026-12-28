"""Experiment (statistics plan WP3): a logistic swap-acceptance score.

Features come only from fields every logged attempt has, so the same code
serves training (scripts/train_acceptance.py) and the gate. The sentence
meaning, grammar and agreement checks stay outside the model.
"""

from __future__ import annotations

import functools
import json

import numpy as np

FEATURES = ("chrf", "cos", "span_cos", "span_missing", "ngram_delta", "ngram_missing", "dict_ok",
            "collocation_ok", "zipf_new", "zipf_gain", "vector_sim", "head")


def features(res, a: dict) -> list[float]:
    from vocab98.pipeline import _vector_sim

    new = (a["new"] or "").split()[0] if a["new"] else ""
    sc, lm = a["span_cos"], a["ngram_delta"]
    return [a["chrf"] / 100, a["cos"], sc if sc is not None else 0.0, float(sc is None),
            max(min(lm if lm is not None else 0.0, 5.0), -5.0), float(lm is None),
            float(a["dict_ok"]), float(a["collocation_ok"]), res.zipf_lemma(new),
            res.zipf_lemma(new) - res.zipf_lemma(a["key"]), _vector_sim(res, a["key"], new),
            float(a["kind"] == "head")]


def fit(x: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 4000, rate: float = 0.1) -> dict:
    """Plain gradient descent from zero: deterministic."""
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std == 0] = 1.0
    z = np.hstack([(x - mean) / std, np.ones((len(x), 1))])
    w = np.zeros(z.shape[1])
    penalty = np.r_[np.ones(x.shape[1]), 0.0] * l2 / len(x)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-z @ w))
        w -= rate * (z.T @ (p - y) / len(x) + penalty * w)
    return {"mean": mean.tolist(), "std": std.tolist(), "weights": w.tolist()}


def score(model: dict, row: list[float]) -> float:
    z = (np.array(row) - np.array(model["mean"])) / np.array(model["std"])
    w = np.array(model["weights"])
    return float(1 / (1 + np.exp(-(z @ w[:-1] + w[-1]))))


@functools.lru_cache(maxsize=32)
def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def accepts(path: str, res, attempt: dict) -> bool:
    model = load(path)
    return score(model, features(res, attempt)) >= model["threshold"]
