"""Step alignment (DS-EV-04): match policy (or verifier) steps to reference steps by embedding
similarity with Hungarian matching. Pairs below `min_sim` are left unmatched ("extra steps").

The spec adds a judge model on top of the similarity; `judge` is an optional callable
(reference_action, candidate_action) -> bool applied to the matched pairs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..features import Embedder


def align(reference: Sequence[str], candidate: Sequence[str], embedder: Embedder, min_sim: float = 0.5,
          judge: Callable[[str, str], bool] | None = None) -> dict[int, int]:
    """Return {reference index: candidate index} for matched steps."""
    if not reference or not candidate:
        return {}
    E = embedder.encode(list(reference) + list(candidate))
    R, C = E[: len(reference)], E[len(reference) :]
    S = R @ C.T
    rows, cols = linear_sum_assignment(-S)
    out = {}
    for i, j in zip(rows, cols):
        if S[i, j] < min_sim:
            continue
        if judge is not None and not judge(reference[i], candidate[j]):
            continue
        out[int(i)] = int(j)
    return out
