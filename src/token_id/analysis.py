import numpy as np


def eligible_layers(certified: dict, min_diff: float = 0.10) -> list[int]:
    """Layers where certified(paraphrase) - certified(unsteered) >= min_diff (per-layer rate arrays)."""
    diff = np.asarray(certified["paraphrase"], dtype=float) - np.asarray(certified["unsteered"], dtype=float)
    return [int(l) for l in np.flatnonzero(diff >= min_diff - 1e-9)]
