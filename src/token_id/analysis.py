import numpy as np


def eligible_layers(certified: dict, min_diff: float = 0.10) -> list[int]:
    """Layers where certified(paraphrase) - certified(unsteered) >= min_diff (per-layer rate arrays)."""
    diff = np.asarray(certified["paraphrase"], dtype=float) - np.asarray(certified["unsteered"], dtype=float)
    return [int(l) for l in np.flatnonzero(diff >= min_diff - 1e-9)]


def assert_steering_active(push, arm: str, steered_layers) -> None:
    """push: [positions, layers] array of ||A_steered - A_unsteered||.

    Raises if any steered layer has zero push at every position (a dead hook). PSR may be
    legitimately zero at some positions because of its ReLU, so only all-zero columns fail.
    """
    push = np.asarray(push, dtype=float)
    dead = [int(l) for l in steered_layers if np.all(push[:, l] <= 1e-8)]
    if dead:
        raise RuntimeError(f"{arm}: steering has no effect at layers {dead}")


def cluster_bootstrap_diff(df, value_col, arm_a, arm_b, cluster="question_id", n_boot=10_000, seed=0):
    """Mean of value(arm_a) - value(arm_b) with a 95% percentile CI, resampling clusters.

    Tokens within an answer are not independent, so questions are the resampling unit.
    Each cluster contributes its own mean difference; a bootstrap replicate averages the
    resampled cluster differences weighted by cluster size.
    """
    g = df[df["arm"].isin([arm_a, arm_b])].groupby([cluster, "arm"])[value_col].agg(["sum", "count"]).unstack("arm")
    g = g.dropna()
    sa, sb = g[("sum", arm_a)].to_numpy(), g[("sum", arm_b)].to_numpy()
    na, nb = g[("count", arm_a)].to_numpy(), g[("count", arm_b)].to_numpy()
    point = sa.sum() / na.sum() - sb.sum() / nb.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    boots = sa[idx].sum(1) / na[idx].sum(1) - sb[idx].sum(1) / nb[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)
