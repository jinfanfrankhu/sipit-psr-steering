import numpy as np
from token_id.analysis import eligible_layers


def test_eligible_layers():
    c = {"paraphrase": np.array([1.0, .60, .30]), "unsteered": np.array([1.0, .50, .25])}
    assert eligible_layers(c) == [1]

import pandas as pd
import pytest
from token_id.analysis import assert_steering_active, cluster_bootstrap_diff


def test_dead_hook_is_caught():
    with pytest.raises(RuntimeError, match="A-PSR"):
        assert_steering_active(np.zeros((10, 28)), "A-PSR", range(28))


def test_partial_zero_push_is_fine():
    p = np.ones((10, 28)); p[:5] = 0
    assert_steering_active(p, "A-PSR", range(28))


def test_bootstrap_known_difference():
    rows = [dict(question_id=q, arm=a, v=float(a == "x")) for q in range(20) for a in "xy" for _ in range(5)]
    assert cluster_bootstrap_diff(pd.DataFrame(rows), "v", "x", "y") == (1.0, 1.0, 1.0)


def test_bootstrap_clusters_by_question():
    rng = np.random.default_rng(0)
    rows = []
    for q in range(20):
        e = rng.normal()
        rows += [dict(question_id=q, arm=a, v=e * (a == "x")) for a in "xy" for _ in range(50)]
    _, lo, hi = cluster_bootstrap_diff(pd.DataFrame(rows), "v", "x", "y")
    assert hi - lo > 0.5   # treating 1,000 tokens as independent would give a far narrower CI
