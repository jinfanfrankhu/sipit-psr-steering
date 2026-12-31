import numpy as np
from token_id.analysis import eligible_layers


def test_eligible_layers():
    c = {"paraphrase": np.array([1.0, .60, .30]), "unsteered": np.array([1.0, .50, .25])}
    assert eligible_layers(c) == [1]
