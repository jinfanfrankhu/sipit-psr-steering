import pytest, torch
from ase.steering.constant_steering import ConstantSteeredModel, ConstantSteeredModelConfig
from ase.steering.focused_steering import FocusedSteeredModel, FocusedSteeredModelConfig
from token_id.candidates import build_candidates, iter_candidate_states
from token_id.states import plain_states, steered_states
from token_id.metrics import score_position

LAYERS = [0, 2, 3]

def test_cached_equals_full(model, ids):
    prefix, cands = ids[:12], torch.tensor([5, 9, 200, 7, 44])
    got = torch.cat([F for _, F in iter_candidate_states(model, prefix, cands, LAYERS, 2)], dim=1)
    for j, v in enumerate(cands):
        full = plain_states(model, torch.cat([prefix, v[None]]), LAYERS)[:, -1]
        assert torch.allclose(got[:, j], full, atol=1e-4)

def test_build_candidates(model):
    E = model.get_input_embeddings().weight.detach().clone(); E[8] = E[7]
    c = build_candidates(E, 7, 20, 30, 0)
    assert c[0] == 7 and len(c) == 51 and len(set(c.tolist())) == 51 and 8 in c[:21]

def test_prompted_control_recovers_exactly(model, ids):
    t = 12; q = plain_states(model, ids[:t+1], LAYERS)[:, -1][None]
    c = torch.cat([ids[t][None], torch.tensor([v for v in range(300) if v != ids[t]])])
    r = score_position(model, ids[:t], ids[t], c, q, LAYERS, 64)
    assert (r["rank"] == 0).all() and (r["margin_ratio"] < 1e-2).all()

def test_ratio_below_one_implies_recovery(model, ids):
    t = 12; base = plain_states(model, ids[:t+1], LAYERS)[:, -1]
    g = torch.Generator().manual_seed(0)
    q = torch.stack([base + s * torch.randn(base.shape, generator=g) for s in (0., .01, .03, .1, .3, 1., 3.)])
    c = torch.cat([ids[t][None], torch.tensor([v for v in range(300) if v != ids[t]])])
    r = score_position(model, ids[:t], ids[t], c, q, LAYERS, 64)
    assert (r["rank"][r["margin_ratio"] < 0.999] == 0).all()
    assert (r["rank"][-1] > 0).any()

@pytest.mark.parametrize("cls,cfg", [(ConstantSteeredModel, ConstantSteeredModelConfig),
                                     (FocusedSteeredModel, FocusedSteeredModelConfig)])
def test_steering_layer_and_mask(model, ids, tok, cls, cfg):
    kw = {"use_steering_coeff_bias": False} if cls is FocusedSteeredModel else {}
    s = cls(model, tok, cfg(layers=[2], steering_location="question_and_answer", **kw))
    base = plain_states(model, ids, LAYERS)
    assert torch.allclose(steered_states(s, ids, 5, 10, 0.0, LAYERS), base, atol=1e-5)
    st = steered_states(s, ids, 5, 10, 5.0, LAYERS)
    assert torch.allclose(st[0], base[0], atol=1e-5)
    assert torch.allclose(st[1:, :5], base[1:, :5], atol=1e-5)
    assert not torch.allclose(st[1, 5:], base[1, 5:], atol=1e-3)
