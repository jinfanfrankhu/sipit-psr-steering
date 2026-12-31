import torch
from token_id.candidates import iter_candidate_states


@torch.no_grad()
def score_position(model, prefix_ids, true_id, cand_ids, queries, layers, batch_size):
    """queries [Q, L, D]; cand_ids[0] == true_id. Ties count against recovery."""
    assert int(cand_ids[0]) == int(true_id)
    q = queries.to(model.device)
    true = err = None
    rank = torch.zeros(q.shape[:2], dtype=torch.long, device=q.device)
    gap = torch.full((q.shape[1],), float("inf"), device=q.device)
    for start, F in iter_candidate_states(model, prefix_ids, cand_ids, layers, batch_size):
        if start == 0:
            true = F[:, 0]
            err = torch.linalg.vector_norm(q - true[None], dim=-1)
        d_true = torch.linalg.vector_norm(F - true[:, None], dim=-1)
        if start == 0:
            d_true[:, 0] = float("inf")
        gap = torch.minimum(gap, d_true.min(dim=1).values)
        for i in range(q.shape[0]):
            d = torch.linalg.vector_norm(F - q[i][:, None], dim=-1)
            if start == 0:
                d[:, 0] = float("inf")
            rank[i] += (d <= err[i][:, None]).sum(dim=1)
    return {"err": err.cpu(), "rank": rank.cpu(), "gap": gap.cpu(), "margin_ratio": (err / (gap / 2)).cpu()}
