import torch
from transformers import DynamicCache
from ase.steering.intervened_model import IntervenedModel


def build_candidates(embed, true_id, n_near, n_random, seed):
    d = torch.linalg.vector_norm(embed.float() - embed[true_id].float(), dim=-1)
    d[true_id] = -1.0  # duplicate embeddings must not displace the true token from slot 0
    near = torch.topk(d, n_near + 1, largest=False).indices.cpu()
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(embed.shape[0], generator=g)
    rest = perm[~torch.isin(perm, near)][:n_random]
    return torch.cat([near, rest])


@torch.no_grad()
def iter_candidate_states(model, prefix_ids, cand_ids, layers, batch_size):
    """Yield (start, F[L, n, D]): layer states at the position after prefix_ids for each candidate token.

    Candidates are packed into one sequence that shares a single copy of the prefix KV cache:
    every candidate sits at position P and a custom 4D mask lets it attend to the prefix and to
    itself only. This avoids replicating (and GQA-expanding) the prefix cache batch_size times.
    """
    im = IntervenedModel(model, None, {})
    dev, dtype = model.device, model.dtype
    P = prefix_ids.shape[0]
    cache = DynamicCache()
    model(input_ids=prefix_ids[None].to(dev), past_key_values=cache, use_cache=True)
    neg = torch.finfo(dtype).min
    for s in range(0, len(cand_ids), batch_size):
        chunk = cand_ids[s:s + batch_size].to(dev)
        n = len(chunk)
        mask = torch.full((1, 1, n, P + n), neg, dtype=dtype, device=dev)
        mask[..., :P] = 0
        idx = torch.arange(n, device=dev)
        mask[0, 0, idx, P + idx] = 0
        out = im.forward_base({
            "input_ids": chunk[None],
            "past_key_values": cache,
            "use_cache": True,
            "attention_mask": mask,
            "position_ids": torch.full((1, n), P, dtype=torch.long, device=dev),
            "cache_position": torch.arange(P, P + n, device=dev),
        })
        cache.crop(P)
        yield s, torch.stack([out.residual_stream[l][0, :n] for l in layers]).float()
