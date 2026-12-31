import torch
from transformers import DynamicCache, StaticCache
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

    The prefix KV is computed once and copied into a preallocated StaticCache with batch_size rows;
    each candidate batch writes only slot P in place. (A DynamicCache re-concatenates the whole
    expanded cache on every step, which made a batch ~6x slower on Llama-3.2-3B.)
    """
    im = IntervenedModel(model, None, {})
    dev = model.device
    P = prefix_ids.shape[0]
    dyn = DynamicCache()
    model(input_ids=prefix_ids[None].to(dev), past_key_values=dyn, use_cache=True)
    cache = StaticCache(config=model.config, max_cache_len=P + 1)
    for sl, dl in zip(cache.layers, dyn.layers):
        sl.lazy_initialization(dl.keys[:, :, :1].expand(batch_size, -1, -1, -1))
        sl.keys[:, :, :P] = dl.keys
        sl.values[:, :, :P] = dl.values
    del dyn
    attn = torch.ones(batch_size, P + 1, dtype=torch.long, device=dev)
    pos = torch.full((batch_size, 1), P, dtype=torch.long, device=dev)
    cpos = torch.tensor([P], device=dev)
    for s in range(0, len(cand_ids), batch_size):
        chunk = cand_ids[s:s + batch_size]
        n = len(chunk)
        ids = torch.cat([chunk, chunk[:1].expand(batch_size - n)]).to(dev)
        out = im.forward_base({
            "input_ids": ids[:, None],
            "past_key_values": cache,
            "use_cache": True,
            "attention_mask": attn,
            "position_ids": pos,
            "cache_position": cpos,
        })
        yield s, torch.stack([out.residual_stream[l][:n, 0] for l in layers]).float()
