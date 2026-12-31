import torch


def nearest_prompt(query: torch.Tensor, pool: torch.Tensor) -> torch.Tensor:
    """query [L, T, D], pool [P, L, T, D] -> index of nearest pool prompt per layer, [L].

    Distance is per-token L2 averaged over response tokens.
    """
    d = torch.linalg.vector_norm(pool - query[None], dim=-1).mean(dim=-1)  # [P, L]
    return d.argmin(dim=0)


def prompt_distances(query: torch.Tensor, pool: torch.Tensor) -> torch.Tensor:
    """Mean per-token L2 distance from query to each pool prompt, [P, L]."""
    return torch.linalg.vector_norm(pool - query[None], dim=-1).mean(dim=-1)
