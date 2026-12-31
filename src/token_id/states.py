import torch
from ase.steering.intervened_model import IntervenedModel


@torch.no_grad()
def plain_states(model, ids, layers):
    out = IntervenedModel(model, None, {}).forward_base({"input_ids": ids[None].to(model.device), "use_cache": False})
    return torch.stack([out.residual_stream[l][0] for l in layers]).float()


@torch.no_grad()
def steered_states(steered, ids, sys_end, input_end, alpha, layers):
    dev = steered.model.device
    out = steered.intervened_model.forward(
        {"input_ids": ids[None].to(dev), "use_cache": False},
        last_system_token_positions=torch.tensor([sys_end], device=dev),
        last_input_token_positions=torch.tensor([input_end], device=dev),
        user_steering_coeffs=torch.tensor([alpha], device=dev),
    )
    return torch.stack([out.residual_stream[l][0] for l in layers]).float()
