import torch
from token_id.instruction import nearest_prompt


def test_nearest_prompt():
    pool = torch.stack([torch.zeros(2, 3, 4), torch.ones(2, 3, 4)])
    assert nearest_prompt(torch.full((2, 3, 4), 0.9), pool).tolist() == [1, 1]
