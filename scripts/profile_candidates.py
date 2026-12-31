"""Time the pieces of candidate-state scoring on the real model (diagnostic only)."""
import time

import torch
from transformers import AutoModelForCausalLM, DynamicCache

from token_id.prompts import MODEL_NAME


def timed(fn, n=5):
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to("cuda").eval()
    P, B = 300, 128
    prefix = torch.randint(0, 120000, (1, P), device="cuda")
    with torch.no_grad():
        cache = DynamicCache()
        model(input_ids=prefix, past_key_values=cache, use_cache=True)
        cache.batch_repeat_interleave(B)
        ids = torch.randint(0, 120000, (B, 1), device="cuda")
        am = torch.ones(B, P + 1, dtype=torch.long, device="cuda")
        pos = torch.full((B, 1), P, device="cuda")

        def step():
            model(input_ids=ids, past_key_values=cache, use_cache=True, attention_mask=am, position_ids=pos)
            cache.crop(P)

        def step_hidden():
            model.model(input_ids=ids, past_key_values=cache, use_cache=True, attention_mask=am, position_ids=pos,
                        output_hidden_states=True)
            cache.crop(P)

        def step_nomask():
            model.model(input_ids=ids, past_key_values=cache, use_cache=True, position_ids=pos)
            cache.crop(P)

        print(f"full step (with lm_head): {timed(step) * 1000:.1f} ms")
        print(f"base model, hidden states: {timed(step_hidden) * 1000:.1f} ms")
        print(f"base model, no mask: {timed(step_nomask) * 1000:.1f} ms")
        x = torch.randn(B, 1, 3072, device="cuda")
        lin = model.model.layers[0].mlp.down_proj
        print(f"one down_proj on 128 tokens: {timed(lambda: lin(torch.randn(B, 1, 8192, device='cuda'))) * 1000:.2f} ms")


if __name__ == "__main__":
    main()
