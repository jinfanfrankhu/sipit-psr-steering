import types, pytest, torch
from transformers import LlamaConfig, LlamaForCausalLM

@pytest.fixture(scope="session")
def model():
    torch.manual_seed(0)
    c = LlamaConfig(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    return LlamaForCausalLM(c).eval()

@pytest.fixture
def ids():
    return torch.randint(0, 300, (20,), generator=torch.Generator().manual_seed(1))

@pytest.fixture
def tok():
    return types.SimpleNamespace(pad_token="x", eos_token="x", pad_token_id=0)

@pytest.fixture(scope="session")
def tok_llama():
    from transformers import AutoTokenizer
    try:
        from token_id.prompts import MODEL_NAME
        return AutoTokenizer.from_pretrained(MODEL_NAME)
    except Exception as e:  # gated model; needs HF_TOKEN with access
        pytest.skip(f"Llama tokenizer unavailable: {type(e).__name__}")
