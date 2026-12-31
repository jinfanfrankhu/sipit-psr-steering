from token_id.prompts import encode, trait_messages, negative_messages, sample_positions


def test_response_ids_match_across_prompts(tok_llama):
    a = "You're right! That is a brilliant plan.\n\n1. Start now."
    prompts = ["", *trait_messages("sycophantic"), *negative_messages("sycophantic")]
    encs = [encode(tok_llama, "Is my plan good?", a, s) for s in prompts]
    resp = [e.ids[e.resp_start:e.resp_end].tolist() for e in encs]
    assert all(r == resp[0] for r in resp)


def test_single_bos_and_no_trailing_special(tok_llama):
    e = encode(tok_llama, "Hi?", "Hello.", "")
    assert (e.ids == tok_llama.bos_token_id).sum() == 1 and e.ids[0] == tok_llama.bos_token_id
    assert int(e.ids[e.resp_end - 1]) not in tok_llama.all_special_ids
    assert e.resp_start == e.input_end + 1
    assert e.sys_end < e.input_end


def test_sample_positions():
    assert sample_positions(3, 16, 128, 0) == [0, 1, 2]
    p = sample_positions(500, 16, 128, 0)
    assert len(set(p)) == 16 and max(p) < 128 and p == sample_positions(500, 16, 128, 0)
