import pytest
import torch

from contamguard.backends.transformers_backend import TransformersBackend

TEXT = "The capital of France is Paris."


@pytest.fixture(scope="module")
def backend():
    return TransformersBackend()


@pytest.mark.slow
def test_matches_model_loss(backend):
    """Tổng log-prob của ta phải khớp -loss * (n-1) do thư viện tính."""
    result = backend.get_logprobs(TEXT, add_bos=True)

    bos = torch.tensor([[backend.tokenizer.eos_token_id]])
    ids = backend.tokenizer(TEXT, return_tensors="pt").input_ids
    ids = torch.cat([bos, ids], dim=1)

    with torch.no_grad():
        loss = backend.model(ids, labels=ids).loss.item()

    n_predicted = ids.shape[1] - 1
    assert len(result.logprobs) == n_predicted
    assert sum(result.logprobs) == pytest.approx(-loss * n_predicted, abs=1e-3)


@pytest.mark.slow
def test_manual_softmax_one_position(backend):
    """Tự tính tay log-prob ở vị trí cuối, so với hàm."""
    result = backend.get_logprobs(TEXT, add_bos=True)

    bos = torch.tensor([[backend.tokenizer.eos_token_id]])
    ids = backend.tokenizer(TEXT, return_tensors="pt").input_ids
    ids = torch.cat([bos, ids], dim=1)

    with torch.no_grad():
        logits = backend.model(ids).logits[0].float()  # [n, V]

    pos = ids.shape[1] - 2  # vị trí cuối có token đứng sau
    target = ids[0, pos + 1].item()
    probs = torch.softmax(logits[pos], dim=-1)
    manual = torch.log(probs[target]).item()

    assert result.logprobs[-1] == pytest.approx(manual, abs=1e-4)


@pytest.mark.slow
def test_no_bos_drops_first_token(backend):
    with_bos = backend.get_logprobs(TEXT, add_bos=True)
    without = backend.get_logprobs(TEXT, add_bos=False)
    assert len(with_bos.logprobs) == len(without.logprobs) + 1


@pytest.mark.slow
def test_pipeline_end_to_end(backend):
    from contamguard.pipeline import score_text

    value = score_text(TEXT, backend)
    assert value < 0  # log-prob luôn âm


@pytest.mark.slow
def test_stats_shapes_and_ranges(backend):
    r = backend.get_logprobs(TEXT, compute_stats=True)
    n = len(r.logprobs)
    assert len(r.mu) == n and len(r.sigma) == n
    assert all(m <= 0 for m in r.mu)  # E[log p] luôn <= 0
    assert all(s > 0 for s in r.sigma)


@pytest.mark.slow
def test_min_k_plus_plus_end_to_end(backend):
    from contamguard.scoring.basic import min_k_plus_plus

    r = backend.get_logprobs(TEXT, compute_stats=True)
    value = min_k_plus_plus(r.logprobs, r.mu, r.sigma)
    assert isinstance(value, float)
