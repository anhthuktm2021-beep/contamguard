from contamguard.backends.transformers_backend import TransformersBackend
from contamguard.scoring.basic import score


def score_text(text: str, backend: TransformersBackend) -> float:
    """text -> log-prob từng token -> 1 điểm."""
    result = backend.get_logprobs(text)
    return score(result.logprobs)
