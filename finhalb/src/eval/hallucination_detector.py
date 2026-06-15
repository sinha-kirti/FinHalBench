from typing import List


def is_hallucination(answer: str, retrieved_texts: List[str], threshold: float = 0.2) -> bool:
    """Simple heuristic: fraction of answer tokens that appear in retrieved texts.

    If overlap fraction < threshold, flag as hallucination.
    """
    ans_tokens = [t for t in answer.lower().split() if t]
    if not ans_tokens:
        return False
    context = " ".join(retrieved_texts).lower()
    match = sum(1 for t in ans_tokens if t in context)
    frac = match / len(ans_tokens)
    return frac < threshold
