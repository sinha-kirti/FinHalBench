from collections import Counter
from typing import List


def normalize_text(s: str) -> List[str]:
    return [t for t in s.lower().split() if t]


def exact_match(pred: str, gold: str) -> bool:
    return pred.strip().lower() == gold.strip().lower()


def f1_score(pred: str, gold: str) -> float:
    p_tokens = normalize_text(pred)
    g_tokens = normalize_text(gold)
    if not p_tokens and not g_tokens:
        return 1.0
    if not p_tokens or not g_tokens:
        return 0.0
    common = Counter(p_tokens) & Counter(g_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(p_tokens)
    recall = num_same / len(g_tokens)
    return 2 * precision * recall / (precision + recall)
