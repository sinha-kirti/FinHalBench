from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


def _tokenize(text: str) -> List[str]:
    return [token.strip(".,;:!?()[]{}\"'`).-_") for token in text.lower().split() if token.strip()]


def _sentence_split(text: str) -> List[str]:
    cleaned = text.replace("\n", " ").strip()
    if not cleaned:
        return []
    sentences = []
    start = 0
    for index, char in enumerate(cleaned):
        if char in ".!?":
            sentence = cleaned[start : index + 1].strip()
            if sentence:
                sentences.append(sentence)
            start = index + 1
    tail = cleaned[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences or [cleaned]


def select_supporting_sentence(question: str, contexts: List[Dict]) -> str:
    question_tokens = set(_tokenize(question))
    best_sentence = ""
    best_score = -1.0
    for context in contexts:
        text = context.get("text", "")
        for sentence in _sentence_split(text):
            sentence_tokens = set(_tokenize(sentence))
            if not sentence_tokens:
                continue
            overlap = len(question_tokens & sentence_tokens)
            score = overlap / max(len(sentence_tokens), 1)
            if score > best_score:
                best_score = score
                best_sentence = sentence
    if not best_sentence and contexts:
        best_sentence = contexts[0].get("text", "")
    return best_sentence.strip()


@dataclass
class BenchmarkPrediction:
    question_id: str
    question: str
    prediction: str
    gold_answer: str
    retrieved_contexts: List[Dict]
    exact_match: bool
    f1: float
    hallucinated: bool
