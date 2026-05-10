"""
Scoring pipeline: parse transcripts → classify FLS → topic-decompose → sentiment-score.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

TOPICS = [
    "revenue_guidance",
    "margin_pressure",
    "capex_plans",
    "regulatory_risk",
    "m_and_a",
    "supply_chain",
    "labour",
    "esg",
]


@dataclass
class ScoredCall:
    ticker: str
    quarter: str
    fls_count: int
    topic_sentiments: dict[str, float]  # topic -> polarity in [-1, 1]
    esg_disclosure_quality: float  # in [0, 1]
    composite_signal: float


class FLSClassifier:
    """Binary classifier: is this sentence a forward-looking statement?"""

    def __init__(self, model_path: str = "models/fls-deberta-v3") -> None:
        self.model_path = model_path
        # TODO: load DeBERTa-v3 fine-tuned on FLS-Sentences corpus

    def classify(self, sentences: list[str]) -> list[bool]:
        # TODO: batch inference, return is_fls bool per sentence
        raise NotImplementedError("FLS classifier in Phase 3")


class TopicClassifier:
    """Multi-label: which of the 8 topics does this sentence cover?"""

    def classify(self, sentences: list[str]) -> list[list[str]]:
        # TODO: multi-label classification head over TOPICS
        raise NotImplementedError("Topic classifier in Phase 4")


class FinBERTSentiment:
    """Polarity scoring using ProsusAI/finbert."""

    def __init__(self) -> None:
        # TODO: from transformers import pipeline; load finbert
        pass

    def score(self, sentences: list[str]) -> list[float]:
        # TODO: return polarity in [-1, 1] per sentence
        raise NotImplementedError("FinBERT integration in Phase 2")


def score_call(transcript: str, ticker: str, quarter: str) -> ScoredCall:
    """Run the full scoring pipeline on a single earnings call transcript."""
    sentences = _segment_sentences(transcript)
    fls_clf = FLSClassifier()
    topic_clf = TopicClassifier()
    sentiment = FinBERTSentiment()

    is_fls_mask = fls_clf.classify(sentences)
    fls_sentences = [s for s, fls in zip(sentences, is_fls_mask) if fls]
    topics_per_sentence = topic_clf.classify(fls_sentences)
    polarities = sentiment.score(fls_sentences)

    topic_sentiments = _aggregate_topic_sentiments(
        sentences=fls_sentences,
        topics=topics_per_sentence,
        polarities=polarities,
    )
    esg_quality = _score_esg_disclosure_quality(transcript)
    composite = _composite_signal(topic_sentiments, esg_quality)

    return ScoredCall(
        ticker=ticker,
        quarter=quarter,
        fls_count=len(fls_sentences),
        topic_sentiments=topic_sentiments,
        esg_disclosure_quality=esg_quality,
        composite_signal=composite,
    )


def _segment_sentences(transcript: str) -> list[str]:
    # TODO: spaCy sentence boundary detection
    raise NotImplementedError("Sentence segmentation in Phase 1")


def _aggregate_topic_sentiments(
    sentences: list[str],
    topics: list[list[str]],
    polarities: list[float],
) -> dict[str, float]:
    # TODO: weighted aggregation per topic
    return {topic: 0.0 for topic in TOPICS}


def _score_esg_disclosure_quality(transcript: str) -> float:
    # TODO: presence of quantitative metrics, time-bound commitments, etc.
    raise NotImplementedError("ESG quality scorer in Phase 5")


def _composite_signal(topic_sentiments: dict[str, float], esg_quality: float) -> float:
    # TODO: weighted combination tuned on validation window
    return 0.0


def main(pipeline: str) -> None:
    logging.basicConfig(level=logging.INFO)
    logger.info("Running scoring pipeline: %s", pipeline)
    # TODO: enumerate transcript files, score each, persist results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", choices=["full", "fls-only", "sentiment-only"], default="full")
    args = parser.parse_args()
    main(args.pipeline)