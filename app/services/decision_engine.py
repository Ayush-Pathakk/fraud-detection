"""Thin application-layer wrapper around the shared decision rule."""
from dataclasses import dataclass

from src.threshold_optimizer import Decision, decide, validate_policy


@dataclass(frozen=True)
class DecisionPolicy:
    review_threshold: float
    block_threshold: float

    def __post_init__(self):
        validate_policy(self.review_threshold, self.block_threshold)

    def decide(self, probability: float) -> Decision:
        return decide(probability, self.review_threshold, self.block_threshold)
