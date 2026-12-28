"""Business-cost model, APPROVE/REVIEW/BLOCK decision rule and threshold search.

Cost assumptions (all configurable, illustrative defaults - NOT real figures):
  * APPROVE a fraudulent transaction  -> missed_fraud_cost
  * BLOCK a legitimate transaction    -> false_block_cost
  * REVIEW any transaction            -> review_cost (analyst time)
      - a reviewed fraud is still missed with prob. (1 - review_catch_rate)
  * APPROVE legit / BLOCK fraud       -> 0
Decision rule: p >= block_threshold -> BLOCK; p >= review_threshold -> REVIEW; else APPROVE.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import Enum

import numpy as np
import pandas as pd


class Decision(str, Enum):
    APPROVE = "APPROVE"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


@dataclass(frozen=True)
class CostConfig:
    missed_fraud_cost: float = 500.0
    false_block_cost: float = 30.0
    review_cost: float = 5.0
    review_catch_rate: float = 0.95

    def __post_init__(self):
        for k in ("missed_fraud_cost", "false_block_cost", "review_cost"):
            if getattr(self, k) < 0:
                raise ValueError(f"{k} must be >= 0")
        if not 0.0 <= self.review_catch_rate <= 1.0:
            raise ValueError("review_catch_rate must be in [0, 1]")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ThresholdResult:
    review_threshold: float
    block_threshold: float
    total_cost: float
    cost_per_1000: float


def validate_policy(review_threshold: float, block_threshold: float) -> None:
    if not (0.0 <= review_threshold <= block_threshold <= 1.0):
        raise ValueError("Require 0 <= review_threshold <= block_threshold <= 1")


def decide(probability: float, review_threshold: float, block_threshold: float) -> Decision:
    if not (isinstance(probability, (int, float)) and 0.0 <= probability <= 1.0) \
            or math.isnan(probability):
        raise ValueError("probability must be a number in [0, 1]")
    validate_policy(review_threshold, block_threshold)
    if probability >= block_threshold:
        return Decision.BLOCK
    if probability >= review_threshold:
        return Decision.REVIEW
    return Decision.APPROVE


def cost_summary(y_true, scores, review_threshold: float, block_threshold: float,
                 cfg: CostConfig) -> dict:
    """Direct (brute-force) cost of a policy on labelled data. Thresholds may be inf."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(scores, dtype=float)
    block = p >= block_threshold
    review = (p >= review_threshold) & ~block
    approve = ~(block | review)
    fraud = y == 1
    missed = int((approve & fraud).sum())
    rev_fraud = int((review & fraud).sum())
    false_blocks = int((block & ~fraud).sum())
    n_review = int(review.sum())
    total = (cfg.missed_fraud_cost * missed
             + cfg.review_cost * n_review
             + (1 - cfg.review_catch_rate) * cfg.missed_fraud_cost * rev_fraud
             + cfg.false_block_cost * false_blocks)
    return {
        "n_approve": int(approve.sum()), "n_review": n_review, "n_block": int(block.sum()),
        "fraud_approved(missed)": missed, "fraud_reviewed": rev_fraud,
        "fraud_blocked": int((block & fraud).sum()), "legit_reviewed": int((review & ~fraud).sum()),
        "legit_blocked(false_block)": false_blocks,
        "total_cost": float(total), "cost_per_1000": float(total / len(y) * 1000),
    }


def candidate_thresholds(scores, n_quantiles: int = 500) -> np.ndarray:
    q = np.quantile(scores, np.linspace(0, 1, n_quantiles + 1))
    grid = np.geomspace(1e-4, 1.0, 120)
    return np.unique(np.clip(np.concatenate([q, grid, [0.0, 1.0]]), 0.0, 1.0))


def optimize_thresholds(y_true, scores, cfg: CostConfig,
                        allow_review: bool = True) -> ThresholdResult:
    """Exhaustive search over candidate thresholds (fast, via cumulative counts).

    allow_review=False restricts to a single binary threshold (APPROVE/BLOCK only).
    Intended to be called on VALIDATION data only.
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(scores, dtype=float)
    order = np.argsort(p, kind="stable")
    ps, ys = p[order], y[order]
    cum_fraud = np.concatenate([[0], np.cumsum(ys)])
    cand = candidate_thresholds(p)
    idx = np.searchsorted(ps, cand, side="left")      # number of scores < threshold
    F = cum_fraud[idx]                                # frauds below threshold
    L = idx - F                                       # legit below threshold
    n_legit = int((y == 0).sum())
    M, R, Fb, c = (cfg.missed_fraud_cost, cfg.review_cost,
                   cfg.false_block_cost, cfg.review_catch_rate)
    if not allow_review:
        cost = M * F + Fb * (n_legit - L)
        k = int(np.argmin(cost))
        rt = bt = float(cand[k])
    else:
        Fi, Fj = F[:, None], F[None, :]
        cost = (M * Fi + R * (idx[None, :] - idx[:, None])
                + (1 - c) * M * (Fj - Fi) + Fb * (n_legit - L[None, :]))
        cost = np.where(cand[:, None] <= cand[None, :], cost, np.inf)
        i, j = np.unravel_index(int(np.argmin(cost)), cost.shape)
        rt, bt = float(cand[i]), float(cand[j])
    s = cost_summary(y, p, rt, bt, cfg)
    return ThresholdResult(rt, bt, s["total_cost"], s["cost_per_1000"])


def binary_cost_curve(y_true, scores, cfg: CostConfig, n_points: int = 200) -> pd.DataFrame:
    grid = np.unique(np.concatenate([np.geomspace(1e-4, 1.0, n_points), [0.5]]))
    rows = [{"threshold": t, "total_cost": cost_summary(y_true, scores, t, t, cfg)["total_cost"]}
            for t in grid]
    return pd.DataFrame(rows)


def decide_array_labels(scores, review_threshold: float, block_threshold: float) -> np.ndarray:
    """Vectorised decide() returning 'APPROVE'/'REVIEW'/'BLOCK' strings."""
    p = np.asarray(scores, dtype=float)
    return np.where(p >= block_threshold, Decision.BLOCK.value,
                    np.where(p >= review_threshold, Decision.REVIEW.value, Decision.APPROVE.value))
