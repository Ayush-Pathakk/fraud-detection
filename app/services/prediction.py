import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from app.services.decision_engine import DecisionPolicy
from src.data import RAW_FEATURES
from src.explainability import build_explainer, explain_instance

log = logging.getLogger(__name__)
REQUIRED = ("calibrated_model.joblib", "base_pipeline.joblib", "metadata.json")


class ModelArtifactsMissingError(RuntimeError):
    """Raised when model artifacts are absent or cannot be loaded."""


class PredictionService:
    def __init__(self, model, base_pipeline, metadata: dict, explainer=None, top_k: int = 5):
        self.model = model
        self.base_pipeline = base_pipeline
        self.metadata = metadata
        self.explainer = explainer
        self.top_k = top_k
        self.policy = DecisionPolicy(metadata["review_threshold"], metadata["block_threshold"])

    @classmethod
    def load(cls, artifacts_dir, top_k: int = 5) -> "PredictionService":
        d = Path(artifacts_dir)
        missing = [f for f in REQUIRED if not (d / f).exists()]
        if missing:
            raise ModelArtifactsMissingError(f"Missing artifacts: {missing}")
        try:  # artifacts are produced by our own training run (trusted); joblib = pickle
            model = joblib.load(d / "calibrated_model.joblib")
            base = joblib.load(d / "base_pipeline.joblib")
            metadata = json.loads((d / "metadata.json").read_text())
        except Exception as exc:
            raise ModelArtifactsMissingError(f"Could not load artifacts: {exc}") from exc
        explainer = None
        try:
            explainer = build_explainer(base, joblib.load(d / "shap_background.joblib"))
        except Exception as exc:  # explanations are optional
            log.warning("SHAP explainer unavailable: %s", exc)
        return cls(model, base, metadata, explainer, top_k)

    @staticmethod
    def _frame(features: dict) -> pd.DataFrame:
        return pd.DataFrame([features], columns=RAW_FEATURES)

    def predict_proba(self, features: dict) -> float:
        return float(self.model.predict_proba(self._frame(features))[0, 1])

    def predict(self, features: dict, explain: bool = False) -> dict:
        p = self.predict_proba(features)
        out = {
            "fraud_probability": p,
            "decision": self.policy.decide(p).value,
            "decision_policy": {"review_threshold": self.policy.review_threshold,
                                "block_threshold": self.policy.block_threshold},
            "model_version": self.metadata["model_version"],
            "explanation": None,
        }
        if explain and self.explainer is not None:
            out["explanation"] = explain_instance(self.explainer, self.base_pipeline,
                                                  self._frame(features), self.top_k)
        return out

    def info(self) -> dict:
        m = self.metadata
        return {
            "model_version": m["model_version"], "model_type": m["model_name"],
            "calibration_method": m["calibration_method"], "data_source": m["data_source"],
            "is_synthetic": m["is_synthetic"],
            "decision_policy": {"review_threshold": self.policy.review_threshold,
                                "block_threshold": self.policy.block_threshold},
            "cost_assumptions": m["cost_config"], "test_metrics": m["test_metrics"],
        }
