from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.data import PCA_FEATURES


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


_fields = {name: (float, Field(..., allow_inf_nan=False,
                               description="Anonymised PCA component"))
           for name in PCA_FEATURES}

TransactionRequest = create_model(
    "TransactionRequest",
    __base__=_StrictModel,
    Time=(float, Field(..., ge=0, allow_inf_nan=False,
                       description="Seconds elapsed since the first transaction in the dataset")),
    Amount=(float, Field(..., ge=0, allow_inf_nan=False, description="Transaction amount")),
    **_fields,
)


class DecisionPolicy(BaseModel):
    review_threshold: float
    block_threshold: float


class FeatureContribution(BaseModel):
    feature: str
    value: float
    effect: str
    shap_value: float


class Explanation(BaseModel):
    summary: str
    top_factors: list[FeatureContribution]


class PredictionResponse(BaseModel):
    fraud_probability: float = Field(ge=0, le=1)
    decision: Literal["APPROVE", "REVIEW", "BLOCK"]
    decision_policy: DecisionPolicy
    model_version: str
    explanation: Optional[Explanation] = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_version: str
    model_type: str
    calibration_method: str
    data_source: str
    is_synthetic: bool
    decision_policy: DecisionPolicy
    cost_assumptions: dict[str, float]
    test_metrics: dict[str, float]
