from enum import Enum


class TimeSeriesDatasetEnum(str, Enum):
    Datetime = "ds"
    UniqueId = "unique_id"
    Target = "y"


class ExplainerEnum(str, Enum):
    IntegratedGradients = "IntegratedGradients"
    ShapleyValueSampling = "ShapleyValueSampling"
    InputXGradient = "InputXGradient"


ALL_EXPLAINERS = tuple(explainer.value for explainer in ExplainerEnum)
ADDITIVE_EXPLAINERS = frozenset(
    {
        ExplainerEnum.IntegratedGradients.value,
        ExplainerEnum.ShapleyValueSampling.value,
    }
)
