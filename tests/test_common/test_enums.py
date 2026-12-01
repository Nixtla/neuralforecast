from neuralforecast.common.enums import (
    ADDITIVE_EXPLAINERS,
    ALL_EXPLAINERS,
    ExplainerEnum,
)


def test_explainer_enum_has_only_the_explainers():
    assert [explainer.value for explainer in ExplainerEnum] == [
        "IntegratedGradients",
        "ShapleyValueSampling",
        "InputXGradient",
    ]


def test_explainer_groups_match_exact_names():
    assert "InputXGradient" in ALL_EXPLAINERS
    assert "InputXGradient" not in ADDITIVE_EXPLAINERS
    assert "IntegratedGradients" in ADDITIVE_EXPLAINERS
    for substring in ["Gradient", "Sampling", "Input"]:
        assert substring not in ALL_EXPLAINERS
        assert substring not in ADDITIVE_EXPLAINERS
