"""The registration metric follows the two images' modalities unless a metric is chosen.

Mean squares only suits CT on CT; every other pairing needs a metric that does not assume the
two images' intensities mean the same thing (Mattes mutual information).
"""

import json

import pytest

from src.Model import ImageFusion
from src.Model.MovingModel import _first_modality


@pytest.mark.parametrize(
    ("fixed", "moving", "expected"),
    [
        ("CT", "CT", "mean_squares"),
        ("CT", "PT", "mattes_mi"),
        ("PT", "CT", "mattes_mi"),
        ("CT", "MR", "mattes_mi"),
        ("MR", "CT", "mattes_mi"),
        ("MR", "MR", "mattes_mi"),
        ("PT", "PT", "mattes_mi"),
        (None, "CT", "mattes_mi"),
        ("CT", None, "mattes_mi"),
        (None, None, "mattes_mi"),
    ],
)
def test_the_default_metric_suits_the_modalities(fixed, moving, expected):
    assert ImageFusion.default_metric(fixed, moving) == expected


@pytest.mark.parametrize("configured", ["auto", None])
def test_auto_or_missing_resolves_from_the_modalities(configured):
    assert ImageFusion.resolve_metric(configured, "CT", "PT") == "mattes_mi"
    assert ImageFusion.resolve_metric(configured, "CT", "CT") == "mean_squares"


@pytest.mark.parametrize("configured", ["correlation", "mean_squares", "mattes_mi", "joint_hist_mi"])
def test_an_explicit_metric_is_kept_whatever_the_modalities(configured):
    assert ImageFusion.resolve_metric(configured, "CT", "PT") == configured


def test_the_shipped_settings_choose_the_metric_from_the_modalities():
    with open("data/json/imageFusion.json") as f:
        assert json.load(f)["metric"] == "auto"


@pytest.fixture
def captured_registration(monkeypatch):
    """Replace platipy's registration with a recorder; nothing is registered."""
    calls = []

    def fake_linear_registration(image_1, image_2, **kwargs):
        calls.append(kwargs)
        return image_2, None

    monkeypatch.setattr(ImageFusion, "linear_registration", fake_linear_registration)
    return calls


def _settings_file(monkeypatch, tmp_path, metric):
    settings = {
        "reg_method": "rigid",
        "optimiser": "gradient_descent",
        "shrink_factors": [8],
        "smooth_sigmas": [10],
        "sampling_rate": 0.25,
        "final_interp": 2,
        "number_of_iterations": 50,
        "default_value": -1000,
    }
    if metric is not None:
        settings["metric"] = metric
    path = tmp_path / "imageFusion.json"
    path.write_text(json.dumps(settings))
    monkeypatch.setattr(ImageFusion, "data_path", lambda name: str(path))


@pytest.mark.parametrize(
    ("metric", "moving", "expected"),
    [
        ("auto", "PT", "mattes_mi"),
        ("auto", "CT", "mean_squares"),
        (None, "PT", "mattes_mi"),
        ("mean_squares", "PT", "mean_squares"),
    ],
)
def test_register_images_passes_the_resolved_metric(monkeypatch, tmp_path, captured_registration, metric, moving, expected):
    _settings_file(monkeypatch, tmp_path, metric)
    ImageFusion.register_images("fixed", "moving", "CT", moving)
    (call,) = captured_registration
    assert call["metric"] == expected


@pytest.mark.parametrize(("moving", "expected"), [("PT", "mattes_mi"), ("CT", "mean_squares")])
def test_register_images_without_a_settings_file_uses_the_modality_default(
    monkeypatch, tmp_path, captured_registration, moving, expected
):
    monkeypatch.setattr(ImageFusion, "data_path", lambda name: str(tmp_path / "absent.json"))
    ImageFusion.register_images("fixed", "moving", "CT", moving)
    (call,) = captured_registration
    assert call["metric"] == expected


def test_the_modality_comes_from_the_first_slice():
    class Slice:
        Modality = "PT"

    assert _first_modality({0: Slice()}) == "PT"
    assert _first_modality({0: object()}) is None
    assert _first_modality({}) is None
    assert _first_modality(None) is None
