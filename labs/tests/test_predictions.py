import pytest

from quantkit.pins import KitError
from quantkit.predictions import STEPS, matches, read_predictions, record_observation, record_prediction
from quantkit.schemas import validate


def test_a_prediction_is_stored_before_anything_is_observed(tmp_path):
    path = tmp_path / "work" / "predictions.jsonl"
    record = record_prediction(path, "m2-collide", "0.05 0.12")
    assert record == {"schema": "prediction/1", "step": "m2-collide", "question": STEPS["m2-collide"]["question"],
                      "predicted": "0.05 0.12", "observed": None, "matched": None}
    assert read_predictions(path) == [record]
    assert validate("prediction", record) == []


def test_an_unknown_step_is_refused(tmp_path):
    with pytest.raises(KitError, match="m2-collide"):
        record_prediction(tmp_path / "predictions.jsonl", "m2-colide", "x")


def test_an_empty_prediction_is_refused(tmp_path):
    with pytest.raises(KitError):
        record_prediction(tmp_path / "predictions.jsonl", "m2-collide", "   ")


def test_a_prediction_can_be_changed_until_the_result_is_known(tmp_path):
    path = tmp_path / "predictions.jsonl"
    record_prediction(path, "m2-collide", "first")
    record_prediction(path, "m2-collide", "second")
    assert [r["predicted"] for r in read_predictions(path)] == ["second"]
    record_observation(path, "m2-collide", "third")
    with pytest.raises(KitError, match="already"):
        record_prediction(path, "m2-collide", "fourth")


def test_observing_fills_observed_and_matched(tmp_path):
    path = tmp_path / "predictions.jsonl"
    record_prediction(path, "m2-collide", "0.05 0.12")
    record = record_observation(path, "m2-collide", "0.05 -0.08 0.12")
    assert record["observed"] == "0.05 -0.08 0.12" and record["matched"] is False
    assert read_predictions(path) == [record]
    assert validate("prediction", record) == []


def test_observing_without_a_prediction_is_refused(tmp_path):
    with pytest.raises(KitError, match="predict"):
        record_observation(tmp_path / "predictions.jsonl", "m2-collide", "0.05")


def test_numbers_match_in_any_order_and_any_punctuation():
    assert matches("0.05, -0.08 and 0.12", "0.12 0.05 -0.08") is True
    assert matches("0.05 0.12", "0.05 -0.08 0.12") is False
    assert matches("-0.08", "0.08") is False


def test_text_without_numbers_matches_ignoring_case_and_spacing():
    assert matches("  The  Outlier ", "the outlier") is True
    assert matches("the outlier", "the smallest value") is False


def test_a_record_with_an_unknown_key_is_invalid():
    assert validate("prediction", {"schema": "prediction/1", "step": "m2-collide", "question": "q",
                                   "predicted": "a", "observed": None, "matched": None, "extra": 1}) != []


def test_module_3_has_its_own_step():
    from quantkit.predictions import steps_for
    assert steps_for("m3") == ["m3-wrap"]
    assert steps_for("m2") == ["m2-collide"]
    assert "109" in STEPS["m3-wrap"]["question"]
