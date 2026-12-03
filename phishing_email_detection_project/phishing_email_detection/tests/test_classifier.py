import pytest
from classifier import predict_email

class DummyModel:
    def predict(self, values):
        return [1 if "claim prize" in values[0].lower() else 0]
    def predict_proba(self, values):
        return [[0.1, 0.9]] if "claim prize" in values[0].lower() else [[0.9, 0.1]]

def test_predicts_phishing():
    result = predict_email("Claim prize now", model=DummyModel())
    assert result["label"] == "Phishing"
    assert result["is_phishing"] is True

def test_predicts_safe():
    result = predict_email("Meeting at 3 PM", model=DummyModel())
    assert result["label"] == "Safe"
    assert result["is_phishing"] is False

def test_rejects_empty_input():
    with pytest.raises(ValueError):
        predict_email("   ", model=DummyModel())
