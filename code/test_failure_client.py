"""Offline tests: a fake runtime records what would have been sent to AWS."""
import io

import pytest

from failure_client import FailureClient
from features import InvalidReading

GOOD = dict(type="M", air_temp_k=298.1, process_temp_k=308.6, speed_rpm=1551, torque_nm=42.8, tool_wear_min=0)
CARD = {"threshold": 0.5, "model_version": "test"}


class FakeRuntime:
    def __init__(self, score):
        self.score, self.sent = score, []

    def invoke_endpoint(self, **kw):
        self.sent.append(kw["Body"])
        return {"Body": io.BytesIO(str(self.score).encode())}


@pytest.mark.parametrize("score,expected", [(0.49, 0), (0.5, 1), (0.93, 1)])
def test_threshold(score, expected):
    assert FailureClient("x", CARD, FakeRuntime(score)).predict(GOOD)["predicted_class"] == expected


def test_feature_order_does_not_depend_on_dict_order():
    fake = FakeRuntime(0.1)
    FailureClient("x", CARD, fake).predict(dict(reversed(GOOD.items())))
    assert fake.sent == ["1.0,298.1,308.6,1551.0,42.8,0.0"]


@pytest.mark.parametrize("change", [
    {"torque_nm": None}, {"type": "X"}, {"speed_rpm": "fast"}, {"air_temp_k": float("inf")}, {"torque_nm": float("nan")}])
def test_invalid_input_never_reaches_aws(change):
    fake = FakeRuntime(0.1)
    with pytest.raises(InvalidReading):
        FailureClient("x", CARD, fake).predict({**GOOD, **change})
    assert fake.sent == []
