"""reporter 机理归因测试：压差预警不得写成温升/热失控。"""
from __future__ import annotations

from src.reporter import build_recommendations, predict_root_cause


def _summary(mechanisms, event_mechanisms=None):
    return {
        "events": [
            {
                "cell_id": "B0007",
                "level": 2,
                "mechanisms": event_mechanisms if event_mechanisms is not None else mechanisms,
            }
        ],
        "warning_mechanisms": list(mechanisms),
        "abnormal_cells_list": [
            {"cell_id": "B0007", "level": 2, "n_alert_samples": 50, "first_trigger_ts": 10.0}
        ],
        "max_abs_delta_v": 0.15,
        "max_pack_spread_T": 0.5,
    }


def test_voltage_only_root_cause_not_thermal():
    summary = _summary(["voltage"])
    root = predict_root_cause(summary, {})
    recs = "；".join(build_recommendations(summary))
    assert "温升" not in root
    assert "压差" in root
    assert "温升斜率" not in recs
    assert "压差" in recs


def test_thermal_only_root_cause_not_voltage():
    summary = _summary(["thermal"])
    root = predict_root_cause(summary, {})
    recs = "；".join(build_recommendations(summary))
    assert "温升" in root
    assert "压差" not in root
    assert "温升" in recs


def test_both_mechanisms_are_reported():
    summary = _summary(["thermal", "voltage"])
    root = predict_root_cause(summary, {})
    recs = "；".join(build_recommendations(summary))
    assert "温升" in root and "压差" in root
    assert "温升" in recs and "压差" in recs


def test_fallback_to_warning_mechanisms_when_event_lacks_field():
    summary = _summary(["voltage"], event_mechanisms=[])
    root = predict_root_cause(summary, {})
    assert "压差" in root
    assert "温升" not in root
