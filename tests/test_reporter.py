"""reporter 机理归因测试：压差预警不得写成温升/热失控。"""
from __future__ import annotations

from src.reporter import (
    BatterySafetyReporter,
    build_recommendations,
    predict_root_cause,
    resolve_health_status,
)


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


def test_comm_loss_only_reports_degraded_status_and_root_cause():
    summary = {
        "pack_health_status": "正常",
        "events": [],
        "warning_mechanisms": [],
        "abnormal_cells_list": [],
        "max_dT_dt": 0.0,
        "max_abs_delta_v": 0.05,
        "max_pack_spread_T": 0.0,
    }
    quality = {
        "n_cells": 4,
        "n_samples_total": 200,
        "n_data_loss_events": 4,
        "data_loss_total_seconds": 80.0,
        "n_interpolated": 0,
    }
    status = resolve_health_status(summary, quality)
    root = predict_root_cause(summary, quality)
    recs = "；".join(build_recommendations(summary, quality))
    rep = BatterySafetyReporter.build_report_dict(summary, quality)

    assert "通信降级" in status and "数据不可用" in status
    assert "通信降级" in root and "数据不可用" in root
    assert "数据质量正常" not in root
    assert "CAN/BMS" in recs and "本地" in recs
    assert rep["pack_health_status"] == status
    assert rep["root_cause_prediction"] == root


def test_comm_loss_with_alert_preserves_alert_and_notes_degradation():
    summary = _summary(["voltage"])
    summary["pack_health_status"] = "二级预警（压差严重发散·疑似内阻异常/析锂）"
    quality = {"n_data_loss_events": 2, "data_loss_total_seconds": 25.0}

    status = resolve_health_status(summary, quality)
    root = predict_root_cause(summary, quality)
    recs = "；".join(build_recommendations(summary, quality))

    assert "二级预警" in status and "通信降级" in status
    assert "压差" in root and "通讯离线" in root
    assert "温升" not in root
    assert "CAN/BMS" in recs


def test_empty_summary_with_comm_loss_reports_unavailable():
    summary = {"pack_health_status": "数据为空", "events": [], "abnormal_cells_list": []}
    quality = {"n_data_loss_events": 4, "data_loss_total_seconds": 120.0}
    assert resolve_health_status(summary, quality) == "通信降级/数据不可用"
    root = predict_root_cause(summary, quality)
    assert "通信降级/数据不可用" in root
