"""HybridAnomalyDetector 单元测试：无注入不误报 / 注入可检出。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.anomaly_model import HybridAnomalyDetector, LEVEL_WARNING
from src.fault_injection import inject_thermal_precursor
from src.preprocessor import BatteryPreprocessor
from src.feature_engine import BatteryFeatureExtractor

from conftest import make_synthetic_pack


def _run(df: pd.DataFrame, warmup: int = 2000):
    cleaned, _ = BatteryPreprocessor().process(df)
    feats, _ = BatteryFeatureExtractor().extract(cleaned)
    det = HybridAnomalyDetector(sensitivity=0.95, warmup_samples=warmup)
    det.fit(feats)
    return det.score(feats), det


def test_no_injection_no_level2():
    df = make_synthetic_pack(n_cells=4, n_cycles=5)
    scored, _ = _run(df)
    assert int((scored["level"] >= LEVEL_WARNING).sum()) == 0


def test_thermal_injection_triggers_level2():
    df = make_synthetic_pack(n_cells=4, n_cycles=5)
    # 注入热失控前兆：C2, cycle 4 区间内 4°C/min
    t0 = 3 * 1260.0 + 100.0
    df2, meta = inject_thermal_precursor(df, "C2", t0, duration_s=300.0, dtdt_cmin=4.0)
    scored, det = _run(df2, warmup=2000)
    hit = scored[
        (scored["cell_id"] == "C2")
        & (scored["timestamp"] >= meta["t_start"])
        & (scored["level"] >= LEVEL_WARNING)
    ]
    assert len(hit) > 0, "注入后应触发二级预警"


def test_comm_loss_does_not_fabricate():
    from src.fault_injection import inject_comm_loss
    df = make_synthetic_pack(n_cells=4, n_cycles=3)
    t0 = 1260.0 + 100.0
    df2, meta = inject_comm_loss(df, "C1", t0, duration_s=10.0)
    cleaned, report = BatteryPreprocessor().process(df2)
    win = cleaned[(cleaned["cell_id"] == "C1") & (cleaned["timestamp"] >= t0 - 1) & (cleaned["timestamp"] <= t0 + 11)]
    assert win["data_loss"].any()
    assert report.n_data_loss_events >= 1


def _dv_feature_frame(
    pack_median_v: float = 3.7,
    boundary_at: int | None = None,
    high_window: tuple[int, int] = (300, 360),
    n_ts: int = 600,
    low_soc_from: int | None = None,
    pack_slope: float = 0.0,
    pack_slope_from: int | None = None,
) -> pd.DataFrame:
    """构造只含 ΔV 异常的检测器输入，用于验证低 SOC 门控与边界重置。"""
    rows = []
    for cid in ("C1", "C2"):
        for i in range(n_ts):
            in_high = high_window[0] <= i < high_window[1]
            cycle = 2 if boundary_at is not None and i >= boundary_at else 1
            delta_v = 0.15 if (cid == "C2" and in_high) else 0.0
            v_pack = float(
                3.2 if low_soc_from is not None and i >= low_soc_from else pack_median_v
            )
            slope = float(
                pack_slope
                if pack_slope_from is None or i >= pack_slope_from
                else 0.0
            )
            rows.append(
                {
                    "timestamp": float(i * 5.0),
                    "cell_id": cid,
                    "cycle": cycle,
                    "phase": "discharge",
                    "regime": "discharge",
                    "voltage": v_pack + delta_v,
                    "dT_dt": 0.0,
                    "delta_V": delta_v,
                    "delta_T": 0.0,
                    "pack_median_V": v_pack,
                    "pack_dV_dt": slope,
                    "pack_spread_T": 0.0,
                }
            )
    return pd.DataFrame(rows)


def _score_dv_frame(frame: pd.DataFrame):
    det = HybridAnomalyDetector(
        sensitivity=0.99,
        warmup_samples=400,
        rule_window=120,
        rule_min_period=30,
        min_sustain_samples=3,
        dv_min_pack_voltage_v=3.3,
    )
    det.fit(frame)
    return det.score(frame), det


def test_low_soc_delta_v_gating_prevents_level2():
    # 前 300 个时间点在平台区建立包络，随后进入低 SOC 区并出现 ΔV 越限；
    # 低 SOC 门控应阻止它升级为二级预警。
    low = _dv_feature_frame(pack_median_v=3.7, low_soc_from=300)
    scored_low, det_low = _score_dv_frame(low)
    assert int((scored_low["level"] >= LEVEL_WARNING).sum()) == 0
    assert "voltage" not in det_low.summarize(scored_low).get("warning_mechanisms", [])
    assert scored_low["dv_context_gated"].any()

    high = _dv_feature_frame(pack_median_v=3.7)
    scored_high, det_high = _score_dv_frame(high)
    window = scored_high[
        (scored_high["cell_id"] == "C2")
        & (scored_high["timestamp"] >= 1500.0)
        & (scored_high["timestamp"] < 1800.0)
    ]
    assert len(window) > 0
    assert (window["level"] >= LEVEL_WARNING).any()
    assert "voltage" in det_high.summarize(scored_high).get("warning_mechanisms", [])


def test_sustained_count_resets_at_cycle_boundary():
    frame = _dv_feature_frame(
        pack_median_v=3.7,
        boundary_at=200,
        high_window=(198, 201),
        n_ts=260,
    )
    det = HybridAnomalyDetector(
        sensitivity=0.99,
        warmup_samples=200,
        rule_window=100,
        rule_min_period=20,
        min_sustain_samples=3,
        dv_min_pack_voltage_v=3.3,
    )
    det.fit(frame)
    scored = det.score(frame)
    c2 = scored[scored["cell_id"] == "C2"].reset_index(drop=True)
    # 第 200 个时间点跨入 cycle 2，只有 1 个连续高 ΔV 样本，不应继承 cycle 1 的持续计数。
    row = c2[c2["timestamp"] == 1000.0].iloc[0]
    assert bool(row["dv_sustained"]) is False
    assert int(row["level"]) < LEVEL_WARNING


def test_sensitivity_is_strictness_monotonic():
    df = make_synthetic_pack(n_cells=4, n_cycles=5)
    cleaned, _ = BatteryPreprocessor().process(df)
    feats, _ = BatteryFeatureExtractor().extract(cleaned)
    loose = HybridAnomalyDetector(sensitivity=0.95, warmup_samples=2000).fit(feats)
    strict = HybridAnomalyDetector(sensitivity=0.99, warmup_samples=2000).fit(feats)
    assert strict.ai_threshold_ >= loose.ai_threshold_


def test_high_pack_slope_gates_delta_v_at_voltage_knee():
    # 电压变化率处于拐点（>0.03 V/min）时，即使 ΔV 越限也不升级二级预警。
    frame = _dv_feature_frame(pack_median_v=3.7, pack_slope=0.12, pack_slope_from=300)
    scored, det = _score_dv_frame(frame)
    assert int((scored["level"] >= LEVEL_WARNING).sum()) == 0
    assert "voltage" not in det.summarize(scored).get("warning_mechanisms", [])
    assert scored["dv_context_gated"].any()
