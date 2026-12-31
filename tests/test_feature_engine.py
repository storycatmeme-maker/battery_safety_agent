"""BatteryFeatureExtractor 单元测试。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.feature_engine import FEATURE_UNITS, BatteryFeatureExtractor


def test_feature_units_metadata():
    assert "dT_dt" in FEATURE_UNITS and "delta_V" in FEATURE_UNITS
    assert "pack_median_V" in FEATURE_UNITS
    assert "pack_dV_dt" in FEATURE_UNITS
    assert FEATURE_UNITS["dT_dt"][0] == "°C/min"
    assert FEATURE_UNITS["pack_median_V"][0] == "V"
    assert FEATURE_UNITS["pack_dV_dt"][0] == "V/min"


def test_dT_dt_sign_by_regime(cleaned_pack):
    feats, _ = BatteryFeatureExtractor().extract(cleaned_pack)
    charge = feats[feats["regime"] == "charge"]
    discharge = feats[feats["regime"] == "discharge"]
    # 充电温升（斜率中位数 > 0），放电降温（< 0）
    assert charge["dT_dt"].median() > 0.0
    assert discharge["dT_dt"].median() < 0.0


def test_delta_v_median_deviation():
    # 构造 3 电芯：C2 电压整体偏高 0.1V
    ts = np.arange(0.0, 50.0, 5.0)
    rows = []
    for cid, bias in (("C1", 0.0), ("C2", 0.1), ("C3", 0.0)):
        for t in ts:
            rows.append({"timestamp": t, "cell_id": cid, "voltage": 3.8 + bias,
                         "current": 0.0, "temp": 25.0, "is_valid": True,
                         "regime": "rest"})
    df = pd.DataFrame(rows)
    feats, _ = BatteryFeatureExtractor().extract(df)
    c2 = feats[feats["cell_id"] == "C2"]
    c1 = feats[feats["cell_id"] == "C1"]
    assert abs(c2["delta_V"].mean() - 0.1) < 1e-9
    assert abs(c1["delta_V"].mean()) < 1e-9
    assert abs(feats["pack_median_V"].mean() - 3.8) < 1e-9


def test_pack_spread_positive():
    ts = np.arange(0.0, 50.0, 5.0)
    rows = []
    for cid, bias in (("C1", 0.0), ("C2", 0.5)):
        for t in ts:
            rows.append({"timestamp": t, "cell_id": cid, "voltage": 3.8 + bias,
                         "current": 0.0, "temp": 25.0 + bias * 10, "is_valid": True,
                         "regime": "rest"})
    df = pd.DataFrame(rows)
    feats, _ = BatteryFeatureExtractor().extract(df)
    assert feats["pack_spread_V"].max() > 0.4
    assert feats["pack_spread_T"].max() > 4.0


def test_valid_only_filtering(cleaned_pack):
    feats_all, _ = BatteryFeatureExtractor().extract(cleaned_pack, use_valid_only=False)
    feats_valid, _ = BatteryFeatureExtractor().extract(cleaned_pack, use_valid_only=True)
    assert len(feats_valid) < len(feats_all)

def test_relaxation_slope_feature_exists(cleaned_pack):
    from src.feature_engine import BatteryFeatureExtractor
    feats, units = BatteryFeatureExtractor().extract(cleaned_pack)
    assert "relax_dV_dt" in feats.columns
    assert "relax_slope_dev" in feats.columns
    assert "relax_dV_dt" in units
    # 充电后的静置段应当被识别为松弛期
    assert feats["relax_dV_dt"].notna().any()


def test_relaxation_slope_responds_to_micro_short():
    """注入静置期微短路后，该电芯的松弛斜率应明显变负，且不影响其他电芯。"""
    from src.fault_injection import inject_micro_short
    from src.preprocessor import BatteryPreprocessor
    from src.feature_engine import BatteryFeatureExtractor
    from conftest import make_synthetic_pack

    raw = make_synthetic_pack(n_cells=3, n_cycles=2)
    # 定位第 1 个“充电->静置”窗口
    base, _ = BatteryPreprocessor().process(raw)
    f0, _ = BatteryFeatureExtractor().extract(base)
    rest = f0[f0["relax_dV_dt"].notna()]
    t0 = float(rest["timestamp"].min())

    inj, _meta = inject_micro_short(raw, "C1", t0, duration_s=55.0, decay_mv_per_min=30.0)
    cleaned, _ = BatteryPreprocessor().process(inj)
    f1, _ = BatteryFeatureExtractor().extract(cleaned)

    def mean_slope(frame, cell):
        w = frame[(frame["cell_id"] == cell) & (frame["timestamp"] >= t0)
                  & frame["relax_dV_dt"].notna()]
        return float(w["relax_dV_dt"].mean())

    normal_c1, normal_c2 = mean_slope(f0, "C1"), mean_slope(f0, "C2")
    after_c1, after_c2 = mean_slope(f1, "C1"), mean_slope(f1, "C2")
    assert after_c1 < normal_c1 - 0.005, f"注入后 C1 松弛斜率应变负：{normal_c1:.4f} -> {after_c1:.4f}"
    assert abs(after_c2 - normal_c2) < 0.005, f"对照电芯 C2 不应受影响：{normal_c2:.4f} -> {after_c2:.4f}"


def test_quantized_ntc_1hz_suppresses_step_spike():
    """1Hz 低分辨率 NTC（0.5°C/1°C 阶跃）不得放大为 6~12°C/min 假温升，真实温升仍可检出。"""
    ts = np.arange(0.0, 360.0, 1.0)
    # 1) 单次 0.5°C 量化跳变（双 NTC 均值场景）
    df_half = pd.DataFrame({
        "timestamp": ts,
        "cell_id": "C1",
        "voltage": 3.8,
        "current": -1.0,
        "temp": np.where(ts >= 120.0, 21.0, 20.5),
        "is_valid": True,
        "regime": "discharge",
    })
    f_half, _ = BatteryFeatureExtractor().extract(df_half)
    assert f_half["dT_dt"].max() <= 0.55

    # 2) 单次 1.0°C 量化跳变（单路整型 NTC 场景）
    df_one = pd.DataFrame({
        "timestamp": ts,
        "cell_id": "C1",
        "voltage": 3.8,
        "current": -1.0,
        "temp": np.where(ts >= 120.0, 21.0, 20.0),
        "is_valid": True,
        "regime": "discharge",
    })
    f_one, _ = BatteryFeatureExtractor().extract(df_one)
    assert f_one["dT_dt"].max() <= 0.55

    # 3) 真实 3.5°C/min 热失控前兆（经 1°C 整型量化）仍能完整还原 >2.5°C/min
    ramp_temp = np.round(np.where(ts >= 120.0, 20.0 + 3.5 * (ts - 120.0) / 60.0, 20.0))
    df_ramp = pd.DataFrame({
        "timestamp": ts,
        "cell_id": "C1",
        "voltage": 3.8,
        "current": -1.0,
        "temp": ramp_temp,
        "is_valid": True,
        "regime": "discharge",
    })
    f_ramp, _ = BatteryFeatureExtractor().extract(df_ramp)
    assert f_ramp["dT_dt"].max() > 2.5


def test_dtdt_isolated_across_segments_and_gaps():
    """dT/dt 计算应严格隔离跨 cycle 与 >max_slope_gap_s 断点，不产生跨段平滑泄露。"""
    # 前段 t=0..50s 在 cycle=1 末端急升，t=55..110s 在 cycle=2 保持恒温 30°C
    rows = []
    for i in range(11):
        rows.append({
            "timestamp": float(i * 5.0), "cell_id": "C1", "cycle": 1, "phase": "charge",
            "voltage": 3.8, "current": 1.0, "temp": 25.0 + 0.5 * i, "is_valid": True, "regime": "charge",
        })
    for i in range(11, 23):
        rows.append({
            "timestamp": float(i * 5.0), "cell_id": "C1", "cycle": 2, "phase": "charge",
            "voltage": 3.8, "current": 1.0, "temp": 30.0, "is_valid": True, "regime": "charge",
        })
    df = pd.DataFrame(rows)
    feats, _ = BatteryFeatureExtractor().extract(df)
    cyc2 = feats[feats["cycle"] == 2]
    assert np.allclose(cyc2["dT_dt"].to_numpy(), 0.0, atol=1e-9)

    # 同一 cycle 内存在 60s 断点（>max_slope_gap_s=30s），断点后恒温段 dT_dt 亦应为 0
    rows_gap = []
    for i in range(10):
        rows_gap.append({
            "timestamp": float(i * 5.0), "cell_id": "C1",
            "voltage": 3.8, "current": 1.0, "temp": 25.0 + 0.5 * i, "is_valid": True, "regime": "charge",
        })
    for i in range(10):
        rows_gap.append({
            "timestamp": float(110.0 + i * 5.0), "cell_id": "C1",
            "voltage": 3.8, "current": 1.0, "temp": 35.0, "is_valid": True, "regime": "charge",
        })
    feats_gap, _ = BatteryFeatureExtractor().extract(pd.DataFrame(rows_gap))
    post_gap = feats_gap[feats_gap["timestamp"] >= 110.0]
    assert np.allclose(post_gap["dT_dt"].to_numpy(), 0.0, atol=1e-9)
