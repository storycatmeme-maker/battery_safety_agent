"""
slope_sweep.py — 热失控前兆注入斜率扫描
========================================
目的：
  1. 扫描 0.5–5 °C/min 的温升斜率，测出双引擎的最小可检斜率区间；
  2. 统计不同电芯、充电/放电工况下的检出率与检出延迟；
  3. 与“T > 60°C 绝对温度阈值”对比，区分“相对注入起点的延迟”与
     “相对 60°C 规则的提前量”。

说明：
  - 使用 NASA 四电芯虚拟电池组的前 8 个循环；在第 4 循环的充电/放电中段
    注入 600s 温升，避免跨工况边界。
  - 这是参数敏感性实验，不是“真实热失控提前量”的认证结论；真实电芯的
    热失控产热速率、散热条件、传感器位置都需在硬件台架上重新标定。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessor import BatteryPreprocessor
from src.feature_engine import BatteryFeatureExtractor
from src.anomaly_model import HybridAnomalyDetector
from src.fault_injection import inject_thermal_precursor

CYCLES = range(1, 9)
INJECT_CYCLE = 4
DURATION_S = 600.0
GRACE_S = 300.0
SLOPES = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
CELLS = ["B0005", "B0006", "B0007", "B0018"]
PHASES = ["charge", "discharge"]


def _injection_windows(df: pd.DataFrame) -> list[tuple[str, str, float, float]]:
    """为每个电芯×工况选择第 4 循环内的 600s 注入窗口（避开相边界）。"""
    windows: list[tuple[str, str, float, float]] = []
    cycle = df[df["cycle"] == INJECT_CYCLE]
    for cid in CELLS:
        for phase in PHASES:
            g = cycle[(cycle["cell_id"] == cid) & (cycle["phase"] == phase)].sort_values("timestamp")
            if g.empty:
                continue
            start = float(g["timestamp"].min())
            end = float(g["timestamp"].max())
            span = end - start
            # 放在该工况的 40% 位置，保证注入 600s 后仍留在同一工况内。
            t_start = start + 0.40 * span
            if t_start + DURATION_S > end:
                t_start = max(start, end - DURATION_S - 5.0)
            windows.append((cid, phase, t_start, end))
    return windows


def _evaluate_trial(
    base: pd.DataFrame,
    cid: str,
    phase: str,
    t_start: float,
    slope: float,
) -> dict:
    injected, meta = inject_thermal_precursor(
        base, cid, t_start, duration_s=DURATION_S, dtdt_cmin=slope
    )
    cleaned, _ = BatteryPreprocessor().process(injected)
    feats, _ = BatteryFeatureExtractor().extract(cleaned)
    det = HybridAnomalyDetector()
    det.fit(feats)
    scored = det.score(feats)

    t_end = float(meta["t_end"])
    w = scored[
        (scored["cell_id"] == cid)
        & (scored["timestamp"] >= t_start)
        & (scored["timestamp"] <= t_end + GRACE_S)
    ].sort_values("timestamp")
    # 必须由温升机理触发，避免把压差等其他二级预警误记为热失控前兆检出。
    heat = w[(w["level"] >= 2) & (w["dtdt_sustained"])]
    t60 = w[w["temp"] > 60.0]

    heat_detected = len(heat) > 0
    t60_detected = len(t60) > 0
    heat_delay = (
        (float(heat["timestamp"].iloc[0]) - t_start) / 60.0 if heat_detected else None
    )
    t60_delay = (
        (float(t60["timestamp"].iloc[0]) - t_start) / 60.0 if t60_detected else None
    )
    lead = (t60_delay - heat_delay) if (heat_detected and t60_detected) else None
    return {
        "slope_cmin": float(slope),
        "cell_id": cid,
        "regime": phase,
        "t_start": round(float(t_start), 1),
        "heat_detected": bool(heat_detected),
        "heat_delay_min": round(heat_delay, 2) if heat_delay is not None else None,
        "t60_detected": bool(t60_detected),
        "t60_delay_min": round(t60_delay, 2) if t60_delay is not None else None,
        "lead_vs_t60_min": round(lead, 2) if lead is not None else None,
        "temp_max_c": round(float(injected.loc[injected["cell_id"] == cid, "temp"].max()), 2),
    }


def main() -> None:
    path = ROOT / "data" / "processed" / "nasa_pack_demo.csv"
    if not path.exists():
        path = ROOT / "data" / "demo" / "nasa_pack_demo_small.csv"
    raw = pd.read_csv(path)
    raw = raw[raw["cycle"].isin(CYCLES)].copy()
    windows = _injection_windows(raw)

    rows = []
    for slope in SLOPES:
        for cid, phase, t_start, _end in windows:
            rows.append(_evaluate_trial(raw, cid, phase, t_start, slope))
    trials = pd.DataFrame(rows)

    agg = (
        trials.groupby("slope_cmin", as_index=False)
        .agg(
            n_trials=("heat_detected", "size"),
            n_heat_detected=("heat_detected", "sum"),
            heat_detection_rate_pct=("heat_detected", lambda s: round(float(s.mean()) * 100.0, 1)),
            median_heat_delay_min=("heat_delay_min", "median"),
            n_t60_detected=("t60_detected", "sum"),
            median_lead_vs_t60_min=("lead_vs_t60_min", "median"),
        )
        .sort_values("slope_cmin")
    )

    def _min_slope(threshold_pct: float) -> float | None:
        hit = agg[agg["heat_detection_rate_pct"] >= threshold_pct]
        return None if hit.empty else float(hit["slope_cmin"].min())

    min_100 = _min_slope(100.0)
    min_80 = _min_slope(80.0)
    print(agg.to_string(index=False))
    print(f"\n最小可检斜率（100% 检出）: {min_100 if min_100 is not None else '未达到'} °C/min")
    print(f"最小可检斜率（>=80% 检出）: {min_80 if min_80 is not None else '未达到'} °C/min")

    outdir = ROOT / "reports"
    outdir.mkdir(parents=True, exist_ok=True)
    trials.to_csv(outdir / "slope_sweep_trials.csv", index=False, encoding="utf-8-sig")
    agg.to_csv(outdir / "slope_sweep_summary.csv", index=False, encoding="utf-8-sig")

    md = [
        "# 热失控前兆注入斜率扫描",
        "",
        f"- 数据：NASA PCoE 四电芯虚拟电池组，前 {max(CYCLES)} 个循环；第 {INJECT_CYCLE} 循环注入 {DURATION_S:.0f}s",
        f"- 注入位置：每颗电芯的充电/放电工况 40% 处（避开相边界）；检测窗口含 {GRACE_S:.0f}s 宽限",
        "- 检出定义：目标电芯在窗口内出现由温升机理触发的二级预警（level≥2 且 dtdt_sustained=True）",
        "- 60°C 规则：同一窗口内目标电芯 temp > 60°C；若未达到 60°C，记为该规则未触发",
        "- 延迟定义：相对注入起点的检出延迟；lead_vs_t60 才是相对 60°C 规则的提前量（仅两者都触发时有值）",
        "",
        "## 汇总",
        "",
        "| 斜率(°C/min) | 试验数 | 温升二级检出数 | 检出率% | 中位检出延迟(min) | 60°C触发数 | 相对60°C中位提前量(min) |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, row in agg.iterrows():
        md.append(
            f"| {row['slope_cmin']} | {int(row['n_trials'])} | {int(row['n_heat_detected'])} | "
            f"{row['heat_detection_rate_pct']} | "
            f"{'-' if pd.isna(row['median_heat_delay_min']) else round(float(row['median_heat_delay_min']), 2)} | "
            f"{int(row['n_t60_detected'])} | "
            f"{'-' if pd.isna(row['median_lead_vs_t60_min']) else round(float(row['median_lead_vs_t60_min']), 2)} |"
        )
    md += [
        "",
        "## 结论",
        "",
        f"- 100% 检出率的最小扫描斜率：**{min_100 if min_100 is not None else '未达到'} °C/min**",
        f"- ≥80% 检出率的最小扫描斜率：**{min_80 if min_80 is not None else '未达到'} °C/min**",
        "- 低斜率下 60°C 规则可能完全不触发，而温升斜率规则可以更早发现异常；但这不是实际热失控认证，需用真实硬件数据重新标定。",
        "- 该实验只回答“检测器对注入斜率的敏感性”，不回答“真实电芯会提前多少分钟热失控”。",
    ]
    (outdir / "slope_sweep.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n已写出: {outdir / 'slope_sweep.md'} / slope_sweep_summary.csv / slope_sweep_trials.csv")


if __name__ == "__main__":
    main()
