"""
ablation_study.py — 消融实验：证明每个模块的必要性
=====================================================
对照配置：
  C0a 修复前：95% 现算阈值 + AI 否决二级
  C0b 只调严格度：99% 现算阈值 + AI 否决二级
  C0c 只修阈值泄露：99% 基线固化阈值 + AI 否决二级
  C1  完整双引擎：99% 基线固化 + 物理规则独立触发二级
  C2  关闭工况抑制窗
  C3  纯物理规则（关闭 AI）
  C4  纯 AI（关闭规则）

两个场景：
  S1 健康数据（前 12 循环）            —— 测误报
  S2 注入热失控前兆（3.5°C/min, 600s） —— 测检出能力与检出延迟

注意：注入场景只统计 [t_start, t_end + GRACE_S] 内、目标电芯的告警。
“检出延迟”是检出时间相对注入起点的延迟，不是相对 60°C 绝对阈值的提前量。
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

T_INJECT = 20000.0
DURATION_S = 600.0
GRACE_S = 300.0
TARGET_CELL = "B0005"
HEALTHY_CYCLES = range(1, 13)


def prep(data: pd.DataFrame) -> pd.DataFrame:
    cleaned, _ = BatteryPreprocessor().process(data)
    feats, _ = BatteryFeatureExtractor().extract(cleaned)
    return feats


def _count_alert_events(r: pd.DataFrame, alerts: np.ndarray) -> int:
    """按电芯统计告警事件数：连续样本或间隔 <= merge_gap 的告警合并为一次。"""
    if len(r) == 0 or not bool(np.any(alerts)):
        return 0
    work = r[["cell_id", "timestamp"]].copy()
    work["alert"] = np.asarray(alerts, dtype=bool)
    events = 0
    for _, g in work[work["alert"]].groupby("cell_id", sort=False):
        ts = g["timestamp"].to_numpy(dtype=float)
        if len(ts) == 0:
            continue
        # 相邻告警时间差 > 120s 视为不同事件；相邻索引但跨大间隔同理。
        events += 1
        events += int(np.sum(np.diff(ts) > 120.0))
    return events


def eval_config(
    r: pd.DataFrame,
    alerts: np.ndarray,
    level2: np.ndarray,
    t_start: float | None = None,
    t_end: float | None = None,
    cell_id: str = TARGET_CELL,
    grace_s: float = GRACE_S,
) -> dict:
    """返回全量误报指标与（若有注入）限定窗口内的检出指标。"""
    alerts = np.asarray(alerts, dtype=bool)
    level2 = np.asarray(level2, dtype=bool)
    ts = r["timestamp"].to_numpy(dtype=float)
    cells = r["cell_id"].astype(str).to_numpy()

    # 全量指标：用于健康场景误报与运维关注的事件频率。
    total_events = _count_alert_events(r, alerts)
    days = max((float(ts.max()) - float(ts.min())) / 86400.0, 1e-9) if len(ts) else 1e-9
    n_cells = max(int(pd.Series(cells).nunique()), 1)
    out = {
        "全量告警样本数": int(alerts.sum()),
        "全量告警占比%": round(float(alerts.mean()) * 100.0, 3) if len(alerts) else 0.0,
        "全量告警事件数": int(total_events),
        "每电芯每天告警事件数": round(total_events / max(days * n_cells, 1e-9), 2),
        "全量二级预警样本数": int(level2.sum()),
    }

    if t_start is None:
        return out

    eval_end = (float(t_end) + float(grace_s)) if t_end is not None else float(ts.max())
    win = (
        (cells == str(cell_id))
        & (ts >= float(t_start))
        & (ts <= eval_end)
    )
    win_alert = alerts & win
    win_l2 = level2 & win
    out["注入窗口告警样本数"] = int(win_alert.sum())
    first_alert = np.flatnonzero(win_alert)
    if len(first_alert):
        out["告警检出"] = "是"
        out["检出延迟(min)"] = round((float(ts[first_alert[0]]) - float(t_start)) / 60.0, 1)
    else:
        out["告警检出"] = "否"
        out["检出延迟(min)"] = None
    first_l2 = np.flatnonzero(win_l2)
    if len(first_l2):
        out["二级预警检出"] = "是"
        out["二级预警延迟(min)"] = round((float(ts[first_l2[0]]) - float(t_start)) / 60.0, 1)
    else:
        out["二级预警检出"] = "否"
        out["二级预警延迟(min)"] = None
    return out


def _config_masks(r: pd.DataFrame, r_ns: pd.DataFrame | None = None) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """生成所有消融配置的 (名称, 告警mask, 二级预警mask)。"""
    score = r["anomaly_score"].to_numpy()
    ai_95_cur = score >= np.quantile(score, 0.95)
    ai_99_cur = score >= np.quantile(score, 0.99)
    ai_99_fixed = r["ai_flag"].to_numpy()
    rule_sus = r["rule_sustained"].to_numpy()
    dtdt_sus = r["dtdt_sustained"].to_numpy()
    ai_eff = r["ai_flag"].to_numpy() & ~r["suppressed"].to_numpy()

    # 旧逻辑：AI 否决二级（仅温升机理），压差不能独立升级。
    old_alert_95 = ai_95_cur | rule_sus
    old_l2_95 = ai_95_cur & dtdt_sus
    old_alert_99_cur = ai_99_cur | rule_sus
    old_l2_99_cur = ai_99_cur & dtdt_sus
    old_alert_99_fixed = ai_99_fixed | rule_sus
    old_l2_99_fixed = ai_99_fixed & dtdt_sus

    c1_alert = r["level"].to_numpy() >= 1
    c1_l2 = r["level"].to_numpy() >= 2
    c3_alert = rule_sus
    c3_l2 = r["level"].to_numpy() >= 2
    c4_alert = ai_eff
    c4_l2 = np.zeros(len(r), dtype=bool)

    configs = [
        ("C0a 修复前（95%现算+AI否决）", old_alert_95, old_l2_95),
        ("C0b 只调严格度（99%现算+AI否决）", old_alert_99_cur, old_l2_99_cur),
        ("C0c 只修泄露（99%基线固化+AI否决）", old_alert_99_fixed, old_l2_99_fixed),
        ("C1 完整双引擎（99%基线固化+物理独立）", c1_alert, c1_l2),
        ("C3 纯物理规则（关闭AI）", c3_alert, c3_l2),
        ("C4 纯AI（关闭规则）", c4_alert, c4_l2),
    ]
    if r_ns is not None:
        configs.insert(
            4,
            (
                "C2 关闭工况抑制窗",
                r_ns["level"].to_numpy() >= 1,
                r_ns["level"].to_numpy() >= 2,
            ),
        )
    return configs


def main() -> None:
    demo_path = ROOT / "data" / "processed" / "nasa_pack_demo.csv"
    if not demo_path.exists():
        demo_path = ROOT / "data" / "demo" / "nasa_pack_demo_small.csv"
    demo = pd.read_csv(demo_path)

    healthy = demo[demo["cycle"].isin(HEALTHY_CYCLES)].copy()
    injected, meta = inject_thermal_precursor(
        demo,
        TARGET_CELL,
        T_INJECT,
        duration_s=DURATION_S,
        dtdt_cmin=3.5,
    )

    rows = []
    for scen_name, data, t_start in (
        ("S1 健康数据（前12循环）", healthy, None),
        ("S2 注入热失控前兆", injected, T_INJECT),
    ):
        feats = prep(data)
        det = HybridAnomalyDetector()
        det.fit(feats)
        r = det.score(feats)
        det_ns = HybridAnomalyDetector(transition_suppress_s=0.0)
        det_ns.fit(feats)
        r_ns = det_ns.score(feats)

        t_end = meta["t_end"] if t_start is not None else None
        for name, alerts, level2 in _config_masks(r, r_ns):
            res = eval_config(
                r,
                alerts,
                level2,
                t_start=t_start,
                t_end=t_end,
                cell_id=TARGET_CELL,
            )
            res.update({"场景": scen_name, "配置": name})
            rows.append(res)

    df = pd.DataFrame(rows)
    preferred = [
        "场景", "配置", "告警检出", "检出延迟(min)", "二级预警检出",
        "二级预警延迟(min)", "注入窗口告警样本数", "全量告警样本数",
        "全量告警占比%", "全量告警事件数", "每电芯每天告警事件数",
        "全量二级预警样本数",
    ]
    cols = [c for c in preferred if c in df.columns]
    df = df[cols]

    # 抑制窗的精确贡献：关闭后新增的告警点（仅健康场景）。
    h = df[df["场景"].str.startswith("S1")]
    c1_rows = h[h["配置"].str.startswith("C1")]
    c2_rows = h[h["配置"].str.startswith("C2")]
    extra = 0
    if len(c1_rows) and len(c2_rows):
        extra = int(c2_rows["全量告警样本数"].iloc[0]) - int(c1_rows["全量告警样本数"].iloc[0])

    print(df.to_string(index=False))
    print(f"\n[抑制窗贡献] 健康数据关闭抑制窗后新增告警 {extra} 个")

    outdir = ROOT / "reports"
    outdir.mkdir(parents=True, exist_ok=True)
    md = [
        "# 消融实验对照表（Ablation Study）",
        "",
        f"- 数据：{demo_path.name}（NASA PCoE 四电芯虚拟电池组）",
        f"- 健康场景：前 12 循环；注入场景：{TARGET_CELL} 在 t={T_INJECT:.0f}s 起注入 {DURATION_S:.0f}s、3.5°C/min",
        f"- 注入窗口：仅统计 [{T_INJECT:.0f}s, {T_INJECT + DURATION_S + GRACE_S:.0f}s] 内的目标电芯告警（含 {GRACE_S:.0f}s 宽限期）",
        "- 延迟定义：检出时间相对注入起点的延迟，**不是相对 60°C 绝对阈值的提前量**。",
        "- 事件口径：连续告警或间隔 ≤120s 的告警合并为一次事件；每电芯每天事件数按总事件数 /（电芯数 × 数据天数）计算。",
        "",
    ]
    for scen in df["场景"].unique():
        md.append(f"## {scen}")
        md.append("")
        sub = df[df["场景"] == scen].drop(columns=["场景"])
        cols2 = list(sub.columns)
        md.append("| " + " | ".join(cols2) + " |")
        md.append("|" + "---|" * len(cols2))
        for _, row in sub.iterrows():
            vals = []
            for c in cols2:
                v = row[c]
                vals.append("-" if (isinstance(v, float) and pd.isna(v)) else str(v))
            md.append("| " + " | ".join(vals) + " |")
        md.append("")
    md += [
        "## 变量拆分说明",
        "",
        "- **C0a → C0b**：只把 AI 阈值从 95% 分位调到 99% 分位，仍使用当前批次现算阈值和 AI 否决二级。",
        "- **C0b → C0c**：只把阈值从“当前批次现算”改为“fit() 健康基线固化”，严格度保持 99%。",
        "- **C0c → C1**：取消 AI 对物理二级预警的否决，压差/温升物理规则可独立升级。",
        "- **C1 vs C2**：只关闭工况切换抑制窗，用于量化切换阶跃引起的额外告警。",
        "- **C3/C4**：单引擎对照，用于说明单用规则或单用 AI 的盲区。",
    ]
    (outdir / "ablation_study.md").write_text("\n".join(md), encoding="utf-8")
    df.to_csv(outdir / "ablation_study.csv", index=False, encoding="utf-8-sig")
    print(f"\n已写出: {outdir / 'ablation_study.md'} / ablation_study.csv")


if __name__ == "__main__":
    main()
