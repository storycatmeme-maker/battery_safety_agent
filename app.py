"""
app.py — 储能电芯安全诊断可视化大屏 (Streamlit)
===============================================
启动：streamlit run app.py

功能：
1. 顶部 Metric 卡片：当前最高温电芯 / 最大单体压差 / AI 风险等级 / 异常电芯数
2. Plotly 多串电芯电压/温度时序 + 故障红色标记点 + 通讯离线灰色阴影
3. 侧边栏：检测严格度调节、时间窗口、故障注入演示（热失控前兆/通讯中断/毛刺）
4. 报告导出：JSON / Markdown / PDF
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.anomaly_model import HybridAnomalyDetector  # noqa: E402
from src.fault_injection import (  # noqa: E402
    inject_comm_loss,
    inject_thermal_precursor,
    inject_voltage_spikes,
)
from src.feature_engine import BatteryFeatureExtractor  # noqa: E402
from src.preprocessor import BatteryPreprocessor  # noqa: E402
from src.reporter import BatterySafetyReporter  # noqa: E402

DEFAULT_DATA = ROOT / "data" / "processed" / "nasa_pack_demo.csv"
# 若未生成完整演示数据，则回退到仓库内的小型演示数据（开箱可运行）
if not DEFAULT_DATA.exists():
    DEFAULT_DATA = ROOT / "data" / "demo" / "nasa_pack_demo_small.csv"
REPORTS_DIR = ROOT / "reports"


def _discover_datasets() -> dict[str, Path]:
    """自动发现可用的真机采集数据与公开基准数据，供侧边栏一键切换。"""
    found: dict[str, Path] = {}
    raw_dir = ROOT / "data" / "raw"
    if raw_dir.exists():
        def _bench_label(p: Path) -> str:
            name = p.name.lower()
            if "discharge" in name:
                return f"真机 1.0A 放电 ({p.stem.replace('decoded_', '')})"
            if "disconnect" in name:
                return f"真机 CAN 断线测试 ({p.stem.replace('decoded_', '')}·观测)"
            if "rest" in name:
                return f"真机 60s 静置基线 ({p.stem.replace('decoded_', '')}·观测)"
            return f"真机台架数据 ({p.name})"

        raw_files = sorted(raw_dir.glob("decoded_*.csv"), reverse=True)
        raw_files.sort(key=lambda p: (0 if "discharge" in p.name else 1 if "disconnect" in p.name else 2))
        for p in raw_files:
            found[_bench_label(p)] = p
    for label, rel in (
        ("NASA PCoE 演示集 (nasa_pack_demo.csv)", "data/processed/nasa_pack_demo.csv"),
        ("NASA PCoE 精简集 (nasa_pack_demo_small.csv)", "data/demo/nasa_pack_demo_small.csv"),
        ("CALCE 电池组 (calce_pack.csv)", "data/processed/calce_pack.csv"),
    ):
        p = ROOT / rel
        if p.exists():
            found[label] = p
    if not found:
        found[f"默认数据 ({DEFAULT_DATA.name})"] = DEFAULT_DATA
    return found


st.set_page_config(page_title="储能电芯安全诊断大屏", page_icon="🔋", layout="wide")
st.title("🔋 储能系统电芯一致性巡检与安全诊断大屏")
st.caption(
    "双引擎：IsolationForest 无监督评分 + 动态 3σ 物理规则包络　|　"
    "支持：4S NMC + 达锂 BMS 真机 CAN 采集数据 & NASA/CALCE 公开基准集"
)

SCENARIOS = {
    "原始数据（无注入）": "none",
    "热失控前兆注入（3.5°C/min）": "thermal",
    "通讯中断模拟（10s）": "comm",
    "电压毛刺注入（5 个）": "spikes",
}


def _pick_target_cell(raw: pd.DataFrame, preferred: str, fallback_idx: int = 0) -> str:
    cells = sorted(raw["cell_id"].astype(str).unique())
    if preferred in cells:
        return preferred
    return cells[min(fallback_idx, len(cells) - 1)]


@st.cache_data(show_spinner=False)
def run_pipeline(data_path: str, sensitivity: float, scenario: str,
                 t_start: float, duration_s: float) -> dict:
    """全链路：注入(可选) -> 预处理 -> 特征 -> 双引擎 -> 报告。"""
    raw = pd.read_csv(data_path)
    meta_inject = None
    ts_min, ts_max = float(raw["timestamp"].min()), float(raw["timestamp"].max())
    eff_t_start = float(t_start)
    if scenario != "none" and not (ts_min <= eff_t_start <= ts_max):
        eff_t_start = ts_min + 0.4 * max(ts_max - ts_min, 1.0)
    if scenario == "thermal":
        target = _pick_target_cell(raw, "B0005", 0)
        eff_dur = min(float(duration_s), max(ts_max - eff_t_start, 30.0))
        raw, meta_inject = inject_thermal_precursor(
            raw, target, eff_t_start, duration_s=eff_dur, dtdt_cmin=3.5
        )
    elif scenario == "comm":
        target = _pick_target_cell(raw, "B0006", 1)
        raw, meta_inject = inject_comm_loss(raw, target, eff_t_start, duration_s=10.0)
    elif scenario == "spikes":
        target = _pick_target_cell(raw, "B0007", 2)
        raw, meta_inject = inject_voltage_spikes(raw, target, n=5, magnitude_v=0.3)

    cleaned, quality = BatteryPreprocessor().process(raw)
    feats, _units = BatteryFeatureExtractor().extract(cleaned)
    if (
        quality.n_cells >= 2
        and len(feats)
        and "pack_spread_T" in feats.columns
        and float(feats["pack_spread_T"].max()) == 0.0
    ):
        quality.warnings.append(
            "各电芯温度在所有时刻完全一致（pack_spread_T=0）：疑似共享包温/板温 NTC"
            "（无独立单体温度），报告中的温差极差与局部散热一致性结论不具单体区分能力。"
        )
    detector = HybridAnomalyDetector(sensitivity=sensitivity)
    min_baseline = max(50, detector.warmup_samples // 10)
    ai_paused = len(feats) < min_baseline
    if ai_paused:
        quality.warnings.append(
            f"有效特征样本不足（{len(feats)} < {min_baseline}）：已自动降级为「短片段观测与数据质量审计模式」，"
            "暂停 IsolationForest 基线训练与 AI 异常评分（BMS 本地硬件保护独立运行）。"
        )
        scored = feats.copy()
        scored["anomaly_score"] = np.nan
        scored["level"] = 0
        scored["is_alert"] = False
        scored["ai_flag"] = False
        scored["rule_flag"] = False
        scored["rule_sustained"] = False
        scored["dtdt_sustained"] = False
        scored["dv_sustained"] = False
        base_status = (
            "正常"
            if quality.n_data_loss_events > 0
            else "观测模式（基线样本不足，AI 评分暂停）"
        )
        summary = {
            "pack_health_status": base_status,
            "abnormal_cells_list": [],
            "max_dT_dt": round(float(feats["dT_dt"].max()), 4) if len(feats) else 0.0,
            "max_abs_delta_v": round(float(feats["delta_V"].abs().max()), 4) if len(feats) else 0.0,
            "max_pack_spread_T": round(float(feats["pack_spread_T"].max()), 3) if len(feats) else 0.0,
            "events": [],
            "warning_mechanisms": [],
        }
    else:
        detector.fit(feats)
        scored = detector.score(feats)
        summary = detector.summarize(scored)

    report = BatterySafetyReporter.build_report_dict(
        summary,
        quality.to_dict(),
        {
            "data_path": str(data_path),
            "sensitivity": float(sensitivity),
            "n_cells": quality.n_cells,
            "n_samples": quality.n_samples_total,
            "time_span_h": round((cleaned["timestamp"].max() - cleaned["timestamp"].min()) / 3600.0, 2),
        },
    )
    return {
        "cleaned": cleaned, "scored": scored, "summary": summary,
        "report": report, "quality": quality, "meta_inject": meta_inject,
        "units": _units, "ai_paused": ai_paused, "min_baseline": min_baseline,
        "n_valid_feats": len(feats),
    }


def _downsample(df: pd.DataFrame, max_points: int = 2500) -> pd.DataFrame:
    if len(df) <= max_points:
        return df
    step = int(np.ceil(len(df) / max_points))
    return df.iloc[::step]


def _loss_runs(cleaned: pd.DataFrame, min_dur_s: float = 5.0) -> pd.DataFrame:
    """提取通讯离线时间段（按电芯），兼容连续 NaN 段与单行断点标记，用于图上灰色阴影。"""
    rows = []
    for cid, g in cleaned.groupby("cell_id", sort=False):
        dl = g["data_loss"].to_numpy()
        if not dl.any():
            continue
        ts = g["timestamp"].to_numpy(dtype=float)
        ldur = (
            g["loss_duration_s"].to_numpy(dtype=float)
            if "loss_duration_s" in g.columns
            else np.zeros(len(g), dtype=float)
        )
        idx = np.flatnonzero(dl)
        start, prev = idx[0], idx[0]
        runs = []
        for k in range(1, len(idx)):
            if idx[k] != prev + 1:
                runs.append((start, prev))
                start = idx[k]
            prev = idx[k]
        runs.append((start, prev))
        for s, e in runs:
            t_start = ts[s] - ldur[s] if s == e and ldur[s] > 0 else ts[s]
            t_end = ts[e]
            if (t_end - t_start) >= min_dur_s:
                rows.append((cid, t_start, t_end))
    return pd.DataFrame(rows, columns=["cell_id", "t0", "t1"])


def _merge_intervals(runs: pd.DataFrame) -> list[tuple[float, float]]:
    """合并多电芯重叠的通讯离线窗口，避免阴影重复叠加。"""
    if runs.empty:
        return []
    pairs = sorted((float(r.t0), float(r.t1)) for r in runs.itertuples(index=False))
    merged = [pairs[0]]
    for s, e in pairs[1:]:
        ps, pe = merged[-1]
        if s <= pe + 1.0:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _insert_loss_breaks(d: pd.DataFrame) -> tuple[list[float], list[float], list[float]]:
    """在 data_loss 断点处插入 NaN，让折线物理断开（直观体现“不伪造插值”）。"""
    ts_in = d["timestamp"].to_numpy(dtype=float)
    v_in = d["voltage"].to_numpy(dtype=float)
    t_in = d["temp"].to_numpy(dtype=float)
    dl_in = d["data_loss"].to_numpy(dtype=bool) if "data_loss" in d.columns else np.zeros(len(d), dtype=bool)
    xs: list[float] = []
    vs: list[float] = []
    ts_out: list[float] = []
    for i in range(len(d)):
        if i > 0 and dl_in[i]:
            xs.append(float(ts_in[i - 1]) + 1e-3)
            vs.append(float("nan"))
            ts_out.append(float("nan"))
        xs.append(float(ts_in[i]))
        vs.append(float(v_in[i]))
        ts_out.append(float(t_in[i]))
    return xs, vs, ts_out


def plot_series(cleaned: pd.DataFrame, scored: pd.DataFrame, t0: float, t1: float) -> go.Figure:
    win = cleaned[(cleaned["timestamp"] >= t0) & (cleaned["timestamp"] <= t1)]
    alert = scored[(scored["level"] >= 1) & (scored["timestamp"] >= t0) & (scored["timestamp"] <= t1)]

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        subplot_titles=("单体电压时序 (V)", "单体温度时序 (°C)"),
        vertical_spacing=0.05,
    )
    for cid in sorted(win["cell_id"].unique()):
        d = _downsample(win[win["cell_id"] == cid].sort_values("timestamp"))
        xs, vs, ts_vals = _insert_loss_breaks(d)
        fig.add_trace(
            go.Scatter(x=xs, y=vs, mode="lines", connectgaps=False,
                       name=f"{cid}·V", legendgroup=cid, line=dict(width=1.4)),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(x=xs, y=ts_vals, mode="lines", connectgaps=False,
                       name=f"{cid}·T", legendgroup=cid, showlegend=False,
                       line=dict(width=1.4)),
            row=2, col=1,
        )

    # 通讯离线阴影（短时台架数据阈值 5s，长时数据阈值 60s）
    loss_min_s = 5.0 if (t1 - t0) <= 7200.0 else 60.0
    intervals = [
        (max(_t0, t0), min(_t1, t1))
        for _t0, _t1 in _merge_intervals(_loss_runs(win, min_dur_s=loss_min_s))
        if _t1 >= t0 and _t0 <= t1
    ]
    for _t0, _t1 in intervals:
        ann = f"通讯离线 ({_t1 - _t0:.1f}s · 未插值)" if len(intervals) <= 5 else None
        vrect_kwargs = dict(fillcolor="grey", opacity=0.22, line_width=0)
        if ann:
            fig.add_vrect(
                x0=_t0, x1=_t1, row=1, col=1,
                annotation_text=ann, annotation_position="top left",
                **vrect_kwargs,
            )
        else:
            fig.add_vrect(x0=_t0, x1=_t1, row=1, col=1, **vrect_kwargs)
        fig.add_vrect(x0=_t0, x1=_t1, row=2, col=1, **vrect_kwargs)

    # 告警标记：一级橙色三角 / 二级红色菱形
    if not alert.empty:
        for cid, g in alert.groupby("cell_id"):
            g1 = g[g["level"] == 1]
            g2 = g[g["level"] == 2]
            if not g1.empty:
                d1 = _downsample(g1, 800)
                fig.add_trace(
                    go.Scatter(x=d1["timestamp"], y=d1["voltage"], mode="markers",
                               name=f"{cid}·L1", legendgroup=cid, showlegend=False,
                               marker=dict(color="orange", symbol="triangle-up", size=6)),
                    row=1, col=1,
                )
            if not g2.empty:
                d2 = _downsample(g2, 400)
                fig.add_trace(
                    go.Scatter(x=d2["timestamp"], y=d2["voltage"], mode="markers",
                               name=f"{cid}·L2·危险", legendgroup=cid,
                               marker=dict(color="red", symbol="diamond", size=9)),
                    row=1, col=1,
                )
    fig.update_layout(height=620, margin=dict(l=40, r=20, t=50, b=30),
                      hovermode="x unified", legend=dict(orientation="h", y=1.08))
    fig.update_xaxes(title_text="电池组运行时长 (s)", row=2, col=1)
    return fig


def _break_on_gaps(d: pd.DataFrame, cols: tuple[str, ...]) -> tuple[list[float], dict[str, list[float]]]:
    """当相邻时间间隔 > max(5s, 3×中位步长) 时插入 NaN，防止特征折线跨断线窗连线。"""
    ts_in = d["timestamp"].to_numpy(dtype=float)
    dt = np.diff(ts_in)
    pos = dt[dt > 0]
    med_dt = float(np.median(pos)) if len(pos) else 1.0
    gap_lim = max(5.0, 3.0 * med_dt)
    xs: list[float] = []
    ys: dict[str, list[float]] = {c: [] for c in cols}
    arrs = {c: d[c].to_numpy(dtype=float) for c in cols}
    for i in range(len(d)):
        if i > 0 and (ts_in[i] - ts_in[i - 1]) > gap_lim:
            xs.append(float(ts_in[i - 1]) + 1e-3)
            for c in cols:
                ys[c].append(float("nan"))
        xs.append(float(ts_in[i]))
        for c in cols:
            ys[c].append(float(arrs[c][i]))
    return xs, ys


def plot_features(scored: pd.DataFrame, t0: float, t1: float, ai_paused: bool = False) -> go.Figure:
    f = scored[(scored["timestamp"] >= t0) & (scored["timestamp"] <= t1)]
    has_relax = "relax_dV_dt" in f.columns and f["relax_dV_dt"].notna().any()
    rows = 4 if has_relax else 3
    ai_title = "AI 异常分数（短片段基线不足 · 评分已暂停）" if ai_paused else "AI 异常分数"
    titles = ["温升速率 dT/dt (°C/min)", "中位数电压差 ΔV (V)", ai_title]
    if has_relax:
        titles.append("静置自松弛斜率 dV/dt (V/min)")
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True,
                        subplot_titles=tuple(titles), vertical_spacing=0.055)
    for cid in sorted(f["cell_id"].unique()):
        d = _downsample(f[f["cell_id"] == cid].sort_values("timestamp"))
        xs, ys = _break_on_gaps(d, ("dT_dt", "delta_V", "anomaly_score"))
        fig.add_trace(go.Scatter(x=xs, y=ys["dT_dt"], mode="lines", connectgaps=False,
                                 name=cid, legendgroup=cid, line=dict(width=1)),
                      row=1, col=1)
        fig.add_trace(go.Scatter(x=xs, y=ys["delta_V"], mode="lines", connectgaps=False,
                                 name=cid, legendgroup=cid, showlegend=False,
                                 line=dict(width=1)),
                      row=2, col=1)
        fig.add_trace(go.Scatter(x=xs, y=ys["anomaly_score"], mode="lines", connectgaps=False,
                                 name=cid, legendgroup=cid, showlegend=False,
                                 line=dict(width=1)),
                      row=3, col=1)
        if has_relax:
            dr = d[d["relax_dV_dt"].notna()]
            if not dr.empty:
                fig.add_trace(go.Scatter(x=dr["timestamp"], y=dr["relax_dV_dt"],
                                         mode="markers", name=cid, legendgroup=cid,
                                         showlegend=False,
                                         marker=dict(size=4, symbol="circle")),
                              row=4, col=1)
    fig.update_layout(height=720 if has_relax else 560,
                      margin=dict(l=40, r=20, t=50, b=30),
                      hovermode="x unified", legend=dict(orientation="h", y=1.09))
    return fig


# --------------------------------------------------------------------- #
# 侧边栏
# --------------------------------------------------------------------- #
DATASETS = _discover_datasets()
DATASET_OPTIONS = list(DATASETS.keys()) + ["自定义路径..."]

with st.sidebar:
    st.header("⚙️ 控制台")
    selected_ds = st.selectbox("快速选择数据集", DATASET_OPTIONS, index=0)
    if selected_ds == "自定义路径...":
        data_path = st.text_input("数据文件路径", value=str(DEFAULT_DATA))
    else:
        data_path = str(DATASETS[selected_ds])
        st.caption(f"当前文件：`{Path(data_path).name}`")
    scenario = st.selectbox("演示场景", list(SCENARIOS.keys()))
    sensitivity = st.slider("检测严格度（基线分位点，越大越严格）", 0.90, 1.0, 0.99, 0.005)
    t_start = st.number_input("故障注入起始时间 (s)", min_value=0.0, value=20000.0, step=100.0)
    duration_s = st.number_input("热失控注入时长 (s)", min_value=60.0, value=600.0, step=60.0)
    run_btn = st.button("🚀 运行诊断", type="primary", use_container_width=True)
    st.divider()
    st.caption("项目：电芯一致性离群与热失控早期预警 Skill\n"
               "模块：preprocessor → feature_engine → anomaly_model → reporter")

if not Path(data_path).exists():
    st.error(f"数据文件不存在：{data_path}")
    st.stop()

auto_init = "result" not in st.session_state
if run_btn or auto_init:
    try:
        with st.spinner("全链路诊断中（预处理→特征→双引擎→报告）..."):
            result = run_pipeline(str(data_path), sensitivity, SCENARIOS[scenario],
                                  t_start, duration_s)
        st.session_state["result"] = result
        st.session_state["scenario"] = scenario
        st.session_state["data_path"] = str(data_path)
    except ValueError as exc:
        st.error(f"诊断未执行：{exc}")
        st.stop()

if "result" not in st.session_state:
    st.info("👈 请在左侧选择演示场景并点击「运行诊断」。")
    st.stop()

if st.session_state.get("data_path") != str(data_path):
    st.info(f"左侧已切换至 `{Path(data_path).name}`，点击「🚀 运行诊断」刷新图表与报告。")

result = st.session_state["result"]
cleaned = result["cleaned"]
scored = result["scored"]
summary = result["summary"]
report = result["report"]
quality = result["quality"]
meta_inject = result["meta_inject"]
ai_paused = bool(result.get("ai_paused", False))

# 自适应时间窗口：短时真机台架数据（<=2h）按秒浏览，长时老化集按小时浏览
t_min, t_max = float(cleaned["timestamp"].min()), float(cleaned["timestamp"].max())
span_s = max(t_max - t_min, 1.0)
if span_s <= 7200.0:
    step_s = float(max(1.0, round(span_s / 100.0)))
    t0, t1 = st.slider(
        "显示窗口（电池组运行时长 / 秒）",
        min_value=float(t_min),
        max_value=float(t_max),
        value=(float(t_min), float(t_max)),
        step=step_s,
    )
else:
    h_min, h_max = t_min / 3600.0, t_max / 3600.0
    w0, w1 = st.slider(
        "显示窗口（电池组运行小时）",
        min_value=h_min,
        max_value=h_max,
        value=(h_min, min(h_min + 25.0, h_max)),
        step=0.5,
    )
    t0, t1 = w0 * 3600.0, w1 * 3600.0

# --------------------------------------------------------------------- #
# 顶部 Metric 卡片
# --------------------------------------------------------------------- #
win_last = cleaned[(cleaned["timestamp"] <= t1) & cleaned["is_valid"]]
hot_cell, max_spread, risk = "-", 0.0, report["pack_health_status"]
if not win_last.empty:
    last = win_last.sort_values("timestamp").groupby("cell_id").last().reset_index()
    hot = last.loc[last["temp"].idxmax()]
    hot_cell = f"{hot['cell_id']} ({hot['temp']:.1f}°C)"
    max_spread = float(last["voltage"].max() - last["voltage"].min())
n_abnormal = len(summary["abnormal_cells_list"])
n_events = len(summary["events"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("当前最高温电芯", hot_cell)
c2.metric("当前最大单体压差 (V)", f"{max_spread:.3f}")
c3.metric("系统状态", risk)
c4.metric("异常电芯 / 事件", "AI 暂停" if ai_paused else f"{n_abnormal} / {n_events}")

if ai_paused:
    st.warning(
        f"⚠️ 当前片段有效样本为 **{result.get('n_valid_feats', 0)} 行**（低于无监督基线门槛 "
        f"**{result.get('min_baseline', 1200)} 行**），已自动切换为**「短片段观测与数据质量审计模式」**："
        "AI 评分已暂停、不伪造预测，保留完整物理特征（dT/dt、ΔV）、通讯断线标注与质量报告。"
    )

if SCENARIOS.get(st.session_state.get("scenario", "")) == "thermal" and meta_inject:
    inj = scored[
        (scored["cell_id"] == meta_inject["cell_id"])
        & (scored["level"] >= 2)
        & (scored["dtdt_sustained"])
        & (scored["timestamp"] >= meta_inject["t_start"])
    ]
    if not inj.empty:
        delay_min = (float(inj["timestamp"].min()) - meta_inject["t_start"]) / 60.0
        st.success(
            f"🎯 检测器在注入后 **{delay_min:.1f} 分钟** 发出温升二级预警"
            f"（检出延迟，不是相对 60°C 绝对温度阈值的提前量）。"
        )
    else:
        st.warning("当前参数下未触发温升二级预警，可尝试调低检测严格度（sensitivity）或延长注入时长。")

# --------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------- #
tab1, tab2, tab3, tab4 = st.tabs(["📈 时序总览", "🧬 特征与评分", "🛡️ 数据质量", "📋 事件与报告"])

with tab1:
    st.plotly_chart(plot_series(cleaned, scored, t0, t1), use_container_width=True)
    with st.expander("图表说明"):
        st.markdown(
            "- **红色菱形**：二级预警（物理规则持续 ≥3 周期独立触发）＝温升异常或压差严重发散\n"
            "- **橙色三角**：一级关注（AI 或规则持续触发）＝一致性/内阻发散\n"
            "- **灰色阴影与断线**：通讯离线窗口（>5s 断点，折线物理断开，系统不伪造插值）\n"
            "- 注：NASA 虚拟电池组中 B0007 放电截止较深，检测器将其识别为一致性偏差；"
            "真机 4S 台架中 `C1` 为弱芯（~1300mAh），`C2–C4` 为正常芯（2000mAh）。"
        )

with tab2:
    st.plotly_chart(plot_features(scored, t0, t1, ai_paused=ai_paused), use_container_width=True)
    st.caption(
        "第 4 张图为**静置自松弛斜率**：只统计“充电结束→静置”600s 内的样本。"
        "健康电芯静置时端电压缓慢回落趋于稳定；若存在微短路/析锂，端电压会异常快速跌落"
        "（注入验证：−15mV/min 的模拟微短路使该电芯斜率由 0 变为 −14.9mV/min，对照组不受影响）。"
    )

with tab3:
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("通讯离线事件", quality.n_data_loss_events)
    q2.metric("离线数据占比 (%)", f"{100.0 * float(cleaned["data_loss"].mean()):.2f}")
    q3.metric("短断点插值", quality.n_interpolated)
    q4.metric("电压/温度毛刺剔除", f"{quality.n_spikes_removed['voltage']} / {quality.n_spikes_removed['temp']}")
    st.subheader("工况分布")
    rd = quality.regime_distribution
    st.bar_chart(pd.Series(rd, name="样本数"))
    if quality.warnings:
        st.subheader("数据质量告警")
        for w in quality.warnings:
            st.warning(w)

with tab4:
    st.subheader("根因预测")
    st.info(report["root_cause_prediction"])
    st.subheader("处置建议")
    for i, r in enumerate(report["recommendations"], 1):
        st.write(f"{i}. {r}")
    st.subheader("异常事件明细")
    if summary["events"]:
        st.dataframe(pd.DataFrame(summary["events"]), use_container_width=True, height=260)
    else:
        st.write("无告警事件。")

# --------------------------------------------------------------------- #
# 导出
# --------------------------------------------------------------------- #
st.divider()
st.subheader("📤 导出报告")
e1, e2, e3 = st.columns(3)
with e1:
    st.download_button("导出 JSON",
                       data=json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"),
                       file_name="safety_report.json", mime="application/json",
                       use_container_width=True)
with e2:
    st.download_button("导出 Markdown",
                       data=BatterySafetyReporter.to_markdown(report).encode("utf-8"),
                       file_name="safety_report.md", mime="text/markdown",
                       use_container_width=True)
with e3:
    try:
        pdf_path = BatterySafetyReporter.save_pdf(report, REPORTS_DIR / "_app_tmp.pdf")
        pdf_bytes = pdf_path.read_bytes()
        st.download_button("导出 PDF", data=pdf_bytes,
                           file_name="safety_report.pdf", mime="application/pdf",
                           use_container_width=True)
    except Exception as exc:  # pragma: no cover
        st.error(f"PDF 生成失败：{exc}")
