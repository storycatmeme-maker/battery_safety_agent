"""
anomaly_model.py — 双重判定算法引擎
====================================

设计（拒绝黑盒、拒绝单点失效）
------------------------------
工业异常检测不能只靠一个算法。本模块实现“双引擎”：
1. AI 引擎  : sklearn IsolationForest 无监督异常评分
              输入 [delta_V, dT_dt, delta_T]，输出归一化 anomaly_score ∈ [0,1]
2. 物理规则引擎 : 动态 3-Sigma 包络
              - dT_dt 超过“该电芯滚动均值 + 3σ”           -> 温升异常
              - |delta_V| 超过“该电芯滚动包络 + 绝对下限” -> 压差异常
              包络随运行状态滚动更新，避免固定阈值失效。

综合判定
--------
- 二级预警（可动作）：物理规则持续 >= 3 个连续采样周期；AI 不参与否决
  * 温升机理：dT_dt 持续超过动态 3σ 包络且超过硬下限
  * 压差机理：|delta_V| 持续超过动态包络且超过硬阈值，并在有效电压平台区
- 一级关注：AI 异常或物理规则单侧触发（未满足持续/硬阈值条件）
- 0 级：正常
输出触发时间戳、电芯编号与触发机理。

参数
----
sensitivity           : 基线分位点/检测严格度 (0,1]；越高阈值越高、告警越保守（默认 0.99）
contamination         : IsolationForest 污染率（默认 0.05）
rule_sigma            : 物理规则 σ 倍数（默认 3.0）
min_sustain_samples   : 持续触发判定窗口（默认 3 个连续采样周期）
warmup_samples        : 训练基线样本数（取最早的健康数据，默认 12000）
rule_window           : 滚动包络窗口（样本数，默认 1200）
rule_min_period       : 滚动包络最小样本数（默认 240）
min_voltage_spread_v  : 压差动态包络的绝对下限 [V]（默认 0.05）
dv_floor_v            : 二级压差预警硬阈值 [V]（默认 0.10）
dv_min_pack_voltage_v : 压差判据的最低单体/组内中位电压 [V]（默认 3.3；NMC/LCO 平台区下限）
dv_max_pack_voltage_v : 压差判据的最高单体/组内中位电压 [V]（默认 4.15；NMC/LCO 平台区上限）
dv_max_pack_slope_v_per_min : 平台区允许的组内中位电压变化率上限 [V/min]（默认 0.03）
dv_rest_settle_s       : 静置后等待稳定再比较压差的时间 [s]（默认 120）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

MODEL_FEATURES = ["delta_V", "dT_dt", "delta_T"]

LEVEL_NORMAL = 0
LEVEL_WATCH = 1
LEVEL_WARNING = 2


@dataclass
class DetectionEvent:
    """一次异常事件。"""

    cell_id: str
    timestamp: float
    cycle: int
    level: int
    anomaly_score: float
    dT_dt: float
    delta_V: float
    duration_samples: int
    mechanisms: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "timestamp": round(float(self.timestamp), 1),
            "cycle": int(self.cycle),
            "level": int(self.level),
            "anomaly_score": round(float(self.anomaly_score), 4),
            "dT_dt": round(float(self.dT_dt), 4),
            "delta_V": round(float(self.delta_V), 4),
            "duration_samples": int(self.duration_samples),
            "mechanisms": list(self.mechanisms),
        }


class HybridAnomalyDetector:
    """IsolationForest + 动态 3-Sigma 规则 双引擎检测器。"""

    def __init__(
        self,
        sensitivity: float = 0.99,
        contamination: float = 0.05,
        rule_sigma: float = 3.0,
        min_sustain_samples: int = 3,
        warmup_samples: int = 12000,
        rule_window: int = 1200,
        rule_min_period: int = 240,
        min_voltage_spread_v: float = 0.05,
        dv_floor_v: float = 0.10,
        dv_min_pack_voltage_v: float = 3.3,
        dv_max_pack_voltage_v: float | None = 4.15,
        dv_max_pack_slope_v_per_min: float | None = 0.03,
        dv_rest_settle_s: float = 120.0,
        dtdt_floor_cmin: float = 2.0,
        transition_suppress_s: float = 30.0,
        merge_gap_s: float = 120.0,
        random_state: int = 42,
    ) -> None:
        if not 0.0 < sensitivity <= 1.0:
            raise ValueError("sensitivity 必须在 (0, 1] 之间")
        self.sensitivity = sensitivity
        self.contamination = contamination
        self.rule_sigma = rule_sigma
        self.min_sustain_samples = min_sustain_samples
        self.warmup_samples = warmup_samples
        self.rule_window = rule_window
        self.rule_min_period = rule_min_period
        self.min_voltage_spread_v = min_voltage_spread_v
        self.dv_floor_v = dv_floor_v
        self.dv_min_pack_voltage_v = dv_min_pack_voltage_v
        self.dv_max_pack_voltage_v = dv_max_pack_voltage_v
        self.dv_max_pack_slope_v_per_min = dv_max_pack_slope_v_per_min
        self.dv_rest_settle_s = dv_rest_settle_s
        self.dtdt_floor_cmin = dtdt_floor_cmin
        self.transition_suppress_s = transition_suppress_s
        self.merge_gap_s = merge_gap_s
        self.random_state = random_state

        self._scaler = StandardScaler()
        self._model: IsolationForest | None = None
        # 阈值与归一化区间在 fit() 阶段由健康基线固化，score() 只做应用，
        # 避免“用测试集自身分布定阈值”造成的数据泄露/漏报。
        self.ai_lo_: float = 0.0
        self.ai_hi_: float = 1.0
        self.ai_threshold_: float = 0.5

    # ------------------------------------------------------------------ #
    # 训练 / 评分
    # ------------------------------------------------------------------ #
    def fit(self, features: pd.DataFrame) -> "HybridAnomalyDetector":
        """用最早的健康窗口训练 IsolationForest 基线。"""
        base = features.sort_values("timestamp").head(self.warmup_samples)
        if len(base) < max(50, self.warmup_samples // 10):
            raise ValueError(f"基线样本不足（{len(base)}），无法训练无监督模型。")
        X = self._prepare_X(base)
        Xs = self._scaler.fit_transform(X)
        self._model = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self._model.fit(Xs)

        # ★ 阈值标定（修复数据泄露）：用健康基线的打分分布固化归一化区间与告警阈值。
        #   这样阈值不再随“当前这批数据”浮动：
        #     - 整包健康时不会硬凑出 5% 的假异常；
        #     - 整包恶化时也不会把阈值整体抬高而漏报。
        base_raw = -self._model.decision_function(Xs)
        # 归一化区间取 [P0.1, P99.9] 而不是 [P1, P99]：
        # 若区间与阈值分位点重合（如都用 99），阈值会饱和到 1.0，
        # 导致 AI 引擎在严格模式下永久失效（实测严格度 0.99 时 ai_flag 恒为 0）。
        self.ai_lo_ = float(np.percentile(base_raw, 0.1))
        self.ai_hi_ = float(np.percentile(base_raw, 99.9))
        span = self.ai_hi_ - self.ai_lo_
        if span > 1e-12:
            base_score = np.clip((base_raw - self.ai_lo_) / span, 0.0, 1.0)
        else:
            base_score = np.zeros_like(base_raw)
        self.ai_threshold_ = float(np.quantile(base_score, self.sensitivity))
        return self

    def score(self, features: pd.DataFrame) -> pd.DataFrame:
        """对全量特征评分，输出带告警标记与风险等级的结果表。"""
        if self._model is None:
            raise RuntimeError("请先调用 fit() 训练基线模型。")

        df = features.sort_values(["timestamp", "cell_id"]).reset_index(drop=True).copy()
        X = self._prepare_X(df)
        Xs = self._scaler.transform(X)

        # ---- AI 引擎：异常分数（越大越异常，归一化到 [0,1]） ----
        # 归一化区间与阈值均来自 fit() 阶段的健康基线（固定不变），
        # 不再使用当前这批数据自身的分位数（避免数据泄露与自适应漏报）。
        raw = -self._model.decision_function(Xs)
        span = self.ai_hi_ - self.ai_lo_
        score = (
            np.clip((raw - self.ai_lo_) / span, 0.0, 1.0)
            if span > 1e-12
            else np.zeros_like(raw)
        )
        df["anomaly_score"] = score
        df["ai_flag"] = score >= self.ai_threshold_

        # ---- 工况切换抑制窗：切换后 N 秒内不参与告警（防电流阶跃毛刺误报） ----
        df["suppressed"] = self._transition_suppression(df)
        ai_eff = df["ai_flag"].to_numpy() & ~df["suppressed"].to_numpy()

        # ---- 物理规则引擎：动态 3-Sigma 包络（逐电芯、逐工况，shift(1) 避免当前样本抬高自身包络） ----
        grp = df.groupby(["cell_id", "regime"], sort=False)
        dtdt_mean = grp["dT_dt"].transform(
            lambda s: s.shift(1).rolling(self.rule_window, min_periods=self.rule_min_period).mean()
        )
        dtdt_std = grp["dT_dt"].transform(
            lambda s: s.shift(1).rolling(self.rule_window, min_periods=self.rule_min_period).std()
        )

        # 先为持续计数/静置时长准备连续段 ID（跨电芯/循环/相/工况/断点重置）。
        df["_sustain_seg"] = self._continuity_group_ids(df)

        # 压差只在有效电压平台区比较，避免低/高 SOC 拐点与静置弛豫天然放大 ΔV：
        #   - 异常电芯自身电压与组内中位电压均在平台窗口内；
        #   - 组内中位电压变化率不处于充/放电拐点；
        #   - 静置段需经过 settle 时间，避免刚停充/停放的极化弛豫。
        dv_context_ok = pd.Series(True, index=df.index)
        if self.dv_min_pack_voltage_v is not None:
            vmin = float(self.dv_min_pack_voltage_v)
            vmax = (
                float(self.dv_max_pack_voltage_v)
                if self.dv_max_pack_voltage_v is not None
                else np.inf
            )
            if "voltage" in df.columns:
                v_cell = pd.to_numeric(df["voltage"], errors="coerce")
                dv_context_ok &= ((v_cell >= vmin) & (v_cell <= vmax)).fillna(False)
            if "pack_median_V" in df.columns:
                v_pack = pd.to_numeric(df["pack_median_V"], errors="coerce")
                dv_context_ok &= ((v_pack >= vmin) & (v_pack <= vmax)).fillna(False)
        if "pack_dV_dt" in df.columns and self.dv_max_pack_slope_v_per_min is not None:
            slope = pd.to_numeric(df["pack_dV_dt"], errors="coerce").abs()
            dv_context_ok &= (slope <= float(self.dv_max_pack_slope_v_per_min)).fillna(False)
        if self.dv_rest_settle_s and self.dv_rest_settle_s > 0 and "regime" in df.columns:
            seg_start = df.groupby("_sustain_seg", sort=False)["timestamp"].transform("min")
            time_in_seg = df["timestamp"] - seg_start
            dv_context_ok &= (
                (df["regime"].astype(str) != "rest")
                | (time_in_seg >= float(self.dv_rest_settle_s))
            )

        # 被上下文门控排除的样本不参与压差包络统计，避免把电压拐点学进基线。
        df["_dv_for_envelope"] = df["delta_V"].where(dv_context_ok)
        grp_dv = df.groupby(["cell_id", "regime"], sort=False)
        dv_mean = grp_dv["_dv_for_envelope"].transform(
            lambda s: s.shift(1).rolling(self.rule_window, min_periods=self.rule_min_period).mean()
        )
        dv_std = grp_dv["_dv_for_envelope"].transform(
            lambda s: s.shift(1).rolling(self.rule_window, min_periods=self.rule_min_period).std()
        )

        std_ok = dtdt_std.fillna(0.0) > 1e-9
        # 温升异常：仅判正向（升温），且需超过物理下限（热失控前兆方向），
        # 消除放电降温/工况切换导致的负向误报。
        rule_dtdt = (
            (df["dT_dt"] > dtdt_mean + self.rule_sigma * dtdt_std)
            & std_ok
            & (df["dT_dt"] > self.dtdt_floor_cmin)
        )
        dv_limit = np.maximum(self.min_voltage_spread_v, dv_std.fillna(0.0) * self.rule_sigma)
        dv_raw = (df["delta_V"] > dv_mean + dv_limit) | (
            df["delta_V"] < dv_mean - dv_limit
        )
        rule_dv = dv_raw & dv_context_ok
        df["dv_context_gated"] = (dv_raw & ~dv_context_ok).fillna(False)
        suppress_np = df["suppressed"].to_numpy()
        df["rule_dtdt_flag"] = (rule_dtdt.to_numpy() & ~suppress_np)
        df["rule_dv_flag"] = (rule_dv.to_numpy() & ~suppress_np)
        rule_eff = (rule_dtdt | rule_dv).to_numpy() & ~suppress_np
        df["rule_flag"] = rule_eff

        # ---- 持续触发判定（连续采样段内 ≥3 个采样周期；跨循环/工况/断点重置） ----
        grp_eff = df.groupby("_sustain_seg", sort=False)
        sustain_any = grp_eff["rule_flag"].transform(
            lambda s: s.rolling(self.min_sustain_samples, min_periods=1).sum()
        )
        sustain_dtdt = grp_eff["rule_dtdt_flag"].transform(
            lambda s: s.rolling(self.min_sustain_samples, min_periods=1).sum()
        )
        sustain_dv = grp_eff["rule_dv_flag"].transform(
            lambda s: s.rolling(self.min_sustain_samples, min_periods=1).sum()
        )
        df["rule_sustained"] = (sustain_any >= self.min_sustain_samples).to_numpy()
        df["dtdt_sustained"] = (sustain_dtdt >= self.min_sustain_samples).to_numpy()
        df["dv_sustained"] = (sustain_dv >= self.min_sustain_samples).to_numpy()

        # ---- 综合等级 ----
        # 二级预警（物理机理判据，AI 不参与否决）：
        #   a) 温升速率持续超出动态包络且超过物理下限 -> 疑似内短路/热失控前兆
        #   b) 单体压差持续超包络且超过硬阈值 -> 疑似严重内阻发散/析锂
        #   ★ 设计说明：AI 用于发现未知模式（一级关注）；若强制 AI 与物理规则同时
        #     成立，单特征突变会被否决，造成漏报。
        severe_dt = df["dtdt_sustained"].to_numpy()
        severe_dv = df["dv_sustained"].to_numpy() & (
            df["delta_V"].abs().to_numpy() > self.dv_floor_v
        )
        level2 = severe_dt | severe_dv
        level1 = (ai_eff | df["rule_sustained"].to_numpy()) & ~level2
        level = np.where(level2, LEVEL_WARNING, np.where(level1, LEVEL_WATCH, LEVEL_NORMAL))
        df["level"] = level
        df["is_alert"] = df["level"] >= LEVEL_WATCH
        # 不把内部辅助列暴露给下游（保留 dv_context_gated 供审计）
        df.drop(columns=["_dv_for_envelope", "_sustain_seg"], inplace=True, errors="ignore")
        return df

    def summarize(self, result: pd.DataFrame) -> Dict[str, Any]:
        """把评分结果压缩为结构化摘要（供 Skill 接口 / 报告使用）。"""
        if result.empty:
            return {
                "pack_health_status": "数据为空",
                "abnormal_cells_list": [],
                "max_dT_dt": 0.0,
                "max_abs_delta_v": 0.0,
                "max_pack_spread_T": 0.0,
                "events": [],
            }

        events = self._extract_events(result)
        cells = result.groupby("cell_id")
        abnormal = []
        for cid, g in result.groupby("cell_id"):
            max_lvl = int(g["level"].max())
            n_alert = int((g["level"] >= LEVEL_WATCH).sum())
            if max_lvl >= LEVEL_WATCH:
                first = g.loc[g["level"] >= LEVEL_WATCH, "timestamp"].min()
                abnormal.append(
                    {
                        "cell_id": str(cid),
                        "level": max_lvl,
                        "n_alert_samples": n_alert,
                        "first_trigger_ts": round(float(first), 1),
                    }
                )

        # 二级预警按“触发机理”区分文案：温升异常 / 压差严重发散
        l2 = result[result["level"] >= LEVEL_WARNING]
        dt_hit = bool(l2["dtdt_sustained"].any()) if len(l2) else False
        dv_hit = bool(
            (l2["dv_sustained"] & (l2["delta_V"].abs() > self.dv_floor_v)).any()
        ) if len(l2) else False
        if dt_hit and dv_hit:
            status = "二级预警（温升+压差异常·疑似内短路/热失控前兆）"
        elif dt_hit:
            status = "二级预警（温升异常·疑似内短路/热失控前兆）"
        elif dv_hit:
            status = "二级预警（压差严重发散·疑似内阻异常/析锂）"
        elif abnormal:
            status = "一级关注（需人工复核）"
        else:
            status = "正常"

        return {
            "pack_health_status": status,
            "abnormal_cells_list": abnormal,
            "max_dT_dt": round(float(result["dT_dt"].max()), 4),
            "max_abs_delta_v": round(float(result["delta_V"].abs().max()), 4),
            "max_pack_spread_T": round(float(result["pack_spread_T"].max()), 3),
            "events": [e.to_dict() for e in events],
            "ai_threshold": round(float(self.ai_threshold_), 4),
            "warning_mechanisms": [m for m, hit in (("thermal", dt_hit), ("voltage", dv_hit)) if hit],
        }

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _continuity_group_ids(self, df: pd.DataFrame) -> pd.Series:
        """为持续计数生成连续段 ID：跨电芯/循环/相/工况/时间断点不连续计数。"""
        seg = np.zeros(len(df), dtype=np.int64)
        offset = 0
        for _, g in df.groupby("cell_id", sort=False):
            ts = g["timestamp"].to_numpy(dtype=float)
            n = len(g)
            if n == 0:
                continue
            dt = np.diff(ts, prepend=ts[0])
            pos = dt[dt > 0]
            med_dt = float(np.median(pos)) if len(pos) else 0.0
            gap_threshold = max(3.0 * med_dt, 30.0) if med_dt > 0 else 30.0
            new_seg = np.zeros(n, dtype=bool)
            new_seg[0] = True
            if n > 1:
                new_seg[1:] = dt[1:] > gap_threshold
                for col in ("cycle", "phase", "regime"):
                    if col in g.columns:
                        arr = g[col].to_numpy()
                        new_seg[1:] |= arr[1:] != arr[:-1]
            cum = np.cumsum(new_seg)
            seg[g.index.to_numpy()] = cum + offset
            offset += int(cum[-1]) + 1
        return pd.Series(seg, index=df.index, name="_sustain_seg")

    def _transition_suppression(self, df: pd.DataFrame) -> np.ndarray:
        """标记工况切换后 transition_suppress_s 秒内的样本（该窗口不参与告警判定）。"""
        out = np.zeros(len(df), dtype=bool)
        for _, g in df.groupby("cell_id", sort=False):
            ts = g["timestamp"].to_numpy()
            regime = g["regime"].to_numpy()
            change = np.zeros(len(g), dtype=bool)
            change[1:] = regime[1:] != regime[:-1]
            idx = np.flatnonzero(change)
            mask = np.zeros(len(g), dtype=bool)
            for c in idx:
                mask |= (ts >= ts[c]) & (ts <= ts[c] + self.transition_suppress_s)
            out[g.index.to_numpy()] = mask
        return out

    @staticmethod
    def _prepare_X(features: pd.DataFrame) -> np.ndarray:
        """把模型特征组织为矩阵；NaN 以 0 填充（中性值，文档化）。"""
        missing = [c for c in MODEL_FEATURES if c not in features.columns]
        if missing:
            raise ValueError(f"特征矩阵缺少模型输入列: {missing}")
        return features[MODEL_FEATURES].fillna(0.0).to_numpy(dtype="float64")

    def _extract_events(self, result: pd.DataFrame) -> List[DetectionEvent]:
        """把连续告警段提取为事件（时间窗内相邻告警归并为一次事件，取段内峰值特征）。"""
        events: List[DetectionEvent] = []
        for cid, g in result.groupby("cell_id", sort=False):
            alert = (g["level"] >= LEVEL_WATCH).to_numpy()
            if not alert.any():
                continue
            ts = g["timestamp"].to_numpy()
            idx = np.flatnonzero(alert)
            runs: List[tuple] = []
            start = idx[0]
            for k in range(1, len(idx)):
                adjacent = idx[k] == idx[k - 1] + 1
                near = (ts[idx[k]] - ts[idx[k - 1]]) <= self.merge_gap_s
                if not (adjacent or near):
                    runs.append((start, idx[k - 1]))
                    start = idx[k]
            runs.append((start, idx[-1]))
            for s, e in runs:
                seg = g.iloc[s : e + 1]
                peak = seg.loc[seg["anomaly_score"].idxmax()]
                mechanisms: List[str] = []
                if bool(seg["dtdt_sustained"].any()):
                    mechanisms.append("thermal")
                if bool(
                    (seg["dv_sustained"] & (seg["delta_V"].abs() > self.dv_floor_v)).any()
                ):
                    mechanisms.append("voltage")
                if not mechanisms:
                    if bool(seg["rule_sustained"].any()):
                        mechanisms.append("rule")
                    if "ai_flag" in seg.columns and bool(seg["ai_flag"].any()):
                        mechanisms.append("ai")
                events.append(
                    DetectionEvent(
                        cell_id=str(cid),
                        timestamp=float(peak["timestamp"]),
                        cycle=int(peak.get("cycle", 0)),
                        level=int(seg["level"].max()),
                        anomaly_score=float(peak["anomaly_score"]),
                        dT_dt=float(peak["dT_dt"]),
                        delta_V=float(peak["delta_V"]),
                        duration_samples=int(e - s + 1),
                        mechanisms=mechanisms,
                    )
                )
        events.sort(key=lambda ev: (-ev.level, ev.timestamp))
        return events


def run_hybrid_detection(
    features: pd.DataFrame,
    sensitivity: float = 0.99,
    warmup_samples: int | None = None,
    **kwargs: Any,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """便捷函数：训练 + 评分 + 摘要，返回 (结果表, 摘要)。

    warmup_samples 为 None 时沿用 HybridAnomalyDetector 的默认值（12000），
    避免便捷函数与类默认值不一致。
    """
    det_kwargs: Dict[str, Any] = {"sensitivity": sensitivity, **kwargs}
    if warmup_samples is not None:
        det_kwargs["warmup_samples"] = warmup_samples
    det = HybridAnomalyDetector(**det_kwargs)
    det.fit(features)
    result = det.score(features)
    return result, det.summarize(result)
