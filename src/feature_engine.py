"""
feature_engine.py — 电化学机理特征提取
=======================================

职责
----
把预处理后的清洗数据（电压/电流/温度时序）转换为“有物理含义”的特征矩阵。
严禁直接拿原始电压/温度训练——本模块提取：

1. dT_dt         温升速率 [°C/min]：
   单体温升一阶差分（dT/dt）并做窗口平滑；温升斜率突变是内短路/热失控的
   早期前兆，比绝对温度阈值（如国标 60°C）提前数分钟到数十分钟。
2. delta_V       中位数电压差 [V]：V_i - median(V_pack)，体现单体微内阻发散。
3. delta_T       中位数温差 [°C]：T_i - median(T_pack)，体现散热/内阻差异。
4. pack_spread_T 组内温度极差 [°C]（滑动窗口内 Tmax-Tmin）。
5. pack_spread_V 组内电压极差 [V]（滑动窗口内 Vmax-Vmin）。
6. c_rate        电流倍率 [1/h] = I / Cn（工况上下文特征）。

输出
----
- 特征矩阵 DataFrame（每列带物理单位注释，见 FEATURE_UNITS）
- FEATURE_UNITS 元数据 {列名: (单位, 说明)}
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

# 特征单位与物理含义元数据（供文档与下游模块使用）
FEATURE_UNITS: Dict[str, Tuple[str, str]] = {
    "dT_dt": ("°C/min", "单体温升速率（一阶差分+平滑），热失控前兆核心特征"),
    "delta_V": ("V", "单体电压相对组内中位数的偏离，体现微内阻/容量发散"),
    "delta_T": ("°C", "单体温度相对组内中位数的偏离，体现散热/内阻差异"),
    "pack_spread_T": ("°C", "组内温度极差（滑动窗口内 Tmax-Tmin），散热一致性"),
    "pack_spread_V": ("V", "组内电压极差（滑动窗口内 Vmax-Vmin），一致性发散"),
    "c_rate": ("1/h", "电流倍率 I/Cn，工况上下文"),
    "pack_median_V": ("V", "同一时刻组内单体电压中位数，用作 SOC/电压平台门控"),
    "pack_dV_dt": ("V/min", "组内中位电压变化率，用于识别电压平台与充放电拐点区"),
    "relax_dV_dt": ("V/min", "充电结束静置段内的端电压变化率（微短路/析锂敏感指标）"),
    "relax_slope_dev": ("V/min", "松弛斜率相对组内中位数的偏离度（一致性视角）"),
}


class BatteryFeatureExtractor:
    """电化学机理特征提取器。

    参数
    ----
    nominal_capacity_ah     : 电芯标称容量 [Ah]（用于 C 倍率，默认 2.0）
    dtdt_smooth_window      : 温升速率基础平滑样本数（默认 5，配合采样周期换算物理窗）
    spread_rolling          : 极差滑动窗口（样本数，默认 12 ≈ 1 min @5s）
    max_slope_gap_s         : 计算斜率允许的最大相邻时间间隔 [s]（默认 30.0）
    align_timestamp_s       : 跨电芯时间戳对齐网格 [s]（默认 1.0）
    relax_window_s          : 充电后静置自松弛窗口 [s]（默认 600.0）
    dtdt_min_window_s       : dT/dt 最小物理时间窗 [s]（默认 25.0，解耦 1Hz 高频采样）
    dtdt_quant_ceiling_cmin : 单步温度量化跳变允许的最大假斜率上限 [°C/min]（默认 0.5）
    dtdt_max_window_s       : 量化自适应扩窗上限 [s]（默认 120.0）
    """

    def __init__(
        self,
        nominal_capacity_ah: float = 2.0,
        dtdt_smooth_window: int = 5,
        spread_rolling: int = 12,
        max_slope_gap_s: float = 30.0,
        align_timestamp_s: float = 1.0,
        relax_window_s: float = 600.0,
        dtdt_min_window_s: float = 25.0,
        dtdt_quant_ceiling_cmin: float = 0.5,
        dtdt_max_window_s: float = 120.0,
    ) -> None:
        self.nominal_capacity_ah = nominal_capacity_ah
        self.dtdt_smooth_window = dtdt_smooth_window
        self.spread_rolling = spread_rolling
        self.max_slope_gap_s = max_slope_gap_s
        self.align_timestamp_s = align_timestamp_s
        self.relax_window_s = relax_window_s
        self.dtdt_min_window_s = dtdt_min_window_s
        self.dtdt_quant_ceiling_cmin = dtdt_quant_ceiling_cmin
        self.dtdt_max_window_s = dtdt_max_window_s

    @staticmethod
    def _estimate_temp_resolution(temp: np.ndarray) -> float:
        """估计单颗电芯温度传感器的量化步长 q [°C]。

        浮点热电偶（如 NASA）去重排序后相邻差值通常 <0.01°C；
        低分辨率整型 NTC（如 1°C/bit 或双 NTC 均值 0.5°C）则呈现离散阶梯。
        """
        finite = temp[np.isfinite(temp)]
        if len(finite) < 2:
            return 0.0
        uniq = np.unique(np.round(finite, 4))
        if len(uniq) < 2:
            return 0.0
        diffs = np.diff(uniq)
        diffs = diffs[diffs > 1e-6]
        if len(diffs) == 0:
            return 0.0
        return float(np.median(diffs))

    def _compute_dtdt(self, df: pd.DataFrame) -> np.ndarray:
        """同段隔离 + 物理时间窗 + 量化步长自适应的温升速率 dT/dt [°C/min]。

        解决三个工程问题：
        1. 段隔离：严格在同电芯×循环×相且无 >max_slope_gap_s 断点的连续段内计算，
           防止平滑窗跨段/跨断点泄露；
        2. 采样率解耦：用物理时间窗 eff_win_s（而非固定样本数），避免 1Hz 真机 BMS
           的 5 样本窗口缩水为 5s；
        3. 低分辨率量化防护：对 q >= 0.2°C 的离散 NTC 按 Tw >= 60*q/ceiling 自动扩窗
           并用 max(span, eff_win_s) 分母保护段首，避免单步 0.5°C/1°C 跳变放大为
           6~12°C/min 假温升。
        """
        out = np.zeros(len(df), dtype=float)
        cell_q = {
            cid: self._estimate_temp_resolution(g["temp"].to_numpy(dtype=float))
            for cid, g in df.groupby("cell_id", sort=False)
        }
        seg_keys = ["cell_id"] + [c for c in ("cycle", "phase") if c in df.columns]
        for key, g in df.groupby(seg_keys, sort=False):
            cid = key[0] if isinstance(key, tuple) else key
            idx = g.index.to_numpy()
            ts = g["timestamp"].to_numpy(dtype=float)
            temp = g["temp"].to_numpy(dtype=float)
            n = len(ts)
            if n < 2:
                continue

            dt = np.diff(ts)
            bad_edge = (dt > self.max_slope_gap_s) | ~np.isfinite(temp[:-1]) | ~np.isfinite(temp[1:])
            splits = np.flatnonzero(bad_edge) + 1
            starts = np.concatenate(([0], splits))
            ends = np.concatenate((splits, [n]))

            q = cell_q.get(cid, 0.0)
            quant_win_s = (
                min(float(self.dtdt_max_window_s), 60.0 * q / float(self.dtdt_quant_ceiling_cmin))
                if (self.dtdt_quant_ceiling_cmin and self.dtdt_quant_ceiling_cmin > 0 and q >= 0.2)
                else 0.0
            )

            for s, e in zip(starts, ends):
                t_sub = ts[s:e]
                y_sub = temp[s:e]
                m = len(t_sub)
                if m < 2 or not np.isfinite(y_sub[0]):
                    continue
                vals = np.zeros(m, dtype=float)
                pos_dt = np.diff(t_sub)
                pos_dt = pos_dt[pos_dt > 0]
                med_dt = float(np.median(pos_dt)) if len(pos_dt) else 1.0
                eff_win_s = max(
                    float(self.dtdt_min_window_s),
                    float(self.dtdt_smooth_window) * med_dt,
                    quant_win_s,
                )
                left = 0
                for i in range(1, m):
                    while left < i - 1 and (t_sub[i] - t_sub[left + 1]) >= eff_win_s:
                        left += 1
                    span = t_sub[i] - t_sub[left]
                    if span > 0:
                        vals[i] = (y_sub[i] - y_sub[left]) / max(span, eff_win_s) * 60.0
                out[idx[s:e]] = vals
        return out

    def extract(
        self, cleaned: pd.DataFrame, use_valid_only: bool = True
    ) -> Tuple[pd.DataFrame, Dict[str, Tuple[str, str]]]:
        """从预处理输出提取特征矩阵。"""
        if cleaned.empty:
            raise ValueError("输入为空，无法提取特征。")
        required = {"timestamp", "cell_id", "voltage", "current", "temp"}
        missing = required - set(cleaned.columns)
        if missing:
            raise ValueError(f"缺少必需列: {sorted(missing)}")

        df = cleaned.copy()
        if use_valid_only and "is_valid" in df.columns:
            df = df[df["is_valid"]].copy()
        if df.empty:
            raise ValueError("有效样本为空（全部被 data_loss/过渡区排除）。")

        df = df.sort_values(["timestamp", "cell_id"]).reset_index(drop=True)

        # 0) 时间戳离散化对齐（防 pivot 失效）
        #    不同电芯的浮点时间戳可能在末位相差毫秒级（如 10.001 与 10.000），
        #    直接 pivot 会被当成两个不同时刻，导致同一时刻只剩单颗电芯、
        #    ΔV/极差大面积失效。这里先对齐到 align_timestamp_s 网格。
        if self.align_timestamp_s and self.align_timestamp_s > 0:
            df["timestamp"] = (
                (df["timestamp"] / self.align_timestamp_s).round() * self.align_timestamp_s
            )

        # 1) C 倍率
        df["c_rate"] = df["current"] / self.nominal_capacity_ah

        # 2) 温升速率 dT/dt [°C/min]（同段隔离 + 物理时间窗 + 量化步长自适应）
        df["dT_dt"] = self._compute_dtdt(df)

        # 3) 组内中位数偏离（同一时间戳下跨电芯取中位数）
        pivot_v = df.pivot_table(index="timestamp", columns="cell_id", values="voltage", aggfunc="first")
        pivot_t = df.pivot_table(index="timestamp", columns="cell_id", values="temp", aggfunc="first")
        median_v = pivot_v.median(axis=1).rename("_med_v")
        median_t = pivot_t.median(axis=1).rename("_med_t")
        spread_v = (pivot_v.max(axis=1) - pivot_v.min(axis=1)).rename("_spread_v")
        spread_t = (pivot_t.max(axis=1) - pivot_t.min(axis=1)).rename("_spread_t")

        df = (
            df.merge(median_v.reset_index(), on="timestamp", how="left")
            .merge(median_t.reset_index(), on="timestamp", how="left")
            .merge(spread_v.reset_index(), on="timestamp", how="left")
            .merge(spread_t.reset_index(), on="timestamp", how="left")
        )
        df["pack_median_V"] = df["_med_v"]
        # 组内中位电压变化率：用于区分平坦电压平台与陡峭低/高 SOC 拐点。
        pack_slope = (
            df[["timestamp", "pack_median_V"]]
            .drop_duplicates("timestamp")
            .sort_values("timestamp")
            .copy()
        )
        pack_dt = pack_slope["timestamp"].diff()
        pack_dv = pack_slope["pack_median_V"].diff()
        pack_slope["pack_dV_dt"] = (pack_dv / pack_dt * 60.0).where(
            pack_dt <= self.max_slope_gap_s
        )
        df = df.merge(pack_slope[["timestamp", "pack_dV_dt"]], on="timestamp", how="left")
        df["delta_V"] = df["voltage"] - df["_med_v"]
        df["delta_T"] = df["temp"] - df["_med_t"]

        # 4) 静置自松弛斜率 [V/min]
        #    物理意义：电芯充满后静置，端电压因极化消除而缓慢回落趋于稳定；
        #    若存在微短路/析锂，端电压会异常快速跌落。
        #    只统计“充电 -> 静置”切换后 relax_window_s 内的静置样本；
        #    并给出相对组内中位数的偏离度（一致性视角）。
        if "regime" in df.columns:
            ts_arr = df["timestamp"].to_numpy(dtype=float)
            is_rest = (df["regime"] == "rest").to_numpy()
            prev_regime = df.groupby("cell_id", sort=False)["regime"].shift(1).to_numpy()
            starts = is_rest & (prev_regime == "charge")
            anchor = pd.Series(
                np.where(starts, ts_arr, np.nan), index=df.index
            ).groupby(df["cell_id"], sort=False).ffill().to_numpy()
            in_relax = (
                is_rest
                & np.isfinite(anchor)
                & ((ts_arr - anchor) <= self.relax_window_s)
            )
            seg_id = df["cell_id"].astype(str) + "#" + pd.Series(anchor, index=df.index).astype(str)
            dV = df.groupby(seg_id, sort=False)["voltage"].diff()
            dtv = df.groupby(seg_id, sort=False)["timestamp"].diff()
            slope = (dV / dtv * 60.0).where(dtv <= self.max_slope_gap_s)
            df["relax_dV_dt"] = np.where(in_relax, slope, np.nan)
            med = df.groupby("timestamp")["relax_dV_dt"].transform("median")
            df["relax_slope_dev"] = (df["relax_dV_dt"] - med).fillna(0.0)
        else:
            df["relax_dV_dt"] = np.nan
            df["relax_slope_dev"] = 0.0

        # 5) 滑动极差（组内发散度，窗口内取峰值）
        df["pack_spread_V"] = (
            df.groupby("cell_id")["_spread_v"]
            .transform(lambda s: s.rolling(self.spread_rolling, min_periods=1).max())
        )
        df["pack_spread_T"] = (
            df.groupby("cell_id")["_spread_t"]
            .transform(lambda s: s.rolling(self.spread_rolling, min_periods=1).max())
        )

        out_cols = [
            "timestamp", "cell_id", "cycle", "phase", "regime",
            "voltage", "current", "temp", "c_rate", "pack_median_V", "pack_dV_dt",
            "dT_dt", "delta_V", "delta_T", "pack_spread_T", "pack_spread_V",
            "relax_dV_dt", "relax_slope_dev",
        ]
        out_cols = [c for c in out_cols if c in df.columns]
        return df[out_cols].reset_index(drop=True), dict(FEATURE_UNITS)
