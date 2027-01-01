# -*- coding: utf-8 -*-
"""can_decode.py — 将达锂 R08AH A 系列 CAN 原始 CSV 解码为标准长表 CSV

输入 CSV 字段: t_rel_s, wall_time, can_id, dlc, data_hex
输出 CSV 字段: timestamp, cell_id, voltage, current, temp

用法:
    python hardware/can_decode.py data/raw/can_log_20261227_rest.csv data/raw/decoded_20261227_rest.csv
    python hardware/can_decode.py raw.csv out.csv --step 1.0 --cells 4 --cell-prefix C
"""
import argparse
import csv
import os
import sys
from typing import Dict, List, Optional


MAX_FRESHNESS_S = 2.5


def parse_data_bytes(data_hex: str) -> List[int]:
    if not data_hex or not data_hex.strip():
        return []
    return [int(tok, 16) for tok in data_hex.strip().split()]


def decode_can_csv(
    raw_csv: str,
    out_csv: str,
    step: float = 1.0,
    cells_override: Optional[int] = 4,
    cell_prefix: str = "C",
    invert_current: bool = False,
    min_cell_v: float = 2.5,
    max_cell_v: float = 4.5,
) -> dict:
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    detected_cells: Optional[int] = None
    detected_ntcs: Optional[int] = None

    voltages: Dict[int, float] = {}
    last_v_t: Dict[int, float] = {}

    current_a: Optional[float] = None
    last_i_t: Optional[float] = None

    sum_v_v: Optional[float] = None
    soc_pct: Optional[float] = None

    shared_temp_c: Optional[float] = None
    last_temp_t: Optional[float] = None

    last_emit_t: Optional[float] = None
    total_frames = 0
    invalid_cell_frames = 0
    snapshots = 0
    rows_written = 0

    first_ts: Optional[float] = None
    last_ts: Optional[float] = None
    cell_stats: Dict[str, List[float]] = {}
    curr_values: List[float] = []
    temp_values: List[float] = []
    soc_values: List[float] = []
    sumv_values: List[float] = []

    with open(raw_csv, "r", encoding="utf-8", newline="") as fin, open(
        out_csv, "w", encoding="utf-8", newline=""
    ) as fout:
        reader = csv.DictReader(fin)
        writer = csv.writer(fout)
        writer.writerow(["timestamp", "cell_id", "voltage", "current", "temp"])

        for row in reader:
            total_frames += 1
            t_rel_s = float(row["t_rel_s"])
            can_id = int(row["can_id"], 16)
            data = parse_data_bytes(row["data_hex"])
            if not data:
                continue

            prefix = can_id >> 8
            n_cells = cells_override if (cells_override is not None and cells_override > 0) else (detected_cells or 4)

            if prefix == 0x040880 and len(data) >= 2:
                if 1 <= data[0] <= 24:
                    detected_cells = data[0]
                    if cells_override is None or cells_override <= 0:
                        n_cells = detected_cells
                if 0 <= data[1] <= 16:
                    detected_ntcs = data[1]

            elif prefix == 0x040080 and len(data) >= 3:
                frame_no = data[0]
                if frame_no >= 1:
                    for k in range(3):
                        hi_idx = 1 + k * 2
                        lo_idx = hi_idx + 1
                        if lo_idx >= len(data):
                            break
                        cell_idx = (frame_no - 1) * 3 + (k + 1)
                        # 过滤超出实际串数的填充字节（如实测 frame 2 槽 5/6 残留 0F AF）
                        if cell_idx < 1 or cell_idx > n_cells:
                            continue
                        raw_mv = (data[hi_idx] << 8) | data[lo_idx]
                        if raw_mv == 0 or raw_mv == 0xFFFF:
                            continue
                        cell_v = raw_mv / 1000.0
                        # 工业数据校验：NMC 单体物理合理区间外的读数不是有效电压，
                        # 不能写入快照；清空该 cell 的新鲜度，让后续产生真实缺口/data_loss。
                        if not (min_cell_v <= cell_v <= max_cell_v):
                            invalid_cell_frames += 1
                            voltages.pop(cell_idx, None)
                            last_v_t.pop(cell_idx, None)
                            continue
                        voltages[cell_idx] = cell_v
                        last_v_t[cell_idx] = t_rel_s

            elif prefix == 0x040180 and len(data) >= 2:
                frame_no = data[0]
                if frame_no == 1:
                    ntc_bytes = data[1:]
                    if detected_ntcs is not None and detected_ntcs > 0:
                        ntc_bytes = ntc_bytes[:detected_ntcs]
                    valid_temps = [b - 40.0 for b in ntc_bytes if b != 0xFF]
                    if valid_temps:
                        shared_temp_c = sum(valid_temps) / len(valid_temps)
                        last_temp_t = t_rel_s

            elif prefix == 0x040280 and len(data) >= 6:
                sum_v_v = ((data[0] << 8) | data[1]) * 0.1
                raw_curr = (data[2] << 8) | data[3]
                curr = (raw_curr - 30000) * 0.1
                if invert_current:
                    curr = -curr
                current_a = curr
                last_i_t = t_rel_s
                soc_pct = ((data[4] << 8) | data[5]) * 0.1
                sumv_values.append(sum_v_v)
                soc_values.append(soc_pct)

            # 按步长输出快照；严禁对 >2.5s 静默期做前向填充，以保留真实通讯中断(data_loss)
            should_emit = (last_emit_t is None) or (t_rel_s - last_emit_t >= step)
            if should_emit:
                all_cells_fresh = all(
                    (i in voltages) and (i in last_v_t) and (t_rel_s - last_v_t[i] <= MAX_FRESHNESS_S)
                    for i in range(1, n_cells + 1)
                )
                curr_fresh = (
                    current_a is not None
                    and last_i_t is not None
                    and (t_rel_s - last_i_t <= MAX_FRESHNESS_S)
                )
                temp_fresh = (
                    shared_temp_c is not None
                    and last_temp_t is not None
                    and (t_rel_s - last_temp_t <= MAX_FRESHNESS_S)
                )
                if all_cells_fresh and curr_fresh and temp_fresh:
                    ts_out = round(t_rel_s, 3)
                    curr_out = round(current_a, 3)
                    temp_out = round(shared_temp_c, 2)
                    for i in range(1, n_cells + 1):
                        cid = f"{cell_prefix}{i}"
                        v_out = round(voltages[i], 4)
                        writer.writerow([ts_out, cid, v_out, curr_out, temp_out])
                        cell_stats.setdefault(cid, []).append(v_out)
                        rows_written += 1
                    curr_values.append(curr_out)
                    temp_values.append(temp_out)
                    if first_ts is None:
                        first_ts = ts_out
                    last_ts = ts_out
                    last_emit_t = t_rel_s
                    snapshots += 1

    return {
        "total_frames": total_frames,
        "invalid_cell_frames": invalid_cell_frames,
        "snapshots": snapshots,
        "rows_written": rows_written,
        "detected_cells": detected_cells,
        "detected_ntcs": detected_ntcs,
        "first_ts": first_ts,
        "last_ts": last_ts,
        "cell_stats": cell_stats,
        "curr_values": curr_values,
        "temp_values": temp_values,
        "sumv_values": sumv_values,
        "soc_values": soc_values,
        "out_csv": out_csv,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Decode DALY R08AH CAN CSV into standard long-table CSV.")
    parser.add_argument("raw_csv", help="Input raw CAN CSV from can_logger.py")
    parser.add_argument("out_csv", help="Output decoded long-table CSV")
    parser.add_argument("--step", type=float, default=1.0, help="Snapshot sampling interval in seconds")
    parser.add_argument("--cells", type=int, default=4, help="Number of series cells (0 = auto-detect from 0x040880)")
    parser.add_argument("--cell-prefix", default="C", help="Cell ID prefix (default: C -> C1..C4)")
    parser.add_argument("--invert-current", action="store_true", help="Invert current sign")
    parser.add_argument("--min-cell-v", type=float, default=2.5, help="Minimum plausible cell voltage [V] (default: 2.5)")
    parser.add_argument("--max-cell-v", type=float, default=4.5, help="Maximum plausible cell voltage [V] (default: 4.5)")
    args = parser.parse_args()

    res = decode_can_csv(
        raw_csv=args.raw_csv,
        out_csv=args.out_csv,
        step=args.step,
        cells_override=args.cells,
        cell_prefix=args.cell_prefix,
        invert_current=args.invert_current,
        min_cell_v=args.min_cell_v,
        max_cell_v=args.max_cell_v,
    )

    print(f"原始帧总数: {res['total_frames']}")
    print(f"电压越界丢弃: {res.get('invalid_cell_frames', 0)} 帧")
    print(f"协议上报: cell_number={res['detected_cells']}, ntc_number={res['detected_ntcs']}")
    print(f"解码快照数: {res['snapshots']}（写入 {res['rows_written']} 行 → {res['out_csv']}）")
    if res["first_ts"] is not None and res["last_ts"] is not None:
        print(f"时间跨度: {res['first_ts']:.3f}s ~ {res['last_ts']:.3f}s（{res['last_ts'] - res['first_ts']:.3f}s）")

    for cid, vals in sorted(res["cell_stats"].items()):
        vmin = min(vals)
        vmax = max(vals)
        vmean = sum(vals) / len(vals)
        print(f"  {cid}: min={vmin:.4f}V, mean={vmean:.4f}V, max={vmax:.4f}V")

    if res["curr_values"]:
        print(f"电流: min={min(res['curr_values']):.3f}A, max={max(res['curr_values']):.3f}A")
    if res["temp_values"]:
        print(
            f"温度(共享 NTC 包温/板温): min={min(res['temp_values']):.2f}°C, "
            f"max={max(res['temp_values']):.2f}°C"
        )
    if res["sumv_values"]:
        print(f"总压(0x040280): min={min(res['sumv_values']):.1f}V, max={max(res['sumv_values']):.1f}V")
    if res["soc_values"]:
        print(f"SOC(0x040280): min={min(res['soc_values']):.1f}%, max={max(res['soc_values']):.1f}%")
    print("说明: temp 字段为共享 NTC 包温/板温平均值，非独立单体温度。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
