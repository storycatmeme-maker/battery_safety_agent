# -*- coding: utf-8 -*-
"""can_logger.py — 把 CAN 帧持续记录成 CSV（支持达锂 29 位查询轮询与断线自动重连）

用法:
    python can_logger.py 250000 data/raw/can_log_20261227.csv
    python can_logger.py 250000 data/raw/can_log_20261227_rest.csv --duration 60
    python can_logger.py 250000 data/raw/can_log.csv --poll-interval 1.5
    python can_logger.py 250000 data/raw/can_log.csv --no-poll
"""
import argparse
import csv
import os
import sys
import time
from typing import Optional
import can

DALY_QUERY_ID = 0x0400FF80
DALY_QUERY_DATA = [0] * 8


def open_bus(channel: str, bitrate: int) -> can.BusABC:
    return can.Bus(interface="pcan", channel=channel, bitrate=bitrate)


def main() -> int:
    parser = argparse.ArgumentParser(description="Record CAN frames to CSV with optional DALY polling.")
    parser.add_argument("bitrate", nargs="?", type=int, default=250000, help="CAN bitrate (bps)")
    parser.add_argument("out", nargs="?", default="can_log.csv", help="Output CSV path")
    parser.add_argument("--duration", type=float, default=None, help="Capture duration in seconds (default: until Ctrl+C)")
    parser.add_argument("--poll-interval", type=float, default=1.5, help="DALY query poll interval in seconds")
    parser.add_argument("--no-poll", action="store_true", help="Disable sending 0x0400FF80 query frames")
    parser.add_argument("--channel", default="PCAN_USBBUS1", help="PCAN channel name")
    parser.add_argument(
        "--stop-after-outage",
        type=float,
        default=None,
        help="After >=10 frames, detect a silence gap >= N seconds and stop after recovery",
    )
    parser.add_argument(
        "--post-recovery",
        type=float,
        default=8.0,
        help="Seconds to keep recording after recovering from an outage",
    )
    args = parser.parse_args()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print(
        f"连接 {args.channel} @ {args.bitrate} bps，输出到 {args.out}"
        f"（poll={'OFF' if args.no_poll else f'0x{DALY_QUERY_ID:08X} / {args.poll_interval:.1f}s'}"
        f"{'' if args.duration is None else f'，时长 {args.duration:.0f}s'}）"
    )
    try:
        bus = open_bus(args.channel, args.bitrate)
    except can.CanError as e:
        print(f"❌ 打开 {args.channel} 失败: {e}")
        return 1

    query_msg = can.Message(
        arbitration_id=DALY_QUERY_ID,
        is_extended_id=True,
        data=DALY_QUERY_DATA,
    )

    n = 0
    t0 = time.time()
    last_poll = 0.0
    last_flush = t0
    last_warn = 0.0
    last_rx_t: Optional[float] = None
    recovered_at: Optional[float] = None

    def reconnect(err: Exception) -> Optional[can.BusABC]:
        nonlocal last_warn
        now = time.time()
        if now - last_warn >= 2.0:
            print(f"\n⚠️ CAN 总线异常 ({err})，0.5s 后尝试重连...")
            last_warn = now
        try:
            bus.shutdown()
        except Exception:
            pass
        time.sleep(0.5)
        try:
            new_bus = open_bus(args.channel, args.bitrate)
            return new_bus
        except can.CanError as reopen_err:
            if time.time() - last_warn >= 2.0:
                print(f"⚠️ 重连失败: {reopen_err}")
                last_warn = time.time()
            return None

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_rel_s", "wall_time", "can_id", "dlc", "data_hex"])
        f.flush()
        print("开始记录（Ctrl+C 停止）...\n")
        try:
            while True:
                now = time.time()
                if args.duration is not None and (now - t0) >= args.duration:
                    break
                if recovered_at is not None and (now - recovered_at) >= args.post_recovery:
                    break

                if bus is None:
                    try:
                        bus = open_bus(args.channel, args.bitrate)
                        last_poll = 0.0
                    except can.CanError as reopen_err:
                        if now - last_warn >= 2.0:
                            print(f"\n⚠️ 等待总线恢复: {reopen_err}")
                            last_warn = now
                        time.sleep(0.5)
                        continue

                if not args.no_poll and (now - last_poll) >= args.poll_interval:
                    try:
                        bus.send(query_msg)
                        last_poll = now
                    except can.CanError as e:
                        bus = reconnect(e)
                        last_poll = 0.0
                        continue

                recv_timeout = 0.3
                if args.duration is not None:
                    remaining = args.duration - (time.time() - t0)
                    if remaining <= 0:
                        break
                    recv_timeout = min(recv_timeout, remaining)

                try:
                    msg = bus.recv(timeout=recv_timeout)
                except can.CanError as e:
                    bus = reconnect(e)
                    last_poll = 0.0
                    continue

                if msg is None or msg.is_error_frame:
                    if time.time() - last_flush >= 2.0:
                        f.flush()
                        last_flush = time.time()
                    continue

                now_rx = time.time()
                if (
                    args.stop_after_outage is not None
                    and recovered_at is None
                    and n >= 10
                    and last_rx_t is not None
                    and (now_rx - last_rx_t) >= args.stop_after_outage
                ):
                    gap_s = now_rx - last_rx_t
                    recovered_at = now_rx
                    print(
                        f"\n🔄 检测到中断恢复（静默 {gap_s:.2f}s），继续记录 {args.post_recovery:.1f}s 后自动结束...",
                        flush=True,
                    )
                last_rx_t = now_rx

                n += 1
                data_hex = " ".join(f"{b:02X}" for b in msg.data)
                w.writerow([
                    round(now_rx - t0, 4),
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    f"0x{msg.arbitration_id:08X}",
                    msg.dlc,
                    data_hex,
                ])

                now_after = now_rx
                if n % 50 == 0 or (now_after - last_flush) >= 2.0:
                    f.flush()
                    last_flush = now_after
                if n % 100 == 0:
                    print(f"  已记录 {n} 帧（{now_after - t0:.1f}s）", end="\r")
        except KeyboardInterrupt:
            pass
        finally:
            f.flush()
            if bus is not None:
                try:
                    bus.shutdown()
                except Exception:
                    pass

    print(f"\n✅ 完成：{n} 帧（{time.time() - t0:.1f}s）→ {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
