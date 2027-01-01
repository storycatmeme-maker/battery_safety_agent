# -*- coding: utf-8 -*-
"""can_sniff.py — 快速抓 CAN 原始帧，确认波特率与帧 ID（默认发送达锂 0x0400FF80 查询帧）

用法:
    python can_sniff.py                    # 默认 250kbps, 10s, 发送查询帧
    python can_sniff.py 500000             # 500kbps, 10s
    python can_sniff.py 250000 30          # 250kbps, 30s
    python can_sniff.py 250000 10 --no-poll
"""
import argparse
import sys
import time
import can

DALY_QUERY_ID = 0x0400FF80
DALY_QUERY_DATA = [0] * 8


def main() -> int:
    parser = argparse.ArgumentParser(description="Sniff CAN frames on PCAN_USBBUS1.")
    parser.add_argument("bitrate", nargs="?", type=int, default=250000, help="CAN bitrate (bps)")
    parser.add_argument("duration", nargs="?", type=float, default=10.0, help="Duration in seconds")
    parser.add_argument("--no-poll", action="store_true", help="Disable sending DALY 0x0400FF80 query frames")
    args = parser.parse_args()

    print(f"连接 PCAN_USBBUS1 @ {args.bitrate} bps（poll={'OFF' if args.no_poll else f'0x{DALY_QUERY_ID:08X}'}）...")
    try:
        bus = can.Bus(interface="pcan", channel="PCAN_USBBUS1", bitrate=args.bitrate)
    except Exception as e:
        print("❌ 连接失败:", e)
        print("检查：① 适配器是否插好 ② PCAN 驱动是否安装 ③ 波特率是否与 BMS 一致 ④ PcanView/Cangaroo 是否已关闭")
        return 1

    query_msg = can.Message(
        arbitration_id=DALY_QUERY_ID,
        is_extended_id=True,
        data=DALY_QUERY_DATA,
    )

    print(f"开始抓帧 {args.duration:.0f} 秒（Ctrl+C 提前结束）...\n")
    print(f"{'时间(s)':>10} {'CAN_ID':>12} {'DLC':>4}  数据")
    count = 0
    t0 = time.time()
    last_poll = 0.0
    try:
        while (time.time() - t0) < args.duration:
            now = time.time()
            if not args.no_poll and (now - last_poll) >= 1.5:
                try:
                    bus.send(query_msg)
                    last_poll = now
                except can.CanError as e:
                    print(f"⚠️ 发送查询帧失败: {e} | status={bus.status_string()}")
                    break

            try:
                msg = bus.recv(timeout=0.3)
            except can.CanError as e:
                print(f"⚠️ 接收异常: {e} | status={bus.status_string()}")
                break

            if msg is None:
                continue
            count += 1
            data = " ".join(f"{b:02X}" for b in msg.data)
            print(f"{time.time() - t0:>10.3f} 0x{msg.arbitration_id:08X} {msg.dlc:>4}  {data}")
    except KeyboardInterrupt:
        pass
    finally:
        bus.shutdown()

    print(f"\n共收到 {count} 帧")
    if count == 0:
        print("⚠️ 没收到帧：检查波特率(250000/500000)、BMS 是否唤醒、CAN_H/CAN_L 接线、终端电阻")
    return 0


if __name__ == "__main__":
    sys.exit(main())
