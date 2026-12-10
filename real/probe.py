"""Read-only check of the real SO-101 follower arm. Never enables torque or writes anything.

    python real\\probe.py                 # find the port, print all servo settings
    python real\\probe.py --port COM5
    python real\\probe.py --live 20       # also print live readings for 20 s (move the arm by hand)

Needs:  pip install feetech-servo-sdk pyserial
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

try:
    import scservo_sdk as scs
    from serial.tools import list_ports
except ImportError:
    sys.exit("Install first:  pip install feetech-servo-sdk pyserial")

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
IDS = [1, 2, 3, 4, 5, 6]
BAUD = 1_000_000

# name: (address, bytes, sign bit or None)   STS3215 memory table
SETTINGS = {
    "Firmware_Major": (0, 1, None),
    "Firmware_Minor": (1, 1, None),
    "Model_Number": (3, 2, None),
    "Min_Position_Limit": (9, 2, None),
    "Max_Position_Limit": (11, 2, None),
    "Max_Torque_Limit": (16, 2, None),
    "P_Coefficient": (21, 1, None),
    "D_Coefficient": (22, 1, None),
    "I_Coefficient": (23, 1, None),
    "CW_Dead_Zone": (26, 1, None),
    "CCW_Dead_Zone": (27, 1, None),
    "Protection_Current": (28, 2, None),
    "Homing_Offset": (31, 2, 11),
    "Operating_Mode": (33, 1, None),
    "Protective_Torque": (34, 1, None),
    "Protection_Time": (35, 1, None),
    "Overload_Torque": (36, 1, None),
    "Torque_Enable": (40, 1, None),
    "Acceleration": (41, 1, None),
    "Torque_Limit": (48, 2, None),
    "Lock": (55, 1, None),
}
LIVE = {  # one block read 56..70
    "Present_Position": (56, 2, 15),
    "Present_Speed": (58, 2, 15),
    "Present_Load": (60, 2, 10),
    "Present_Voltage": (62, 1, None),
    "Present_Temperature": (63, 1, None),
    "Moving": (66, 1, None),
    "Present_Current": (69, 2, 15),
}


def decode(raw: bytes | list[int], addr0: int, spec) -> int:
    addr, n, sign = spec
    i = addr - addr0
    v = raw[i] if n == 1 else raw[i] | (raw[i + 1] << 8)
    if sign is not None and v & (1 << sign):
        v = -(v & ~(1 << sign))
    return v


class Bus:
    def __init__(self, port: str):
        self.port = scs.PortHandler(port)
        self.ph = scs.PacketHandler(0)
        if not self.port.openPort() or not self.port.setBaudRate(BAUD):
            raise OSError(f"cannot open {port}")

    def ping(self, i):
        model, res, err = self.ph.ping(self.port, i)
        return res == scs.COMM_SUCCESS

    def read_block(self, i, addr, n):
        data, res, err = self.ph.readTxRx(self.port, i, addr, n)
        if res != scs.COMM_SUCCESS:
            raise IOError(f"id {i} read @{addr}: {self.ph.getTxRxResult(res)}")
        return data

    def close(self):
        self.port.closePort()


def find_port() -> str:
    ports = list(list_ports.comports())
    if not ports:
        sys.exit("No COM ports found. Is the USB cable plugged in?")
    print("COM ports:", ", ".join(f"{p.device} ({p.description})" for p in ports))
    for p in ports:
        try:
            b = Bus(p.device)
        except OSError:
            continue
        found = [i for i in IDS if b.ping(i)]
        b.close()
        if found:
            print(f"-> servos answer on {p.device}: ids {found}")
            return p.device
    sys.exit("No port answered at 1 Mbaud. Check the 12 V supply is on and the board is connected.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--live", type=float, default=0, help="seconds of live readings")
    ap.add_argument("--out", default="results/probe.json")
    a = ap.parse_args()

    port = a.port or find_port()
    bus = Bus(port)
    present = [i for i in IDS if bus.ping(i)]
    missing = [i for i in IDS if i not in present]
    print(f"\nPort {port}: servos found {present}" + (f", MISSING {missing}" if missing else ""))

    report = {"port": port, "servos": {}}
    for i in present:
        s = bus.read_block(i, 0, 56)
        live = bus.read_block(i, 56, 15)
        row = {k: decode(s, 0, v) for k, v in SETTINGS.items()}
        row.update({k: decode(live, 56, v) for k, v in LIVE.items()})
        report["servos"][JOINTS[i - 1]] = row

    names = list(report["servos"])
    keys = list(SETTINGS) + list(LIVE)
    print("\n" + "register".ljust(22) + "".join(n[:13].rjust(14) for n in names))
    for k in keys:
        print(k.ljust(22) + "".join(str(report["servos"][n][k]).rjust(14) for n in names))
    volts = [report["servos"][n]["Present_Voltage"] / 10 for n in names]
    print(f"\nSupply voltage seen by servos: {min(volts):.1f}-{max(volts):.1f} V")
    if any(report["servos"][n]["Torque_Enable"] for n in names):
        print("Note: some servos have torque ON (left on by an earlier program). This script does not change it.")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(f"Saved {a.out}")

    if a.live > 0:
        print(f"\nLive readings for {a.live:.0f} s (position ticks / load). Move the arm gently by hand if torque is off.")
        t_end = time.time() + a.live
        while time.time() < t_end:
            line = []
            for i in present:
                live = bus.read_block(i, 56, 15)
                line.append(f"{JOINTS[i-1][:6]} {decode(live, 56, LIVE['Present_Position']):5d}/{decode(live, 56, LIVE['Present_Load']):+5d}")
            print("  ".join(line), end="\r")
            time.sleep(0.1)
        print()
    bus.close()


if __name__ == "__main__":
    main()
