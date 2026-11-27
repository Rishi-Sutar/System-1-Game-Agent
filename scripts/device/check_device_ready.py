"""Preflight diagnostic CLI for Temple Run Android device connectivity.

Verifies:
1. ADB availability (PATH or Android SDK locations).
2. Authorized device detection over USB.
3. Port forwarding status (9999 state, 9998 action, 27042 gadget).
4. Live socket reachability and telemetry heartbeat from Temple Run.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path


def find_adb(explicit_path: str | None = None) -> str | None:
    if explicit_path and Path(explicit_path).exists():
        return explicit_path
    env_adb = os.environ.get("ADB")
    if env_adb and Path(env_adb).exists():
        return env_adb
    path_adb = shutil.which("adb")
    if path_adb:
        return path_adb
    # Common Windows Android SDK locations
    common_locations = [
        Path.home() / "AppData" / "Local" / "Android" / "Sdk" / "platform-tools" / "adb.exe",
        Path("C:/Program Files/Android/platform-tools/adb.exe"),
        Path("D:/Android/platform-tools/adb.exe"),
    ]
    for loc in common_locations:
        if loc.exists():
            return str(loc)
    return None


def probe_socket(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except (OSError, TimeoutError):
        return False


def test_telemetry_stream(host: str, port: int, num_frames: int = 3, timeout: float = 3.0) -> list[dict]:
    frames = []
    try:
        with socket.create_connection((host, port), timeout=timeout) as s:
            s.settimeout(timeout)
            buf = ""
            deadline = time.time() + timeout
            while len(frames) < num_frames and time.time() < deadline:
                chunk = s.recv(4096).decode("utf-8", errors="ignore")
                if not chunk:
                    break
                buf += chunk
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    line = line.strip()
                    if line:
                        try:
                            frames.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
    except (OSError, TimeoutError) as e:
        print(f"  [Warning] Error reading state stream: {e}")
    return frames


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Android device and Temple Run readiness.")
    parser.add_argument("--adb", default=None, help="Explicit path to adb binary")
    parser.add_argument("--host", default="127.0.0.1", help="Host address")
    parser.add_argument("--state-port", type=int, default=9999, help="State broadcast port")
    parser.add_argument("--action-port", type=int, default=9998, help="Action command port")
    parser.add_argument("--gadget-port", type=int, default=27042, help="Frida gadget port")
    args = parser.parse_args()

    print("=================================================================")
    print("       TEMPLE RUN REAL-DEVICE PREFLIGHT DIAGNOSTICS")
    print("=================================================================")

    # 1. Locate ADB
    adb_bin = find_adb(args.adb)
    if adb_bin:
        print(f"[1/4] ADB binary found: {adb_bin}")
    else:
        print("[1/4] ADB binary NOT found in PATH or standard SDK locations.")
        print("      To fix: download Android SDK platform-tools and set $env:ADB='<path>\\adb.exe'")
        return 1

    # 2. Query Devices
    try:
        res = subprocess.run([adb_bin, "devices"], capture_output=True, text=True, check=True)
        lines = [ln.strip() for ln in res.stdout.splitlines() if "\tdevice" in ln]
        if lines:
            print(f"[2/4] Authorized Android device(s) detected: {len(lines)}")
            for d in lines:
                print(f"      - {d.split()[0]}")
        else:
            print("[2/4] No authorized device found.")
            print("      Connect phone via USB, enable Developer Options -> USB Debugging, and accept prompt.")
            return 1
    except (subprocess.SubprocessError, OSError) as e:
        print(f"[2/4] Failed to invoke ADB: {e}")
        return 1

    # 3. Check Port Forwards
    state_open = probe_socket(args.host, args.state_port)
    action_open = probe_socket(args.host, args.action_port)
    gadget_open = probe_socket(args.host, args.gadget_port)

    print("[3/4] Socket Reachability:")
    print(f"      - Gadget port ({args.gadget_port}): {'CONNECTED' if gadget_open else 'NOT REACHABLE'}")
    print(f"      - State port  ({args.state_port}):  {'CONNECTED' if state_open else 'NOT REACHABLE'}")
    print(f"      - Action port ({args.action_port}): {'CONNECTED' if action_open else 'NOT REACHABLE'}")

    if not (state_open and action_open):
        print("\n  >>> PORTS NOT CONNECTED. Run:")
        print(f"      python TempleRun-RL/scripts/device/setup_device.py --adb \"{adb_bin}\"")
        return 2

    # 4. Stream Telemetry Heartbeat
    print("[4/4] Testing live telemetry reception...")
    frames = test_telemetry_stream(args.host, args.state_port, num_frames=3)
    if frames:
        latest = frames[-1]
        print("      SUCCESS: Telemetry heartbeat active!")
        print(f"      - Distance:      {latest.get('distance', 0.0):.1f} m")
        print(f"      - Velocity:      {latest.get('velocity', 0.0):.1f}")
        print(f"      - Score:         {latest.get('score', 0)}")
        print(f"      - Is Dead:       {latest.get('is_dead', False)}")
        print(f"      - Cell Progress: {latest.get('cell_progress', 0.0):.3f}")
        print("\nDevice is 100% READY for real-game closed-loop execution!")
        return 0
    else:
        print("      No state frames received. Ensure Temple Run is open in the foreground.")
        return 2


if __name__ == "__main__":
    sys.exit(main())
