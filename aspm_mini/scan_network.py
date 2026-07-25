"""
NETWORK MAP + NEW-DEVICE ALERTS.

Lists every device on YOUR OWN home network, and remembers them. The next time
you scan, anything it hasn't seen before is flagged "NEW" — an unrecognized
device joining your network is one of the clearest signs something is off.

Maps to MITRE ATT&CK T1200 (Hardware Additions). Uses nmap.

=============================  READ THIS  =================================
ONLY EVER SCAN A NETWORK YOU OWN OR HAVE WRITTEN PERMISSION TO SCAN.
This script auto-detects YOUR OWN local network and scans only that.
==========================================================================

    python scan_network.py            (host discovery, safest)
    python scan_network.py --ports    (adds a fast port scan)

Output: network_devices.json (+ known_devices.json memory) + refreshes dashboard
"""

import datetime
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KNOWN = os.path.join(HERE, "known_devices.json")

NMAP_FALLBACKS = [
    r"C:\Program Files (x86)\Nmap\nmap.exe",
    r"C:\Program Files\Nmap\nmap.exe",
]


def local_subnet():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    finally:
        s.close()
    return ip, str(ipaddress.ip_network(ip + "/24", strict=False))


def find_nmap():
    p = shutil.which("nmap")
    if p:
        return p
    for cand in NMAP_FALLBACKS:
        if os.path.exists(cand):
            return cand
    return None


def scan(nmap_path, subnet, do_ports):
    args = [nmap_path, "-sn", subnet] if not do_ports else [nmap_path, "-F", subnet]
    print(f"      running: nmap {'-sn' if not do_ports else '-F'} {subnet}")
    return subprocess.run(args, capture_output=True, text=True, timeout=600).stdout


def parse(output):
    devices, cur = [], None
    for line in output.splitlines():
        m = re.match(r"Nmap scan report for (.+)", line)
        if m:
            if cur:
                devices.append(cur)
            target = m.group(1)
            ipm = re.search(r"\(([\d.]+)\)", target)
            cur = {
                "host": target,
                "ip": ipm.group(1) if ipm else target,
                "mac": "",
                "vendor": "",
                "ports": [],
            }
        elif cur and line.startswith("MAC Address:"):
            mm = re.match(r"MAC Address: (\S+)\s*\((.*)\)", line)
            if mm:
                cur["mac"], cur["vendor"] = mm.group(1), mm.group(2)
        elif cur and re.match(r"\d+/tcp\s+open", line):
            parts = line.split()
            cur["ports"].append(
                {"port": parts[0], "service": parts[2] if len(parts) > 2 else ""}
            )
    if cur:
        devices.append(cur)
    return devices


def load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def main():
    do_ports = "--ports" in sys.argv
    nmap_path = find_nmap()
    if not nmap_path:
        print("[net] Could not find nmap. Install it, then re-run:\n")
        print("        winget install Insecure.Nmap")
        print(
            "      (this script also checks the default install folders automatically)"
        )
        return
    print(f"[net] using nmap at: {nmap_path}")

    ip, subnet = local_subnet()
    print(f"[net 1/3] Your machine: {ip}  ·  scanning your own network: {subnet}")

    try:
        devices = parse(scan(nmap_path, subnet, do_ports))
    except Exception as e:
        print(f"      nmap failed: {e}")
        return

    # ---- new-device detection (persistent memory) ----
    known = load_json(KNOWN, {})
    today = datetime.date.today().isoformat()
    new_devices = []
    for d in devices:
        key = d["mac"] or d["ip"]
        if key and key not in known:
            known[key] = {
                "first_seen": today,
                "ip": d["ip"],
                "vendor": d["vendor"],
                "host": d["host"],
            }
            d["new"] = True
            new_devices.append(d)
        else:
            d["new"] = False
    try:
        with open(KNOWN, "w", encoding="utf-8") as f:
            json.dump(known, f, indent=2)
    except Exception:
        pass

    result = {
        "subnet": subnet,
        "self_ip": ip,
        "devices": devices,
        "new_devices": new_devices,
    }
    with open(os.path.join(HERE, "network_devices.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(
        f"[net 2/3] {len(devices)} devices found · {len(new_devices)} NEW "
        f"-> network_devices.json"
    )
    for d in new_devices[:8]:
        v = f" [{d['vendor']}]" if d["vendor"] else ""
        print(f"          NEW: {d['ip']}{v}")
    print("[net 3/3] device memory updated (known_devices.json)")

    try:
        import build_my_dashboard

        build_my_dashboard.main()
    except Exception as e:
        print(f"      (dashboard step: {e})")


if __name__ == "__main__":
    main()
