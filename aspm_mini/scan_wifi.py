"""
WI-FI SECURITY AUDIT.

Checks the wireless network you're actually on (WPA3 / WPA2 / — yikes — Open),
and every Wi-Fi network your machine has SAVED, flagging any open/insecure ones.
Saved open networks are how "evil twin" attacks catch you: an attacker names a
rogue hotspot the same as one you trust, and your laptop connects automatically.

Maps to MITRE ATT&CK T1557 (Adversary-in-the-Middle). Read-only, no install.

    python scan_wifi.py

Output: wifi_audit.json + refreshes my_dashboard.html
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def netsh(args):
    try:
        return subprocess.run(["netsh"] + args, capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return ""


def field(text, label):
    m = re.search(r"^\s*" + label + r"\s*:\s*(.+?)\s*$", text, re.MULTILINE)
    return m.group(1).strip() if m else ""


def is_secure(auth):
    a = (auth or "").upper()
    if "WPA3" in a or "WPA2" in a:
        return True
    return False


def main():
    if not sys.platform.startswith("win"):
        print("scan_wifi.py targets Windows. Skipping.")
        return

    print("[wifi 1/2] Checking your wireless security (read-only)...")
    iface = netsh(["wlan", "show", "interfaces"])

    if "no wireless interface" in iface.lower() or not iface.strip():
        result = {"has_wifi": False, "note": "No Wi-Fi adapter, or not connected to Wi-Fi."}
        with open(os.path.join(HERE, "wifi_audit.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print("[wifi 2/2] No Wi-Fi adapter / not on Wi-Fi — nothing to check.")
        _dash()
        return

    current = {
        "ssid": field(iface, "SSID"),
        "auth": field(iface, "Authentication"),
        "signal": field(iface, "Signal"),
        "state": field(iface, "State"),
    }
    current["secure"] = is_secure(current["auth"])
    current_open = bool(current["ssid"]) and not current["secure"]

    # saved profiles
    profs_out = netsh(["wlan", "show", "profiles"])
    names = re.findall(r"All User Profile\s*:\s*(.+?)\s*$", profs_out, re.MULTILINE)
    profiles, insecure = [], []
    for name in names:
        detail = netsh(["wlan", "show", "profile", "name=" + name])
        auth = field(detail, "Authentication")
        sec = is_secure(auth)
        profiles.append({"name": name, "auth": auth or "Open/Unknown", "secure": sec})
        if not sec:
            insecure.append(name)

    result = {
        "has_wifi": True, "current": current, "current_open": current_open,
        "profiles": profiles, "insecure_saved": insecure,
    }
    with open(os.path.join(HERE, "wifi_audit.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    tag = " ** OPEN/INSECURE **" if current_open else ""
    print(f"[wifi 2/2] On '{current['ssid']}' ({current['auth'] or 'unknown'}){tag} · "
          f"{len(profiles)} saved networks · {len(insecure)} insecure -> wifi_audit.json")
    _dash()


def _dash():
    try:
        import build_my_dashboard
        build_my_dashboard.main()
    except Exception as e:
        print(f"      (dashboard step: {e})")


if __name__ == "__main__":
    main()
