"""
STAGE 1 — Scan YOUR OWN PC (read-only posture inventory).

This is the module that answers "what's actually on MY machine." It only
READS your system — it installs nothing, changes nothing, sends nothing
anywhere. Everything stays in local files on your computer.

It collects:
  - installed software + versions   (from the Windows uninstall registry)
  - listening network ports         (what on your PC is reachable)
  - Windows Defender status         (antivirus on? signatures current?)
  - firewall status                 (per profile)
  - most recent Windows patches     (posture: how up to date are you)

Then it cross-references your installed software against the REAL CISA KEV
list (run real_feeds.py first so real_vulns.csv exists) and flags CANDIDATE
matches — products you have that also appear on the actively-exploited list.

    python scan_pc.py

Output: my_posture.json  + refreshes my_dashboard.html
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd


def run_ps(cmd):
    """Run one PowerShell command, return parsed JSON (always a list)."""
    full = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", cmd]
    try:
        out = subprocess.run(
            full, capture_output=True, text=True, timeout=120
        ).stdout.strip()
    except Exception as e:
        print(f"      (skipped a probe: {e})")
        return []
    if not out:
        return []
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else [data]


def get_software():
    cmd = r"""
$paths = @(
 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*',
 'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*',
 'HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*')
Get-ItemProperty $paths -ErrorAction SilentlyContinue |
 Where-Object { $_.DisplayName } |
 Select-Object DisplayName, DisplayVersion, Publisher |
 Sort-Object DisplayName -Unique | ConvertTo-Json -Compress
"""
    return run_ps(cmd)


def get_ports():
    cmd = r"""
Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | ForEach-Object {
  $p = Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue
  [PSCustomObject]@{ LocalAddress=$_.LocalAddress; LocalPort=$_.LocalPort; Process=$p.ProcessName }
} | Sort-Object LocalPort -Unique | ConvertTo-Json -Compress
"""
    return run_ps(cmd)


def get_defender():
    cmd = (
        "Get-MpComputerStatus -ErrorAction SilentlyContinue | "
        "Select-Object RealTimeProtectionEnabled, AntivirusEnabled, "
        "AntivirusSignatureLastUpdated | ConvertTo-Json -Compress"
    )
    r = run_ps(cmd)
    return r[0] if r else {}


def get_firewall():
    cmd = (
        "Get-NetFirewallProfile -ErrorAction SilentlyContinue | "
        "Select-Object Name, Enabled | ConvertTo-Json -Compress"
    )
    return run_ps(cmd)


def get_patches():
    cmd = (
        "Get-HotFix -ErrorAction SilentlyContinue | "
        "Sort-Object InstalledOn -Descending | "
        "Select-Object -First 5 HotFixID, InstalledOn | ConvertTo-Json -Compress"
    )
    return run_ps(cmd)


# words too generic to be a reliable product match
STOP = {
    "server",
    "enterprise",
    "manager",
    "management",
    "edition",
    "software",
    "systems",
    "system",
    "application",
    "applications",
    "suite",
    "client",
    "agent",
    "service",
    "services",
    "framework",
    "core",
    "cloud",
    "data",
    "security",
    "network",
    "windows",
    "microsoft",
    "update",
    "runtime",
    "redistributable",
    "tools",
    "driver",
    "drivers",
    "component",
    "components",
}


def product_tokens(name):
    toks = re.findall(r"[A-Za-z][A-Za-z0-9]{3,}", str(name).lower())
    return [t for t in toks if t not in STOP]


def cross_reference(software):
    """Match installed apps against the real KEV list (candidate hits only)."""
    kev_path = Path("real_vulns.csv")
    if not kev_path.exists():
        print(
            "      real_vulns.csv not found — run 'python real_feeds.py' first "
            "to enable KEV cross-referencing."
        )
        return []

    kev = pd.read_csv(kev_path)
    names = [
        (
            str(s.get("DisplayName", "")).lower(),
            str(s.get("DisplayName", "")),
            str(s.get("DisplayVersion", "")),
        )
        for s in software
    ]

    hits, seen = [], set()
    for _, row in kev.iterrows():
        toks = product_tokens(row.get("product", ""))
        if not toks:
            continue
        for low, disp, ver in names:
            if any(t in low for t in toks):
                key = (disp, row["cveID"])
                if key in seen:
                    continue
                seen.add(key)
                hits.append(
                    {
                        "installed": disp,
                        "version": ver,
                        "cve": row["cveID"],
                        "vendor": row.get("vendorProject", ""),
                        "product": row.get("product", ""),
                        "epss": float(row.get("epss", 0) or 0),
                        "ransomware": bool(row.get("ransomware", False)),
                        "risk_score": float(row.get("risk_score", 0) or 0),
                    }
                )
                break
    hits.sort(key=lambda h: h["risk_score"], reverse=True)
    return hits


def main():
    if not sys.platform.startswith("win"):
        print("scan_pc.py targets Windows (it uses PowerShell). Skipping.")
        return

    print("[me 1/2] Inventorying your PC (read-only)...")
    software = get_software()
    ports = get_ports()
    defender = get_defender()
    firewall = get_firewall()
    patches = get_patches()
    print(
        f"      {len(software)} programs · {len(ports)} listening ports · "
        f"Defender {'ON' if defender.get('RealTimeProtectionEnabled') else 'unknown/off'}"
    )

    candidates = cross_reference(software)
    if candidates:
        print(
            f"      {len(candidates)} CANDIDATE KEV matches (verify versions — not confirmed vulns)"
        )

    posture = {
        "software": software,
        "ports": ports,
        "defender": defender,
        "firewall": firewall,
        "patches": patches,
        "kev_candidates": candidates,
    }
    with open("my_posture.json", "w", encoding="utf-8") as f:
        json.dump(posture, f, indent=2, default=str)
    print("[me 2/2] Saved my_posture.json")

    try:
        import build_my_dashboard

        build_my_dashboard.main()
    except Exception as e:
        print(f"      (dashboard step: {e})")


if __name__ == "__main__":
    main()
