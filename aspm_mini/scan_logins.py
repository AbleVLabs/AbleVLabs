"""
FAILED-LOGIN / BRUTE-FORCE DETECTION.

Every failed sign-in to Windows is recorded in the Security event log as
event 4625. A burst of them means someone (or something) is guessing your
password — a "brute-force" attack. This reads those events and flags bursts.

Maps to MITRE ATT&CK T1110 (Brute Force). Read-only.

NOTE: reading the Security log requires administrator rights. Without admin
this reports "needs admin" instead of failing. Run Start-ParanoidPenguin.bat
as administrator to enable it.

    python scan_logins.py

Output: login_audit.json + refreshes my_dashboard.html
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Pull recent failed logons (4625) and account lockouts (4740).
PS = r"""
try {
  $ev = Get-WinEvent -FilterHashtable @{ LogName='Security'; Id=4625 } -MaxEvents 300 -EA Stop
  $now = Get-Date
  $last24 = ($ev | Where-Object { $_.TimeCreated -gt $now.AddHours(-24) }).Count
  $last7  = ($ev | Where-Object { $_.TimeCreated -gt $now.AddDays(-7) }).Count
  # group by the target account name (property index 5 in 4625)
  $byUser = $ev | ForEach-Object { $_.Properties[5].Value } |
            Group-Object | Sort-Object Count -Descending |
            Select-Object -First 5 @{n='user';e={$_.Name}}, Count
  [PSCustomObject]@{
    available=$true; total=$ev.Count; last24=$last24; last7=$last7; topUsers=$byUser
  } | ConvertTo-Json -Compress -Depth 4
} catch {
  if ($_.Exception.Message -match 'No events were found') {
    [PSCustomObject]@{ available=$true; total=0; last24=0; last7=0; topUsers=@() } | ConvertTo-Json -Compress
  } else {
    [PSCustomObject]@{ available=$false; reason='needs-admin' } | ConvertTo-Json -Compress
  }
}
"""


def main():
    if not sys.platform.startswith("win"):
        print("scan_logins.py targets Windows. Skipping.")
        return

    print("[logins 1/2] Checking for failed sign-in attempts (read-only)...")
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", PS],
            capture_output=True, text=True, timeout=120)
        raw = proc.stdout.strip()
        data = json.loads(raw) if raw else {"available": False, "reason": "no-output"}
    except Exception as e:
        data = {"available": False, "reason": str(e)}

    # brute-force heuristic: many failures in a short window
    if data.get("available"):
        data["brute_force"] = data.get("last24", 0) >= 10
        # normalize topUsers to a list
        tu = data.get("topUsers")
        if isinstance(tu, dict):
            data["topUsers"] = [tu]
        elif tu is None:
            data["topUsers"] = []

    with open(os.path.join(HERE, "login_audit.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    if not data.get("available"):
        print("[logins 2/2] Needs administrator to read the Security log — "
              "run as admin to enable this check.")
    else:
        bf = " ** possible brute-force **" if data.get("brute_force") else ""
        print(f"[logins 2/2] {data.get('total',0)} failed logins on record · "
              f"{data.get('last24',0)} in last 24h{bf} -> login_audit.json")

    try:
        import build_my_dashboard
        build_my_dashboard.main()
    except Exception as e:
        print(f"      (dashboard step: {e})")


if __name__ == "__main__":
    main()
