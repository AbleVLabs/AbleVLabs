"""
STARTUP / PERSISTENCE REVIEW.

Malware's #1 trick is "persistence" — making sure it runs again every time you
reboot. It hides in the same handful of places: registry Run keys and the
Startup folders. This lists everything that auto-launches, and flags anything
that looks suspicious (runs from a Temp folder, or is a script file).

Maps to MITRE ATT&CK T1547 (Boot or Logon Autostart Execution). Read-only.

    python scan_startup.py

Output: startup_audit.json + refreshes my_dashboard.html
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

PS = r"""
$items=@()
$keys=@(
 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Run',
 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\RunOnce',
 'HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Run',
 'HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\RunOnce',
 'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Run'
)
foreach($k in $keys){
  try{
    $p=Get-ItemProperty $k -EA Stop
    $p.PSObject.Properties | Where-Object { $_.Name -notlike 'PS*' } | ForEach-Object {
      $items += [PSCustomObject]@{ name=$_.Name; command=[string]$_.Value; location=($k -replace ':','') }
    }
  } catch {}
}
$folders=@(
 "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\Startup",
 "$env:ProgramData\Microsoft\Windows\Start Menu\Programs\Startup")
foreach($f in $folders){
  if(Test-Path $f){
    Get-ChildItem $f -File -EA SilentlyContinue | ForEach-Object {
      $items += [PSCustomObject]@{ name=$_.Name; command=$_.FullName; location='Startup folder' }
    }
  }
}
$items | ConvertTo-Json -Compress
"""

SUSPICIOUS = re.compile(
    r"\\Temp\\|\\AppData\\Local\\Temp|-enc |-EncodedCommand|\.vbs|\.bat\b|\.ps1|\.js\b|\.scr\b",
    re.IGNORECASE)


def main():
    if not sys.platform.startswith("win"):
        print("scan_startup.py targets Windows. Skipping.")
        return

    print("[startup 1/2] Listing programs that run at boot (read-only)...")
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", PS],
            capture_output=True, text=True, timeout=90)
        raw = proc.stdout.strip()
        items = json.loads(raw) if raw else []
        if isinstance(items, dict):
            items = [items]
    except Exception as e:
        print(f"      Could not read startup items: {e}")
        items = []

    for it in items:
        it["suspicious"] = bool(SUSPICIOUS.search(str(it.get("command", ""))))

    flagged = [i for i in items if i["suspicious"]]
    with open(os.path.join(HERE, "startup_audit.json"), "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)

    print(f"[startup 2/2] {len(items)} startup entries · {len(flagged)} look suspicious "
          f"-> startup_audit.json")
    for f in flagged[:5]:
        print(f"          [SUSPICIOUS] {f['name']}: {f['command'][:70]}")

    try:
        import build_my_dashboard
        build_my_dashboard.main()
    except Exception as e:
        print(f"      (dashboard step: {e})")


if __name__ == "__main__":
    main()
