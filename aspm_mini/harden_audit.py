"""
HARDENING AUDIT — a mini Windows security-configuration benchmark.

This is what security auditors run: instead of looking for vulnerabilities,
it checks whether your machine is CONFIGURED securely. Inspired by the CIS
Windows Benchmark, simplified into plain-English PASS / WARN / FAIL.

Everything is read-only. Some checks (disk encryption) read more when you run
as administrator; without admin they just report "needs admin to check."

    python harden_audit.py

Output: harden_audit.json + refreshes my_dashboard.html
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# One PowerShell script runs every check inside its own try/catch and prints a
# JSON array. If any single check fails, it reports "unknown" instead of crashing.
PS = r"""
$out = @()

function Add($id,$title,$status,$detail,$fix){
  $script:out += [PSCustomObject]@{ id=$id; title=$title; status=$status; detail=$detail; fix=$fix }
}

# --- UAC (User Account Control) ---
try {
  $v = (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System' -Name EnableLUA -EA Stop).EnableLUA
  if ($v -eq 1) { Add 'uac' 'User Account Control (UAC)' 'pass' 'UAC is enabled.' '' }
  else { Add 'uac' 'User Account Control (UAC)' 'fail' 'UAC is turned OFF.' 'Turn UAC back on in Control Panel > User Accounts > Change UAC settings.' }
} catch { Add 'uac' 'User Account Control (UAC)' 'unknown' 'Could not read UAC setting.' '' }

# --- Antivirus (all registered products, incl. third-party) ---
try {
  $av = Get-CimInstance -Namespace root/SecurityCenter2 -ClassName AntiVirusProduct -EA Stop
  if ($av) {
    $names = ($av | ForEach-Object { $_.displayName }) -join ', '
    Add 'av' 'Antivirus installed' 'pass' "Antivirus present: $names" ''
  } else { Add 'av' 'Antivirus installed' 'fail' 'No antivirus product is registered.' 'Enable Windows Defender or install an antivirus.' }
} catch { Add 'av' 'Antivirus installed' 'unknown' 'Could not read antivirus status.' '' }

# --- Firewall (all three profiles) ---
try {
  $fw = Get-NetFirewallProfile -EA Stop
  $off = ($fw | Where-Object { -not $_.Enabled } | ForEach-Object { $_.Name }) -join ', '
  if (-not $off) { Add 'fw' 'Firewall' 'pass' 'Firewall is on for all profiles.' '' }
  else { Add 'fw' 'Firewall' 'fail' "Firewall is OFF for: $off" 'Turn the firewall on for every profile in Windows Security > Firewall.' }
} catch { Add 'fw' 'Firewall' 'unknown' 'Could not read firewall status.' '' }

# --- Remote Desktop (RDP) exposure ---
try {
  $deny = (Get-ItemProperty 'HKLM:\System\CurrentControlSet\Control\Terminal Server' -Name fDenyTSConnections -EA Stop).fDenyTSConnections
  if ($deny -eq 1) { Add 'rdp' 'Remote Desktop (RDP)' 'pass' 'Remote Desktop is disabled (good if you do not use it).' '' }
  else { Add 'rdp' 'Remote Desktop (RDP)' 'warn' 'Remote Desktop is ENABLED — a common attack target.' 'If you do not use RDP, disable it: Settings > System > Remote Desktop = Off.' }
} catch { Add 'rdp' 'Remote Desktop (RDP)' 'unknown' 'Could not read RDP status.' '' }

# --- Guest account ---
try {
  $g = Get-LocalUser -Name 'Guest' -EA Stop
  if (-not $g.Enabled) { Add 'guest' 'Guest account' 'pass' 'The built-in Guest account is disabled.' '' }
  else { Add 'guest' 'Guest account' 'fail' 'The Guest account is ENABLED.' 'Disable it: run "net user guest /active:no" in an admin terminal.' }
} catch { Add 'guest' 'Guest account' 'unknown' 'Could not read the Guest account.' '' }

# --- SMBv1 (legacy file-sharing protocol, EternalBlue) ---
try {
  $smb = Get-SmbServerConfiguration -EA Stop
  if (-not $smb.EnableSMB1Protocol) { Add 'smb1' 'SMBv1 protocol' 'pass' 'The obsolete SMBv1 protocol is disabled.' '' }
  else { Add 'smb1' 'SMBv1 protocol' 'fail' 'SMBv1 is ENABLED (exploited by WannaCry/EternalBlue).' 'Disable it: Windows Features > uncheck "SMB 1.0/CIFS File Sharing Support".' }
} catch { Add 'smb1' 'SMBv1 protocol' 'unknown' 'Could not read SMB config (try running as administrator).' '' }

# --- BitLocker disk encryption (needs admin) ---
try {
  $bl = Get-BitLockerVolume -MountPoint $env:SystemDrive -EA Stop
  if ($bl.ProtectionStatus -eq 'On') { Add 'bl' 'Disk encryption (BitLocker)' 'pass' 'Your system drive is encrypted.' '' }
  else { Add 'bl' 'Disk encryption (BitLocker)' 'warn' 'System drive is NOT encrypted.' 'Turn on BitLocker (or Device Encryption) so a stolen laptop cannot be read.' }
} catch { Add 'bl' 'Disk encryption (BitLocker)' 'unknown' 'Needs administrator to check disk encryption.' 'Re-run this scan from an admin terminal to check BitLocker.' }

# --- Screen lock on resume ---
try {
  $active = (Get-ItemProperty 'HKCU:\Control Panel\Desktop' -Name ScreenSaveActive -EA SilentlyContinue).ScreenSaveActive
  $secure = (Get-ItemProperty 'HKCU:\Control Panel\Desktop' -Name ScreenSaverIsSecure -EA SilentlyContinue).ScreenSaverIsSecure
  if ($secure -eq '1') { Add 'lock' 'Lock screen on idle' 'pass' 'Your screen locks and asks for a password when idle.' '' }
  else { Add 'lock' 'Lock screen on idle' 'warn' 'Screen may not lock automatically when you step away.' 'Settings > Accounts > Sign-in options, and set a screensaver with "On resume, display logon screen".' }
} catch { Add 'lock' 'Lock screen on idle' 'unknown' 'Could not read lock settings.' '' }

# --- Windows Update recency ---
try {
  $last = (Get-HotFix -EA Stop | Sort-Object InstalledOn -Descending | Select-Object -First 1).InstalledOn
  if ($last) {
    $days = [int]((Get-Date) - $last).TotalDays
    if ($days -le 45) { Add 'upd' 'Windows updates' 'pass' "Last update $days day(s) ago." '' }
    else { Add 'upd' 'Windows updates' 'warn' "Last update was $days days ago." 'Check for updates: Settings > Windows Update.' }
  } else { Add 'upd' 'Windows updates' 'unknown' 'Could not determine last update date.' '' }
} catch { Add 'upd' 'Windows updates' 'unknown' 'Could not read update history.' '' }

$out | ConvertTo-Json -Compress
"""


def main():
    if not sys.platform.startswith("win"):
        print("harden_audit.py targets Windows. Skipping.")
        return

    print("[harden 1/2] Auditing your Windows security configuration (read-only)...")
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", PS],
            capture_output=True,
            text=True,
            timeout=180,
        )
        raw = proc.stdout.strip()
        checks = json.loads(raw) if raw else []
        if isinstance(checks, dict):
            checks = [checks]
    except Exception as e:
        print(f"      Audit failed: {e}")
        checks = []

    with open(os.path.join(HERE, "harden_audit.json"), "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=2)

    counts = {"pass": 0, "warn": 0, "fail": 0, "unknown": 0}
    for c in checks:
        counts[c.get("status", "unknown")] = (
            counts.get(c.get("status", "unknown"), 0) + 1
        )
    print(
        f"[harden 2/2] {counts['pass']} pass · {counts['warn']} warn · "
        f"{counts['fail']} fail -> harden_audit.json"
    )
    for c in checks:
        if c.get("status") in ("fail", "warn"):
            print(f"          [{c['status'].upper()}] {c['title']}: {c['detail']}")

    try:
        import build_my_dashboard

        build_my_dashboard.main()
    except Exception as e:
        print(f"      (dashboard step: {e})")


if __name__ == "__main__":
    main()
