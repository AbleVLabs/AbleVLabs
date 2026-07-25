"""
Run every check end to end — real data only. This is what the weekly
scheduled task runs, and what CLI users can run by hand.

    python run_me.py

  1. real_feeds   — today's live CISA KEV + EPSS threat intel
  2. scan_pc      — inventory your machine vs KEV
  3. audit_python — real CVEs in your packages
  4. harden_audit — mini CIS benchmark (mapped to MITRE ATT&CK)
  5. scan_startup — startup / persistence review
  6. scan_logins  — failed sign-in / brute-force detection (needs admin)
  7. scan_network — network map + new-device alerts (needs nmap)
  8. grade        — roll it all into one A-F security grade

Most people just double-click Start-ParanoidPenguin.bat instead.

Outputs: real_dashboard.html (global) and my_dashboard.html (your machine + grade).
"""
import real_feeds
import scan_pc
import audit_python
import harden_audit
import scan_startup
import scan_logins
import scan_network
import scan_connections
import scan_wifi
import grade

STEPS = [
    ("Global threat intel", real_feeds),
    ("Your PC posture", scan_pc),
    ("Your app packages", audit_python),
    ("Your security configuration", harden_audit),
    ("Startup / persistence", scan_startup),
    ("Failed sign-ins", scan_logins),
    ("Network map + new-device alerts", scan_network),
    ("Live connection monitor", scan_connections),
    ("Wi-Fi security audit", scan_wifi),
]

if __name__ == "__main__":
    print("=== PARANOID PENGUIN — full run (real data only) ===\n")
    for label, mod in STEPS:
        print(f">> {label}")
        try:
            mod.main()
        except Exception as e:
            print(f"   (skipped: {e})")
        print()

    g = grade.compute()
    print(f">> Security grade: {g['letter']}  ({g['score']}/100)")
    print("\n=== Done. Open my_dashboard.html in your browser. ===")
