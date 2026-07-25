"""
STAGE 2 — Audit the Python packages on YOUR machine (real CVEs).

This is the fastest way to get REAL, confirmed vulnerability findings about
your own computer. It uses pip-audit, the official tool from the Python
Packaging Authority, which checks every installed package against the real
PyPI Advisory + OSV vulnerability databases.

    python audit_python.py

If pip-audit isn't installed, this script tells you the one command to
install it. It changes nothing — it only reads your installed package list.

Output: python_audit.json + refreshes my_dashboard.html
"""

import json
import shutil
import subprocess
import sys


def _python():
    """Resolve a real Python interpreter. When packaged as an .exe, sys.executable
    is the .exe itself, so fall back to whatever python is on the system."""
    if getattr(sys, "frozen", False):
        return shutil.which("python") or shutil.which("py") or "python"
    return sys.executable


def main():
    print("[py 1/2] Auditing installed Python packages against real CVE data...")
    pyexe = _python()

    # pip-audit emits JSON directly. --progress-spinner off keeps output clean.
    cmd = [pyexe, "-m", "pip_audit", "-f", "json", "--progress-spinner", "off"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except Exception as e:
        print(f"      pip-audit failed to run: {e}")
        return

    raw = proc.stdout.strip()
    if not raw:
        err = proc.stderr or ""
        if "No module named" in err or "not be found" in err.lower():
            print(
                "      pip-audit is not installed. Install it with:\n"
                "          pip install pip-audit\n"
                "      then run this again."
            )
        else:
            print("      No output from pip-audit (network issue?). stderr:")
            print(err[:400])
        return

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        print("      Could not parse pip-audit output.")
        return

    # normalize: newer pip-audit wraps results under "dependencies"
    deps = data.get("dependencies", data) if isinstance(data, dict) else data

    findings = []
    for dep in deps:
        vulns = dep.get("vulns", []) or []
        for v in vulns:
            findings.append(
                {
                    "package": dep.get("name", "?"),
                    "version": dep.get("version", "?"),
                    "vuln_id": v.get("id", "?"),
                    "fix_versions": ", ".join(v.get("fix_versions", []) or [])
                    or "none listed",
                    "description": (v.get("description", "") or "")[:200],
                }
            )

    with open("python_audit.json", "w", encoding="utf-8") as f:
        json.dump(findings, f, indent=2)

    if findings:
        print(
            f"[py 2/2] Found {len(findings)} real vulnerabilities across your Python packages "
            f"-> python_audit.json"
        )
        for x in findings[:5]:
            print(
                f"          {x['package']} {x['version']}  {x['vuln_id']}  "
                f"(fix: {x['fix_versions']})"
            )
    else:
        print(
            "[py 2/2] No known vulnerabilities in your Python packages. Clean bill of health."
        )

    try:
        import build_my_dashboard

        build_my_dashboard.main()
    except Exception as e:
        print(f"      (dashboard step: {e})")


if __name__ == "__main__":
    main()
