"""
Security Grade engine — turns all your scan results into ONE letter grade
(A-F) plus a plain-English "top things to fix" list.

This is the ASPM idea in miniature: many signals -> one prioritized answer.
Everyone from a CISO to a first-time user understands a report card.

Reads whatever scan outputs exist and is safe to call anytime.
"""
import json
import os
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    p = Path(HERE) / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def compute():
    harden = _load("harden_audit.json") or []
    pyaudit = _load("python_audit.json")
    posture = _load("my_posture.json")
    startup = _load("startup_audit.json")
    logins = _load("login_audit.json")
    netdata = _load("network_devices.json")
    wifi = _load("wifi_audit.json")

    score = 100
    fixes = []          # each: {title, why, fix, sev}  sev: high|med|low
    scanned = []

    # ---- Windows hardening checks (the heaviest weight) ----
    if harden:
        scanned.append("hardening")
        for c in harden:
            if c.get("status") == "fail":
                score -= 8
                fixes.append({"title": c["title"], "why": c.get("detail", ""),
                              "fix": c.get("fix", ""), "sev": "high"})
            elif c.get("status") == "warn":
                score -= 3
                fixes.append({"title": c["title"], "why": c.get("detail", ""),
                              "fix": c.get("fix", ""), "sev": "med"})

    # ---- vulnerable software packages ----
    if pyaudit is not None:
        scanned.append("apps")
        n = len(pyaudit)
        if n:
            score -= min(20, n)          # cap the damage; many are low severity
            pkgs = sorted({f["package"] for f in pyaudit})
            fixes.append({
                "title": f"Update {len(pkgs)} vulnerable app package(s)",
                "why": "Known security advisories affect: " + ", ".join(pkgs[:6])
                       + ("…" if len(pkgs) > 6 else ""),
                "fix": "pip install --upgrade " + " ".join(pkgs[:8]),
                "sev": "high" if n >= 8 else "med",
            })

    # ---- posture: exposed (non-loopback) listening ports ----
    if posture:
        scanned.append("pc")
        ports = posture.get("ports", []) or []
        exposed = [p for p in ports
                   if str(p.get("LocalAddress", "")) in ("0.0.0.0", "::")]
        if len(exposed) >= 6:
            score -= 4
            fixes.append({
                "title": f"{len(exposed)} services are reachable from your network",
                "why": "Ports listening on 0.0.0.0/:: accept connections from other devices.",
                "fix": "Review the open-ports panel; bind local-only services to 127.0.0.1.",
                "sev": "med",
            })
        # NOTE: KEV product-name matches are deliberately NOT scored — they
        # over-flag (no version check yet), so counting them would be dishonest.

    # ---- brute-force sign-in attempts ----
    if logins and logins.get("available"):
        scanned.append("logins")
        if logins.get("brute_force"):
            score -= 8
            fixes.append({
                "title": "Possible brute-force sign-in attempts detected",
                "why": f"{logins.get('last24', 0)} failed logins in the last 24 hours.",
                "fix": "Use a strong password; if this PC is exposed, disable Remote Desktop.",
                "sev": "high"})

    # ---- suspicious startup / persistence ----
    if startup is not None:
        scanned.append("startup")
        sus = [s for s in startup if s.get("suspicious")]
        if sus:
            score -= 4
            fixes.append({
                "title": f"{len(sus)} suspicious startup item(s)",
                "why": "Programs that auto-run from Temp folders or as scripts — a common malware hiding spot.",
                "fix": "Review them in the Startup panel; disable anything you don't recognize.",
                "sev": "med"})

    # ---- Wi-Fi security ----
    if wifi and wifi.get("has_wifi"):
        scanned.append("wifi")
        if wifi.get("current_open"):
            score -= 8
            fixes.append({
                "title": "You're on an open / unsecured Wi-Fi network",
                "why": f"'{wifi.get('current', {}).get('ssid', '')}' has no encryption — traffic can be intercepted.",
                "fix": "Avoid sensitive activity; use WPA2/WPA3 networks or a VPN.",
                "sev": "high"})
        elif wifi.get("insecure_saved"):
            score -= 3
            fixes.append({
                "title": f"{len(wifi['insecure_saved'])} saved open Wi-Fi network(s)",
                "why": "Saved open networks let 'evil twin' hotspots auto-connect you.",
                "fix": "Forget open networks you don't need: Settings > Wi-Fi > Manage known networks.",
                "sev": "med"})

    # ---- unrecognized network devices ----
    if netdata and netdata.get("new_devices"):
        scanned.append("network")
        n = len(netdata["new_devices"])
        score -= 3
        fixes.append({
            "title": f"{n} unrecognized device(s) joined your network",
            "why": "Devices your scanner had not seen before appeared on your network.",
            "fix": "Identify them in the Network panel; if any are unknown, change your Wi-Fi password.",
            "sev": "med"})

    score = max(0, min(100, score))
    letter = ("A" if score >= 90 else "B" if score >= 80 else
              "C" if score >= 70 else "D" if score >= 60 else "F")

    sev_rank = {"high": 0, "med": 1, "low": 2}
    fixes.sort(key=lambda f: sev_rank.get(f["sev"], 3))

    result = {
        "score": score,
        "letter": letter,
        "top_fixes": fixes[:5],
        "scanned": scanned,
        "has_data": bool(scanned),
    }

    try:
        (Path(HERE) / "grade.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    except Exception:
        pass
    return result


if __name__ == "__main__":
    r = compute()
    print(f"Security grade: {r['letter']}  ({r['score']}/100)")
    for f in r["top_fixes"]:
        print(f"  [{f['sev'].upper()}] {f['title']}")
