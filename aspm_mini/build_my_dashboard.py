"""
Builds my_dashboard.html — YOUR machine's security posture, AbleV Labs branded.

Shows a security grade (A-F), top fixes, a hardening audit mapped to the
MITRE ATT&CK framework, plus your ports, packages, and network devices.

Run any scanner and it refreshes this automatically, or run:
    python build_my_dashboard.py
"""
import json
from pathlib import Path

# ---- AbleV Labs palette (from ablevlabs.com) ----
ACCENT = "#00d4ff"; PURPLE = "#6c3fff"; GOLD = "#e8960a"
GREEN = "#00ff88"; EMBER = "#c23b22"; INK = "#e8edf5"
MUTED = "#5a6480"; DIM = "#2a3050"; ORANGE = "#e0a35a"

# Each hardening check -> the MITRE ATT&CK technique it defends against.
# (CIS Benchmarks now map to ATT&CK; this is the simplified personal version.)
MITRE = {
    "uac":   "T1548 · Elevation Control",
    "av":    "T1562.001 · Impair Defenses",
    "fw":    "T1562.004 · Disable Firewall",
    "rdp":   "T1021.001 · Remote Desktop",
    "guest": "T1078 · Valid Accounts",
    "smb1":  "T1210 · Exploit Remote Svc",
    "bl":    "T1005 · Data on Local System",
    "lock":  "T1078 · Valid Accounts",
    "upd":   "T1190 · Exploit Public App",
}

STATUS_COLOR = {"pass": GREEN, "warn": GOLD, "fail": EMBER, "unknown": MUTED, "info": ACCENT}


def load(path):
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def kpi(label, value, color):
    return (f'<div class="kpi"><div class="v" style="color:{color}">{value}</div>'
            f'<div class="k">{label}</div></div>')


def table(cols, rows, hl=False):
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{"hl" if hl else ""}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


STYLE = """
:root{
  --bg:#04050a; --accent:#00d4ff; --purple:#6c3fff; --gold:#e8960a;
  --green:#00ff88; --ember:#c23b22; --text:#e8edf5; --muted:#5a6480;
  --dim:#2a3050; --border:rgba(0,212,255,.14); --card:rgba(8,14,26,.72);
}
*{margin:0;padding:0;box-sizing:border-box}
body{background:var(--bg);color:var(--text);font-family:'Rajdhani',sans-serif;
     min-height:100vh;overflow-x:hidden;position:relative}
#stars{position:fixed;inset:0;z-index:0;pointer-events:none}
.grid-bg{position:fixed;inset:0;z-index:0;pointer-events:none;
  background-image:linear-gradient(rgba(0,212,255,.04) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(0,212,255,.04) 1px,transparent 1px);
  background-size:64px 64px;
  -webkit-mask-image:radial-gradient(ellipse at 50% 0%,#000 30%,transparent 80%);
  mask-image:radial-gradient(ellipse at 50% 0%,#000 30%,transparent 80%)}
.wrap{position:relative;z-index:2;max-width:1120px;margin:0 auto;padding:40px 22px 60px}
.brand{font-family:'Bebas Neue',sans-serif;font-size:2.5rem;line-height:.9;
  letter-spacing:.015em;color:#fff;text-shadow:0 0 26px rgba(0,212,255,.25)}
.brand .c{color:var(--accent);text-shadow:0 0 18px rgba(0,212,255,.7)}
.sub{font-family:'Space Mono',monospace;font-size:.62rem;letter-spacing:.24em;
  text-transform:uppercase;color:var(--muted);margin:8px 0 26px}
.grade{display:flex;gap:26px;align-items:stretch;background:var(--card);border:1px solid var(--border);
  border-radius:16px;padding:22px;margin-bottom:22px;flex-wrap:wrap;backdrop-filter:blur(6px)}
.badge{border:2px solid var(--dim);border-radius:16px;min-width:158px;padding:16px 26px;
  display:flex;flex-direction:column;align-items:center;justify-content:center}
.badge .ltr{font-family:'Bebas Neue',sans-serif;font-size:5rem;line-height:.85}
.badge .scr{font-family:'Space Mono',monospace;font-size:.62rem;letter-spacing:.14em;color:var(--muted);margin-top:8px}
.fixes{flex:1;min-width:280px}
.fh{font-family:'Space Mono',monospace;font-size:.6rem;letter-spacing:.22em;text-transform:uppercase;
  color:var(--accent);margin-bottom:12px}
.fix{display:flex;gap:12px;padding:9px 0;border-bottom:1px solid rgba(0,212,255,.08)}
.fix .sev{font-family:'Space Mono',monospace;font-size:.54rem;font-weight:700;letter-spacing:.06em;min-width:44px;padding-top:3px}
.fix b{color:var(--text);font-size:1rem;font-weight:600}
.fix .why{color:var(--muted);font-size:.84rem;margin:2px 0;line-height:1.45}
.fix .cmd{color:var(--green);font-size:.8rem;font-family:'Space Mono',monospace;word-break:break-all}
.row{display:flex;gap:13px;flex-wrap:wrap;margin-bottom:22px}
.kpi{background:var(--card);border:1px solid var(--border);border-radius:13px;padding:15px 20px;
  flex:1;min-width:150px;backdrop-filter:blur(6px)}
.kpi .v{font-family:'Rajdhani',sans-serif;font-weight:700;font-size:1.7rem;line-height:1}
.kpi .k{font-family:'Space Mono',monospace;color:var(--muted);font-size:.56rem;letter-spacing:.14em;
  text-transform:uppercase;margin-top:8px}
.panel{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px;
  margin-bottom:20px;backdrop-filter:blur(6px)}
.panel h2{font-family:'Space Mono',monospace;font-size:.62rem;letter-spacing:.2em;text-transform:uppercase;
  color:var(--accent);margin-bottom:15px}
table{width:100%;border-collapse:collapse;font-size:.82rem}
th,td{padding:8px 10px;border-bottom:1px solid rgba(0,212,255,.07);text-align:left}
th{font-family:'Space Mono',monospace;color:var(--muted);font-size:.54rem;letter-spacing:.13em;text-transform:uppercase}
tbody tr:hover{background:rgba(0,212,255,.03)}
table.hl tbody tr:first-child td{color:var(--accent);font-weight:600}
.mono{font-family:'Space Mono',monospace;font-size:.7rem;color:var(--purple);white-space:nowrap}
.note{color:var(--muted);font-size:.84rem;line-height:1.7;margin-top:10px}
.note b{color:#bfe9f6}
code{color:var(--green);font-family:'Space Mono',monospace}
.foot{color:var(--muted);font-size:.8rem;line-height:1.8;margin-top:28px;border-top:1px solid var(--border);padding-top:16px}
.foot b{color:#bfe9f6;font-family:'Space Mono',monospace;font-size:.6rem;letter-spacing:.1em;text-transform:uppercase}
"""

SCRIPT = """
(function(){var c=document.getElementById('stars'),x=c.getContext('2d'),st=[];
function sz(){c.width=innerWidth;c.height=innerHeight;}sz();addEventListener('resize',sz);
for(var i=0;i<130;i++)st.push({x:Math.random(),y:Math.random(),r:Math.random()*1.3+.2,
a:Math.random()*.5+.1,t:Math.random()*6.28,s:Math.random()*.9+.2});
(function loop(){x.clearRect(0,0,c.width,c.height);for(var i=0;i<st.length;i++){var d=st[i];
d.t+=.02*d.s;var tw=d.a*(.6+.4*Math.sin(d.t));x.beginPath();
x.arc(d.x*c.width,d.y*c.height,d.r,0,7);x.fillStyle='rgba(150,210,255,'+tw.toFixed(3)+')';x.fill();}
requestAnimationFrame(loop);})();})();
addEventListener('mousemove',function(e){var gx=(e.clientX/innerWidth-.5)*12,gy=(e.clientY/innerHeight-.5)*12;
document.querySelector('.grid-bg').style.transform='translate('+gx+'px,'+gy+'px)';});
"""


def main():
    posture = load("my_posture.json")
    pyaudit = load("python_audit.json")
    net = load("network_devices.json")
    harden = load("harden_audit.json")
    startup = load("startup_audit.json")
    logins = load("login_audit.json")
    conns = load("connections_audit.json")
    wifi = load("wifi_audit.json")

    if not any([posture, pyaudit, net, harden, startup, logins, conns, wifi]):
        print("      Nothing to show yet — run a scan first.")
        return

    kpis, panels = [], []

    # ---------- security grade ----------
    grade_html = ""
    try:
        import grade as grade_engine
        g = grade_engine.compute()
        gcol = {"A": GREEN, "B": ACCENT, "C": GOLD, "D": ORANGE, "F": EMBER}.get(g["letter"], DIM)
        if g["top_fixes"]:
            sev_c = {"high": EMBER, "med": GOLD, "low": ACCENT}
            fx = "".join(
                f'<div class="fix"><span class="sev" style="color:{sev_c.get(f["sev"], MUTED)}">'
                f'{f["sev"].upper()}</span><div><b>{esc(f["title"])}</b>'
                f'<div class="why">{esc(f["why"])}</div>'
                f'<div class="cmd">{esc(f["fix"])}</div></div></div>'
                for f in g["top_fixes"])
        else:
            fx = '<div class="note">No priority issues in what you have scanned. Nice.</div>'
        grade_html = (
            f'<div class="grade"><div class="badge" style="border-color:{gcol}">'
            f'<div class="ltr" style="color:{gcol}">{g["letter"]}</div>'
            f'<div class="scr">{g["score"]} / 100</div></div>'
            f'<div class="fixes"><div class="fh">Top things to fix</div>{fx}</div></div>')
    except Exception as e:
        grade_html = f'<div class="panel"><div class="note">Grade unavailable: {esc(e)}</div></div>'

    # ---------- hardening audit (with MITRE) ----------
    if harden:
        passes = sum(1 for c in harden if c.get("status") == "pass")
        fails = sum(1 for c in harden if c.get("status") == "fail")
        kpis.append(kpi("Hardening passed", f"{passes}/{len(harden)}", GREEN if not fails else EMBER))
        rows = []
        for c in harden:
            s = c.get("status", "unknown")
            badge = f'<span style="color:{STATUS_COLOR.get(s, MUTED)};font-weight:700">{s.upper()}</span>'
            mitre = f'<span class="mono">{MITRE.get(c.get("id",""), "—")}</span>'
            rows.append((badge, esc(c.get("title", "")), mitre,
                         esc(c.get("detail", "")), esc(c.get("fix", "") or "—")))
        panels.append(("Hardening audit · mapped to MITRE ATT&CK",
            table(["status", "check", "attack technique", "finding", "how to fix"], rows)
            + '<p class="note">A mini <b>CIS Benchmark</b>: is your machine <b>configured</b> securely? '
              'Each row is mapped to the <b>MITRE ATT&amp;CK</b> technique it defends against — the same '
              'framework used in enterprise security operations. Run as administrator for the disk-encryption check.</p>'))

    # ---------- PC posture ----------
    if posture:
        sw = posture.get("software", []); ports = posture.get("ports", [])
        dfn = posture.get("defender", {}); cands = posture.get("kev_candidates", [])
        rtp = dfn.get("RealTimeProtectionEnabled")
        exposed = [p for p in ports if str(p.get("LocalAddress", "")) in ("0.0.0.0", "::")]
        kpis.append(kpi("Programs installed", len(sw), INK))
        kpis.append(kpi("Ports reachable from network", len(exposed), GOLD if exposed else GREEN))
        kpis.append(kpi("Defender real-time", "on" if rtp else "off / 3rd-party", GREEN if rtp else GOLD))

        if ports:
            def pcolor(a):
                return GREEN if a in ("127.0.0.1", "::1") else GOLD
            rows = []
            for p in ports[:26]:
                a = str(p.get("LocalAddress", ""))
                scope = ("local only" if a in ("127.0.0.1", "::1") else "network")
                rows.append((f'<span style="color:{pcolor(a)}">{esc(a)}</span>',
                             esc(p.get("LocalPort", "")),
                             f'<span style="color:{pcolor(a)}">{scope}</span>',
                             esc(p.get("Process", "") or "?")))
            panels.append(("Attack surface · what is listening on your PC",
                table(["address", "port", "exposure", "process"], rows)
                + '<p class="note"><b style="color:#00ff88">local only</b> = reachable only from this PC (safe). '
                  '<b style="color:#e8960a">network</b> = other devices can reach it. Bind services you use locally '
                  'to <code>127.0.0.1</code> to shrink your attack surface.</p>'))

        if cands:
            rows = [(esc(c["installed"]), esc(c["version"] or "?"), f'<span class="mono">{esc(c["cve"])}</span>',
                     esc(c["product"]), f'{c["epss"]:.0%}', "yes" if c["ransomware"] else "no")
                    for c in cands[:15]]
            panels.append(("Products that also appear on the exploited-vulnerability list",
                table(["installed software", "version", "cve", "kev product", "epss", "ransomware"], rows)
                + '<p class="note">A name match is a <b>lead to verify</b>, not a confirmed hole — it does not yet '
                  'compare version numbers, so treat these as "check whether I am patched," not "I am vulnerable."</p>'))

    # ---------- python audit ----------
    if pyaudit is not None:
        kpis.append(kpi("App package vulns", len(pyaudit), EMBER if pyaudit else GREEN))
        if pyaudit:
            rows = [(esc(f["package"]), esc(f["version"]), f'<span class="mono">{esc(f["vuln_id"])}</span>',
                     esc(f["fix_versions"])) for f in pyaudit[:25]]
            panels.append(("Confirmed vulnerabilities in your app packages (pip-audit)",
                table(["package", "installed", "advisory", "fixed in"], rows)
                + '<p class="note">Real advisories from the PyPI/OSV databases — this check <b>does</b> compare '
                  'versions, so it is your most trustworthy result. Fix with <code>pip install --upgrade &lt;package&gt;</code>.</p>'))

    # ---------- new-device alert (prominent) ----------
    if net and net.get("new_devices"):
        nd = net["new_devices"]
        rows = [(f'<span style="color:{EMBER};font-weight:700">NEW</span>',
                 esc(d.get("ip", "")), esc(d.get("vendor", "") or "—"), esc(d.get("host", "")))
                for d in nd]
        panels.append(("⚠ Unrecognized device(s) joined your network · T1200 Hardware Additions",
            table(["", "ip", "vendor", "hostname"], rows)
            + '<p class="note">These devices were not on your network the last time you scanned. '
              'If you recognize them (a new phone, a guest), fine. If not, <b>change your Wi-Fi password.</b></p>'))

    # ---------- failed logins ----------
    if logins:
        if not logins.get("available"):
            panels.append(("Failed sign-in attempts · T1110 Brute Force",
                '<p class="note">Needs administrator to read the Security log. '
                'Right-click <code>Start-ParanoidPenguin.bat</code> → Run as administrator to enable this check.</p>'))
        else:
            bf = logins.get("brute_force")
            kpis.append(kpi("Failed logins (24h)", logins.get("last24", 0),
                            EMBER if bf else (GOLD if logins.get("last24", 0) else GREEN)))
            tu = logins.get("topUsers", []) or []
            rows = [(esc(u.get("user", "?")), esc(u.get("Count", u.get("count", "")))) for u in tu]
            banner = ('<p class="note" style="color:#c23b22"><b>Possible brute-force activity — '
                      'a burst of failed sign-ins.</b></p>') if bf else ''
            panels.append(("Failed sign-in attempts · T1110 Brute Force",
                f'<p class="note">{logins.get("total",0)} failed sign-ins on record · '
                f'{logins.get("last24",0)} in the last 24h · {logins.get("last7",0)} in the last 7 days.</p>'
                + banner
                + (table(["account targeted", "attempts"], rows) if rows else '')))

    # ---------- startup / persistence ----------
    if startup is not None:
        sus = [s for s in startup if s.get("suspicious")]
        kpis.append(kpi("Startup items", len(startup), GOLD if sus else INK))
        rows = []
        for s in startup[:30]:
            flag = (f'<span style="color:{EMBER};font-weight:700">SUSPICIOUS</span>'
                    if s.get("suspicious") else f'<span style="color:{MUTED}">ok</span>')
            rows.append((flag, esc(s.get("name", "")),
                         esc((s.get("command", "") or "")[:70]), esc(s.get("location", ""))))
        panels.append(("Startup / persistence review · T1547 Autostart Execution",
            table(["", "name", "command", "location"], rows)
            + '<p class="note">Everything that auto-runs at boot — where malware hides to survive reboots. '
              '<b style="color:#c23b22">SUSPICIOUS</b> = runs from a Temp folder or is a script; verify anything you don\'t recognize.</p>'))

    # ---------- Wi-Fi audit ----------
    if wifi:
        if not wifi.get("has_wifi"):
            panels.append(("Wi-Fi security · T1557 Adversary-in-the-Middle",
                f'<p class="note">{esc(wifi.get("note", "No Wi-Fi to check."))}</p>'))
        else:
            cur = wifi.get("current", {})
            open_now = wifi.get("current_open")
            ins = wifi.get("insecure_saved", [])
            kpis.append(kpi("Wi-Fi encryption",
                            "open!" if open_now else (cur.get("auth", "?") or "?").split("-")[0],
                            EMBER if open_now else GREEN))
            rows = []
            for p in wifi.get("profiles", [])[:30]:
                ok = p.get("secure")
                badge = (f'<span style="color:{GREEN}">secure</span>' if ok
                         else f'<span style="color:{EMBER};font-weight:700">OPEN</span>')
                rows.append((badge, esc(p.get("name", "")), esc(p.get("auth", ""))))
            banner = (f'<p class="note" style="color:#c23b22"><b>You are on an OPEN network '
                      f'({esc(cur.get("ssid",""))}) — traffic is not encrypted.</b></p>' if open_now else
                      f'<p class="note">Currently on <b>{esc(cur.get("ssid",""))}</b> · '
                      f'{esc(cur.get("auth","") or "unknown")} · signal {esc(cur.get("signal",""))}</p>')
            panels.append(("Wi-Fi security · T1557 Adversary-in-the-Middle",
                banner + (table(["", "saved network", "security"], rows) if rows else '')
                + '<p class="note">Saved <b style="color:#c23b22">OPEN</b> networks are risky — an attacker can '
                  'broadcast a fake hotspot with the same name and your device may auto-connect. Forget the ones you don\'t need.</p>'))

    # ---------- connection monitor ----------
    if conns:
        ext = conns.get("total_external", 0)
        kpis.append(kpi("Live internet connections", ext, ACCENT))
        rows = []
        for p in conns.get("processes", [])[:20]:
            rows.append((esc(p.get("name", "")), p.get("count", 0),
                         esc(", ".join(p.get("hosts", [])[:4]) or "—")))
        panels.append(("Connection monitor · who your PC is talking to · T1071 C2 / T1041 Exfiltration",
            table(["program", "connections", "reaching servers"], rows)
            + f'<p class="note">{ext} live outbound internet connections right now. '
              f'{conns.get("unresolved", 0)} go to servers with no public name — usually cloud/CDN infrastructure, '
              'but a program you don\'t recognize talking to an unnamed server is worth investigating. '
              'This is how analysts catch malware "phoning home."</p>'))

    # ---------- network map ----------
    if net:
        devs = net.get("devices", [])
        kpis.append(kpi("Devices on your network", len(devs), ACCENT))
        rows = []
        for d in devs[:40]:
            tag = (f'<span style="color:{EMBER};font-weight:700">NEW</span> ' if d.get("new") else '')
            rows.append((tag + esc(d.get("ip", "")), esc(d.get("vendor", "") or "—"),
                         esc(d.get("host", "")), ", ".join(p["port"] for p in d.get("ports", [])) or "—"))
        panels.append((f"Network map · {esc(net.get('subnet',''))}",
            table(["ip", "vendor", "hostname", "open ports"], rows)
            + '<p class="note">Everything on the network you own. Unknown devices are the ones worth identifying.</p>'))

    kpi_html = "".join(kpis)
    panel_html = "".join(f'<div class="panel"><h2>{esc(t)}</h2>{c}</div>' for t, c in panels)

    html = (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>AbleV Labs · Security Report</title>'
        '<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link href="https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Rajdhani:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&display=swap" rel="stylesheet">'
        f'<style>{STYLE}</style></head><body>'
        '<canvas id="stars"></canvas><div class="grid-bg"></div>'
        '<div class="wrap">'
        '<span id="lb" style="display:inline-block;background:#fff;border-radius:20px;padding:8px;line-height:0;'
        'box-shadow:0 14px 46px -14px rgba(108,63,255,.6),0 0 0 1px rgba(0,212,255,.18);margin-bottom:12px">'
        '<img src="logo.png" alt="Paranoid Penguin" style="max-height:98px;display:block;border-radius:13px" '
        'onerror="document.getElementById(\'lb\').remove();document.getElementById(\'wm\').style.display=\'block\'"></span>'
        '<div id="wm" class="brand" style="display:none">PARANOID <span class="c">PENGUIN</span></div>'
        '<div class="sub">by Able<span style="color:var(--accent)">V</span>Labs · paranoid so you don\'t have to be · security report</div>'
        f'{grade_html}'
        f'<div class="row">{kpi_html}</div>'
        f'{panel_html}'
        '<div class="foot">'
        '<b>Privacy</b> &nbsp;This report describes your own machine — keep it private. '
        'The <b>.gitignore</b> stops it being uploaded to GitHub.<br>'
        '<b>How to read the grade</b> &nbsp;It rolls every check into one score, then lists the highest-impact fixes first — '
        'the same "many signals, one prioritized answer" idea used in enterprise ASPM.'
        '</div></div>'
        f'<script>{SCRIPT}</script></body></html>'
    )

    Path("my_dashboard.html").write_text(html, encoding="utf-8")
    print("      Refreshed my_dashboard.html")


if __name__ == "__main__":
    main()
