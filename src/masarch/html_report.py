"""Self-contained interactive HTML blueprint exporter (zero external CDN/JS dependencies).

Renders a clean dark/light responsive dashboard with:
- Interactive layered SVG topology diagram + clickable role & gate inspector
- Architecture & framework comparison score bars
- Per-role token & USD milestone cost breakdown
- Live MAST & privilege governance scorecard
"""
from __future__ import annotations

import html
import json
from typing import Any

from .knowledge import ARCHITECTURES, AUTONOMY_LEVELS, AUTONOMY_RO_DESC, FRAMEWORKS
from .models import Blueprint


def _esc(text: object) -> str:
    return html.escape(str(text or ""), quote=True)


def _safe_json_for_script(obj: object) -> str:
    """Embed JSON safely inside an HTML <script> block (prevents </script> breakout)."""
    raw = json.dumps(obj)
    return raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _build_topology_svg(bp: Blueprint) -> str:
    """Render an interactive layered SVG diagram for ``bp``."""
    nodes: list[dict[str, Any]] = [
        {"key": "human", "title": "Human", "sub": "Approvals & Goals", "badge": "GATE", "tier": 0, "color": "#0284c7"},
    ]
    for a in bp.assignments:
        key = a.role.key
        ag = a.agent.name if a.agent else "Unassigned"
        rw = "RW" if a.role.writes else "RO"
        if key in ("orchestrator", "pm_architect"):
            tier = 1
            col = "#6366f1"
        elif "review" in key or "qa" in key or "security" in key or "test" in key:
            tier = 3
            col = "#059669" if "security" not in key else "#d97706"
        else:
            tier = 2
            col = "#2563eb" if a.role.writes else "#64748b"
        nodes.append({
            "key": key,
            "title": a.role.title[:26],
            "sub": ag[:24],
            "badge": f"{rw} · L{a.autonomy}",
            "tier": tier,
            "color": col,
        })
    if "blackboard" in bp.overlays:
        nodes.append({
            "key": "blackboard",
            "title": "Shared Blackboard",
            "sub": "PLAN.md / SPEC.md",
            "badge": "STATE",
            "tier": 1,
            "color": "#475569",
        })

    by_tier: dict[int, list[dict[str, Any]]] = {}
    for n in nodes:
        t = int(n["tier"])
        by_tier.setdefault(t, []).append(n)

    width = 880
    tier_keys = sorted(by_tier)
    height = max(320, 115 * len(tier_keys) + 40)
    coords: dict[str, tuple[float, float]] = {}

    node_w, node_h = 196, 62
    for row_idx, t in enumerate(tier_keys):
        row = by_tier[t]
        row_y = 32.0 + row_idx * 110.0
        span = width / (len(row) + 1)
        for col_idx, n in enumerate(row, 1):
            cx = span * col_idx
            coords[str(n["key"])] = (cx, row_y + node_h / 2)
            n["x"] = cx - node_w / 2
            n["y"] = row_y

    svg = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="MAS Topology Diagram" '
        'style="max-height:460px;display:block;margin:0 auto;">',
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/></marker></defs>',
    ]

    for e in bp.edges:
        if e.src in coords and e.dst in coords:
            x1, y1 = coords[e.src]
            x2, y2 = coords[e.dst]
            dy = 28.0 if y2 > y1 else (-28.0 if y2 < y1 else 0.0)
            svg.append(
                f'<line x1="{x1:.1f}" y1="{y1 + dy:.1f}" x2="{x2:.1f}" y2="{y2 - dy:.1f}" '
                'stroke="#94a3b8" stroke-width="1.6" stroke-opacity="0.75" marker-end="url(#arrow)"/>'
            )

    for n in nodes:
        k = _esc(n["key"])
        pos_x = float(n["x"])
        pos_y = float(n["y"])
        col = _esc(n["color"])
        clickable = 'class="topo-node" style="cursor:pointer;"' if n["key"] not in ("human", "blackboard") else ""
        svg.append(f'<g {clickable} data-role="{k}" transform="translate({pos_x:.1f},{pos_y:.1f})">')
        svg.append(
            f'<rect width="{node_w}" height="{node_h}" rx="10" fill="var(--surface-2)" '
            f'stroke="{col}" stroke-width="2"/>'
        )
        svg.append(
            f'<text x="12" y="23" fill="var(--fg)" font-size="12.5" font-weight="600">{_esc(n["title"])}</text>'
        )
        svg.append(
            f'<text x="12" y="43" fill="var(--muted)" font-size="11">{_esc(n["sub"])}</text>'
        )
        svg.append(
            f'<rect x="{node_w - 64}" y="30" width="54" height="20" rx="5" fill="{col}" fill-opacity="0.16"/>'
            f'<text x="{node_w - 37}" y="44" text-anchor="middle" fill="{col}" font-size="10" font-weight="600">'
            f'{_esc(n["badge"])}</text>'
        )
        svg.append("</g>")

    svg.append("</svg>")
    return "\n".join(svg)


def render_html(bp: Blueprint) -> str:
    """Render ``bp`` as a self-contained interactive HTML5 document."""
    p = bp.profile
    arch = bp.architecture
    fw = bp.framework
    cost = bp.cost_profile or {}

    roles_payload = [
        {
            "key": a.role.key,
            "title": a.role.title,
            "agent": a.agent.name if a.agent else "Unassigned",
            "writes": a.role.writes,
            "autonomy": a.autonomy_label,
            "desc": AUTONOMY_LEVELS[a.autonomy][1] if a.role.writes else AUTONOMY_RO_DESC[a.autonomy],
            "responsibilities": a.role.responsibilities,
            "gates": a.gates,
            "rationale": a.rationale,
        }
        for a in bp.assignments
    ]

    max_arch = max((s.score for s in bp.architectures), default=100.0) or 100.0
    arch_bars = []
    for s in bp.architectures:
        pct = max(6, min(100, int((s.score / max_arch) * 100)))
        reason = s.reasons[0] if s.reasons else (s.penalties[0] if s.penalties else "—")
        arch_bars.append(
            f'<div class="bar-row"><div class="bar-head"><span><strong>{_esc(s.name)}</strong></span>'
            f'<span class="mono">{s.score:.0f}</span></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct}%"></div></div>'
            f'<div class="bar-note">{_esc(reason)}</div></div>'
        )

    max_fw = max((f.score for f in bp.frameworks[:6]), default=100.0) or 100.0
    fw_bars = []
    for f in bp.frameworks[:6]:
        pct = max(6, min(100, int((f.score / max_fw) * 100)))
        fw_bars.append(
            f'<div class="bar-row"><div class="bar-head"><span><strong>{_esc(f.name)}</strong></span>'
            f'<span class="mono">{f.score:.0f}</span></div>'
            f'<div class="bar-track"><div class="bar-fill alt" style="width:{pct}%"></div></div>'
            f'<div class="bar-note">{_esc(FRAMEWORKS[f.key].notes[:115])}</div></div>'
        )

    cost_rows = []
    for item in cost.get("role_breakdown", []):
        cost_rows.append(
            f'<tr><td><strong>{_esc(item.get("title"))}</strong></td>'
            f'<td class="mono">{_esc(item.get("agent"))}</td>'
            f'<td class="mono num">{int(item.get("input_tokens", 0)):,}</td>'
            f'<td class="mono num">{int(item.get("output_tokens", 0)):,}</td>'
            f'<td class="mono num">${float(item.get("estimated_usd", 0.0)):.3f}</td></tr>'
        )

    warn_banner = ""
    if bp.warnings:
        items = "".join(f"<li>{_esc(w)}</li>" for w in bp.warnings)
        warn_banner = f'<section class="card warn-card"><h3> Governance Warnings ({len(bp.warnings)})</h3><ul>{items}</ul></section>'

    svg_markup = _build_topology_svg(bp)
    usd_range = _esc(cost.get("estimated_milestone_usd_range", "—"))
    mult = _esc(cost.get("relative_token_multiplier", "—"))
    overlays_txt = ", ".join(ARCHITECTURES[o].name for o in bp.overlays) if bp.overlays else "None"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>MAS Blueprint — {_esc(bp.spec.title)}</title>
<style>
:root {{
  --bg: #f8fafc; --surface: #ffffff; --surface-2: #f1f5f9;
  --fg: #0f172a; --muted: #475569; --border: #e2e8f0;
  --accent: #2563eb; --accent-2: #0d9488; --warn-bg: #fffbeb; --warn-border: #f59e0b;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #0b1120; --surface: #111827; --surface-2: #1e293b;
    --fg: #f1f5f9; --muted: #94a3b8; --border: #334155;
    --accent: #60a5fa; --accent-2: #2dd4bf; --warn-bg: #291d09; --warn-border: #d97706;
  }}
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; padding: 28px 20px 56px; background: var(--bg); color: var(--fg);
  font: 14.5px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}}
.wrap {{ max-width: 1120px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}
header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 12px; }}
h1 {{ margin: 0; font-size: 24px; letter-spacing: -0.02em; }}
h2 {{ margin: 0 0 12px; font-size: 16.5px; }}
h3 {{ margin: 0 0 8px; font-size: 15px; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }}
.chip {{
  padding: 3px 10px; border-radius: 999px; background: var(--surface-2);
  border: 1px solid var(--border); font-size: 12px; color: var(--muted);
}}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; }}
.card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }}
.warn-card {{ background: var(--warn-bg); border-color: var(--warn-border); }}
.kpi-label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
.kpi-val {{ font-size: 18px; font-weight: 700; margin-top: 4px; }}
.kpi-sub {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
.two-col {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; }}
@media (max-width: 860px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
.mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; }}
.num {{ text-align: right; }}
.bar-row {{ margin-bottom: 12px; }}
.bar-head {{ display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px; }}
.bar-track {{ height: 7px; background: var(--surface-2); border-radius: 4px; overflow: hidden; }}
.bar-fill {{ height: 100%; background: var(--accent); border-radius: 4px; }}
.bar-fill.alt {{ background: var(--accent-2); }}
.bar-note {{ font-size: 12px; color: var(--muted); margin-top: 3px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
th {{ color: var(--muted); font-weight: 600; font-size: 12px; }}
ul {{ margin: 6px 0 0; padding-left: 18px; }}
li {{ margin-bottom: 4px; }}
.role-tabs {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }}
.role-btn {{
  border: 1px solid var(--border); background: var(--surface-2); color: var(--fg);
  padding: 5px 10px; border-radius: 7px; font-size: 12px; cursor: pointer;
}}
.role-btn.active {{ border-color: var(--accent); color: var(--accent); font-weight: 600; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>MAS Blueprint: {_esc(bp.spec.title)}</h1>
      <div class="chips">
        <span class="chip">Maturity: <strong>{_esc(p.maturity.value)}</strong></span>
        <span class="chip">Size: <strong>{_esc(p.size.value)}</strong></span>
        <span class="chip">Risk: <strong>{_esc(p.risk.value)}</strong></span>
        <span class="chip">Parallelizability: <strong>{_esc(p.parallelizability.value)}</strong></span>
        <span class="chip">Mode: <strong>{_esc(bp.llm_used)}</strong></span>
        {f'<span class="chip">Compliance: <strong>{_esc(", ".join(p.compliance))}</strong></span>' if p.compliance else ""}
      </div>
    </div>
  </header>

  {warn_banner}

  <section class="kpi-grid">
    <div class="card">
      <div class="kpi-label">Architecture</div>
      <div class="kpi-val">{_esc(arch.name)}</div>
      <div class="kpi-sub">Score {arch.score:.0f} · Overlays: {_esc(overlays_txt)}</div>
    </div>
    <div class="card">
      <div class="kpi-label">Framework</div>
      <div class="kpi-val">{_esc(fw.name)}</div>
      <div class="kpi-sub">Score {fw.score:.0f} · {len(bp.assignments)} configured roles</div>
    </div>
    <div class="card">
      <div class="kpi-label">Milestone Cost Est.</div>
      <div class="kpi-val">{usd_range}</div>
      <div class="kpi-sub">{mult}</div>
    </div>
    <div class="card">
      <div class="kpi-label">Safety &amp; Gates</div>
      <div class="kpi-val">{len(bp.global_gates)} Global Gates</div>
      <div class="kpi-sub">Single-writer &amp; human checkpoints</div>
    </div>
  </section>

  <section class="two-col">
    <div class="card">
      <h2>Interactive MAS Topology (click any role node)</h2>
      {svg_markup}
    </div>
    <div class="card">
      <h2>Role &amp; Autonomy Inspector</h2>
      <div class="role-tabs" id="role-tabs"></div>
      <div id="role-detail"></div>
    </div>
  </section>

  <section class="two-col">
    <div class="card">
      <h2>Architecture Scoring</h2>
      {"".join(arch_bars)}
    </div>
    <div class="card">
      <h2>Framework Ranking</h2>
      {"".join(fw_bars)}
    </div>
  </section>

  <section class="two-col">
    <div class="card">
      <h2>Per-Role Token &amp; Cost Breakdown</h2>
      <table>
        <thead><tr><th>Role</th><th>Agent</th><th class="num">In Tokens</th><th class="num">Out Tokens</th><th class="num">Est. USD</th></tr></thead>
        <tbody>{"".join(cost_rows) or '<tr><td colspan="5">No role breakdown available</td></tr>'}</tbody>
      </table>
    </div>
    <div class="card">
      <h2>Global Safety &amp; Approval Gates</h2>
      <ul>{"".join(f"<li>{_esc(g)}</li>" for g in bp.global_gates)}</ul>
      <h3 style="margin-top:14px;">Problem &amp; Core Features</h3>
      <p style="color:var(--muted);margin:4px 0 8px;">{_esc(bp.spec.problem)}</p>
      <ul>{"".join(f"<li>{_esc(ft)}</li>" for ft in bp.spec.features[:6])}</ul>
    </div>
  </section>
</div>
<script>
const ROLES = {_safe_json_for_script(roles_payload)};
const tabsEl = document.getElementById("role-tabs");
const detailEl = document.getElementById("role-detail");

function selectRole(key) {{
  const r = ROLES.find((x) => x.key === key) || ROLES[0];
  if (!r) return;
  document.querySelectorAll(".role-btn").forEach((b) => b.classList.toggle("active", b.dataset.key === r.key));
  detailEl.textContent = "";
  const h = document.createElement("h3");
  h.textContent = `${{r.title}} → ${{r.agent}}`;
  const meta = document.createElement("p");
  meta.className = "mono";
  meta.textContent = `${{r.writes ? "Read-Write" : "Read-Only"}} | ${{r.autonomy}} — ${{r.desc}}`;
  const rlTitle = document.createElement("strong");
  rlTitle.textContent = "Responsibilities:";
  const rl = document.createElement("ul");
  r.responsibilities.forEach((item) => {{ const li = document.createElement("li"); li.textContent = item; rl.appendChild(li); }});
  const glTitle = document.createElement("strong");
  glTitle.textContent = "Approval Gates:";
  const gl = document.createElement("ul");
  r.gates.forEach((item) => {{ const li = document.createElement("li"); li.textContent = item; gl.appendChild(li); }});
  detailEl.append(h, meta, rlTitle, rl, glTitle, gl);
}}

ROLES.forEach((r) => {{
  const btn = document.createElement("button");
  btn.className = "role-btn";
  btn.dataset.key = r.key;
  btn.textContent = r.key;
  btn.addEventListener("click", () => selectRole(r.key));
  tabsEl.appendChild(btn);
}});
document.querySelectorAll(".topo-node").forEach((el) => {{
  el.addEventListener("click", () => selectRole(el.getAttribute("data-role")));
}});
if (ROLES.length) selectRole(ROLES[0].key);
</script>
</body>
</html>
"""


__all__ = ["render_html"]
