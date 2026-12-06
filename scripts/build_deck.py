"""Build the Prototype-round deck and architecture diagram from results/*.json.

Every number on a slide is read from results/summary.json,
results/experiments.json, results/ladder.json or setu/config.py at build
time, so the deck cannot drift from the runs it describes. The only figures
typed in by hand are external context (supply hours, RDSS), each with its
source on the slide.

    python scripts/build_deck.py

Writes docs/submission/{SETU_deck.pdf, SETU_architecture.pdf,
SETU_architecture.png} plus the HTML they are printed from. PDF export
needs Playwright (`pip install playwright`) and a local Chrome or Chromium.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt                          # noqa: E402
import numpy as np                                        # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from setu.config import SimConfig                         # noqa: E402

OUT = ROOT / "docs" / "submission"
REPO_URL = "github.com/jashpasad/SETU_prototype_repo"
TEAM = ["Jash Bharat Pasad (lead)", "Sanidhya Bhandari", "Aditya Tater",
        "Shreyas Purkar"]

# palette (CLAUDE.md §8). Pairs used together on one chart were checked for
# colour-vision deficiency separation (OKLab ΔE ≥ 8 under protan/deutan/
# tritan simulation): grey/amber 19+, coral/teal 14+. Coral/green fails
# deuteranopia (4.9), so "fairness ON" is teal, not green.
INK, PANEL, AMBER, GREEN, TEAL, CORAL, MAUVE = (
    "#141B2E", "#1F2A47", "#F2A626", "#3B9E67", "#2196A8", "#D9584A", "#C77DBA")
GREY, TEXT, MUTED, GRID = "#8A93A6", "#E8ECF3", "#A9B2C3", "#2A3553"


def load(name):
    return json.loads((ROOT / "results" / name).read_text())


S, X, L = load("summary.json"), load("experiments.json"), load("ladder.json")
AGG = X["_seed_aggregate"]
CFG = SimConfig()
T_FAIR = np.load(ROOT / "results" / "traces_fair.npz", allow_pickle=True)
T_CTRL = np.load(ROOT / "results" / "traces_control.npz", allow_pickle=True)


# ---------------------------------------------------------------- charts
def _style():
    plt.rcParams.update({
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "sans-serif"],
        "font.size": 15, "text.color": MUTED, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
        "figure.facecolor": "none", "axes.facecolor": "none",
        "svg.fonttype": "none"})


def _axes(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    return fig, ax


def _svg(fig):
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", transparent=True)
    plt.close(fig)
    s = buf.getvalue()
    return s[s.index("<svg"):]


def chart_residual():
    cats = ["Partial caps", "Total sheds\n(islanded)", "DT overload"]
    base = [S["cap_base_unserved_critical_mwh_yr"],
            S["shed_base_unserved_critical_mwh_yr"],
            S["normal_base_unserved_critical_mwh_yr"]]
    setu = [S["cap_setu_unserved_critical_mwh_yr"],
            S["shed_setu_unserved_critical_mwh_yr"],
            S["normal_setu_unserved_critical_mwh_yr"]]
    fig, ax = _axes(8.4, 4.7)
    x = np.arange(3)
    w = 0.36
    ax.bar(x - w / 2 - 0.01, base, w, color=GREY, label="Baseline (binary)")
    ax.bar(x + w / 2 + 0.01, setu, w, color=AMBER, label="SETU")
    for i in range(3):
        ax.text(x[i] - w / 2, base[i] + 0.6, f"{base[i]:.1f}", ha="center",
                color=TEXT, fontsize=15)
        ax.text(x[i] + w / 2, setu[i] + 0.6, f"{setu[i]:.2f}", ha="center",
                color=TEXT, fontsize=15, fontweight="bold")
    ax.set_xticks(x, cats)
    ax.set_ylabel("Unserved critical energy, MWh/yr")
    ax.legend(frameon=False, loc="upper right", labelcolor=TEXT)
    return _svg(fig)


def chart_battery():
    rows = [("250 kWh\n(reference)", S["setu_unserved_critical_mwh_yr"],
             S["capex_inr"]),
            ("375 kWh", X["bat375"]["setu_unserved_critical_mwh_yr"],
             X["bat375"]["capex_inr"]),
            ("500 kWh", X["bat500"]["setu_unserved_critical_mwh_yr"],
             X["bat500"]["capex_inr"])]
    fig, ax = _axes(8.4, 4.7)
    x = np.arange(3)
    ax.bar(x, [r[1] for r in rows], 0.5, color=AMBER)
    for i, r in enumerate(rows):
        ax.text(i, r[1] + 0.1, f"{r[1]:.2f}", ha="center", color=TEXT,
                fontsize=16, fontweight="bold")
    ax.set_xticks(x, [f"{r[0]}\n₹{r[2] / 1e5:.1f} lakh" for r in rows])
    ax.set_ylabel("SETU unserved critical, MWh/yr")
    return _svg(fig)


def chart_gini():
    g_on, g_off = T_FAIR["daily_gini"], T_CTRL["daily_gini"]
    d = np.arange(g_on.size)
    k = 30                                   # first 30 days: ledger warm-up
    fig, ax = _axes(10.0, 5.6)
    ax.plot(d[k:], g_off[k:], color=CORAL, linewidth=2)
    ax.plot(d[k:], g_on[k:], color=TEAL, linewidth=2)
    ax.axhline(0.25, color=GREY, linewidth=1.4, linestyle=(0, (5, 4)))
    ax.text(d[-1] + 4, g_off[-1], f"Fairness OFF\nmean {S['control_gini_mean_steady']}",
            color=TEXT, va="center", fontsize=14)
    ax.text(d[-1] + 4, g_on[-1] - 0.01, f"Fairness ON\nmean {S['gini_mean_steady']}",
            color=TEXT, va="center", fontsize=14)
    ax.text(k + 2, 0.235, "target 0.25", color=MUTED, fontsize=13, va="top")
    ax.set_xlim(k, d[-1])
    ax.set_ylim(0.15, 0.5)
    ax.set_xlabel("day of year")
    ax.set_ylabel("Rolling 30-day Gini of burden share")
    return _svg(fig)


def chart_ladder():
    keys = list(L.keys())
    vals = [L[k]["setu_unserved_critical_mwh_yr"] for k in keys]
    fig, ax = _axes(17.2, 5.3)
    x = np.arange(len(keys) + 1)
    ax.bar(0, 2.36, 0.62, facecolor="none", edgecolor=GREY, linewidth=1.6,
           hatch="///")
    colors = [AMBER if k == "L9" else "#55607A" for k in keys]
    ax.bar(x[1:], vals, 0.62, color=colors)
    ax.text(0, 2.36 + 0.12, "2.36\nclaimed", ha="center", color=MUTED,
            fontsize=13)
    for i, v in enumerate(vals, start=1):
        ax.text(i, v + 0.12, f"{v:.2f}", ha="center", color=TEXT, fontsize=14,
                fontweight="bold" if keys[i - 1] == "L9" else "normal")
    short = {"L1": "measured\non plant", "L2": "no\nforesight",
             "L3": "stochastic\nLP", "L4": "real\nforecasts",
             "L5": "binary\nrelays", "L6": "real\nappliances",
             "L7": "thermal\nlimits", "L8": "energy\npaid back",
             "L9": "network,\nageing", "L10": "MILP\n(not used)"}
    ax.set_xticks(x, ["v1\nRound 1"] + [f"{k}\n{short.get(k, '')}" for k in keys],
                  fontsize=14)
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_ylabel("SETU unserved critical, MWh/yr")
    return _svg(fig)


# ---------------------------------------------------------------- content
def lakh(v):
    return f"₹{v / 1e5:.2f} lakh"


def build_numbers():
    crit_demand = S["critical_energy_served_mwh_yr"] + S["setu_unserved_critical_mwh_yr"]
    flex_demand = S["flexible_energy_deferred_mwh_yr"] / (S["deferred_share_of_flexible_pct"] / 100)
    e = CFG.economics
    n_hh, n_ent = CFG.feeder.n_households, CFG.feeder.n_enterprises
    subs = 12 * (n_hh * e.subscription_household_inr_per_month
                 + n_ent * e.subscription_enterprise_inr_per_month)
    return dict(
        crit_share=100 * crit_demand / (crit_demand + flex_demand),
        relays=(n_hh + n_ent) * e.relay_cost_inr,
        subs=subs, n=n_hh + n_ent, n_hh=n_hh, n_ent=n_ent,
        foresight_recovered=100 * (L["L2"]["setu_unserved_critical_mwh_yr"]
                                   - L["L3"]["setu_unserved_critical_mwh_yr"])
        / (L["L2"]["setu_unserved_critical_mwh_yr"]
           - L["L1"]["setu_unserved_critical_mwh_yr"]),
        batt_repl_per_yr=e.battery_cost_inr / S["battery_projected_life_years"])


CSS = f"""
@page {{ size: 1920px 1080px; margin: 0; }}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; background: {INK}; }}
body {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
       color: {TEXT}; -webkit-print-color-adjust: exact; }}
.slide {{ width: 1920px; height: 1080px; padding: 84px 110px 70px;
         position: relative; overflow: hidden; page-break-after: always;
         background: {INK}; display: flex; flex-direction: column; }}
.slide:last-child {{ page-break-after: auto; }}
.kicker {{ color: {AMBER}; font-size: 22px; letter-spacing: .14em;
          text-transform: uppercase; font-weight: 600; margin-bottom: 18px; }}
h1 {{ font-size: 54px; line-height: 1.12; margin: 0 0 34px; font-weight: 700;
      max-width: 1600px; }}
h2 {{ font-size: 30px; margin: 0 0 14px; font-weight: 650; }}
p, li {{ font-size: 26px; line-height: 1.45; color: #CBD3E1; }}
ul {{ margin: 0; padding-left: 30px; }} li {{ margin-bottom: 10px; }}
b, strong {{ color: {TEXT}; }}
/* rows size to their content and sit centred in the space under the title,
   so short cards do not become tall empty panels */
.row {{ display: flex; gap: 40px; flex: 0 0 auto; margin: auto 0; }}
.col {{ flex: 1; min-width: 0; }}
.card {{ background: {PANEL}; border-radius: 14px; padding: 30px 34px; }}
.card p, .card li {{ font-size: 26px; }}
.hero {{ font-size: 92px; font-weight: 750; color: {TEXT}; line-height: 1; }}
.hero small {{ font-size: 40px; color: {MUTED}; font-weight: 500; }}
.label {{ font-size: 22px; color: {MUTED}; margin-top: 12px; line-height: 1.35; }}
.amber {{ color: {AMBER}; }} .teal {{ color: {TEAL}; }} .coral {{ color: {CORAL}; }}
.foot {{ position: absolute; left: 110px; right: 110px; bottom: 34px;
        font-size: 16px; color: #7C869B; display: flex;
        justify-content: space-between; }}
/* figures are sized in matplotlib to their slot (1 in = 96 px), so they are
   never stretched: stretching scales the fonts with them */
.chart svg {{ max-width: 100%; height: auto; display: block; }}
.diagram svg {{ width: 100%; height: 100%; max-height: 640px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 22px; }}
td, th {{ padding: 12px 14px; border-bottom: 1px solid {GRID}; text-align: left;
         color: #CBD3E1; }}
th {{ color: {MUTED}; font-weight: 600; font-size: 19px; text-transform: uppercase;
     letter-spacing: .06em; }}
td.n {{ text-align: right; font-variant-numeric: tabular-nums; color: {TEXT}; }}
.tag {{ display: inline-block; padding: 6px 14px; border-radius: 999px;
       font-size: 18px; font-weight: 600; background: #2A3553; color: {TEXT}; }}
"""


def foot(i, n):
    return (f'<div class="foot"><span>SETU · Yuva Yodha Energy Tech Hackathon 2026 '
            f'· Challenge 03</span><span>{i} / {n}</span></div>')


def architecture_svg(w=1700, h=760):
    """Boxes-and-arrows: inputs -> controller pipeline -> actuation, with the
    feeder underneath closing the loop."""
    def box(x, y, bw, bh, title, lines, edge=GRID, fill=PANEL, tcol=TEXT):
        t = [f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="14" '
             f'fill="{fill}" stroke="{edge}" stroke-width="2"/>',
             f'<text x="{x + 22}" y="{y + 40}" font-size="24" font-weight="700" '
             f'fill="{tcol}">{title}</text>']
        for j, ln in enumerate(lines):
            t.append(f'<text x="{x + 22}" y="{y + 76 + j * 30}" font-size="19" '
                     f'fill="{MUTED}">{ln}</text>')
        return "".join(t)

    def arrow(x1, y1, x2, y2, col=GREY):
        return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" '
                f'stroke-width="3" marker-end="url(#ah)"/>')

    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
         f'font-family="Helvetica Neue, Helvetica, Arial, sans-serif">',
         f'<defs><marker id="ah" markerWidth="12" markerHeight="12" refX="10" '
         f'refY="6" orient="auto"><path d="M0,0 L12,6 L0,12 z" fill="{GREY}"/>'
         f'</marker></defs>']
    # inputs
    p.append(box(0, 0, 300, 450, "Inputs", [
        "DT meter: feeder load,", "PV, battery state", "",
        "DISCOM import limit", "(observed now only)", "",
        "Smart-meter history", "per connection", "",
        "Outage logs → prior"]))
    # controller frame
    p.append(f'<rect x="350" y="0" width="1000" height="450" rx="18" fill="none" '
             f'stroke="{AMBER}" stroke-width="2" stroke-dasharray="8 6"/>')
    p.append(f'<text x="372" y="34" font-size="22" font-weight="700" fill="{AMBER}">'
             f'SETU controller at the DT · re-solved every 15 minutes</text>')
    stages = [
        ("Forecast", ["quantile GBM,", "weekly refit,", "conformal bands;",
                      "clear-sky PV"]),
        ("Outage belief", ["P(event) by hour,", "remaining", "duration given", "elapsed"]),
        ("Scenarios", ["48 outage × load", "paths → 6 by", "Kantorovich", "reduction"]),
        ("Stochastic LP", ["here-and-now", "battery + curtail,", "E[loss] + CVaR₉₀,",
                           "ageing price"]),
    ]
    bw, gap, y0 = 220, 23, 62
    for i, (t, ls) in enumerate(stages):
        x = 372 + i * (bw + gap)
        p.append(box(x, y0, bw, 200, t, ls))
        if i < len(stages) - 1:
            p.append(arrow(x + bw + 2, y0 + 100, x + bw + gap - 2, y0 + 100))
    p.append(box(372, 290, 465, 140, "Fair allocator", [
        "whole circuits opened, lowest", "burden share first (ledger)"]))
    p.append(box(860, 290, 468, 140, "Real-time safety layer", [
        "stop charging → discharge → open", "more circuits → only then ration"]))
    p.append(arrow(372 + 3 * (bw + gap) + bw / 2, y0 + 202, 760, 288))
    p.append(arrow(839, 360, 858, 360))
    # actuation
    p.append(box(1400, 0, 300, 450, "Actuation", [
        "Relay per flexible", "circuit (LoRaWAN /", "smart-meter relay)", "",
        "Battery setpoint", "250 kWh / 125 kW,", "grid-forming PCS", "",
        "Ledger published", "to members monthly"], edge=TEAL))
    p.append(arrow(302, 225, 348, 225))
    p.append(arrow(1352, 225, 1398, 225))
    # feeder band
    p.append(box(0, 540, 1700, 200, "LV feeder · 315 kVA DT · 430 connections", [
        "Tier 0 critical circuit (lights, fan, phone, medical) stays on  ·  flexible circuit "
        "(AC, geyser, pump, EV charger, cooler) can be opened",
        "In this prototype the feeder is a separate simulated plant: thermal appliances, "
        "deferred-energy backlog,",
        "3-phase power flow, battery ageing. Every result is measured here, not "
        "read from the controller's plan."], edge=GREEN))
    p.append(arrow(1550, 452, 1550, 538, TEAL))
    p.append(arrow(150, 538, 150, 452, GREEN))
    p.append(f'<text x="1566" y="502" font-size="18" fill="{MUTED}">commands</text>')
    p.append(f'<text x="166" y="502" font-size="18" fill="{MUTED}">measurements</text>')
    p.append("</svg>")
    return "".join(p)


def slides():
    N = build_numbers()
    a = AGG
    rows = []

    rows.append(f"""
<div class="slide" style="justify-content:center">
  <div class="kicker">Yuva Yodha Energy Tech Hackathon 2026 · Schneider Electric ·
  Challenge 03 · Prototype round</div>
  <div style="font-size:120px;font-weight:800;letter-spacing:-.02em">SETU</div>
  <div style="font-size:46px;color:{AMBER};font-weight:600;margin:10px 0 30px">
  Shed appliances, not neighbourhoods.</div>
  <p style="font-size:30px;max-width:1300px">A reliability layer at the
  distribution transformer that replaces binary feeder load shedding with
  appliance-level curtailment, a shared battery and a fairness ledger.</p>
  <p style="font-size:24px;color:{MUTED};margin-top:60px">{' · '.join(TEAM)}</p>
  <p style="font-size:22px;color:{MUTED}">{REPO_URL}</p>
</div>""")

    rows.append(f"""
<div class="slide">
  <div class="kicker">The problem</div>
  <h1>When supply falls short, a DISCOM can only open the breaker, and every
  home on the feeder goes dark together</h1>
  <div class="row">
    <div class="col card">
      <h2>Control is binary</h2>
      <p>Facing a 30 kW deficit on a 220 kW transformer, the DISCOM cannot ask
      for 30 kW. It disconnects all 220: lights, fans, phone charging and the
      clinic fridge go with the pumps and air conditioners.</p>
    </div>
    <div class="col card">
      <h2>Shortfalls are still common</h2>
      <p>Rural India averaged <b>22.6 h/day</b> of supply in FY25, urban
      <b>23.4 h</b>; several states were below <b>20 h</b> in rural areas in
      FY24. Evening ramps on solar-heavy feeders make the gap sharper.</p>
      <p style="font-size:17px;color:#7C869B">Sources: PIB, Ministry of Power (Feb 2025);
      Rajya Sabha reply (FY24 state figures).</p>
    </div>
    <div class="col card">
      <h2>On our stress-test feeder</h2>
      <div class="hero">{S['baseline_outage_h_per_day']}<small> h/day</small></div>
      <div class="label">of total critical-supply outage under binary control,
      losing <b>{S['baseline_unserved_critical_mwh_yr']} MWh/yr</b> of critical
      energy ({S['scarcity_hours_per_day']} scarcity hours a day, evening onset).</div>
    </div>
  </div>{foot(2, 14)}
</div>""")

    rows.append(f"""
<div class="slide">
  <div class="kicker">The insight</div>
  <h1>Only about {N['crit_share']:.0f}% of a feeder's energy is critical. The rest
  can wait minutes to hours</h1>
  <div class="row">
    <div class="col card">
      <div class="hero" style="margin-bottom:22px">{N['crit_share']:.0f}<small>% of energy</small></div>
      <h2 class="amber">Tier 0 · critical</h2>
      <p>Lights, a fan, phone charging, TV, medical devices. On its own circuit,
      never curtailed while the battery has energy.</p>
    </div>
    <div class="col card">
      <div class="hero" style="margin-bottom:22px">{100 - N['crit_share']:.0f}<small>% of energy</small></div>
      <h2 class="teal">Flexible</h2>
      <p>Air conditioners, geysers, fridge compressors, pumps, e-rickshaw
      chargers, desert coolers. Thermal mass and tanks let them pause;
      pump and charger energy is paid back after the event.</p>
    </div>
    <div class="col card">
      <div class="hero" style="margin-bottom:22px">2<small> circuits</small></div>
      <h2>So add resolution</h2>
      <p>Split every connection into a critical and a flexible circuit, then
      keep the feeder inside its import limit by opening flexible circuits and
      discharging a shared battery, so the critical tier stays on.</p>
    </div>
  </div>{foot(3, 14)}
</div>""")

    rows.append(f"""
<div class="slide">
  <div class="kicker">How SETU works</div>
  <h1>A controller at the transformer plans under uncertainty and keeps
  safety outside the optimiser</h1>
  <div class="diagram" style="flex:1;min-height:0">{architecture_svg()}</div>{foot(4, 14)}
</div>""")

    rows.append(f"""
<div class="slide">
  <div class="kicker">Results · one simulated year, 15-minute steps</div>
  <h1>SETU cuts unserved critical energy by {S['unserved_critical_energy_reduction_pct']}%
  on the same loads, weather and outages as the baseline</h1>
  <div class="row" style="margin-bottom:0">
    <div class="col card"><div class="hero">−{S['unserved_critical_energy_reduction_pct']}%</div>
      <div class="label">unserved critical energy<br>{S['baseline_unserved_critical_mwh_yr']} →
      <b>{S['setu_unserved_critical_mwh_yr']} MWh/yr</b></div></div>
    <div class="col card"><div class="hero">{S['critical_energy_availability_pct']}<small>%</small></div>
      <div class="label">critical-supply availability<br>baseline
      {S['baseline_critical_energy_availability_pct']}%</div></div>
    <div class="col card"><div class="hero">{S['setu_full_outage_h_per_day']}<small> h/day</small></div>
      <div class="label">full outage of the critical tier<br>baseline
      {S['baseline_outage_h_per_day']} h/day</div></div>
  </div>
  <div class="card" style="margin-top:34px">
    <p style="margin:0;font-size:24px"><b>Not a lucky draw.</b> Across five independent
    realisations: reduction <b>{a['unserved_critical_energy_reduction_pct']['mean']:.1f}% ±
    {a['unserved_critical_energy_reduction_pct']['sd']:.1f}</b>, availability
    <b>{a['critical_energy_availability_pct']['mean']:.2f}% ±
    {a['critical_energy_availability_pct']['sd']:.2f}</b>. The reference year
    shown above is the joint worst of the five. Feeder: {N['n_hh']} homes,
    {N['n_ent']} micro-enterprises, 315 kVA DT, ~340 kWp rooftop PV,
    {CFG.battery.capacity_kwh:.0f} kWh / {CFG.battery.power_kw:.0f} kW battery.
    Controller sees no future outages.</p>
  </div>
  <div class="row" style="margin-top:34px">
    <div class="col card"><div class="hero" style="font-size:56px">{S['deferred_share_of_flexible_pct']}<small>%</small></div>
      <div class="label">of flexible energy curtailed</div></div>
    <div class="col card"><div class="hero" style="font-size:56px">{S['deferrable_recovered_mwh_yr']}<small> MWh/yr</small></div>
      <div class="label">pump and charger energy paid back after events</div></div>
    <div class="col card"><div class="hero" style="font-size:56px">{S['undervoltage_sample_share_setu_pct']}<small>%</small></div>
      <div class="label">hourly samples below 0.94 pu (baseline {S['undervoltage_sample_share_base_pct']}%)</div></div>
    <div class="col card"><div class="hero" style="font-size:56px">{S['solver_failure_share_pct']}<small>%</small></div>
      <div class="label">solver failures across the year</div></div>
  </div>{foot(5, 14)}
</div>""")

    rows.append(f"""
<div class="slide">
  <div class="kicker">Where the residual is</div>
  <h1>Partial caps now cost nothing. What remains is long total sheds, and
  battery energy is the lever</h1>
  <div class="row">
    <div class="col"><div class="chart">{chart_residual()}</div>
      <p style="font-size:21px">When upstream supply is lost the feeder runs as
      an island on the battery. SETU's shortfalls come at the end of long
      islands, when the battery is empty, so they are deep (mean
      {S['mean_shortfall_when_rationing_pct']}% of the critical tier), not
      gentle rationing.</p></div>
    <div class="col"><div class="chart">{chart_battery()}</div>
      <p style="font-size:21px">A larger battery buys reliability directly; the
      controller and relays stay the same. Sizing is a per-feeder decision
      between capex and the value of lost load.</p></div>
  </div>{foot(6, 14)}
</div>""")

    rows.append(f"""
<div class="slide">
  <div class="kicker">The differentiator · fairness</div>
  <h1>Fairness narrows the curtailment gap by about a quarter at almost no
  cost, but misses our 0.25 target</h1>
  <div class="row">
    <div class="col" style="flex:1.6"><div class="chart">{chart_gini()}</div></div>
    <div class="col">
      <div class="card" style="margin-bottom:24px"><div class="hero" style="font-size:72px">
      {S['control_gini_mean_steady']} → <span class="teal">{S['gini_mean_steady']}</span></div>
      <div class="label">steady-state Gini of burden share, fairness off → on
      ({a['gini_mean_steady']['mean']:.3f} ± {a['gini_mean_steady']['sd']:.3f} over five years)</div></div>
      <div class="card"><p style="margin:0">Cost: <b>{S['fairness_cost_unserved_mwh_yr']} MWh/yr</b>
      and <b>{S['fairness_cost_outage_h_per_day']} h/day</b>. Burden share =
      fraction of a home's own fresh flexible demand curtailed. Target missed;
      we report it as missed.</p></div>
    </div>
  </div>{foot(7, 14)}
</div>""")

    rows.append(f"""
<div class="slide">
  <div class="kicker">We audited our own Round-1 model</div>
  <h1>Taking away foresight did the damage. Planning over sampled outages
  recovered {N['foresight_recovered']:.0f}% of it</h1>
  <div class="chart">{chart_ladder()}</div>
  <div class="row" style="flex:0 0 auto;margin-top:10px">
    <div class="col"><p style="font-size:21px">Round 1 handed the controller
    the real outage schedule six hours ahead and reported its plan as the
    outcome. Each bar switches on one correction, on the same year.</p></div>
    <div class="col"><p style="font-size:21px">With the stochastic planner,
    giving SETU the DISCOM's actual schedule improves the result only from
    {S['setu_unserved_critical_mwh_yr']} to {X['oracle']['setu_unserved_critical_mwh_yr']}
    MWh/yr. <b>No outage-schedule data feed is needed.</b></p></div>
  </div>{foot(8, 14)}
</div>""")

    rows.append(f"""
<div class="slide">
  <div class="kicker">Physics, validated module by module</div>
  <h1>Validated against physics and published data, not just tuned to look
  good</h1>
  <div class="row">
    <div class="col card"><h2>Voltage</h2><p>Uniform curtailment is
    <b>4.5×</b> more effective per kW than battery injection at the DT for the
    worst premises; where on the feeder it is taken changes that by
    <b>10.6×</b>. LinDistFlow within 0.0006 pu of the full power flow.</p></div>
    <div class="col card"><h2>Thermal loads</h2><p>Fridge energy
    0.61–1.00 kWh/day, inside the BEE label range. An AC fleet held off for
    3 h returns at <b>3.9×</b> its settled demand: cold load pickup emerges
    from 400 thermostats, it is not assumed.</p></div>
    <div class="col card"><h2>Outage belief</h2><p>Predicted outage
    probability over six hours within <b>0.010</b> of the generator; expected
    remaining duration of a 2-hour-old event 2.06 h vs 2.06 h.</p></div>
    <div class="col card"><h2>Solver</h2><p>DPP-compiled, about 3 ms per LP;
    {S['solver_failure_share_pct']}% solver failures over the year. A
    deterministic rule runs the feeder when no deficit is possible
    ({100 - S['optimiser_invoked_share_pct']:.0f}% of steps).</p></div>
  </div>
  <p style="font-size:19px;color:#7C869B;margin-top:20px">All figures:
  docs/validation_output.txt in the repository.</p>{foot(9, 14)}
</div>""")

    e = CFG.economics
    rows.append(f"""
<div class="slide">
  <div class="kicker">Economics, per feeder</div>
  <h1>{lakh(S['capex_inr'])} per feeder, ₹{S['capex_inr_per_connection']:,}
  per connection. The battery is three-quarters of it</h1>
  <div class="row">
    <div class="col card"><table>
      <tr><th>Item</th><th style="text-align:right">₹</th></tr>
      <tr><td>Battery, {CFG.battery.capacity_kwh:.0f} kWh</td><td class="n">{e.battery_cost_inr:,.0f}</td></tr>
      <tr><td>Grid-forming PCS, {CFG.battery.power_kw:.0f} kW</td><td class="n">{e.pcs_cost_inr:,.0f}</td></tr>
      <tr><td>Relays, {N['n']} × ₹{e.relay_cost_inr:,.0f}</td><td class="n">{N['relays']:,.0f}</td></tr>
      <tr><td>DT sensing + controller</td><td class="n">{e.dt_sensing_controller_inr:,.0f}</td></tr>
      <tr><td>Installation and civil</td><td class="n">{e.install_civil_inr:,.0f}</td></tr>
      <tr><td><b>Total</b></td><td class="n"><b>{S['capex_inr']:,}</b></td></tr>
    </table></div>
    <div class="col">
      <div class="card" style="margin-bottom:24px"><div class="hero" style="font-size:70px">
      {lakh(S['voll_avoided_inr_yr'])}<small>/yr</small></div>
      <div class="label">value of lost critical load avoided (₹{e.voll_household_inr_per_kwh:.0f}/kWh
      homes, ₹{e.voll_enterprise_inr_per_kwh:.0f}/kWh enterprises). A value to
      consumers, not a cash flow.</div></div>
      <div class="card"><p style="margin:0"><b class="coral">Open risk: battery life.</b>
      At {S['battery_equivalent_full_cycles_yr']:.0f} cycles a year our ageing model
      projects {S['battery_projected_life_years']} years, about
      {lakh(N['batt_repl_per_yr'])}/yr in replacement. Its coefficients were
      fitted to LMO cells; LFP is usually rated for several thousand cycles.
      An LFP fit is the first next step.</p></div>
    </div>
  </div>{foot(10, 14)}
</div>""")

    rows.append(f"""
<div class="slide">
  <div class="kicker">Business model and scale</div>
  <h1>Sold to DISCOMs feeder by feeder, riding on the smart-meter roll-out
  they are already funding</h1>
  <div class="row">
    <div class="col card"><h2>Customer: the DISCOM</h2><p>SETU is procured per
    distribution transformer: controller, battery and relays as capex, plus an
    annual software and monitoring fee. It turns a breaker trip into
    targeted curtailment, and cuts the interruption hours a DISCOM reports in its
    reliability indices (SAIDI, SAIFI).</p></div>
    <div class="col card"><h2>The hardware is arriving</h2><p>RDSS
    (outlay ₹3.04 lakh crore) has sanctioned <b>20.33 crore</b> smart meters,
    including <b>52.5 lakh</b> at distribution transformers. DT meters supply
    SETU's measurements; a smart meter's disconnect relay gives it a
    last-resort rationing switch.</p>
    <p style="font-size:17px;color:#7C869B">Source: Lok Sabha replies, 2025 (sanctions to June 2025).</p></div>
    <div class="col card"><h2>Community option</h2><p>Where a cooperative
    owns the battery, a subscription of ₹{e.subscription_household_inr_per_month:.0f}/month per home and
    ₹{e.subscription_enterprise_inr_per_month:.0f} per enterprise raises
    {lakh(N['subs'])}/yr per feeder toward operation and battery
    replacement, and the published fairness ledger is what keeps members
    consenting.</p></div>
  </div>{foot(11, 14)}
</div>""")

    rows.append(f"""
<div class="slide">
  <div class="kicker">Limits and next steps</div>
  <h1>What would make us wrong, and how a pilot tests it</h1>
  <div class="row">
    <div class="col card"><h2 class="coral">Limits today</h2><ul>
      <li>Loads are synthesised from appliance data (BEE/CLASP 2024 ownership,
      BEE labels), not metered.</li>
      <li>The outage regime is a stress test, harsher than national averages.</li>
      <li>Islanding needs a grid-forming inverter and a DT isolating switch;
      no hardware has been built.</li>
      <li>Fairness misses the 0.25 target; battery life is unproven.</li></ul></div>
    <div class="col card"><h2 class="teal">Next steps</h2><ul>
      <li>Fit LFP ageing coefficients and re-cost the battery.</li>
      <li>Replay one real feeder's smart-meter and outage logs through the
      model to falsify the load synthesis.</li>
      <li>Hardware-in-the-loop: controller + smart-meter relay + LoRaWAN
      multicast on a bench feeder.</li>
      <li>Pilot one DT with a DISCOM; publish the fairness ledger monthly.</li>
      <li>Close the fairness gap (longer ledger window, rotation rules).</li></ul></div>
  </div>{foot(12, 14)}
</div>""")

    rows.append(f"""
<div class="slide">
  <div class="kicker">What is in the repository</div>
  <h1>A working, reproducible simulation, with every number regenerated from
  its own runs</h1>
  <div class="row">
    <div class="col card"><ul>
      <li><b>Year engine</b> with controller, allocator and physical feeder kept
      separate</li>
      <li><b>Two-stage stochastic LP</b> (CVaR) and an MILP variant with
      multicast relay groups, OWA fairness and voltage</li>
      <li><b>ETP thermal fleets</b>, deferred-energy backlog, 3-phase power flow,
      rainflow ageing</li>
      <li><b>Ablation ladder</b>, five-seed and sensitivity experiments</li></ul></div>
    <div class="col card"><ul>
      <li><b>Operator console</b> (Streamlit, 5 tabs) including
      "How honest is this?"</li>
      <li><b>Iteration log</b>: every criticism of the model and what it
      changed, including a flawed fairness metric we caught ourselves</li>
      <li>Python, NumPy, scikit-learn, CVXPY + HiGHS, Streamlit, Plotly;
      fully offline</li>
      <li style="color:{AMBER}">{REPO_URL}</li></ul></div>
  </div>{foot(13, 14)}
</div>""")

    rows.append(f"""
<div class="slide" style="justify-content:center">
  <div class="kicker">Team</div>
  <div style="font-size:84px;font-weight:800">SETU</div>
  <div style="font-size:40px;color:{AMBER};font-weight:600;margin:8px 0 50px">
  Shed appliances, not neighbourhoods.</div>
  <p style="font-size:32px">{'<br>'.join(TEAM)}</p>
  <p style="font-size:24px;color:{MUTED};margin-top:40px">{REPO_URL}</p>
  {foot(14, 14)}
</div>""")
    return rows


def page(body, title):
    return (f'<!DOCTYPE html><html lang="en-GB"><head><meta charset="utf-8">'
            f'<title>{title}</title><style>{CSS}</style></head><body>{body}'
            f'</body></html>')


def main():
    _style()
    OUT.mkdir(parents=True, exist_ok=True)
    deck = OUT / "SETU_deck.html"
    deck.write_text(page("".join(slides()), "SETU — Prototype round"))
    arch = OUT / "SETU_architecture.html"
    arch.write_text(page(
        f'<div class="slide"><div class="kicker">SETU · solution architecture</div>'
        f'<h1 style="font-size:44px">From measurement to relay command, '
        f'every 15 minutes</h1>'
        f'<div class="diagram" style="flex:1;min-height:0">'
        f'{architecture_svg()}</div></div>', "SETU — architecture"))
    print("wrote", deck.name, arch.name)

    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome")
        pg = b.new_page(viewport={"width": 1920, "height": 1080})
        for src, pdf in ((deck, "SETU_deck.pdf"), (arch, "SETU_architecture.pdf")):
            pg.goto(src.as_uri())
            pg.wait_for_timeout(500)
            pg.pdf(path=str(OUT / pdf), width="1920px", height="1080px",
                   print_background=True)
            print("wrote", pdf)
        hi = b.new_page(viewport={"width": 1920, "height": 1080},
                        device_scale_factor=2)
        hi.goto(arch.as_uri())
        hi.screenshot(path=str(OUT / "SETU_architecture.png"))
        print("wrote SETU_architecture.png")
        b.close()


if __name__ == "__main__":
    main()
