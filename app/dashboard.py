"""SETU operator console.

Reads the traces produced by scripts/run_year.py and presents them the way a
DISCOM control-room operator and a cooperative administrator would use them.

    streamlit run app/dashboard.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"

INK, AMBER, GREEN, TEAL, CORAL, MAUVE = (
    "#141B2E", "#F2A626", "#3B9E67", "#2196A8", "#D9584A", "#C77DBA")

st.set_page_config(page_title="SETU Operator Console", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown(f"""
<style>
 .stApp {{ background:{INK}; }}
 h1,h2,h3,h4,p,span,label,div {{ color:#E8ECF3 !important; }}
 .kpi {{ background:#1F2A47; border-radius:10px; padding:14px 16px; }}
 .kpi .v {{ font-size:28px; font-weight:700; line-height:1.1; }}
 .kpi .l {{ font-size:12px; color:#9BA6BC !important; }}
 .tag {{ display:inline-block; padding:3px 10px; border-radius:12px;
        font-size:12px; font-weight:700; }}
 [data-testid="stMetricValue"] {{ color:#F2A626 !important; }}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load():
    s = json.loads((RESULTS / "summary.json").read_text())
    t = dict(np.load(RESULTS / "traces_fair.npz"))
    c = {}
    if (RESULTS / "traces_control.npz").exists():
        c = dict(np.load(RESULTS / "traces_control.npz"))
    lad = {}
    if (RESULTS / "ladder.json").exists():
        lad = json.loads((RESULTS / "ladder.json").read_text())
    ex = {}
    if (RESULTS / "experiments.json").exists():
        ex = json.loads((RESULTS / "experiments.json").read_text())
    return s, t, c, lad, ex


try:
    S, T, C, L, X = load()
except FileNotFoundError:
    st.error("No results found. Run `python scripts/run_year.py` first.")
    st.stop()

SPD = 96


def kpi(col, value, label, colour=AMBER):
    col.markdown(
        f"<div class='kpi'><div class='v' style='color:{colour}'>{value}</div>"
        f"<div class='l'>{label}</div></div>", unsafe_allow_html=True)


# ----------------------------------------------------------------- header
left, right = st.columns([3, 1])
left.markdown("## SETU · Operator Console")
left.caption("Feeder DT-4471 · 400 households + 30 micro-enterprises · "
             "315 kVA distribution transformer · 250 kWh / 125 kW community battery")
right.markdown(
    f"<div style='text-align:right;margin-top:18px'>"
    f"<span class='tag' style='background:{GREEN};color:#0B1220'>SIMULATION · 365 DAYS</span>"
    f"</div>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Reliability", "Evening replay", "Fairness ledger", "Method & economics",
     "How honest is this?"])

# ------------------------------------------------------------- reliability
with tab1:
    c = st.columns(4)
    kpi(c[0], f"{S['critical_energy_availability_pct']}%",
        f"Critical-supply availability (baseline {S['baseline_critical_energy_availability_pct']}%)", GREEN)
    kpi(c[1], f"−{S['unserved_critical_energy_reduction_pct']}%",
        "Unserved critical energy vs baseline", AMBER)
    kpi(c[2], f"{S['baseline_outage_h_per_day']} → {S['setu_full_outage_h_per_day']}",
        "Full outage hours per day", TEAL)
    # Not "peak shaved": during scarcity the baseline breaker is open, so its
    # peak is demand waiting behind it, not import that SETU avoided.
    kpi(c[3], f"{S['baseline_unserved_critical_mwh_yr']} → "
              f"{S['setu_unserved_critical_mwh_yr']}",
        "Unserved critical energy, MWh/yr", MAUVE)

    st.write("")
    a, b = st.columns([3, 2])

    uc = T["unserved_critical_kw"]
    buc = T["base_unserved_critical_kw"]
    days = uc.size // SPD
    month_idx = ((np.arange(uc.size) // SPD) // 30.5).astype(int).clip(0, 11)
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
             "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    bm = [buc[month_idx == m].sum() * 0.25 / 1000 for m in range(12)]
    sm = [uc[month_idx == m].sum() * 0.25 / 1000 for m in range(12)]

    fig = go.Figure()
    fig.add_bar(x=names, y=bm, name="Baseline (binary feeder control)",
                marker_color="#8E97A8")
    fig.add_bar(x=names, y=sm, name="With SETU", marker_color=AMBER)
    fig.update_layout(
        barmode="group", height=330, template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=36, b=10),
        title="Unserved critical energy by month (MWh)",
        legend=dict(orientation="h", y=-0.18))
    a.plotly_chart(fig, width="stretch")

    b.markdown("#### Where the residual comes from")
    b.markdown(
        f"""Two kinds of scarcity behave very differently.

**Partial caps** — the DISCOM cuts the feeder's import, but some supply
remains. SETU curtails flexible load and the critical tier is served:
**{S.get('cap_setu_unserved_critical_mwh_yr', '—')} MWh/yr** unserved, against
**{S.get('cap_base_unserved_critical_mwh_yr', '—')} MWh/yr** with binary control.

**Total sheds** — upstream supply is lost and the feeder runs as an island on
the {int(S.get('battery_kwh', 250))} kWh battery. Battery energy is the binding
constraint: the tail of long sheds still goes dark —
**{S.get('shed_setu_unserved_critical_mwh_yr', '—')} MWh/yr** unserved against
**{S.get('shed_base_unserved_critical_mwh_yr', '—')} MWh/yr**, and
**{S['setu_full_outage_h_per_day']} h/day** of full outage against
{S['baseline_outage_h_per_day']} h/day.""")
    b.metric("Flexible energy deferred",
             f"{S['flexible_energy_deferred_mwh_yr']} MWh/yr",
             f"{S['deferred_share_of_flexible_pct']}% of flexible load")
    b.caption(f"Pump, charger and machinery energy is paid back after the "
              f"event ({S.get('deferrable_recovered_mwh_yr', '—')} MWh/yr "
              f"recovered, {S.get('deferrable_lapsed_mwh_yr', '—')} lapsed). "
              f"Desert-cooler comfort is lost, not deferred "
              f"({S.get('comfort_energy_lost_mwh_yr', '—')} MWh/yr).")

# ----------------------------------------------------------- evening replay
with tab2:
    scarce_days = sorted({int(i // SPD) for i in np.where(
        T["import_limit_kw"] < 249.9)[0]})
    d = st.select_slider("Day of simulation", options=scarce_days,
                         value=scarce_days[len(scarce_days) // 2])
    sl = slice(d * SPD, (d + 1) * SPD)
    t = np.arange(SPD) / 4

    crit, flex = T["critical_kw"][sl], T["flexible_kw"][sl]
    curt, pv = T["curtail_kw"][sl], T["pv_kw"][sl]
    lim, imp = T["import_limit_kw"][sl], T["import_kw"][sl]
    dis, soc = T["discharge_kw"][sl], T["soc_kwh"][sl]

    f = go.Figure()
    f.add_scatter(x=t, y=crit, name="Tier 0 critical", stackgroup="s",
                  line=dict(width=0), fillcolor=GREEN)
    f.add_scatter(x=t, y=flex - curt, name="Flexible served", stackgroup="s",
                  line=dict(width=0), fillcolor="#3C4F74")
    f.add_scatter(x=t, y=curt, name="Flexible curtailed", stackgroup="s",
                  line=dict(width=0), fillcolor=CORAL)
    f.add_scatter(x=t, y=lim, name="DISCOM import limit",
                  line=dict(color=AMBER, width=3, dash="dash"))
    f.add_scatter(x=t, y=dis, name="Battery discharge",
                  line=dict(color=MAUVE, width=2))
    f.add_scatter(x=t, y=pv, name="Rooftop PV",
                  line=dict(color="#C9D44B", width=2))
    f.update_layout(height=400, template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=10, r=10, t=36, b=10),
                    title=f"Day {d} · feeder power (kW) by hour",
                    xaxis_title="hour", legend=dict(orientation="h", y=-0.28))
    st.plotly_chart(f, width="stretch")

    g = go.Figure()
    g.add_scatter(x=t, y=soc, name="State of charge",
                  line=dict(color=TEAL, width=3), fill="tozeroy",
                  fillcolor="rgba(33,150,168,0.18)")
    g.update_layout(height=220, template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=10, r=10, t=34, b=10),
                    title="Community battery state of charge (kWh)",
                    xaxis_title="hour", showlegend=False)
    st.plotly_chart(g, width="stretch")

    shed = lim < 1e-6
    c = st.columns(4)
    kpi(c[0], f"{shed.sum() * 0.25:.2f} h", "Upstream shed duration today", CORAL)
    kpi(c[1], f"{curt.max():.0f} kW", "Peak flexible load curtailed", AMBER)
    kpi(c[2], f"{dis.max():.0f} kW", "Peak battery discharge", MAUVE)
    kpi(c[3], f"{soc.min():.0f} kWh", "Minimum state of charge", TEAL)

# ---------------------------------------------------------- fairness ledger
with tab3:
    c = st.columns(4)
    kpi(c[0], f"{S['gini_mean_steady']}", "Curtailment Gini, SETU (target ≤ 0.25)",
        GREEN if S["gini_mean_steady"] <= 0.25 else AMBER)
    kpi(c[1], f"{S.get('control_gini_mean_steady', '—')}",
        "Gini with fairness constraint OFF (control)", CORAL)
    kpi(c[2], f"{S['ledger_burden_share_mean_pct']:.1f}%",
        "Mean burden share — fraction of own flexible energy taken", AMBER)
    kpi(c[3], f"{S.get('fairness_cost_outage_h_per_day', 0.0)}",
        "Reliability cost of fairness (outage h/day)", TEAL)

    st.write("")
    a, b = st.columns(2)

    fig = go.Figure()
    fig.add_scatter(y=T["daily_gini"], name="Fairness constraint ON",
                    line=dict(color=TEAL, width=2))
    if "daily_gini" in C:
        fig.add_scatter(y=C["daily_gini"], name="Control — constraint OFF",
                        line=dict(color=CORAL, width=2))
    fig.add_hline(y=0.25, line=dict(color=AMBER, dash="dash"),
                  annotation_text="target 0.25")
    fig.update_layout(height=330, template="plotly_dark",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=36, b=10),
                      title="Rolling 30-day curtailment Gini",
                      xaxis_title="day", legend=dict(orientation="h", y=-0.2))
    a.plotly_chart(fig, width="stretch")

    h = go.Figure()
    h.add_histogram(x=T["burden_share"] * 100, nbinsx=34, name="Fairness ON",
                    marker_color=TEAL, opacity=0.78)
    if "burden_share" in C:
        h.add_histogram(x=C["burden_share"] * 100, nbinsx=34, name="Control",
                        marker_color=CORAL, opacity=0.6)
    h.update_layout(barmode="overlay", height=330, template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=10, r=10, t=36, b=10),
                    title="Distribution of burden share across participants (%)",
                    xaxis_title="% of own flexible energy curtailed",
                    legend=dict(orientation="h", y=-0.2))
    b.plotly_chart(h, width="stretch")

    st.info(
        "Fairness is measured as **burden share** — the fraction of a "
        "connection's own fresh flexible demand that SETU has curtailed — not "
        "absolute kWh, which is unequal by construction across connections "
        "with very different flexible load. Paid-back deferred energy is left "
        "out of both sides so curtailment cannot dilute its own burden. The "
        "fairness constraint narrows the gap but does not reach the 0.25 "
        "target. The ledger is published monthly to members as the "
        "accountability metric.")

# ------------------------------------------------------- method & economics
with tab4:
    a, b = st.columns(2)
    a.markdown("#### Method")
    a.markdown(f"""
- **{S['days_simulated']} days** at 15-minute resolution, {S['connections']} connections
- Load synthesised **bottom-up from appliances**; ACs, fridges and geysers
  are **thermal models** with comfort limits, so cold load pickup is emergent
- {S['total_pv_kwp']} kWp of rooftop PV with a daily cloud index and clear-sky geometry
- The **same realisation** drives baseline and SETU; each has its own plant
- The controller **does not see the future**: it observes the import limit
  now and samples outages from a prior learned from outage history
- Forecast: rolling **quantile GBM**, conformally calibrated
  ({S.get('forecast_1h_coverage_raw_pct', '—')}% → {S.get('forecast_1h_coverage_conformal_pct', '—')}%
  coverage of a nominal 80% band)
- Dispatch: **two-stage stochastic program** with CVaR over reduced scenarios,
  re-solved every 15 min; every outcome measured on the plant, not the plan
- Optimiser invoked on **{S['optimiser_invoked_share_pct']}%** of steps; a
  deterministic rule runs the rest. Solver failures: **{S['solver_failure_share_pct']}%**
""")
    b.markdown("#### Prototype economics (per feeder)")
    b.markdown(f"""
| Item | Value |
|---|---|
| Capex | ₹{S['capex_inr']:,} |
| Capex per connection | ₹{S['capex_inr_per_connection']:,} |
| Value of lost load avoided | ₹{S['voll_avoided_inr_yr']:,}/yr |
| Battery throughput cycles | {S['battery_equivalent_full_cycles_yr']}/yr |
| Battery projected life (rainflow) | {S.get('battery_projected_life_years', '—')} years |
| Peak import in scarcity (SETU) | {S['peak_import_in_scarcity_kw']} kW |
""")
    b.caption("Value of lost load valued at ₹95/kWh residential — the "
              "conservative end of published Indian VoLL estimates. Deferred "
              "pump and charger energy is paid back and is NOT valued as loss.")

    with st.expander("Full results JSON"):
        st.json(S)

# ------------------------------------------------------ honesty / ablation
with tab5:
    st.markdown("#### Every correction, measured")
    st.markdown(
        "The first version of this simulation flattered itself: the controller "
        "could see outages six hours ahead, the plan was reported as the "
        "outcome, curtailed energy vanished and two appliance models were "
        "physically wrong. Each rung below switches on one correction, on the "
        "same realisation, so its effect is measured rather than asserted.")
    if L:
        keys = list(L.keys())
        fig = go.Figure()
        fig.add_bar(x=keys, y=[L[k]["setu_unserved_critical_mwh_yr"] for k in keys],
                    marker_color=AMBER, name="SETU unserved critical (MWh/yr)",
                    text=[f"{L[k]['setu_unserved_critical_mwh_yr']:.2f}" for k in keys],
                    textposition="outside")
        fig.update_layout(height=360, template="plotly_dark",
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          margin=dict(l=10, r=10, t=36, b=10),
                          title="Unserved critical energy under SETU, by rung")
        st.plotly_chart(fig, width="stretch")
        rows = "| Rung | Change | Baseline MWh/yr | SETU MWh/yr | Reduction | Full outage h/day | Gini |\n|---|---|---|---|---|---|---|\n"
        for k in keys:
            r = L[k]
            rows += (f"| {k} | {r['description']} | {r['baseline_unserved_critical_mwh_yr']} | "
                     f"{r['setu_unserved_critical_mwh_yr']} | {r['unserved_critical_energy_reduction_pct']}% | "
                     f"{r['setu_full_outage_h_per_day']} | {r['gini_mean']} |\n")
        st.markdown(rows)
    if X.get("_seed_aggregate"):
        st.markdown("#### Five independent realisations")
        agg = X["_seed_aggregate"]
        names = {
            "setu_unserved_critical_mwh_yr": "Unserved critical energy, SETU (MWh/yr)",
            "baseline_unserved_critical_mwh_yr": "Unserved critical energy, baseline (MWh/yr)",
            "unserved_critical_energy_reduction_pct": "Reduction (%)",
            "critical_energy_availability_pct": "Critical-supply availability, SETU (%)",
            "baseline_critical_energy_availability_pct": "Critical-supply availability, baseline (%)",
            "setu_full_outage_h_per_day": "Full outage, SETU (h/day)",
            "baseline_outage_h_per_day": "Full outage, baseline (h/day)",
            "gini_mean_steady": "Curtailment Gini, steady state",
            "deferred_share_of_flexible_pct": "Flexible energy curtailed (%)"}
        st.markdown("| Metric | Mean | SD | Range |\n|---|---|---|---|\n" + "".join(
            f"| {names.get(k, k)} | {v['mean']} | {v['sd']} | {v['min']} – {v['max']} |\n"
            for k, v in agg.items()))
