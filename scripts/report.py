"""Regenerate the results tables in README.md from results/*.json.

Every number in the README's results section is written by this script, so
it cannot drift from the runs it describes.

    python scripts/report.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else {}


def pm(agg, key, nd=2, suffix=""):
    a = agg.get(key)
    if not a:
        return "—"
    return f"{a['mean']:.{nd}f}{suffix} ± {a['sd']:.{nd}f}"


def main():
    S, L, X = load("summary.json"), load("ladder.json"), load("experiments.json")
    agg = X.get("_seed_aggregate", {})
    out = []

    out.append("### Headline (reference realisation, seed 20261207)\n")
    out.append("| Metric | Baseline (binary feeder control) | SETU |")
    out.append("|---|---|---|")
    rows = [
        ("Critical-supply availability (energy basis)",
         f"{S['baseline_critical_energy_availability_pct']}%",
         f"**{S['critical_energy_availability_pct']}%**"),
        ("Unserved critical energy",
         f"{S['baseline_unserved_critical_mwh_yr']} MWh/yr",
         f"**{S['setu_unserved_critical_mwh_yr']} MWh/yr** "
         f"(−{S['unserved_critical_energy_reduction_pct']}%)"),
        ("— in partial-cap events",
         f"{S['cap_base_unserved_critical_mwh_yr']} MWh/yr",
         f"{S['cap_setu_unserved_critical_mwh_yr']} MWh/yr"),
        ("— in total-shed events (feeder islanded)",
         f"{S['shed_base_unserved_critical_mwh_yr']} MWh/yr",
         f"{S['shed_setu_unserved_critical_mwh_yr']} MWh/yr"),
        ("— outside scarcity events (DT overload)",
         f"{S['normal_base_unserved_critical_mwh_yr']} MWh/yr",
         f"{S['normal_setu_unserved_critical_mwh_yr']} MWh/yr"),
        ("Full outage (>50% of critical tier unserved)",
         f"{S['baseline_outage_h_per_day']} h/day",
         f"**{S['setu_full_outage_h_per_day']} h/day**"),
        ("Any critical shortfall", f"{S['baseline_outage_h_per_day']} h/day",
         f"{S['setu_any_shortfall_h_per_day']} h/day "
         f"(mean shortfall {S['mean_shortfall_when_rationing_pct']}%)"),
        # the baseline breaker is open during scarcity, so its figure is the
        # demand waiting behind it (thermal and backlog build-up), not import
        ("Peak demand the feeder would draw during scarcity → SETU peak import",
         f"{S['peak_net_demand_in_scarcity_kw']} kW (unmet, breaker open)",
         f"{S['peak_import_in_scarcity_kw']} kW"),
        ("Flexible energy curtailed", "—",
         f"{S['flexible_energy_deferred_mwh_yr']} MWh/yr "
         f"({S['deferred_share_of_flexible_pct']}% of flexible load)"),
        ("Deferred pump/charger energy paid back later", "—",
         f"{S['deferrable_recovered_mwh_yr']} MWh/yr "
         f"({S['deferrable_lapsed_mwh_yr']} MWh/yr lapsed)"),
        ("Curtailment Gini, rolling 30 days (target ≤ 0.25)",
         f"{S.get('control_gini_mean_steady', '—')} *(fairness OFF)*",
         f"**{S['gini_mean_steady']}** *(fairness ON)*"),
        ("Reliability cost of the fairness constraint", "—",
         f"{S.get('fairness_cost_unserved_mwh_yr', '—')} MWh/yr, "
         f"{S.get('fairness_cost_outage_h_per_day', '—')} outage h/day"),
        ("Hourly power-flow samples below 0.94 pu",
         f"{S.get('undervoltage_sample_share_base_pct', '—')}%",
         f"{S.get('undervoltage_sample_share_setu_pct', '—')}%"),
        ("Forecast coverage of a nominal 80% band (1 h ahead)", "—",
         f"{S.get('forecast_1h_coverage_raw_pct', '—')}% raw → "
         f"{S.get('forecast_1h_coverage_conformal_pct', '—')}% conformal"),
        ("Battery: throughput cycles · rainflow fade · projected life", "—",
         f"{S['battery_equivalent_full_cycles_yr']}/yr · "
         f"{S['battery_fade_per_year_pct']}%/yr · "
         f"{S['battery_projected_life_years']} years"),
        ("Optimiser invoked · solver failures", "—",
         f"{S['optimiser_invoked_share_pct']}% of steps · "
         f"{S['solver_failure_share_pct']}%"),
        ("Capex", "—", f"₹{S['capex_inr']:,} (₹{S['capex_inr_per_connection']:,} "
         f"per connection)"),
    ]
    out += [f"| {a} | {b} | {c} |" for a, b, c in rows]

    if agg:
        n = sum(1 for k in X if k.startswith("seed"))
        out.append(f"\n### Across {n} independent realisations (mean ± SD)\n")
        out.append("| Metric | Baseline | SETU |")
        out.append("|---|---|---|")
        out.append(f"| Unserved critical energy, MWh/yr | "
                   f"{pm(agg, 'baseline_unserved_critical_mwh_yr')} | "
                   f"{pm(agg, 'setu_unserved_critical_mwh_yr')} |")
        out.append(f"| Reduction | — | "
                   f"{pm(agg, 'unserved_critical_energy_reduction_pct', 1, '%')} |")
        out.append(f"| Critical-supply availability | "
                   f"{pm(agg, 'baseline_critical_energy_availability_pct', 2, '%')} | "
                   f"{pm(agg, 'critical_energy_availability_pct', 2, '%')} |")
        out.append(f"| Full outage, h/day | {pm(agg, 'baseline_outage_h_per_day', 3)} | "
                   f"{pm(agg, 'setu_full_outage_h_per_day', 3)} |")
        out.append(f"| Curtailment Gini (steady state) | — | "
                   f"{pm(agg, 'gini_mean_steady', 3)} |")

    if L:
        out.append("\n### From v1 to v2, one correction at a time\n")
        out.append("Each rung switches on one correction relative to the rung "
                   "above it, on the same realisation. Details in "
                   "[docs/iteration_log.md](docs/iteration_log.md).\n")
        out.append("| Rung | Correction | Baseline MWh/yr | SETU MWh/yr | "
                   "Reduction | Full outage h/day | Gini, year mean |")
        out.append("|---|---|---|---|---|---|---|")
        out.append("| v1 | as submitted in Round 1 (plan reported as outcome) "
                   "| 58.16 | 2.36 | 95.9% | 0.002 | — |")
        for k, r in L.items():
            out.append(f"| {k} | {r['description']} | "
                       f"{r['baseline_unserved_critical_mwh_yr']} | "
                       f"{r['setu_unserved_critical_mwh_yr']} | "
                       f"{r['unserved_critical_energy_reduction_pct']}% | "
                       f"{r['setu_full_outage_h_per_day']} | {r['gini_mean']} |")

    sens = [(k, X[k]) for k in ("oracle", "bat375", "bat500", "overrides_all",
                                "graceful") if k in X]
    if sens and "seed0" in X:
        b0 = X["seed0"]
        out.append("\n### Sensitivities (same realisation as the headline)\n")
        out.append("| Variant | SETU unserved critical MWh/yr | Full outage h/day | "
                   "Capex ₹ |")
        out.append("|---|---|---|---|")
        label = {"oracle": "DISCOM shares its outage schedule in advance",
                 "bat375": "375 kWh / 188 kW battery",
                 "bat500": "500 kWh / 250 kW battery",
                 "overrides_all": "AC and geyser comfort overrides honoured "
                                  "even when islanded",
                 "graceful": "graceful degradation (ration early) on"}
        out.append(f"| reference model | {b0['setu_unserved_critical_mwh_yr']} | "
                   f"{b0['setu_full_outage_h_per_day']} | {b0['capex_inr']:,} |")
        for k, r in sens:
            out.append(f"| {label[k]} | {r['setu_unserved_critical_mwh_yr']} | "
                       f"{r['setu_full_outage_h_per_day']} | {r['capex_inr']:,} |")

    block = "\n".join(out)
    readme = ROOT / "README.md"
    txt = readme.read_text()
    a, b = "<!-- RESULTS:BEGIN -->", "<!-- RESULTS:END -->"
    if a in txt and b in txt:
        pre, rest = txt.split(a, 1)
        _, post = rest.split(b, 1)
        readme.write_text(pre + a + "\n" + block + "\n" + b + post)
        print("README results block updated")
    else:
        print(block)


if __name__ == "__main__":
    main()
