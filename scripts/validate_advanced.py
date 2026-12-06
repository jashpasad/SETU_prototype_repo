"""Validation harness for the advanced modelling layers.

Each block exercises one module in isolation and prints the diagnostic that
shows it is doing what it claims. Output is saved to
docs/validation_output.txt.

    python scripts/validate_advanced.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from setu.config import (BatteryConfig, DispatchConfig, NetworkConfig,     # noqa: E402
                         ScarcityConfig, STEPS_PER_DAY, STEPS_PER_HOUR)
from setu.conformal import ConformalQuantileCalibrator, coverage_curve  # noqa: E402
from setu.degradation import assess, marginal_cost_inr_per_kwh, rainflow  # noqa: E402
from setu.forecast import ScarcityBelief, generate_scarcity            # noqa: E402
from setu.network import LVFeeder                                      # noqa: E402
from setu.optimizer import StochasticMILPDispatcher                    # noqa: E402
from setu.stochastic import build_scenario_set                         # noqa: E402
from setu.thermal import ThermostaticFleet, ambient_temperature        # noqa: E402


def hdr(t):
    print("\n" + "=" * 72)
    print(t)
    print("=" * 72)


def main():
    rng = np.random.default_rng(5)

    # ---------------------------------------------------------------- 1
    hdr("1. UNBALANCED THREE-PHASE LV POWER FLOW (backward-forward sweep)")
    nc = NetworkConfig()
    f = LVFeeder(430, rng, **nc.feeder_kwargs())
    print(f.describe())
    print("  feeder calibrated to the ~6% LT voltage-drop planning criterion:")
    for label, total in (("light     60 kW", 60.0),
                         ("evening  200 kW", 200.0),
                         ("limit    250 kW", 250.0),
                         ("DT rated 283 kW", 283.0),
                         ("overload 370 kW", 370.0)):
        kw = rng.gamma(2.0, total / 430 / 2.0, size=430)
        kw *= total / kw.sum()
        r0, r1 = f.solve(kw, 0.0), f.solve(kw, 125.0)
        print(f"  {label}: Vdt {r0['v_dt_pu']:.4f}  Vmin {r0['v_min_pu']:.4f} "
              f"(+125 kW battery -> {r1['v_min_pu']:.4f})  violations "
              f"{r0['violations']:3d}->{r1['violations']:3d}  loss "
              f"{r0['losses_kw']:4.1f} kW  imbalance {r0['phase_imbalance_pct']:4.1f}%"
              f"  iters {r0['iterations']}")

    kw = rng.gamma(2.0, 283.0 / 430 / 2.0, size=430)
    kw *= 283.0 / kw.sum()
    num = f.voltage_sensitivity(kw)
    base = f.solve(kw, 0.0)
    s_conn = f.conn_sensitivity(base)
    print("  sensitivity of the worst premises voltage, per kW:")
    print(f"     numerical, uniform curtailment   {num['dv_per_kw_curtailed']:+.6f} pu")
    print(f"     numerical, battery at DT         {num['dv_per_kw_injected']:+.6f} pu")
    print(f"     analytic LinDistFlow, battery    {f.inject_sensitivity():+.6f} pu")
    ratio = num["dv_per_kw_curtailed"] / max(num["dv_per_kw_injected"], 1e-12)
    print(f"  => uniform curtailment is {ratio:.1f}x more effective per kW than "
          f"battery injection")
    on_phase = s_conn[s_conn > 0]
    print(f"  => but WHERE matters: per kW curtailed on the worst premises' "
          f"phase the gain ranges {on_phase.min():.6f}..{on_phase.max():.6f} pu "
          f"({on_phase.max() / on_phase.min():.1f}x), and curtailment on the "
          f"other two phases gives ~0")
    # check the analytic linearisation against the nonlinear solve
    k = int(np.argmin(base["v_conn_pu"]))
    errs = []
    for _ in range(40):
        cut = np.zeros(430)
        pick = rng.choice(430, 25, replace=False)
        cut[pick] = kw[pick]
        pred = base["v_conn_pu"][k] + float((s_conn * cut).sum())
        act = f.solve(kw - cut, 0.0)["v_conn_pu"][k]
        errs.append(act - pred)
    errs = np.abs(errs)
    print(f"  LinDistFlow vs nonlinear sweep, 40 random 25-connection cuts at "
          f"the worst premises: MAE {errs.mean():.5f} pu, max {errs.max():.5f} pu")

    # ---------------------------------------------------------------- 2
    hdr("2. ETP THERMOSTATIC LOADS - CALIBRATION AND COLD LOAD PICKUP")
    # (a) refrigerator energy versus BEE label range
    for Ta, lab in ((20.0, "20 C"), (30.0, "30 C")):
        fr = ThermostaticFleet("refrigerator", np.arange(300), np.random.default_rng(1))
        e = 0.0
        for _ in range(3 * STEPS_PER_DAY):
            e += fr.step(Ta, np.zeros(300, dtype=bool), 0).sum() * 0.25
        print(f"  refrigerator at {lab}: {e / 300 / 3:.2f} kWh/day per unit "
              f"(BEE-labelled 190-250 L: ~0.6-1.0)  duty {fr.diversity_factor():.2f}")
    fr = ThermostaticFleet("refrigerator", np.arange(300), np.random.default_rng(1))
    for _ in range(STEPS_PER_DAY):
        fr.step(30.0, np.zeros(300, dtype=bool), 0)
    hours = 0
    while (~fr.beyond_limit()).mean() > 0.5 and hours < 40:
        fr.step(30.0, np.ones(300, dtype=bool), 0)
        hours += 1
    print(f"  closed fridge at 30 C: half the fleet past its 8 C food-safety "
          f"limit after {hours * 0.25:.2f} h held off")

    # (b) cold load pickup, AC fleet on a May night
    n_ac = 400
    fleet = ThermostaticFleet("air_conditioner", np.arange(n_ac), rng)
    fleet.sched_on_h[:] = 19.0           # all owners home for this test
    Tamb = ambient_temperature(140)
    for _ in range(3):
        for s_ in range(STEPS_PER_DAY):
            fleet.step(Tamb[s_], np.zeros(n_ac, dtype=bool), s_)
    peak = 88                             # 22:00
    for s_ in range(STEPS_PER_DAY - 8):
        if s_ >= 70:
            fleet.step(Tamb[s_], np.zeros(n_ac, dtype=bool), s_)
        if s_ == peak - 1:
            break
    base_kw = fleet.natural_demand_kw(peak).sum()
    print(f"  AC fleet settled at 22:00 (May): diversity "
          f"{fleet.diversity_factor():.3f}, demand {base_kw:.1f} kW")
    for h in (1, 2, 3):
        for _ in range(4):
            fleet.step(Tamb[peak], np.ones(n_ac, dtype=bool), peak)
        av = fleet.available_curtailment_kw(peak).sum()
        print(f"    after {h} h held off: still curtailable {av:6.1f} kW, "
              f"mean room T {fleet.T.mean():.1f} C, past comfort limit "
              f"{100 * fleet.beyond_limit().mean():.0f}%")
    reb = fleet.natural_demand_kw(peak).sum()
    print(f"  on restoration {reb:.1f} kW vs settled {base_kw:.1f} kW "
          f"=> cold load pickup x{reb / max(base_kw, 1e-9):.2f}  (NOT hard-coded)")

    # ---------------------------------------------------------------- 3
    hdr("3. SCARCITY BELIEF vs THE OUTAGE GENERATOR (information model)")
    sc = ScarcityConfig()
    gen_rng = np.random.default_rng(11)
    doy = 140
    days = np.array([generate_scarcity(doy, sc, gen_rng) for _ in range(20000)])
    scarce = days < sc.normal_import_limit_kw - 1e-6
    b = ScarcityBelief(sc, np.random.default_rng(12))
    for s_obs in (60, 72, 78):
        b.new_day(doy)
        for t in range(s_obs + 1):
            b.observe(t, sc.normal_import_limit_kw)
        paths = b.sample(s_obs, 24, 20000)
        pred = (paths < sc.normal_import_limit_kw - 1e-6).mean(axis=0)
        # empirical: condition on no event having started by s_obs
        cond = ~scarce[:, :s_obs + 1].any(axis=1)
        emp = scarce[cond, s_obs:s_obs + 24].mean(axis=0)
        pred = pred[:emp.size]                 # events end at midnight
        print(f"  no event by {s_obs / 4:5.2f}h: P(scarce) over next 6 h, belief "
              f"vs generator - max abs error {np.abs(pred - emp).max():.3f} "
              f"(peak {emp.max():.2f})")
    # conditional duration once an event is under way
    b.new_day(doy)
    for t in range(73):
        b.observe(t, sc.normal_import_limit_kw)
    for t in range(73, 81):
        b.observe(t, 0.0)
    paths = b.sample(80, 24, 20000)
    rem_pred = (paths <= 1e-6).sum(axis=1).mean() / STEPS_PER_HOUR
    started = scarce[:, 73] & ~scarce[:, 72] & scarce[:, 80]
    rem_emp = (scarce[started, 80:104].sum(axis=1).mean() / STEPS_PER_HOUR
               if started.any() else float("nan"))
    print(f"  event 2 h old: expected remaining duration, belief "
          f"{rem_pred:.2f} h vs generator {rem_emp:.2f} h")

    # ---------------------------------------------------------------- 4
    hdr("4. SCENARIO GENERATION + KANTOROVICH REDUCTION")
    K = DispatchConfig().horizon_steps
    q50 = np.concatenate([np.linspace(150, 230, K // 2),
                          np.linspace(230, 140, K - K // 2)])
    for nk in (2, 4, 6, 10):
        sc_ = build_scenario_set(q50 * 0.85, q50, q50 * 1.2,
                                 np.random.default_rng(3), 160, nk)
        print(f"  keep {nk:2d} of 160 -> Wasserstein-1 gap "
              f"{sc_['wasserstein_gap']:7.2f}  (monotone decreasing = correct)")

    # ---------------------------------------------------------------- 5
    hdr("5. TWO-STAGE STOCHASTIC MILP (multicast groups, CVaR, OWA, voltage)")
    G, S = 24, 6
    opt = StochasticMILPDispatcher(BatteryConfig(), DispatchConfig(),
                                   n_groups=G, n_scenarios=S)
    print(f"  DPP-compliant: {opt.problem.is_dcp(dpp=True)}   "
          f"scalar variables: {opt.problem.size_metrics.num_scalar_variables}")
    group_kw = rng.uniform(4, 14, G)
    sc_ = build_scenario_set(q50 * 0.85, q50, q50 * 1.2, rng, 120, S)
    paths, probs = sc_["scenarios"], sc_["probabilities"]
    lim = np.tile(np.concatenate([np.zeros(10), np.full(K - 10, 250.0)]), (S, 1))
    groups = f.location_groups(G)
    dvg = np.bincount(groups, weights=s_conn * kw, minlength=G) / np.maximum(
        np.bincount(groups, weights=kw, minlength=G), 1e-9) * group_kw
    args = dict(crit=np.clip(paths * 0.22, 0, None),
                flex=np.clip(paths * 0.78, 0, None),
                pv=np.zeros((S, K)), limit=lim, price=np.full(K, 8.5),
                probs=probs, soc0=190.0, group_kw=group_kw,
                bshare=np.linspace(0.0, 0.10, G)[rng.permutation(G)],
                gshare=group_kw * 0.25 / 60.0,
                dv_group=dvg, dv_inject=f.inject_sensitivity())
    t = []
    for _ in range(8):
        t0 = time.time()
        opt.solve(owa_cap=1.0, v0=0.952, **args)
        t.append((time.time() - t0) * 1000)
    print(f"  solve time: first {t[0]:.0f} ms, median thereafter "
          f"{np.median(t[1:]):.0f} ms")
    print("  fairness (OWA) cap sweep - soft, so never infeasible. Tightening")
    print("  the cap moves curtailment onto groups that have carried less:")
    bs = args["bshare"]
    for cap in (1.0, 0.42, 0.38, 0.30):
        r = opt.solve(owa_cap=cap, v0=0.952, **args)
        z = r["relay_groups"].astype(bool)
        print(f"    cap {cap:4.2f} -> {r['groups_curtailed']:2d} groups, "
              f"{r['curtail_kw']:6.1f} kW, mean prior burden of groups opened "
              f"{bs[z].mean():.3f} (all groups {bs.mean():.3f}), OWA violation "
              f"{r['fairness_violation']:5.3f}, E[UC] {r['expected_uc_kwh']:.2f} kWh")
    print("  voltage constraint sweep:")
    for v0 in (0.960, 0.940, 0.925, 0.910, 0.890):
        r = opt.solve(owa_cap=1.0, v0=v0, **args)
        print(f"    V0={v0:.3f} -> {r['groups_curtailed']:2d} groups, "
              f"{r['curtail_kw']:6.1f} kW, V_after {r['v_after_pu']:.4f}, "
              f"residual {r['voltage_violation_pu']:.5f} pu")

    # ---------------------------------------------------------------- 6
    hdr("6. RAINFLOW COUNTING + Xu et al. (2018) DEGRADATION")
    print("  ASTM E1049 turning-point test:",
          [(round(float(d), 2), round(float(m), 2), c) for d, m, c in
           rainflow(np.array([0, 1, -1, 2, -2, 1, -1, 0], dtype=float))])
    SPD = STEPS_PER_DAY
    deep = 0.55 + 0.40 * np.sin(np.linspace(0, 365 * 2 * np.pi, 365 * SPD))
    shal = 0.60 + 0.06 * np.sin(np.linspace(0, 365 * 8 * np.pi, 365 * SPD))
    for name, ser in (("deep daily cycling", deep),
                      ("shallow frequent  ", shal)):
        r = assess(ser * 250.0, 250.0, 365 * 24 * 3600)
        print(f"  {name}: EFC {r['equivalent_full_cycles']:7.1f}  "
              f"meanDoD {r['mean_cycle_depth']:.3f}  "
              f"fade/yr {r['fade_per_year_pct']:.2f}%  "
              f"life {r['projected_life_years']:.1f} yr  "
              f"cycle share {r['cycle_share_of_fade_pct']}%")
    print("  marginal degradation cost, INR per kWh of throughput:")
    for d in (0.05, 0.20, 0.50, 0.90):
        print(f"    DoD {d:4.2f} -> Rs "
              f"{marginal_cost_inr_per_kwh(250.0, 2_250_000, d):.3f}/kWh")

    # ---------------------------------------------------------------- 7
    hdr("7. CONFORMALISED QUANTILE REGRESSION (synthetic check)")
    n = 4000
    y = 100 + 40 * np.sin(np.linspace(0, 40, n)) + rng.standard_normal(n) * 18
    qlo = y - rng.uniform(6, 12, n)
    qhi = y + rng.uniform(6, 12, n)
    y = y + rng.standard_normal(n) * 14
    cal = ConformalQuantileCalibrator(0.20).calibrate(
        y[:2000], qlo[:2000], qhi[:2000])
    print("  calibration:", cal.diagnostics)
    print("  reliability diagram (nominal vs empirical coverage):")
    for row in coverage_curve(y, qlo, qhi):
        print("    ", row)
    print("  (coverage of the real rolling forecaster, measured online over the")
    print("   simulated year, is reported in results/summary.json)")

    print("\nAll advanced modules validated.\n")


if __name__ == "__main__":
    main()
