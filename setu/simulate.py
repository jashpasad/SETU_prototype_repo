"""Year-long simulation of one feeder, with and without SETU.

Baseline represents what a DISCOM can actually do today: control is binary,
so when demand exceeds the import limit the feeder breaker opens and every
connection on it loses supply - critical load included.

SETU keeps the feeder inside its import limit by curtailing flexible load and
discharging the community battery, so the critical tier stays energised.

Structure (v2)
--------------
Each 15-minute step has three layers, kept strictly apart:

  1. CONTROLLER - sees only what a DT controller could: the current
     measurement, the current import limit, forecasts, and a prior over
     outages. It produces a battery setpoint and a curtailment target.
  2. ALLOCATOR - turns the target into relay positions: whole flexible
     circuits, lowest burden share first (or by multicast group in 'milp').
  3. PLANT - the true feeder. A real-time layer resolves the step against
     realised load, PV and import limit, and appliance temperatures and
     deferred energy evolve. Every reported number comes from here.

The baseline runs its own plant on the same realisation. Random streams are
separated so that changing the controller never changes the weather, the
loads or the outages it is tested against.
"""
from __future__ import annotations

import numpy as np

from .config import (STEPS_PER_DAY, STEPS_PER_HOUR, DT_HOURS, SimConfig)
from .profiles import FeederPopulation, cloud_index
from .forecast import (QuantileNetLoadForecaster, generate_scarcity,
                       horizon_quantiles, ScarcityBelief, LoadForecaster)
from .dispatch import RollingHorizonDispatcher
from .fairness import (FairnessLedger, allocate_curtailment, allocate_binary,
                       priority_order, gini)
from .plant import FeederPlant, battery_limits, realtime_balance
from .optimizer import ScenarioDispatcher
from .stochastic import kantorovich_reduce
from .thermal import ambient_temperature
from . import degradation as degr

FULL_OUTAGE_FRACTION = 0.50
ISSUE_EVERY = 4           # forecast re-issued hourly
PV_DERATE = 0.86          # must match profiles.pv_output
PV_CLOUD_MEAN = 0.775     # mean of (0.55 + 0.45 U), profiles.pv_output


def _price_vector(cfg) -> np.ndarray:
    """Time-of-day energy price, used by the optimiser to value imports."""
    t = np.arange(STEPS_PER_DAY) / STEPS_PER_HOUR
    peak = ((t >= 7) & (t < 11)) | ((t >= 18) & (t < 23))
    p = np.full(STEPS_PER_DAY, cfg.economics.tariff_offpeak_inr_per_kwh)
    p[peak] = cfg.economics.tariff_peak_inr_per_kwh
    return p


def _ar1_paths(q10, q50, q90, n, rng, rho):
    """Sample paths through forecast quantiles with AR(1) latent errors."""
    k = q50.size
    z = np.empty((n, k))
    eps = rng.standard_normal((n, k))
    z[:, 0] = eps[:, 0]
    sd = np.sqrt(1 - rho ** 2)
    for j in range(1, k):
        z[:, j] = rho * z[:, j - 1] + sd * eps[:, j]
    up = (q90 - q50) / 1.2816
    dn = (q50 - q10) / 1.2816
    return np.clip(q50 + z * np.where(z >= 0, up, dn), 0.0, None)


class _WaterDraws:
    """Hot-water draw schedule per water-heater unit, per day.

    Daily hot-water energy is seasonal (winter bathing) and split between a
    morning and an evening draw. Drawn once per day from the driver stream
    and shared by the baseline and SETU plants.
    """

    def __init__(self, n_units, rng):
        self.n, self.rng = n_units, rng
        self.scale = rng.lognormal(0.0, 0.25, n_units)

    def day(self, doy):
        winter = np.exp(-((((doy - 15) % 365)) ** 2) / (2 * 45.0 ** 2))
        winter = max(winter, np.exp(-((doy - 380) ** 2) / (2 * 45.0 ** 2)))
        e = 1.2 * (0.25 + 1.40 * winter) * self.scale          # kWh thermal
        d = np.zeros((self.n, STEPS_PER_DAY))
        if self.n == 0:
            return d
        m0 = (self.rng.uniform(6.0, 8.5, self.n) * STEPS_PER_HOUR).astype(int)
        e0 = (self.rng.uniform(19.0, 21.5, self.n) * STEPS_PER_HOUR).astype(int)
        u = np.arange(self.n)
        for j in (0, 1):                      # morning draw over two steps
            d[u, m0 + j] += 0.35 * e / DT_HOURS
        d[u, e0] += 0.30 * e / DT_HOURS
        return d


# ======================================================================
def run(cfg: SimConfig, enforce_fairness: bool | None = None,
        progress: bool = True) -> dict:
    """Run the simulation and return per-step traces and summary metrics."""
    m, fcfg, bat, dsp = cfg.model, cfg.forecast, cfg.battery, cfg.dispatch
    if enforce_fairness is None:
        enforce_fairness = dsp.enforce_fairness
    dsp.graceful = m.graceful
    if m.load_info == "oracle" and m.appliance_set == "v2" and m.thermal:
        raise ValueError("oracle loads are only defined for the lumped v1 "
                         "load model; thermal demand depends on plant state")

    # the realisation stream is consumed in exactly the v1 order
    rng = np.random.default_rng(cfg.seed)
    pop = FeederPopulation(cfg.feeder, rng, appliance_set=m.appliance_set,
                           thermal=m.thermal)
    rng_drv = np.random.default_rng(cfg.seed + 101)   # weather, water draws
    rng_ctl = np.random.default_rng(cfg.seed + 202)   # controller sampling
    tiebreak = np.random.default_rng(cfg.seed + 303).random(pop.n)

    plant_b = FeederPlant(pop, cfg, cfg.seed + 404)
    plant_s = FeederPlant(pop, cfg, cfg.seed + 404)
    wh_units = (plant_s.fleets["water_heater"].n
                if "water_heater" in plant_s.fleets else 0)
    draws_gen = _WaterDraws(wh_units, rng_drv)

    n = pop.n
    K = dsp.horizon_steps
    N = cfg.days * STEPS_PER_DAY
    normal = cfg.scarcity.normal_import_limit_kw
    price = _price_vector(cfg)
    price_x = np.concatenate([price, price[:K]])

    # weather known one day ahead (forecasts of ambient are good)
    offsets = rng_drv.normal(0.0, cfg.loads.ambient_day_sd_c, cfg.days + 2)
    doys = [((cfg.start_month - 1) * 30 + d) % 365 + 1 for d in range(cfg.days + 2)]
    amb_all = np.concatenate([ambient_temperature(doys[d], STEPS_PER_DAY,
                                                  offsets[d])
                              for d in range(cfg.days + 2)])

    # ---- controller components ----------------------------------------
    legacy = m.engine == "legacy"
    if legacy:
        dispatcher = RollingHorizonDispatcher(bat, dsp)
        old_fc = QuantileNetLoadForecaster()
    else:
        G = cfg.network.n_groups if m.engine == "milp" else 0
        dispatcher = ScenarioDispatcher(bat, dsp, n_scenarios=fcfg.n_scenarios,
                                        n_groups=G,
                                        v_min_pu=cfg.network.v_min_pu)
    belief = ScarcityBelief(cfg.scarcity, rng_ctl)
    lf = LoadForecaster(fcfg)
    ledger = FairnessLedger(n, dsp.fairness_window_days, STEPS_PER_DAY)

    # ---- network ----------------------------------------------------
    net = None
    if m.network or m.engine == "milp":
        from .network import LVFeeder
        net = LVFeeder(n, np.random.default_rng(cfg.seed + 505),
                       **cfg.network.feeder_kwargs())
        pv_share = pop.pv_kwp / max(pop.total_pv_kwp, 1e-9)
        groups = net.location_groups(cfg.network.n_groups)

    # ---- histories (global index) --------------------------------------
    pad = N + 2 * STEPS_PER_DAY
    hist = {"critical": np.zeros(pad), "flexible": np.zeros(pad)}
    pv_hist = np.zeros(pad)

    tr = {k: np.zeros(N) for k in (
        "critical_kw", "flexible_kw", "pv_kw", "import_limit_kw",
        "discharge_kw", "charge_kw", "curtail_kw", "unserved_critical_kw",
        "import_kw", "soc_kwh", "base_unserved_critical_kw",
        "base_unserved_flexible_kw", "base_demand_kw", "gini",
        "planned_curtail_kw", "extra_curtail_kw", "spill_kw",
        "relays_open", "ambient_c", "emergency_override_kw", "rationed_kw")}
    tr["mpc_used"] = np.zeros(N, dtype=bool)
    tr["fallback"] = np.zeros(N, dtype=bool)
    for k in ("v_min_setu", "v_min_base", "viol_setu", "viol_base",
              "v_lin_err"):
        tr[k] = np.full(N, np.nan)
    cov = {k: np.full(pad, np.nan) for k in ("y", "lo_raw", "hi_raw",
                                             "lo_cal", "hi_cal")}
    daily_gini = []
    milp_stats = {"solves": 0, "v_slack_steps": 0, "groups": [],
                  "fair_slack_steps": 0}

    soc = bat.capacity_kwh * bat.soc_init
    c_hat = 0.3
    w_cyc = dsp.w_cycling
    warm = {"net": [], "pv": [], "doy": []}
    hist_v1 = np.full(STEPS_PER_DAY, 60.0)
    fc_cache = None

    for d in range(cfg.days):
        doy = doys[d]
        prof = pop.day_profiles(doy)
        crit_i = prof["critical"]
        def_i, com_i = prof["deferrable"], prof["comfort"]
        crit = crit_i.sum(axis=0)
        pv = pop.pv_output(doy, cloud_index(doy, rng))
        limit = generate_scarcity(doy, cfg.scarcity, rng)
        clear = pop.clear_sky(doy)
        clear_x = np.concatenate([clear, clear[:K]])
        lim_x = np.concatenate([limit, limit[:K]])
        crit_x = np.concatenate([crit, crit[:K]])
        flex_lumped = prof["flexible"].sum(axis=0)
        flex_x = np.concatenate([flex_lumped, flex_lumped[:K]])
        pv_x = np.concatenate([pv, pv[:K]])
        draws_day = draws_gen.day(doy)
        belief.new_day(doy)
        g0 = d * STEPS_PER_DAY

        # ---- forecaster (re)fit at the day boundary ----------------------
        if legacy:
            net_day = crit + flex_lumped - pv
            if d < 14:
                warm["net"].append(net_day); warm["pv"].append(pv)
                warm["doy"].append(np.full(STEPS_PER_DAY, doy))
            elif d == 14:
                old_fc.fit(np.concatenate(warm["net"]),
                           np.concatenate(warm["pv"]),
                           np.concatenate(warm["doy"]))
        elif (m.load_info == "forecast" and d >= fcfg.warmup_days
              and (d - fcfg.warmup_days) % fcfg.retrain_every_days == 0):
            lf.fit(hist, amb_all, g0)

        for s in range(STEPS_PER_DAY):
            g = g0 + s
            hour = s / STEPS_PER_HOUR
            T_amb = amb_all[g]
            draws = {"water_heater": draws_day[:, s]} if wh_units else None

            # ============ BASELINE: binary feeder control ===============
            nat_b, _ = plant_b.natural(s, def_i[:, s], com_i[:, s])
            demand_b = crit[s] + nat_b.sum()
            tr["base_demand_kw"][g] = demand_b
            if demand_b - pv[s] > limit[s] + 1e-6:
                tr["base_unserved_critical_kw"][g] = crit[s]
                tr["base_unserved_flexible_kw"][g] = nat_b.sum()
                drawn_b = plant_b.apply(np.ones(n), T_amb, s, draws)
                base_out = True
            else:
                drawn_b = plant_b.apply(np.zeros(n), T_amb, s, draws)
                base_out = False

            # ============ SETU: measurement ===============================
            nat, curtailable = plant_s.natural(s, def_i[:, s], com_i[:, s],
                                               island=limit[s] <= 1e-6)
            emergency_ok = (nat > 1e-6) & ~curtailable
            flex_now = float(nat.sum())
            belief.observe(s, limit[s])
            hist["critical"][g] = crit[s]
            hist["flexible"][g] = flex_now
            pv_hist[g] = pv[s]
            if clear[s] > 0.15:   # cloud estimate from today's PV so far
                ratio = pv[s] / max(pop.total_pv_kwp * PV_DERATE * clear[s], 1e-6)
                c_hat = 0.7 * c_hat + 0.3 * float(np.clip((1 - ratio) / PV_CLOUD_MEAN, 0, 1))

            prepos = dsp.preposition_start_h <= hour < dsp.preposition_end_h
            soc_target = bat.capacity_kwh * dsp.preposition_soc_target if prepos else 0.0
            max_dis, max_ch = battery_limits(soc, bat)

            # ============ SETU: controller ================================
            plan = None
            mode = "rule"
            if legacy:
                if m.scarcity_info == "oracle":
                    lim_h = lim_x[s:s + K]
                else:
                    lim_h = np.full(K, limit[s])
                fc = horizon_quantiles(old_fc, hist_v1, pv_x[s:s + K], doy, K)
                scale = (np.clip(fc[0.90] / np.maximum(fc[0.50], 1e-3), 0.95, 1.30)
                         if old_fc.fitted else np.ones(K))
                crit_h = crit_x[s:s + K] * scale
                crit_h[0] = crit[s]
                flex_h = flex_x[s:s + K].copy()
                flex_h[0] = flex_now
                act = dispatcher.step(crit=crit_h, flex=flex_h, pv=pv_x[s:s + K],
                                      limit=lim_h, price=price_x[s:s + K],
                                      soc0=soc, normal_limit=normal,
                                      soc_target=soc_target, force_mpc=prepos)
                if act["mode"] == "mpc":
                    plan, mode = act, "mpc"
                elif act["mode"] == "fallback":
                    mode = "fallback"
            else:
                # ---- forecasts ----
                if m.load_info == "oracle":
                    fq = None
                elif lf.fitted:
                    # An edge controller re-issues its forecast hourly and
                    # shifts it in between; step 0 is replaced by measurement.
                    if fc_cache is None or g - fc_cache[0] >= ISSUE_EVERY:
                        fc_cache = (g,) + lf.predict(hist, amb_all, g, K + ISSUE_EVERY)
                    off = g - fc_cache[0]
                    fq = {t: {q: v[off:off + K] for q, v in d_.items()}
                          for t, d_ in fc_cache[1].items()}
                    raw = {t: {q: v[off:off + K] for q, v in d_.items()}
                           for t, d_ in fc_cache[2].items()}
                    h4 = g + 4
                    cov["lo_raw"][h4] = raw["flexible"][0.10][4] + raw["critical"][0.10][4]
                    cov["hi_raw"][h4] = raw["flexible"][0.90][4] + raw["critical"][0.90][4]
                    cov["lo_cal"][h4] = fq["flexible"][0.10][4] + fq["critical"][0.10][4]
                    cov["hi_cal"][h4] = fq["flexible"][0.90][4] + fq["critical"][0.90][4]
                else:
                    fq = _fallback_quantiles(hist, g, K, crit[s], flex_now)
                pv_fc = (pop.total_pv_kwp * PV_DERATE * clear_x[s:s + K]
                         * (1 - c_hat * PV_CLOUD_MEAN))
                pv_fc[0] = pv[s]
                if m.load_info == "oracle":
                    pv_fc = pv_x[s:s + K]

                # ---- should the optimiser run at all? ----
                if m.scarcity_info == "belief":
                    event_ahead = belief.event_possible_within(s, K)
                elif m.scarcity_info == "oracle":
                    event_ahead = bool(np.any(lim_x[s:s + K] < normal - 1e-6))
                else:
                    event_ahead = limit[s] < normal - 1e-6
                if fq is not None:
                    peak90 = fq["critical"][0.90] + fq["flexible"][0.90] - pv_fc
                else:
                    peak90 = crit_x[s:s + K] + flex_x[s:s + K] - pv_fc
                overload = bool(np.any(peak90 > limit[s] - 1e-6))
                if prepos or event_ahead or overload:
                    plan = _plan_stochastic(
                        m, fcfg, dispatcher, belief, rng_ctl, s, K, limit[s],
                        lim_x, fq, crit_x, flex_x, crit[s], flex_now, pv_fc,
                        price_x[s:s + K], soc, soc_target, w_cyc, normal,
                        milp_ctx=(_milp_inputs(net, groups, nat, curtailable,
                                               crit_i[:, s], pv[s] * pv_share,
                                               ledger, plant_s)
                                  if m.engine == "milp" else None))
                    mode = "mpc" if plan is not None else "fallback"
                    if m.engine == "milp" and plan is not None:
                        milp_stats["solves"] += 1
                        milp_stats["groups"].append(plan["groups_curtailed"])
                        milp_stats["v_slack_steps"] += plan["voltage_violation_pu"] > 1e-6
                        milp_stats["fair_slack_steps"] += plan["fairness_violation"] > 1e-6

            if plan is None:
                # deterministic rule: keep the battery full, never curtail
                # ahead of need; the real-time layer protects the limit
                plan = {"discharge_kw": 0.0, "charge_kw": max_ch,
                        "curtail_kw": 0.0}

            # ============ SETU: allocation + real-time plant ==============
            burden = ledger.cumulative_kwh / np.maximum(ledger.available_kwh, 1.0)
            if m.binary_relays:
                if m.engine == "milp" and "relay_groups" in plan:
                    order_g = _group_order(groups, ledger, enforce_fairness)
                    frac = _open_groups(plan["relay_groups"], groups, curtailable)
                    extra_fn = _GroupExtra(groups, order_g, curtailable, nat, frac, emergency_ok)
                else:
                    order = priority_order(burden, nat, enforce_fairness, tiebreak)
                    target = min(plan["curtail_kw"], float((nat * curtailable).sum()))
                    frac = allocate_binary(target, nat, curtailable, order).astype(float)
                    extra_fn = _BinaryExtra(nat, curtailable, order, frac, emergency_ok)
            else:
                target = min(plan["curtail_kw"], flex_now)
                alloc = allocate_curtailment(target, nat, burden,
                                             enforce_fairness=enforce_fairness)
                frac = np.where(nat > 1e-9, alloc / np.maximum(nat, 1e-9), 0.0)
                extra_fn = _ContinuousExtra(nat, burden, enforce_fairness, frac)
            planned_curt = float((nat * frac).sum())
            rt = realtime_balance(crit[s], flex_now - planned_curt, pv[s],
                                  limit[s], plan["discharge_kw"],
                                  plan["charge_kw"], max_dis, max_ch, extra_fn,
                                  ration=plan.get("ration_kw", 0.0)
                                  if dsp.graceful else 0.0)
            frac = extra_fn.frac
            curtailed_i = nat * frac
            drawn = plant_s.apply(frac, T_amb, s, draws)
            # Burden share counts curtailment of FRESH demand against fresh
            # demand. Owed backlog is left out of both sides: counted as
            # "available" it lets a connection's own deferred energy dilute
            # its burden, and re-curtailing it counts the same kWh twice.
            fresh = np.maximum(nat - plant_s.recovering_kw, 0.0)
            ledger.record(fresh * frac * DT_HOURS, fresh * DT_HOURS)

            soc = float(np.clip(
                soc + (rt["charge_kw"] * bat.eta_charge
                       - rt["discharge_kw"] / bat.eta_discharge) * DT_HOURS,
                bat.capacity_kwh * bat.soc_min, bat.capacity_kwh * bat.soc_max))

            # ============ network: sampled full power flow =================
            if net is not None and m.network and s % cfg.network.verify_every_steps == 0:
                uc_frac = rt["unserved_critical_kw"] / max(crit[s], 1e-9)
                kw_s = crit_i[:, s] * (1 - uc_frac) + drawn - pv[s] * pv_share
                r_s = net.solve(kw_s, rt["discharge_kw"] - rt["charge_kw"])
                tr["v_min_setu"][g] = r_s["v_min_pu"]
                tr["viol_setu"][g] = r_s["violations"]
                if not base_out:
                    kw_b = crit_i[:, s] + drawn_b - pv[s] * pv_share
                    r_b = net.solve(kw_b, 0.0)
                    tr["v_min_base"][g] = r_b["v_min_pu"]
                    tr["viol_base"][g] = r_b["violations"]
                if m.engine == "milp" and plan.get("v_after_pu") is not None \
                        and mode == "mpc":
                    tr["v_lin_err"][g] = r_s["v_min_pu"] - plan["v_after_pu"]

            # ============ traces ===========================================
            tr["critical_kw"][g] = crit[s]
            tr["flexible_kw"][g] = flex_now
            tr["pv_kw"][g] = pv[s]
            tr["import_limit_kw"][g] = limit[s]
            tr["discharge_kw"][g] = rt["discharge_kw"]
            tr["charge_kw"][g] = rt["charge_kw"]
            tr["curtail_kw"][g] = float(curtailed_i.sum())
            tr["planned_curtail_kw"][g] = planned_curt
            tr["extra_curtail_kw"][g] = rt["extra_curtail_kw"]
            tr["unserved_critical_kw"][g] = rt["unserved_critical_kw"]
            tr["import_kw"][g] = rt["import_kw"]
            tr["spill_kw"][g] = rt["spill_kw"]
            tr["soc_kwh"][g] = soc
            tr["gini"][g] = ledger.current_gini
            tr["relays_open"][g] = float((frac > 0.5).sum())
            tr["emergency_override_kw"][g] = extra_fn.emergency_kw
            tr["rationed_kw"][g] = rt["rationed_kw"]
            tr["ambient_c"][g] = T_amb
            tr["mpc_used"][g] = mode == "mpc"
            tr["fallback"][g] = mode == "fallback"
            cov["y"][g] = crit[s] + flex_now

            hist_v1 = np.roll(hist_v1, -1)
            hist_v1[-1] = crit[s] + flex_lumped[s] - pv[s]

        # ---- daily: degradation price from the last week of cycling -------
        if m.dynamic_cycling_cost and d >= 7:
            w_cyc = _cycling_weight(tr["soc_kwh"][max(0, g0 - 6 * STEPS_PER_DAY):g0 + STEPS_PER_DAY],
                                    cfg)
        daily_gini.append(ledger.current_gini)
        if progress and (d + 1) % 30 == 0:
            print(f"  simulated day {d + 1}/{cfg.days}", flush=True)

    return {"traces": tr, "population": pop, "ledger": ledger,
            "daily_gini": np.array(daily_gini), "config": cfg,
            "plant_setu": plant_s.comfort(), "plant_base": plant_b.comfort(),
            "coverage": {k: v[:N] for k, v in cov.items()},
            "forecast_log": lf.fit_log, "milp": milp_stats,
            "final_w_cycling": w_cyc}


# ----------------------------------------------------------------------
def _fallback_quantiles(hist, g, K, crit_now, flex_now):
    """Before the forecaster has history: yesterday's value, +/- 20%."""
    out = {}
    for t, now in (("critical", crit_now), ("flexible", flex_now)):
        if g >= STEPS_PER_DAY:
            base = hist[t][g - STEPS_PER_DAY:g - STEPS_PER_DAY + K].copy()
        else:
            base = np.full(K, now)
        base[0] = now
        out[t] = {0.10: base * 0.8, 0.50: base, 0.90: base * 1.2}
    return out


def _plan_stochastic(m, fcfg, dispatcher, belief, rng, s, K, lim_now, lim_x,
                     fq, crit_x, flex_x, crit_now, flex_now, pv_fc, price_h,
                     soc, soc_target, w_cyc, normal, milp_ctx=None):
    """Build the scenario set and solve the two-stage program."""
    n = fcfg.n_scarcity_samples
    if m.scarcity_info == "belief":
        lim_p = belief.sample(s, K, n)
    elif m.scarcity_info == "oracle":
        lim_p = np.tile(lim_x[s:s + K], (n, 1))
    else:
        lim_p = np.full((n, K), lim_now)
    lim_p[:, 0] = lim_now

    if fq is None:     # oracle loads (v1 reproduction only)
        crit_p = np.tile(crit_x[s:s + K], (n, 1))
        flex_p = np.tile(flex_x[s:s + K], (n, 1))
    else:
        crit_p = _ar1_paths(fq["critical"][0.10], fq["critical"][0.50],
                            fq["critical"][0.90], n, rng, fcfg.ar_rho)
        flex_p = _ar1_paths(fq["flexible"][0.10], fq["flexible"][0.50],
                            fq["flexible"][0.90], n, rng, fcfg.ar_rho)
    crit_p[:, 0] = crit_now
    flex_p[:, 0] = flex_now

    # reduce on the joint (limit, net load) path; the limit is weighted up
    # because a missed outage costs far more than a missed load wiggle
    feat = np.hstack([2.0 * lim_p / normal, (crit_p + flex_p - pv_fc) / normal])
    idx, probs = kantorovich_reduce(feat, dispatcher.S)
    if idx.size < dispatcher.S:          # degenerate: pad with zero mass
        extra = np.resize(idx, dispatcher.S - idx.size)
        idx = np.concatenate([idx, extra])
        probs = np.concatenate([probs, np.zeros(extra.size)])
    pv_s = np.tile(pv_fc, (dispatcher.S, 1))
    kw = dict(soc_target=soc_target, w_cycling=w_cyc)
    if milp_ctx is not None:
        kw.update(milp_ctx)
    return dispatcher.solve(crit_p[idx], flex_p[idx], pv_s, lim_p[idx],
                            price_h, probs, soc, **kw)


def _milp_inputs(net, groups, nat, curtailable, crit_now_i, pv_i, ledger, plant):
    """Group-level quantities for the MILP: curtailable kW, burden share and
    linearised voltage gain per group, at the current operating point."""
    G = groups.max() + 1
    avail = nat * curtailable
    group_kw = np.bincount(groups, weights=avail, minlength=G)
    cum = np.bincount(groups, weights=ledger.cumulative_kwh, minlength=G)
    av = np.bincount(groups, weights=ledger.available_kwh, minlength=G)
    bshare = cum / np.maximum(av, 1.0)
    fresh_kw = np.bincount(groups, weights=np.maximum(nat - plant.recovering_kw,
                                                      0.0) * curtailable,
                           minlength=G)
    gshare = fresh_kw * DT_HOURS / np.maximum(av, 1.0)  # same basis as ledger
    load = crit_now_i + nat - pv_i
    base = net.solve(load, 0.0)
    s_conn = net.conn_sensitivity(base)             # pu per kW removed
    dv_group = np.bincount(groups, weights=s_conn * avail, minlength=G)
    mean_share = float(bshare.mean())
    return dict(group_kw=group_kw, bshare=bshare, gshare=gshare,
                owa_cap=4 * max(mean_share * 1.25, 0.01),
                v0=base["v_min_pu"], dv_group=dv_group,
                dv_inject=net.inject_sensitivity())


def _group_order(groups, ledger, enforce_fairness):
    G = groups.max() + 1
    cum = np.bincount(groups, weights=ledger.cumulative_kwh, minlength=G)
    av = np.bincount(groups, weights=ledger.available_kwh, minlength=G)
    share = cum / np.maximum(av, 1.0)
    return np.argsort(share if enforce_fairness else -av, kind="stable")


def _open_groups(z, groups, curtailable):
    return (z[groups].astype(bool) & curtailable).astype(float)


class _BinaryExtra:
    """Real-time extra curtailment: open more whole circuits in order.

    Priority is explicit: the critical tier outranks comfort limits. Circuits
    held closed by a comfort override (a fridge or AC past its excursion
    limit) are opened only if every ordinary circuit is already open and the
    alternative is rationing lights and fans. Each such breach is counted.
    The first version of this engine got the priority backwards and kept
    air conditioners running while it rationed critical load."""
    def __init__(self, nat, curtailable, order, frac, emergency_ok):
        self.nat, self.cur, self.order, self.frac = nat, curtailable, order, frac.copy()
        self.emg = emergency_ok
        self.emergency_kw = 0.0

    def __call__(self, kw):
        before = float((self.nat * self.frac).sum())
        mask = allocate_binary(kw, self.nat, self.cur, self.order,
                               already_open=self.frac > 0.5)
        got = float((self.nat * mask).sum()) - before
        if got < kw - 1e-9 and self.emg.any():
            mask2 = allocate_binary(kw - got, self.nat, self.emg, self.order,
                                    already_open=mask)
            self.emergency_kw = float((self.nat * (mask2 & ~mask)).sum())
            mask = mask2
        self.frac = mask.astype(float)
        return float((self.nat * self.frac).sum()) - before


class _GroupExtra:
    """Real-time extra curtailment by multicast group; comfort-override
    circuits only as a last resort before rationing critical load."""
    def __init__(self, groups, order_g, curtailable, nat, frac, emergency_ok):
        self.groups, self.order_g, self.cur, self.nat = groups, order_g, curtailable, nat
        self.frac = frac.copy()
        self.emg = emergency_ok
        self.emergency_kw = 0.0

    def __call__(self, kw):
        before = float((self.nat * self.frac).sum())
        need = kw
        for pool, is_emg in ((self.cur, False), (self.emg, True)):
            for g in self.order_g:
                if need <= 1e-9:
                    break
                sel = (self.groups == g) & pool & (self.frac < 0.5)
                add = float(self.nat[sel].sum())
                if add <= 1e-9:
                    continue
                self.frac[sel] = 1.0
                need -= add
                if is_emg:
                    self.emergency_kw += add
        return float((self.nat * self.frac).sum()) - before


class _ContinuousExtra:
    """v1 reproduction: fractional water-filling."""
    def __init__(self, nat, burden, fair, frac):
        self.nat, self.burden, self.fair, self.frac = nat, burden, fair, frac.copy()
        self.emergency_kw = 0.0

    def __call__(self, kw):
        rem = self.nat * (1 - self.frac)
        add = allocate_curtailment(kw, rem, self.burden, enforce_fairness=self.fair)
        self.frac = np.where(self.nat > 1e-9,
                             np.clip(self.frac + add / np.maximum(self.nat, 1e-9), 0, 1), 0.0)
        return float(add.sum())


def _cycling_weight(soc_kwh, cfg) -> float:
    """Degradation price per kWh of battery throughput, from rainflow on the
    last week's SoC: the Xu et al. marginal cost at the depth and mean SoC the
    battery is actually cycling at, instead of a fixed constant."""
    cyc = degr.rainflow(np.clip(soc_kwh / cfg.battery.capacity_kwh, 0, 1))
    if not cyc:
        return cfg.dispatch.w_cycling
    dd = np.array([c[0] for c in cyc]); mm = np.array([c[1] for c in cyc])
    nn = np.array([c[2] for c in cyc])
    wts = nn * dd
    if wts.sum() <= 1e-9:
        return cfg.dispatch.w_cycling
    depth = float(np.clip((wts * dd).sum() / wts.sum(), 0.05, 1.0))
    mean_soc = float((wts * mm).sum() / wts.sum())
    # marginal_cost is per kWh of charge+discharge throughput, which is what
    # the optimiser's cycling term multiplies
    return degr.marginal_cost_inr_per_kwh(cfg.battery.capacity_kwh,
                                          cfg.economics.battery_cost_inr,
                                          depth, mean_soc)


# ======================================================================
def summarise(res: dict) -> dict:
    """Headline metrics, computed from the PLANT traces (never the plan)."""
    tr, cfg = res["traces"], res["config"]
    days = cfg.days
    ec = cfg.economics
    scale = 365.0 / days

    # A baseline outage is total: the breaker opens and 100% of critical
    # load is lost. SETU rations instead, so a step with a small shortfall
    # is not the same event. We report a strict full-outage measure and
    # total unserved critical energy, and lead with the latter.
    crit_kw = np.maximum(tr["critical_kw"], 1e-9)
    base_out_steps = int((tr["base_unserved_critical_kw"] > 1e-6).sum())
    setu_any = tr["unserved_critical_kw"] > 1e-6
    setu_out_steps = int(((tr["unserved_critical_kw"] / crit_kw)
                          > FULL_OUTAGE_FRACTION).sum())
    base_out_h_day = base_out_steps * DT_HOURS / days
    setu_out_h_day = setu_out_steps * DT_HOURS / days

    crit_energy = tr["critical_kw"].sum() * DT_HOURS
    base_uce = tr["base_unserved_critical_kw"].sum() * DT_HOURS
    setu_uce = tr["unserved_critical_kw"].sum() * DT_HOURS
    deferred = tr["curtail_kw"].sum() * DT_HOURS
    flex_energy = tr["flexible_kw"].sum() * DT_HOURS

    scarce = tr["import_limit_kw"] < cfg.scarcity.normal_import_limit_kw - 1e-6
    net_demand = tr["base_demand_kw"] - tr["pv_kw"]
    peak_base = float(net_demand[scarce].max()) if scarce.any() else float(net_demand.max())
    peak_setu = float(tr["import_kw"][scarce].max()) if scarce.any() else float(tr["import_kw"].max())

    throughput = tr["discharge_kw"].sum() * DT_HOURS
    capex = (ec.battery_cost_inr + ec.pcs_cost_inr + ec.dt_sensing_controller_inr
             + ec.relay_cost_inr * (cfg.feeder.n_households + cfg.feeder.n_enterprises)
             + ec.install_civil_inr)
    voll_avoided = (base_uce - setu_uce) * ec.voll_household_inr_per_kwh * scale

    ps, pb = res["plant_setu"], res["plant_base"]
    out = {
        "model": {k: getattr(cfg.model, k) for k in cfg.model.__dataclass_fields__},
        "days_simulated": days,
        "seed": cfg.seed,
        "connections": cfg.feeder.n_households + cfg.feeder.n_enterprises,
        "total_pv_kwp": round(res["population"].total_pv_kwp, 1),
        "battery_kwh": cfg.battery.capacity_kwh,
        "battery_kw": cfg.battery.power_kw,

        "baseline_outage_h_per_day": round(base_out_h_day, 3),
        "setu_full_outage_h_per_day": round(setu_out_h_day, 3),
        "setu_any_shortfall_h_per_day": round(float(setu_any.sum()) * DT_HOURS / days, 3),
        "mean_shortfall_when_rationing_pct": round(float(
            100 * (tr["unserved_critical_kw"][setu_any] / crit_kw[setu_any]).mean())
            if setu_any.any() else 0.0, 1),
        "full_outage_reduction_pct": round(100 * (1 - setu_out_h_day / max(base_out_h_day, 1e-9)), 1),
        "critical_energy_availability_pct": round(100 * (1 - setu_uce / max(crit_energy, 1e-9)), 2),
        "baseline_critical_energy_availability_pct": round(100 * (1 - base_uce / max(crit_energy, 1e-9)), 2),
        "unserved_critical_energy_reduction_pct": round(100 * (1 - setu_uce / max(base_uce, 1e-9)), 1),
        "baseline_time_availability_pct": round(100 * (1 - base_out_steps / (days * STEPS_PER_DAY)), 2),
        "setu_time_availability_pct": round(100 * (1 - setu_out_steps / (days * STEPS_PER_DAY)), 2),
        "baseline_unserved_critical_mwh_yr": round(base_uce * scale / 1000, 2),
        "setu_unserved_critical_mwh_yr": round(setu_uce * scale / 1000, 2),
        "critical_energy_served_mwh_yr": round(crit_energy * scale / 1000, 2),

        "flexible_energy_deferred_mwh_yr": round(deferred * scale / 1000, 2),
        "deferred_share_of_flexible_pct": round(100 * deferred / max(flex_energy, 1e-9), 2),
        "realtime_extra_curtail_share_pct": round(
            100 * tr["extra_curtail_kw"].sum() / max(tr["curtail_kw"].sum(), 1e-9), 1),
        "deferrable_recovered_mwh_yr": round(ps["recovered_kwh"] * scale / 1000, 2),
        "deferrable_lapsed_mwh_yr": round(ps["lost_deferrable_kwh"] * scale / 1000, 2),
        "comfort_energy_lost_mwh_yr": round(ps["lost_comfort_kwh"] * scale / 1000, 2),
        "baseline_deferrable_lapsed_mwh_yr": round(pb["lost_deferrable_kwh"] * scale / 1000, 2),
        "comfort_override_circuit_events_yr": int(ps["override_events"] * scale),
        "comfort_limit_breached_for_critical_mwh_yr": round(
            tr["emergency_override_kw"].sum() * DT_HOURS * scale / 1000, 2),

        "scarcity_hours_per_day": round(float(scarce.sum()) * DT_HOURS / days, 2),
        "peak_net_demand_in_scarcity_kw": round(peak_base, 1),
        "peak_import_in_scarcity_kw": round(peak_setu, 1),
        "peak_shaved_kw": round(peak_base - peak_setu, 1),

        "battery_throughput_efc_yr": round(throughput / cfg.battery.capacity_kwh * scale, 1),
        "battery_equivalent_full_cycles_yr": round(throughput / cfg.battery.capacity_kwh * scale, 1),
        "optimiser_invoked_share_pct": round(100 * tr["mpc_used"].mean(), 2),
        "solver_failure_share_pct": round(100 * tr["fallback"].mean(), 3),

        "gini_mean": round(float(res["daily_gini"].mean()), 3),
        "gini_p95": round(float(np.percentile(res["daily_gini"], 95)), 3),
        "gini_max": round(float(res["daily_gini"].max()), 3),
        "share_never_curtailed_pct": round(
            100 * float((res["ledger"].cumulative_kwh <= 1e-6).mean()), 1),

        "capex_inr": int(capex),
        "capex_inr_per_connection": int(capex / (cfg.feeder.n_households
                                                 + cfg.feeder.n_enterprises)),
        "voll_avoided_inr_yr": int(voll_avoided),
    }

    # ---- by event type: a partial cap and a total shed are different -----
    # problems. Under a cap the feeder still imports; under a shed it is an
    # island on the battery, and battery energy is the binding constraint.
    lim = tr["import_limit_kw"]
    shed = lim <= 1e-6
    cap = scarce & ~shed
    for name, sel in (("shed", shed), ("cap", cap), ("normal", ~scarce)):
        out[f"{name}_hours_per_day"] = round(float(sel.sum()) * DT_HOURS / days, 3)
        out[f"{name}_base_unserved_critical_mwh_yr"] = round(
            float(tr["base_unserved_critical_kw"][sel].sum()) * DT_HOURS * scale / 1000, 2)
        out[f"{name}_setu_unserved_critical_mwh_yr"] = round(
            float(tr["unserved_critical_kw"][sel].sum()) * DT_HOURS * scale / 1000, 2)

    # ---- thermal comfort: SETU versus the baseline's own outages ---------
    for kind in ("air_conditioner", "refrigerator", "water_heater"):
        if kind in ps:
            out[f"{kind}_excursion_degh_mean_setu"] = round(ps[kind]["mean_excursion_degh"], 2)
            out[f"{kind}_excursion_degh_mean_base"] = round(pb[kind]["mean_excursion_degh"], 2)
            out[f"{kind}_excursion_degh_p95_setu"] = round(ps[kind]["p95_excursion_degh"], 2)

    # ---- forecast calibration, measured online over the year ------------
    cv = res["coverage"]
    ok = ~np.isnan(cv["lo_raw"]) & ~np.isnan(cv["y"])
    if ok.sum() > 100:
        y = cv["y"][ok]
        out["forecast_1h_coverage_raw_pct"] = round(100 * float(
            ((y >= cv["lo_raw"][ok]) & (y <= cv["hi_raw"][ok])).mean()), 1)
        out["forecast_1h_coverage_conformal_pct"] = round(100 * float(
            ((y >= cv["lo_cal"][ok]) & (y <= cv["hi_cal"][ok])).mean()), 1)
        out["forecast_nominal_coverage_pct"] = round(100 * (1 - cfg.forecast.conformal_alpha), 1)

    # ---- voltage, from sampled three-phase power flows --------------------
    vs, vb = tr["v_min_setu"], tr["v_min_base"]
    both = ~np.isnan(vs) & ~np.isnan(vb)
    if both.sum() > 10:
        vmin = cfg.network.v_min_pu
        out["voltage_samples"] = int(both.sum())
        out["v_min_p1_setu_pu"] = round(float(np.percentile(vs[both], 1)), 4)
        out["v_min_p1_base_pu"] = round(float(np.percentile(vb[both], 1)), 4)
        out["undervoltage_sample_share_setu_pct"] = round(100 * float((vs[both] < vmin).mean()), 2)
        out["undervoltage_sample_share_base_pct"] = round(100 * float((vb[both] < vmin).mean()), 2)
        out["undervoltage_conn_hours_setu_yr"] = int(np.nansum(tr["viol_setu"][both])
                                                   * cfg.network.verify_every_steps * DT_HOURS * scale)
        out["undervoltage_conn_hours_base_yr"] = int(np.nansum(tr["viol_base"][both])
                                                   * cfg.network.verify_every_steps * DT_HOURS * scale)
    le = tr["v_lin_err"][~np.isnan(tr["v_lin_err"])]
    if le.size > 10:
        out["voltage_linearisation_mae_pu"] = round(float(np.abs(le).mean()), 5)
        out["voltage_linearisation_p95_abs_pu"] = round(float(np.percentile(np.abs(le), 95)), 5)

    mi = res.get("milp", {})
    if mi.get("solves"):
        out["milp_solves"] = mi["solves"]
        out["milp_mean_groups_open"] = round(float(np.mean(mi["groups"])), 2)
        out["milp_voltage_slack_share_pct"] = round(100 * mi["v_slack_steps"] / mi["solves"], 2)
        out["milp_fairness_slack_share_pct"] = round(100 * mi["fair_slack_steps"] / mi["solves"], 2)

    # ---- battery ageing from rainflow on the realised SoC ---------------
    a = degr.assess(tr["soc_kwh"], cfg.battery.capacity_kwh,
                    days * 24 * 3600.0)
    out["battery_rainflow_efc_yr"] = round(a["equivalent_full_cycles"] * scale, 1)
    out["battery_fade_per_year_pct"] = a["fade_per_year_pct"]
    out["battery_projected_life_years"] = a["projected_life_years"]
    out["battery_mean_cycle_depth"] = a["mean_cycle_depth"]
    out["final_cycling_weight_inr_per_kwh"] = round(float(res.get("final_w_cycling", 0.0)), 3)
    return out
