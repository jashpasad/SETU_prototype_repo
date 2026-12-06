"""Two-stage stochastic dispatch: scenario LP, or MILP with relay groups.

This replaces the deterministic LP with a formulation that matches what the
controller actually faces:

  * The future is UNCERTAIN. The import limit over the horizon is not known
    (forecast.ScarcityBelief samples it) and neither is demand
    (forecast.LoadForecaster). A reduced scenario set with probabilities
    represents both; continuous recourse adapts per scenario, and the
    here-and-now decision is shared across scenarios (non-anticipativity).
  * The tail matters more than the mean. Expected unserved critical energy is
    the wrong objective when the failure mode is a long evening outage; we
    minimise expectation plus CVaR of unserved critical energy, using the
    Rockafellar-Uryasev linearisation.

With n_groups > 0 the same program becomes a MILP:

  * Relays are DISCRETE and are commanded in MULTICAST GROUPS. LoRaWAN class-C
    multicast reaches a group in one downlink; addressing 430 devices one by
    one inside a 15-minute step is not credible. The first-stage decision is
    a binary vector over location-based groups.
  * Fairness is a CONSTRAINT inside the program. Gini is not convex, but the
    sum of the k largest elements of a vector is LP-representable, so we bound
    the burden share of the worst-off k groups directly (OWA / Lorenz).
  * Voltage is enforced with linearised sensitivities from the three-phase
    power flow: curtailing a group at the tail of a lateral lifts the worst
    premises voltage far more than curtailing one next to the transformer.

Both fairness and voltage are SOFT (penalised slack). A real-time controller
that can be made infeasible by its own bookkeeping fails at the worst moment.
"""
from __future__ import annotations

import cvxpy as cp
import numpy as np

from .config import DT_HOURS, BatteryConfig, DispatchConfig


class ScenarioDispatcher:
    """Scenario-based two-stage dispatch; integer first stage if n_groups > 0."""

    W_FAIRNESS = 3000.0     # per unit of OWA burden-share violation
    W_VOLTAGE = 9.0e4       # per pu of voltage-band violation
    W_GROUP = 1.5           # per multicast group switched (relay wear, SMS)

    def __init__(self, bat: BatteryConfig, dsp: DispatchConfig,
                 n_scenarios: int = 6, n_groups: int = 0,
                 cvar_alpha: float = 0.90, owa_k: int = 4,
                 v_min_pu: float = 0.94):
        self.bat, self.dsp = bat, dsp
        self.S, self.G = n_scenarios, n_groups
        self.K = dsp.horizon_steps
        self.alpha = cvar_alpha
        self.owa_k = owa_k
        self.v_min = v_min_pu
        self.integer = n_groups > 0
        self._build()

    # ------------------------------------------------------------------
    def _build(self):
        S, K, G = self.S, self.K, self.G
        bat, dsp = self.bat, self.dsp

        self.p_crit = cp.Parameter((S, K), nonneg=True)
        self.p_flex = cp.Parameter((S, K), nonneg=True)
        self.p_pv = cp.Parameter((S, K), nonneg=True)
        self.p_limit = cp.Parameter((S, K), nonneg=True)
        # Products of two Parameters with a Variable break DPP and force a
        # recompile on every solve (measured: 653 ms -> 18 ms). Probability is
        # therefore folded into the price and cycling-cost parameters.
        self.p_price_w = cp.Parameter((S, K), nonneg=True)
        self.p_cyc_w = cp.Parameter(S, nonneg=True)
        self.p_prob = cp.Parameter(S, nonneg=True)
        self.p_soc0 = cp.Parameter(nonneg=True)
        self.p_soc_target = cp.Parameter(nonneg=True)

        dis = cp.Variable((S, K), nonneg=True)
        ch = cp.Variable((S, K), nonneg=True)
        curt = cp.Variable((S, K), nonneg=True)
        uc = cp.Variable((S, K), nonneg=True)
        imp = cp.Variable((S, K), nonneg=True)
        spill = cp.Variable((S, K), nonneg=True)
        soc = cp.Variable((S, K + 1), nonneg=True)

        cons = [
            dis <= bat.power_kw, ch <= bat.power_kw,
            curt <= self.p_flex, uc <= self.p_crit,
            imp <= self.p_limit,
            soc >= bat.capacity_kwh * bat.soc_min,
            soc <= bat.capacity_kwh * bat.soc_max,
            soc[:, 0] == self.p_soc0,
            self.p_crit - uc + self.p_flex - curt + ch + spill
            == imp + self.p_pv + dis,
            soc[:, 1:] == soc[:, :-1]
            + (ch * bat.eta_charge - dis / bat.eta_discharge) * DT_HOURS,
        ]
        if S > 1:
            # non-anticipativity: the here-and-now step is common to all
            cons += [dis[1:, 0] == dis[0, 0], ch[1:, 0] == ch[0, 0],
                     curt[1:, 0] == curt[0, 0]]

        if S > 1:
            # rationing now is a here-and-now decision too
            cons.append(uc[1:, 0] == uc[0, 0])
        loss = cp.sum(uc, axis=1) * DT_HOURS                # kWh per scenario
        zeta = cp.Variable()
        u = cp.Variable(S, nonneg=True)
        cons.append(u >= loss - zeta)
        cvar = zeta + (1.0 / (1.0 - self.alpha)) * (self.p_prob @ u)

        exp_soc_T = self.p_prob @ soc[:, K]
        soc_short = cp.Variable(nonneg=True)    # epigraph, not cp.pos (DPP bug)
        cons.append(soc_short >= self.p_soc_target - exp_soc_T)

        obj = (dsp.w_unserved_critical * (self.p_prob @ loss)
               + dsp.w_unserved_critical * 0.5 * cvar
               + dsp.w_curtail_flexible
               * (self.p_prob @ (cp.sum(curt, axis=1) * DT_HOURS))
               + dsp.w_import_energy * cp.sum(cp.multiply(self.p_price_w, imp))
               * DT_HOURS
               + self.p_cyc_w @ (cp.sum(dis + ch, axis=1) * DT_HOURS)
               - dsp.w_terminal_soc * exp_soc_T
               + dsp.w_soc_target * soc_short)

        if dsp.graceful:
            # shortfall beyond the ration cap is a blackout for those homes
            deep = cp.Variable((S, K), nonneg=True)
            cons.append(deep >= uc - dsp.ration_cap_frac * self.p_crit)
            obj = obj + dsp.w_blackout * (self.p_prob @ (cp.sum(deep, axis=1)
                                                         * DT_HOURS))

        self.vars = dict(dis=dis, ch=ch, curt=curt, uc=uc, imp=imp, soc=soc,
                         cvar=cvar)

        if self.integer:
            self.p_group_kw = cp.Parameter(G, nonneg=True)
            self.p_bshare = cp.Parameter(G, nonneg=True)   # burden share so far
            self.p_gshare = cp.Parameter(G, nonneg=True)   # share added if opened
            self.p_owa_cap = cp.Parameter(nonneg=True)
            self.p_v0 = cp.Parameter()
            self.p_dv_group = cp.Parameter(G, nonneg=True)  # pu if group opened
            self.p_dv_inject = cp.Parameter(nonneg=True)    # pu per kW at DT

            z = cp.Variable(G, boolean=True)
            cons.append(curt[0, 0] == self.p_group_kw @ z)

            step_share = self.p_bshare + cp.multiply(self.p_gshare, z)
            r = cp.Variable()
            w = cp.Variable(G, nonneg=True)
            f_slack = cp.Variable(nonneg=True)
            cons += [w >= step_share - r,
                     self.owa_k * r + cp.sum(w) <= self.p_owa_cap + f_slack]

            v_slack = cp.Variable(nonneg=True)
            cons.append(self.p_v0 + self.p_dv_group @ z
                        + self.p_dv_inject * dis[0, 0] + v_slack >= self.v_min)

            obj = (obj + self.W_FAIRNESS * f_slack + self.W_VOLTAGE * v_slack
                   + self.W_GROUP * cp.sum(z))
            self.vars.update(z=z, f_slack=f_slack, v_slack=v_slack)

        self.problem = cp.Problem(cp.Minimize(obj), cons)

    # ------------------------------------------------------------------
    @staticmethod
    def _mip_solvers():
        """MIP backends in preference order, filtered to what is installed."""
        avail = set(cp.installed_solvers())
        return [s for s in ("HIGHS", "SCIP", "GUROBI", "CBC", "GLPK_MI", "SCIPY")
                if s in avail]

    # ------------------------------------------------------------------
    def solve(self, crit, flex, pv, limit, price, probs, soc0,
              soc_target=0.0, w_cycling=None, group_kw=None, bshare=None,
              gshare=None, owa_cap=None, v0=1.0, dv_group=None,
              dv_inject=0.0) -> dict | None:
        """crit/flex/pv/limit are (S, K); price is (K,). Returns first-step
        decisions, or None if no solver produced a solution."""
        S = self.S
        pr = np.asarray(probs, dtype=float)
        pr = pr / pr.sum()
        w_cyc = self.dsp.w_cycling if w_cycling is None else float(w_cycling)
        flex = np.array(np.maximum(flex, 0.0), dtype=float)
        if self.integer:
            # the measured curtailable kW now must be expressible
            flex[:, 0] = np.maximum(flex[:, 0], float(np.sum(group_kw)))
        self.p_crit.value = np.maximum(crit, 0.0)
        self.p_flex.value = flex
        self.p_pv.value = np.maximum(pv, 0.0)
        self.p_limit.value = np.maximum(limit, 0.0)
        self.p_prob.value = pr
        self.p_price_w.value = np.outer(pr, np.maximum(price, 0.0))
        self.p_cyc_w.value = pr * max(w_cyc, 0.0)
        self.p_soc0.value = float(soc0)
        self.p_soc_target.value = float(max(soc_target, 0.0))
        if self.integer:
            self.p_group_kw.value = np.maximum(group_kw, 0.0)
            self.p_bshare.value = np.maximum(bshare, 0.0)
            self.p_gshare.value = np.maximum(gshare, 0.0)
            self.p_owa_cap.value = float(max(owa_cap, 1e-6))
            self.p_v0.value = float(v0)
            self.p_dv_group.value = np.maximum(dv_group, 0.0)
            self.p_dv_inject.value = float(max(dv_inject, 0.0))

        solvers = self._mip_solvers() if self.integer else ["HIGHS", "CLARABEL"]
        for solver in solvers:
            try:
                if solver == "HIGHS" and self.integer:
                    self.problem.solve(solver=solver, time_limit=2.0,
                                       mip_rel_gap=1e-3)
                else:
                    self.problem.solve(solver=solver)
                if self.vars["dis"].value is not None:
                    break
            except Exception:
                continue
        if self.vars["dis"].value is None:
            return None

        v = self.vars
        out = {
            "discharge_kw": float(v["dis"].value[0, 0]),
            "charge_kw": float(v["ch"].value[0, 0]),
            "curtail_kw": float(v["curt"].value[0, 0]),
            "unserved_critical_kw": float(pr @ v["uc"].value[:, 0]),
            "ration_kw": float(v["uc"].value[0, 0]),
            "import_kw": float(pr @ v["imp"].value[:, 0]),
            "expected_uc_kwh": float(pr @ (v["uc"].value.sum(axis=1) * DT_HOURS)),
            "cvar_kwh": float(v["cvar"].value),
            "status": self.problem.status,
        }
        if self.integer:
            zv = np.asarray(v["z"].value).round().astype(int)
            out.update(relay_groups=zv, groups_curtailed=int(zv.sum()),
                       curtail_kw=float(np.dot(self.p_group_kw.value, zv)),
                       fairness_violation=float(v["f_slack"].value),
                       voltage_violation_pu=float(v["v_slack"].value),
                       v_after_pu=float(self.p_v0.value
                                        + np.dot(self.p_dv_group.value, zv)
                                        + self.p_dv_inject.value
                                        * v["dis"].value[0, 0]))
        return out


class StochasticMILPDispatcher(ScenarioDispatcher):
    """Name kept for the validation harness: the integer-group variant."""

    def __init__(self, bat, dsp, n_groups: int = 16, n_scenarios: int = 6,
                 **kw):
        super().__init__(bat, dsp, n_scenarios=n_scenarios, n_groups=n_groups,
                         **kw)
