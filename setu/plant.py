"""The physical feeder: what actually happens when the controller acts.

v1 had no plant. The optimiser solved against a P90-inflated forecast and
its PLANNED unserved energy was reported as the outcome; curtailed energy
simply vanished. Here the controller and the feeder are separate:

  * the controller (simulate.py) sees forecasts and the current measurement
    and issues a battery setpoint and a curtailment target;
  * the plant holds the true state - appliance temperatures, deferred
    energy, relay positions - and a real-time layer resolves the step
    against the REALISED load, PV and import limit.

The real-time layer is what a DT controller does within seconds, faster
than the 15-minute optimiser: if the import limit is about to be breached
it first stops charging, then discharges harder, then opens more flexible
circuits, and only then rations the critical tier. It never exceeds the
import limit and never violates battery limits.

The baseline gets its own plant built from the same seed, so it starts with
an identical appliance population and suffers its own cold load pickup and
deferral payback after every outage.
"""
from __future__ import annotations

import numpy as np

from .config import DT_HOURS, STEPS_PER_HOUR, BatteryConfig
from .profiles import THERMAL_KINDS
from .thermal import ThermostaticFleet


class FeederPlant:
    """Flexible-load state of one feeder: thermal fleets, backlogs, relays."""

    def __init__(self, pop, cfg, seed: int):
        rng = np.random.default_rng(seed)
        m = cfg.model
        self.n = pop.n
        self.deferral = m.deferral
        self.expiry_steps = int(cfg.loads.backlog_expiry_h * STEPS_PER_HOUR)
        self.hold_steps = cfg.loads.override_hold_steps
        self.island_overrides = set(cfg.loads.island_overrides)
        self.fleets: dict[str, ThermostaticFleet] = {}
        if pop.thermal:
            for kind in THERMAL_KINDS:
                owners = pop.thermal_owners[kind]
                if owners.size:
                    self.fleets[kind] = ThermostaticFleet(kind, owners, rng)
        self.def_rate = pop.deferrable_kw.copy()
        self.backlog = np.zeros(self.n)          # kWh owed per connection
        self.backlog_age = np.zeros(self.n, dtype=int)
        self.hold = np.zeros(self.n, dtype=int)
        # accounting
        self.lost_deferrable_kwh = 0.0
        self.lost_comfort_kwh = 0.0
        self.recovered_kwh = 0.0
        self.override_events = 0
        self._cache = None

    # ------------------------------------------------------------------
    def natural(self, s_day: int, deferrable_kw: np.ndarray,
                comfort_kw: np.ndarray, island: bool = False
                ) -> tuple[np.ndarray, np.ndarray]:
        """Per-connection flexible demand if every relay stayed closed, and
        which connections may be curtailed this step."""
        thermal_kw = np.zeros(self.n)
        locked = np.zeros(self.n, dtype=bool)
        unit_want = {}
        for kind, f in self.fleets.items():
            want_kw = f.natural_demand_kw(s_day)
            unit_want[kind] = want_kw
            thermal_kw += np.bincount(f.owner, weights=want_kw, minlength=self.n)
            if island and kind not in self.island_overrides:
                continue
            beyond = f.beyond_limit()
            if beyond.any():
                locked[f.owner[beyond]] = True
        recover = (np.minimum(self.backlog / DT_HOURS, self.def_rate)
                   if self.deferral else np.zeros(self.n))
        flex = thermal_kw + deferrable_kw + comfort_kw + recover
        # a unit past its comfort limit forces its circuit closed, and keeps
        # it closed for a short hold so it actually recovers
        newly = locked & (self.hold == 0)
        self.override_events += int(newly.sum())
        self.hold[locked] = np.maximum(self.hold[locked], self.hold_steps)
        if island:
            # a hold set before the island formed is released for suspended
            # classes; only connections locked now stay closed
            curtailable = ~locked & (flex > 1e-6)
        else:
            curtailable = (self.hold == 0) & (flex > 1e-6)
        self._cache = dict(deferrable=deferrable_kw, comfort=comfort_kw,
                           recover=recover, thermal=thermal_kw)
        return flex, curtailable

    @property
    def recovering_kw(self) -> np.ndarray:
        """Backlog payback inside this step's natural flexible demand."""
        return self._cache["recover"]

    # ------------------------------------------------------------------
    def apply(self, frac: np.ndarray, T_amb: float, s_day: int,
              draws: dict | None = None) -> np.ndarray:
        """Advance one step. frac is the curtailed fraction of each
        connection's flexible circuit: 0/1 with binary relays, fractional only
        in the v1 reproduction. Returns flexible power drawn per connection."""
        c = self._cache
        open_mask = np.asarray(frac, dtype=float)
        closed = 1.0 - open_mask
        unit_open = open_mask > 0.5
        drawn = np.zeros(self.n)
        for kind, f in self.fleets.items():
            draw = draws.get(kind) if draws else None
            p = f.step(T_amb, unit_open[f.owner], s_day, draw)
            drawn += np.bincount(f.owner, weights=p, minlength=self.n)
        drawn += (c["deferrable"] + c["comfort"] + c["recover"]) * closed

        self.lost_comfort_kwh += float((c["comfort"] * open_mask).sum() * DT_HOURS)
        if self.deferral:
            paid = c["recover"] * closed * DT_HOURS
            self.backlog -= paid
            self.recovered_kwh += float(paid.sum())
            # deferrable energy blocked this step is owed later; a backlog
            # already being paid back stays owed if the circuit is reopened
            self.backlog += c["deferrable"] * open_mask * DT_HOURS
            owed = self.backlog > 1e-9
            self.backlog_age = np.where(owed, self.backlog_age + 1, 0)
            lapse = self.backlog_age > self.expiry_steps
            if lapse.any():
                self.lost_deferrable_kwh += float(self.backlog[lapse].sum())
                self.backlog[lapse] = 0.0
                self.backlog_age[lapse] = 0
            self.backlog = np.clip(self.backlog, 0.0, None)
        else:
            self.lost_deferrable_kwh += float(
                (c["deferrable"] * open_mask).sum() * DT_HOURS)
        self.hold = np.maximum(self.hold - 1, 0)
        return drawn

    # ------------------------------------------------------------------
    def comfort(self) -> dict:
        out = {k: f.comfort_summary() for k, f in self.fleets.items()}
        out["lost_deferrable_kwh"] = self.lost_deferrable_kwh
        out["lost_comfort_kwh"] = self.lost_comfort_kwh
        out["recovered_kwh"] = self.recovered_kwh
        out["override_events"] = self.override_events
        return out


# ----------------------------------------------------------------------
def battery_limits(soc: float, bat: BatteryConfig) -> tuple[float, float]:
    """Maximum discharge and charge power this step, kW, at the AC side."""
    max_dis = min(bat.power_kw, max(0.0, soc - bat.capacity_kwh * bat.soc_min)
                  * bat.eta_discharge / DT_HOURS)
    max_ch = min(bat.power_kw, max(0.0, bat.capacity_kwh * bat.soc_max - soc)
                 / (bat.eta_charge * DT_HOURS))
    return max_dis, max_ch


def realtime_balance(crit: float, flex_served: float, pv: float, limit: float,
                     dis: float, ch: float, max_dis: float, max_ch: float,
                     extra_curtail, ration: float = 0.0) -> dict:
    """Resolve one step against realised values.

    extra_curtail(kw) opens more flexible circuits (in fairness order) and
    returns the kW actually removed. Order of measures when short:
    stop charging, discharge harder, open circuits, ration critical.
    """
    dis = min(dis, max_dis)
    ch = min(ch, max_ch)
    if dis > 0 and ch > 0:              # never both in one step
        net = dis - ch
        dis, ch = max(net, 0.0), max(-net, 0.0)
    # Deliberate rationing planned by the optimiser to stretch the battery.
    # It is restored at once from any import headroom (a cap event that turns
    # out milder than feared) but never by drawing extra battery energy.
    ration = min(max(ration, 0.0), crit)
    if ration > 0:
        head = limit - (crit - ration + flex_served + ch - pv - dis)
        ration -= min(ration, max(head, 0.0))
    crit_load = crit - ration
    imp = crit_load + flex_served + ch - pv - dis
    extra = uc = spill = 0.0
    if imp > limit + 1e-9:
        r = min(ch, imp - limit); ch -= r; imp -= r
        r = min(max_dis - dis, imp - limit); dis += max(r, 0.0); imp -= max(r, 0.0)
        if imp > limit + 1e-9:
            extra = extra_curtail(imp - limit)
            imp -= extra
        if imp > limit + 1e-9:
            uc = min(crit_load, imp - limit)
            imp -= uc
    elif imp < 0:
        r = min(dis, -imp); dis -= r; imp += r
        r = min(max_ch - ch, -imp); ch += max(r, 0.0); imp += max(r, 0.0)
        if imp < 0:
            spill = -imp
            imp = 0.0
    return {"import_kw": imp, "discharge_kw": dis, "charge_kw": ch,
            "extra_curtail_kw": extra, "unserved_critical_kw": uc + ration,
            "rationed_kw": ration, "spill_kw": spill}
