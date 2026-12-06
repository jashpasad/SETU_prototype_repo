"""Equivalent-thermal-parameter (ETP) models for thermostatically controlled loads.

Why this matters: in the first version of this prototype, flexible load was a
number of kilowatts that could be subtracted at will. That is wrong in a way
that flatters the result. Air conditioners, refrigerators and water heaters
are thermal integrators with deadband control. Curtailing them does not
remove energy, it defers it into a temperature excursion, and when supply
returns every unit that drifted outside its deadband switches on at once.

Modelling the state explicitly gives three things the lumped model could not:

  1. a real comfort cost for curtailment (degree-hours outside the deadband),
  2. cold load pickup as an EMERGENT phenomenon rather than an assumption,
  3. an upper bound on how long each appliance can honestly be held off.

Each appliance is a first-order lumped-capacitance system (Ihara and
Schweppe 1981; Mathieu and Callaway 2012)

    C dT/dt = (T_amb - T)/R + Q

integrated exactly over a step of length dt:

    T(k+1) = T_inf + (T(k) - T_inf) * exp(-dt / (R C)),   T_inf = T_amb + Q R

which is unconditionally stable for any dt, unlike a forward-Euler update.

Calibration (v2). The v1 parameters were checked against published
consumption and two of the three classes were wrong:

  * refrigerator: v1 heat leak (0.43 kW thermal at 30 C) exceeded the
    compressor's cooling (0.30 kW), a 140% duty cycle. The fridge could never
    reach its setpoint and drew 3.8 kWh/day. A BEE-labelled 190-250 L fridge
    uses roughly 0.6-1.0 kWh/day. R and C below give 0.6 kWh/day at 20 C and
    1.0 kWh/day at 30 C, and a closed fridge warms at about 1.5 K/h.
  * water heater: v1 had no hot-water draws, so all of its energy was
    standing loss (4.9 kWh/day, around the clock). Indian storage geysers are
    15-35 L; demand is driven by morning and evening draws, which are now
    modelled explicitly.
  * the v1 "air_cooler" was a 1.4 kW, COP 2.6 machine - that is an air
    conditioner. Indian desert coolers draw 150-220 W and have no thermostat
    or meaningful thermal storage; they are modelled in profiles.py as a
    comfort load. This class is renamed accordingly.
"""
from __future__ import annotations

import numpy as np

from .config import DT_HOURS, STEPS_PER_HOUR

# kind: (R [degC/kW], C [kWh/degC], P_rated [kW], COP, setpoint, deadband, cooling)
ETP_CLASSES = {
    "air_conditioner": dict(R=(3.6, 6.2), C=(1.1, 2.2), P=(1.20, 1.60),
                            cop=2.6, setpoint=(24.0, 27.0), deadband=1.6,
                            cooling=True),
    "refrigerator":    dict(R=(280.0, 430.0), C=(0.035, 0.065), P=(0.10, 0.16),
                            cop=1.75, setpoint=(3.0, 6.0), deadband=2.2,
                            cooling=True),
    "water_heater":    dict(R=(900.0, 1600.0), C=(0.017, 0.041), P=(1.80, 2.20),
                            cop=1.0, setpoint=(50.0, 60.0), deadband=5.0,
                            cooling=False),
}

# How far outside the deadband each class may be pushed before SETU must
# restore it, regardless of what the optimiser would prefer. These are the
# hard comfort/safety limits, in degrees C beyond the deadband edge. The
# refrigerator limit keeps food below ~8 C.
EXCURSION_LIMIT = {"air_conditioner": 3.5, "refrigerator": 2.5,
                   "water_heater": 9.0}


class ThermostaticFleet:
    """A vectorised population of ETP appliances of one class.

    State is carried across the whole simulation, so a unit curtailed at
    19:00 is genuinely warmer at 19:15 and draws for longer once released.
    """

    def __init__(self, kind: str, owner_idx: np.ndarray,
                 rng: np.random.Generator):
        spec = ETP_CLASSES[kind]
        self.kind = kind
        self.owner = np.asarray(owner_idx, dtype=int)   # connection per unit
        n = self.owner.size
        self.n = n

        self.R = rng.uniform(*spec["R"], size=n)
        self.C = rng.uniform(*spec["C"], size=n)
        self.P = rng.uniform(*spec["P"], size=n)
        self.cop = spec["cop"]
        self.setpoint = rng.uniform(*spec["setpoint"], size=n)
        self.deadband = np.full(n, spec["deadband"])
        self.cooling = spec["cooling"]
        self.limit = EXCURSION_LIMIT[kind]

        # thermal power delivered to the mass when the unit is energised
        self.Q_on = (-self.P * self.cop) if self.cooling else (self.P * self.cop)

        self.T = self.setpoint + rng.uniform(-0.5, 0.5, n) * self.deadband
        self.on = rng.random(n) < 0.3
        self.tau = self.R * self.C                      # time constant, hours
        self.decay = np.exp(-DT_HOURS / self.tau)
        self.excursion_degh = np.zeros(n)               # comfort accounting
        self.forced_off_steps = np.zeros(n, dtype=int)

        # Usage schedule. A refrigerator and a water-heater thermostat run
        # around the clock; an air conditioner is switched on by its owner.
        # Without a schedule the model would run every AC all night and all
        # afternoon in May, which no metered study supports.
        self.sched_on_h = None
        if kind == "air_conditioner":
            self.sched_on_h = rng.uniform(19.0, 22.5, n)      # evening on
            self.sched_off_h = rng.uniform(5.5, 7.5, n)       # morning off
            self.afternoon = rng.random(n) < 0.40             # 13:00-17:00 too

    # ------------------------------------------------------------------
    @property
    def upper(self) -> np.ndarray:
        return self.setpoint + self.deadband / 2.0

    @property
    def lower(self) -> np.ndarray:
        return self.setpoint - self.deadband / 2.0

    def enabled(self, step_of_day: int) -> np.ndarray:
        """Whether the owner has the appliance switched on at this step."""
        if self.sched_on_h is None:
            return np.ones(self.n, dtype=bool)
        h = step_of_day / STEPS_PER_HOUR
        night = (h >= self.sched_on_h) | (h < self.sched_off_h)
        noon = self.afternoon & (h >= 13.0) & (h < 17.0)
        return night | noon

    def _thermostat(self, enable: np.ndarray) -> np.ndarray:
        """Deadband hysteresis: returns the desired on/off state."""
        want = self.on.copy()
        if self.cooling:
            want[self.T > self.upper] = True
            want[self.T < self.lower] = False
        else:
            want[self.T < self.lower] = True
            want[self.T > self.upper] = False
        return want & enable

    def natural_demand_kw(self, step_of_day: int) -> np.ndarray:
        """Power each unit would draw this step with no SETU intervention."""
        return self.P * self._thermostat(self.enabled(step_of_day))

    def beyond_limit(self) -> np.ndarray:
        """Units pushed past their excursion limit: not curtailable at any
        price. This is what stops the optimiser treating thermal load as a
        free battery, and the main reason the lumped model over-promised."""
        if self.cooling:
            return self.T > self.upper + self.limit
        return self.T < self.lower - self.limit

    def available_curtailment_kw(self, step_of_day: int) -> np.ndarray:
        """Power that may be deferred WITHOUT breaching the excursion limit."""
        want = self._thermostat(self.enabled(step_of_day))
        return self.P * (want & ~self.beyond_limit())

    # ------------------------------------------------------------------
    def step(self, T_amb, curtail_mask: np.ndarray, step_of_day: int,
             draw_kw: np.ndarray | None = None) -> np.ndarray:
        """Advance one step. Returns actual power drawn per unit, kW.

        draw_kw is heat removed by use (hot water drawn off), kW thermal.
        """
        enable = self.enabled(step_of_day)
        want = self._thermostat(enable)
        actual = want & ~curtail_mask

        # units held off against their own thermostat
        self.forced_off_steps += (want & curtail_mask).astype(int)

        Q = np.where(actual, self.Q_on, 0.0)
        if draw_kw is not None:
            Q = Q - draw_kw
        T_inf = T_amb + Q * self.R
        self.T = T_inf + (self.T - T_inf) * self.decay
        self.on = actual

        # Comfort accounting in degree-hours outside the deadband. For the
        # air conditioner this is only counted while the owner wants it on:
        # a warm empty room at noon is not a SETU-caused comfort loss.
        if self.cooling:
            over = np.clip(self.T - self.upper, 0, None)
        else:
            over = np.clip(self.lower - self.T, 0, None)
        self.excursion_degh += over * enable * DT_HOURS

        return self.P * actual

    # ------------------------------------------------------------------
    def diversity_factor(self) -> float:
        """Fraction of the fleet currently energised.

        A settled fleet sits near its duty cycle. After a long interruption
        it approaches 1.0 - that collapse of diversity IS cold load pickup.
        """
        return float(self.on.mean())

    def comfort_summary(self) -> dict:
        return {
            "units": int(self.n),
            "mean_excursion_degh": float(self.excursion_degh.mean()),
            "p95_excursion_degh": float(np.percentile(self.excursion_degh, 95))
            if self.n else 0.0,
        }


# ----------------------------------------------------------------------
# Approximate monthly mean dry-bulb temperature and mean diurnal range for
# Ahmedabad (IMD climatological normals, rounded). A single sinusoid cannot
# represent western India: the hottest month is May, before the monsoon,
# and October is still warm. v1 used a sinusoid that put the peak in July.
MONTHLY_MEAN_C = (20.0, 22.5, 27.0, 31.0, 33.5, 32.5,
                  29.5, 28.5, 29.0, 28.0, 24.5, 21.0)
MONTHLY_RANGE_C = (14.0, 14.5, 14.5, 13.5, 12.0, 9.0,
                   6.5, 6.0, 7.5, 12.5, 14.0, 14.0)


def _monthly_interp(doy: float, table) -> float:
    """Smooth interpolation of a monthly table, centred mid-month."""
    mid = (np.arange(12) + 0.5) * 365.0 / 12.0
    x = np.concatenate([mid - 365.0, mid, mid + 365.0])
    y = np.tile(np.asarray(table, dtype=float), 3)
    return float(np.interp(doy, x, y))


def ambient_temperature(doy: int, steps_per_day: int = 96,
                        offset_c: float = 0.0) -> np.ndarray:
    """Dry-bulb ambient profile, degC: monthly normal plus a diurnal swing
    with its minimum near 06:00 and maximum near 15:00."""
    t = np.arange(steps_per_day) / (steps_per_day / 24.0)
    mean = _monthly_interp(doy, MONTHLY_MEAN_C) + offset_c
    half = _monthly_interp(doy, MONTHLY_RANGE_C) / 2.0
    return mean + half * np.sin(2 * np.pi * (t - 9.0) / 24.0)
