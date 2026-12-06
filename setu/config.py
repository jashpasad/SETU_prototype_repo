"""Feeder, asset and simulation configuration for SETU.

All parameters are explicit and in SI / INR units so that any number
reported by the simulation can be traced back to an assumption here.
"""
from dataclasses import dataclass, field

STEPS_PER_HOUR = 4          # 15-minute resolution
STEPS_PER_DAY = 24 * STEPS_PER_HOUR
DT_HOURS = 1.0 / STEPS_PER_HOUR


@dataclass
class FeederConfig:
    """The physical neighbourhood SETU is deployed on."""
    n_households: int = 400
    n_enterprises: int = 30
    dt_rating_kva: float = 315.0          # distribution transformer rating

    # Rooftop PV on and around the feeder
    pv_household_fraction: float = 0.35   # share of homes with rooftop PV
    pv_kwp_per_household: float = 2.0
    pv_kwp_enterprise: float = 2.0

    latitude_deg: float = 23.2            # Ahmedabad / Gandhinagar


@dataclass
class BatteryConfig:
    """Shared community battery at the distribution transformer."""
    capacity_kwh: float = 250.0
    power_kw: float = 125.0
    eta_charge: float = 0.94
    eta_discharge: float = 0.94
    soc_min: float = 0.10
    soc_max: float = 1.00
    soc_init: float = 0.80
    # Energy held back so a scarcity event always has something to draw on
    reserve_fraction: float = 0.20


@dataclass
class ScarcityConfig:
    """How often the upstream network fails to deliver, and how badly.

    Two event types are modelled:
      'shed' - upstream breaker opens, import limit falls to zero
      'cap'  - import is curtailed to a fraction of demand
    """
    daily_event_probability: float = 0.85
    mean_duration_h: float = 3.70
    duration_sd_h: float = 1.10
    min_duration_h: float = 0.75
    max_duration_h: float = 6.50
    earliest_start_h: float = 17.5
    latest_start_h: float = 21.0
    shed_probability: float = 0.60        # remainder are 'cap' events
    cap_fraction_range: tuple = (0.55, 0.78)
    # Seasonal multiplier on event probability, by month (Jan..Dec)
    seasonal_multiplier: tuple = (
        0.80, 0.85, 1.00, 1.25, 1.40, 1.30,
        1.15, 1.05, 0.95, 0.85, 0.80, 0.80,
    )
    normal_import_limit_kw: float = 250.0


@dataclass
class DispatchConfig:
    """Objective weights and horizon for the rolling-horizon optimiser."""
    horizon_steps: int = 24               # 6 hours at 15-minute resolution
    w_unserved_critical: float = 1000.0   # alpha - dominates everything
    w_curtail_flexible: float = 14.0      # beta  - discomfort, not loss
    w_import_energy: float = 1.00         # gamma - cost of imported energy
    w_terminal_soc: float = 3.5           # value of energy left in the battery
    w_cycling: float = 0.60               # battery throughput / degradation cost
    w_soc_target: float = 45.0            # penalty for missing the pre-position target
    preposition_start_h: float = 11.0     # charge the battery ahead of the evening
    preposition_end_h: float = 17.5
    preposition_soc_target: float = 0.95
    enforce_fairness: bool = True
    gini_limit: float = 0.25
    fairness_window_days: int = 30
    # Graceful degradation (switched by ModelConfig.graceful). Minimising
    # expected unserved energy is indifferent between rationing every home a
    # little and blacking every home out at the end of a long outage. Those
    # are not the same experience. With it on, shortfall beyond
    # ration_cap_frac of the critical tier (a blackout for the homes
    # affected) carries an extra penalty, so when the scenarios say a long
    # island is likely the controller rations early - rotating critical
    # circuits in 15-minute blocks through the smart meter's disconnect relay
    # - and stretches the battery across the event.
    graceful: bool = True
    ration_cap_frac: float = 0.50
    w_blackout: float = 3000.0


@dataclass
class EconomicsConfig:
    """Capital and operating assumptions, INR."""
    battery_cost_inr: float = 2_250_000
    pcs_cost_inr: float = 600_000
    dt_sensing_controller_inr: float = 150_000
    relay_cost_inr: float = 900
    install_civil_inr: float = 340_000

    tariff_peak_inr_per_kwh: float = 8.50
    tariff_offpeak_inr_per_kwh: float = 4.20
    voll_household_inr_per_kwh: float = 95.0     # value of lost load
    voll_enterprise_inr_per_kwh: float = 320.0

    subscription_household_inr_per_month: float = 90.0
    subscription_enterprise_inr_per_month: float = 450.0
    dr_capacity_inr_per_kw_year: float = 1800.0


@dataclass
class ModelConfig:
    """Which physics, which information and which engine a run uses.

    Every flag here exists so that one modelling correction can be switched
    off and its effect on the headline measured in isolation. The defaults
    are the honest model; setting every flag to its 'v1' value reproduces the
    original prototype. docs/iteration_log.md walks the ladder between them.
    """
    # ---- what the controller is allowed to know ------------------------
    # 'oracle'  : sees the realised import limit over the whole horizon (v1).
    #             No DISCOM gives a feeder controller this.
    # 'persist' : assumes the limit it observes now holds for the horizon.
    # 'belief'  : observes the limit now and samples the future from a prior
    #             learned from outage history (onset window, duration, type).
    scarcity_info: str = "belief"
    # 'oracle' gives the optimiser realised loads and PV (v1); 'forecast'
    # gives it rolling quantile forecasts and a clear-sky PV forecast.
    load_info: str = "forecast"
    # 'legacy' deterministic LP (v1) | 'slp' scenario LP with CVaR |
    # 'milp' scenario MILP with multicast relay groups, OWA fairness, voltage
    engine: str = "slp"

    # ---- plant physics -------------------------------------------------
    appliance_set: str = "v2"       # 'v1' original | 'v2' recalibrated
    thermal: bool = True            # ETP fleets for AC, fridge, water heater
    deferral: bool = True           # curtailed pump/EV/machinery energy returns
    binary_relays: bool = True      # one on/off relay per flexible circuit
    network: bool = True            # sampled three-phase power flow
    dynamic_cycling_cost: bool = True   # rainflow-informed degradation price
    # Ration early rather than black out at the end of a long island.
    # Tested and REJECTED as a default: over May it raised unserved critical
    # energy 21% for a 7% cut in full-outage time, because the duration
    # prior is wide and most early rationing turned out to be unnecessary.
    # Kept as an option; see docs/iteration_log.md.
    graceful: bool = False


@dataclass
class ForecastConfig:
    """Rolling quantile forecaster and its conformal calibration."""
    warmup_days: int = 14           # history needed before the first fit
    train_window_days: int = 28
    calibration_days: int = 4       # held out from training, used for CQR
    retrain_every_days: int = 7
    horizons_trained: tuple = (1, 2, 4, 8, 12, 16, 20, 24)
    conformal: bool = True
    conformal_alpha: float = 0.20   # nominal 80% interval, [P10, P90]
    hgb_max_iter: int = 80
    n_scarcity_samples: int = 48    # limit paths sampled from the belief
    n_scenarios: int = 6            # kept after Kantorovich reduction
    ar_rho: float = 0.85            # forecast-error autocorrelation per step


@dataclass
class LoadModelConfig:
    """Parameters of the v2 flexible-load physics."""
    backlog_expiry_h: float = 12.0  # deferred pump/EV energy lapses after this
    ambient_day_sd_c: float = 1.5   # day-to-day weather noise on the ambient
    # Minimum time a relay must stay closed after a comfort override, so a
    # unit pushed to its excursion limit actually recovers before it can be
    # curtailed again.
    override_hold_steps: int = 2
    # When the upstream supply is lost entirely the feeder runs as an island
    # on the battery, and every kWh spent on comfort is a kWh not available
    # for lights and fans later in the event. Comfort overrides are then
    # honoured only for these classes: a refrigerator protects food and
    # medicine; an air conditioner or geyser protects comfort, and the fan on
    # the critical circuit keeps running.
    island_overrides: tuple = ("refrigerator",)


@dataclass
class NetworkConfig:
    verify_every_steps: int = 4             # full power flow, hourly samples
    v_min_pu: float = 0.94
    n_groups: int = 24                      # multicast relay groups (milp)
    # Calibrated so the worst premises sits near 0.94 pu at transformer
    # rated load (315 kVA at 0.9 pf), i.e. a feeder that meets the usual
    # ~6% LT voltage-drop planning criterion. The v1 layout (4 laterals x 8
    # poles, 30-55 m spans) fell to 0.88 pu at rated load: it violated the
    # statutory band before SETU did anything, which made every voltage
    # comparison meaningless.
    n_laterals: int = 6
    poles_per_lateral: int = 5
    span_km: tuple = (0.030, 0.040)

    def feeder_kwargs(self) -> dict:
        return dict(n_laterals=self.n_laterals,
                    poles_per_lateral=self.poles_per_lateral,
                    span_km=self.span_km)


@dataclass
class SimConfig:
    days: int = 365
    seed: int = 20261207
    start_month: int = 1
    feeder: FeederConfig = field(default_factory=FeederConfig)
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    scarcity: ScarcityConfig = field(default_factory=ScarcityConfig)
    dispatch: DispatchConfig = field(default_factory=DispatchConfig)
    economics: EconomicsConfig = field(default_factory=EconomicsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    loads: LoadModelConfig = field(default_factory=LoadModelConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)


def v1_model() -> ModelConfig:
    """The original prototype's assumptions, for the ablation ladder."""
    return ModelConfig(scarcity_info="oracle", load_info="oracle",
                       engine="legacy", appliance_set="v1", thermal=False,
                       deferral=False, binary_relays=False, network=False,
                       dynamic_cycling_cost=False, graceful=False)
