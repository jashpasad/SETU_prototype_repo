# Model iteration log

How the SETU simulation went from the Round-1 prototype (v1) to the model in
this repository (v2), one criticism at a time. Every number here is from a
full 365-day run at 15-minute resolution and traces to `results/ladder.json`,
`results/experiments.json`, `results/summary.json` or
`docs/validation_output.txt`.

The rule we held to: a correction that makes the headline worse is still a
correction. Several of these did.

---

## Iteration 0 — audit of v1

v1 reported unserved critical energy falling from **58.16 to 2.36 MWh/yr
(−95.9%)** and full outage from **3.28 to 0.002 h/day**. Before changing
anything we listed what in the model could be flattering that result,
ranked by expected effect.

| # | Criticism | Why it matters |
|---|---|---|
| 1 | **The controller saw the future.** The optimiser was handed the *realised* import limit for the next six hours: it knew when every outage would start, how long it would last and how deep it would be. It also read realised loads and PV. The quantile forecaster only scaled critical load by a P90/P50 ratio. | No DISCOM gives a feeder controller this. The value of holding battery energy against an outage that *may* come is the core decision, and foresight removes it. |
| 2 | **The plan was reported as the outcome.** Unserved critical energy was read from the optimiser's own plan, solved against an inflated forecast. Nothing replayed the plan against what actually happened. | The reported number was a forecast, not a measurement. |
| 3 | **Curtailed energy vanished.** The README said deferred energy was "recovered off-peak"; nothing in the code recovered it. No pump refilled its tank, no cooler rebounded. | Deferral looked free. |
| 4 | **Three appliance models were wrong.** The 1.4 kW "air cooler" owned by 40% of homes is an air conditioner (Indian desert coolers draw 150–220 W; the 2024 BEE/CLASP survey found ACs in 17% of urban homes). The refrigerator ETP model leaked heat faster than its compressor could remove it — a 140% duty cycle, 3.8 kWh/day against a BEE-label 0.6–1.0. The water heater had no hot-water draws, so its demand was pure standing loss, around the clock. | Load composition and flexibility were both wrong. |
| 5 | **The forecaster stopped learning in January.** Trained once on 14 January days, used all year; a tree model cannot extrapolate to May. | Forecast quality was overstated. |
| 6 | **Fractional relays.** The allocator water-filled fractional kilowatts across connections; each connection has one on/off relay on its flexible circuit. | Fairness and overshoot were computed for a device that does not exist. |
| 7 | **The LV network broke its own planning rule.** The validated feeder fell to 0.88 pu at transformer rated load, so it violated the statutory band before SETU did anything, and the "curtailment is 7× better than the battery for voltage" claim was measured on it. | Every voltage comparison was against a broken reference. |
| 8 | **One random seed.** | No error bars. |

We also found while working: the saved `validation_output.txt` did not
match the figures quoted in the project notes (8.8× vs 7×; 1.41× vs 1.47×).

---

## Iteration 1 — separate the controller from the feeder

**Change.** A plant (`setu/plant.py`) now holds the true state and resolves
every step against *realised* load, PV and import limit through a real-time
layer: stop charging, discharge harder, open more circuits, and only then
ration the critical tier. The baseline gets its own plant from the same seed.
Random streams are separated so the controller can never change the weather,
loads or outages it is tested against. Every reported number comes from the
plant.

**Check.** With all v1 assumptions restored, the baseline reproduces v1
exactly — identical to the original code over 120 days (max difference
6×10⁻¹³ kW).

**Bug found in our own work.** The first reproduction did not match after
day 57. Cause: giving the new desert cooler a monsoon reduction had also
changed v1's `air_cooler` profile, which shared the name. Renamed; the L1–L5
rungs were re-run.

**Result.** See ladder rung L1.

---

## Iteration 2 — take away the crystal ball

**Change.** `forecast.ScarcityBelief` observes only the current import limit.
Its prior — seasonal event probability, onset window, duration distribution,
shed/cap mix — is what a utility could estimate from its own outage logs.
Within a day it updates: once an event is under way its depth is known and
its remaining duration is conditioned on the time elapsed.

**Validation.** Against 20,000 generated days, the belief's predicted outage
probability over the next six hours is within 1 percentage point of the
generator, and its expected remaining duration for an event two hours old is
2.06 h against the generator's 2.06 h.

**Two controllers tested without foresight.**
- L2: the original deterministic LP, assuming the limit it sees now persists.
- L3: a two-stage stochastic LP — 48 sampled outage paths reduced to 6 by
  Kantorovich fast-forward selection, a here-and-now decision shared across
  scenarios, CVaR₉₀ on unserved critical energy.

---

## Iteration 3 — real forecasts

**Change.** Realised loads and PV replaced by a direct multi-horizon quantile
GBM refitted weekly on a rolling 28-day window, split-conformal calibrated
per horizon band on held-out days, re-issued hourly; and a clear-sky PV
forecast with a persistence cloud estimate.

---

## Iteration 4 — physical relays

**Change.** One on/off relay per flexible circuit. A connection is curtailed
whole or not at all, lowest burden share first.

---

## Iteration 5 — load physics

**Changes.** Recalibrated appliance set (AC 17% at 1.4 kW, desert cooler 45%
at 190 W); ETP thermal fleets for ACs, fridges and geysers with usage
schedules, hot-water draws and hard comfort limits; deferred pump, charger
and machinery energy owed as a backlog and paid back after the event; monthly
Ahmedabad climate normals instead of a sinusoid that put the hottest month in
July.

**Bug found in our own work: priority inversion.** The first thermal run kept
air conditioners running during a total shed, because a unit past its comfort
limit forced its circuit closed — and the real-time layer then rationed
lights and fans to pay for it. Fixed twice:
1. Critical outranks comfort: an override circuit is opened if the
   alternative is rationing the critical tier (each breach is counted).
2. In island mode only refrigerator overrides (food and medicine safety) are
   honoured; AC and geyser overrides are suspended — the fan on the critical
   circuit keeps running. Over 30 May days this cut rationing steps from 91 to 58.

---

## Iteration 6 — network and battery ageing

**Changes.** The LV feeder re-laid out (6 laterals × 5 poles, 30–40 m spans)
to meet the ~6% LT voltage-drop planning criterion: 0.943 pu at the 250 kW
limit, 0.933 pu at DT rated load. A full unbalanced power flow runs hourly in
both baseline and SETU. Degradation is priced from rainflow on the previous
week's SoC (Xu et al. marginal cost) instead of a fixed constant.

**Findings that replace v1 claims.**
- Uniform curtailment is **4.5×** (not 7×) more effective per kW than battery
  injection at the DT for the worst premises' voltage.
- Location matters more than the ratio: the voltage gain per kW curtailed
  varies **10.6×** with where on the feeder it is taken, and curtailment on the
  other two phases does almost nothing.
- The LinDistFlow linearisation used by the MILP is within 0.0006 pu MAE of the
  nonlinear sweep.

---

## Iteration 7 — MILP engine

Multicast relay groups (24 street sections), OWA fairness bound inside the
program, linearised voltage constraint. See rung L10.

---

## Iteration 8 — the fairness metric was partly marking its own homework

**Criticism.** Once deferred energy came back (Iteration 5), the backlog a
household was owed became part of its flexible demand. The fairness ledger
recorded that demand as "available" energy. So every time SETU curtailed a
connection, the payback later enlarged the denominator of that connection's
burden share and made its burden look smaller. Curtailing the payback again
counted the same kilowatt-hours as burden a second time. The Gini fell from
0.307 to 0.208 when deferral was switched on (L7 → L8), which is what
prompted the check.

**Change.** Burden share now counts only curtailment of *fresh* demand,
against fresh demand. Owed backlog is excluded from both sides, in the
ledger and in the MILP's group shares. Rungs L1–L7 have no backlog and are
unaffected; L8–L10 and every headline run were re-run.

**Result.** The year-mean Gini at L8 went from 0.208 back to 0.303;
reliability did not change (4.08 → 4.02 MWh/yr). On the corrected measure
SETU's steady-state Gini is 0.297 against 0.387 with fairness off. The 0.25
target is **not** met. Without this check we would have reported it as met.

---

## Rejected: graceful degradation as a default

**Idea.** Minimising expected unserved energy is indifferent between rationing
everyone a little and blacking everyone out at the end of a long island. Add a
penalty on shortfall above 50% of the critical tier so the controller rations
early when the scenarios say a long shed is likely.

**Measured over 30 May days.** Unserved critical energy +21% (6.61 → 7.98
MWh/yr); full-outage time −7% (0.458 → 0.425 h/day). The duration prior is
wide, so most early rationing turned out to be unnecessary, and the longest
events still end with an empty battery. Kept as an option, off by default.

**Confirmed over the full year** (`results/experiments.json`): unserved
critical energy 4.04 → 4.82 MWh/yr (+19%), full outage 0.336 → 0.334 h/day.
A large cost for no benefit.

---

## Iteration 9 — robustness and what actually moves the result

Full-year runs on the final model (`results/experiments.json`).

- **Five independent realisations** of load, weather and outages: unserved
  critical energy 3.83 ± 0.25 MWh/yr, a reduction of 93.2% ± 0.7%; Gini
  0.298 ± 0.004. The reference realisation (4.04, 92.4%) is the joint worst of the
  five, so the headline is not a lucky draw.
- **An outage-schedule data feed is worth almost nothing** once the
  stochastic planner is in place: 4.04 → 3.95 MWh/yr. The belief captures
  nearly all of what foresight was worth.
- **Battery energy is the lever.** All residual unserved energy is in total
  sheds. 375 kWh: 1.85 MWh/yr; 500 kWh: 0.72 MWh/yr, at ₹14.3 and ₹28.5
  lakh more capex.
- **The island override policy is right.** Honouring AC and geyser comfort
  overrides while islanded raises unserved critical energy 44%
  (4.04 → 5.80).
- **Battery life is a real concern.** At 280 equivalent full cycles a year,
  the Xu et al. LMO coefficients project 4.3 years. These coefficients are
  conservative for LFP, but until an LFP fit is done the economics are
  unproven.
- **Conformal calibration over-covers on the real forecaster.** The raw
  one-hour band already covered 80.1% of a nominal 80%; after conformal
  adjustment it covers 85.0%. The synthetic test, where raw bands covered
  49%, overstated the problem. The extra width makes dispatch slightly
  conservative; we left it on.

---

## The ladder

Each rung adds one correction to the rung above it. All rungs use the same
seed and run 365 days. Source: `results/ladder.json`.

| Rung | Correction | Baseline MWh/yr | SETU MWh/yr | Reduction | Full outage h/day | Gini, year mean |
|---|---|---|---|---|---|---|
| v1 | Round-1 submission (plan reported as outcome) | 58.16 | 2.36 | 95.9% | 0.002 | — |
| L1 | v1 assumptions, outcome measured on the plant | 58.16 | 0.50 | 99.1% | 0.045 | 0.294 |
| L2 | no foresight; deterministic LP assumes today's limit persists | 58.16 | 4.73 | 91.9% | 0.300 | 0.336 |
| L3 | two-stage stochastic LP over sampled outages | 58.16 | 0.77 | 98.7% | 0.079 | 0.314 |
| L4 | real forecasts (rolling conformal GBM, clear-sky PV) | 58.16 | 2.03 | 96.5% | 0.210 | 0.322 |
| L5 | one on/off relay per flexible circuit | 58.16 | 2.02 | 96.5% | 0.209 | 0.320 |
| L6 | recalibrated appliance set | 50.71 | 2.41 | 95.2% | 0.224 | 0.432 |
| L7 | ETP thermal fleets with comfort limits | 51.15 | 3.24 | 93.7% | 0.292 | 0.307 |
| L8 | deferred energy owed and paid back | 53.48 | 4.02 | 92.5% | 0.334 | 0.303 |
| L9 | power flow + rainflow cycling price | 53.48 | 4.04 | 92.4% | 0.336 | 0.302 |
| L10 | MILP: multicast groups, OWA fairness, voltage | 53.48 | 3.97 | 92.6% | 0.330 | 0.352 |

L8–L10 are on the corrected fairness measure (iteration 8).

**What each rung says, and the criticism it answers.**

- **L1: measuring on the plant made v1 look *better*.** We expected the
  reverse. v1 read unserved energy from a plan solved against an inflated
  P90 critical forecast, so the plan over-reserved. When the plan is replayed
  against realised load, the real-time layer can also discharge harder than
  planned. Correction #2 was real, but it had been costing v1, not flattering
  it. We report this rather than keep the 2.36 figure, which was never a
  measurement.
- **L2: foresight was the big flattery.** Taking away the outage schedule
  raises unserved energy 9.5× (0.50 → 4.73 MWh/yr), and full outage rises
  from 0.045 to 0.300 h/day. A deterministic controller that assumes no
  outage is coming has no reason to hold battery energy back.
- **L3: the stochastic optimiser earns its place.** Planning over outages
  sampled from the prior recovers 94% of what foresight was worth
  (4.73 → 0.77). This is the strongest single argument for the optimisation
  layer.
- **L4: real forecasts cost 1.26 MWh/yr** (0.77 → 2.03). This is the price
  of not knowing the evening's load and PV exactly.
- **L5: binary relays cost nothing measurable** (2.03 → 2.02). With 430
  connections, whole-circuit granularity is fine enough.
- **L6: less flexibility than v1 assumed.** With ACs in 17% of homes instead
  of 40%, and desert coolers at 190 W, there is less load to curtail. SETU
  gets worse (2.41) and the baseline improves (lower total load). Gini rises
  to 0.432: the remaining flexible load sits in fewer homes.
- **L7: thermal limits cap deferral.** An AC past its comfort limit must come
  back on, so long curtailment is no longer free (3.24). Gini improves to
  0.307, probably because the limits force held-off units back on and spread
  curtailment to others.
- **L8: deferred energy comes back.** Paying the backlog back raises load
  after each event, in the baseline as well (51.15 → 53.48 MWh/yr from extra
  DT overload). SETU goes to 4.02. On the first run the Gini fell to 0.208;
  that turned out to be a flaw in the metric (iteration 8). Corrected, it is
  0.303.
- **L9: no effect on reliability.** The power flow is measurement only on
  the LP engine, and the dynamic cycling price barely moves dispatch when the
  binding constraint is battery *energy* in a long shed.
- **L10: the MILP was not adopted.** Reliability is within 2% of L9
  (3.97 vs 4.04), but fairness is worse (0.352 vs 0.302) and it takes
  about 1.6–1.9× as long per year. Its 24 street-section groups are coarser than
  per-connection relays, so the OWA bound works on blunter units than the
  burden-share allocator. The MILP stays as an option for feeders where
  voltage binds: it is the only engine that can target curtailment by
  location.

**Net effect.** Making the model honest and physical took SETU's unserved
critical energy from a claimed 2.36 to a measured 4.04 MWh/yr. The
reduction against the baseline went from 95.9% to 92.4%, and full outage
from 0.002 to 0.336 h/day, and the Gini from a claimed 0.298 to a measured
0.297, still above the 0.25 target. The product engine is the stochastic LP
(L9).
