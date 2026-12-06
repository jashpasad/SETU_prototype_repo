# SETU — Prototype-round form answers

Ready to paste into YouNoodle. Every result figure traces to
`results/summary.json`, `results/experiments.json` or
`docs/validation_output.txt`; external figures carry their source.

---

## Project name

SETU — Neighbourhood Reliability Layer for Renewable-Heavy Feeders

## Prototype stage

Working software simulation, validated end to end. No hardware has been
built.

## What the prototype does, and the key features built

SETU is a control layer at the low-voltage distribution transformer (DT). When
supply falls short, a DISCOM today can only open the feeder breaker, so every
home goes dark. SETU splits each connection into a critical circuit (lights,
fan, phone, medical) and a flexible circuit (AC, geyser, pump, EV charger,
cooler). It then keeps the feeder inside its import limit by opening flexible
circuits and discharging a shared battery, so the critical tier stays on.

Key features built:
- A year-long simulator of a 430-connection feeder at 15-minute resolution.
  The controller, the relay allocator and the physical feeder are separate
  models, and every result is measured on the feeder model, not read from the
  controller's plan.
- A controller with no foresight. It sees only the import limit now and
  plans over outages sampled from a prior learnt from outage history. A
  two-stage stochastic optimiser (CVaR on lost critical energy) picks the
  battery and curtailment decision every 15 minutes.
- Rolling quantile load forecasting with conformal calibration, and a
  clear-sky PV forecast.
- Physical appliance models: air conditioners, fridges and geysers as thermal
  systems with comfort limits; pump and charger energy that is paid back after
  an event.
- A fairness ledger: whole circuits are opened lowest burden share first, and
  the Gini of burden share is published as an accountability metric.
- Three-phase LV power flow, battery ageing from rainflow counting, and an
  MILP variant with multicast relay groups and a voltage constraint.
- An operator console (Streamlit, five tabs) and a self-audit: an ablation
  ladder that switches on each modelling correction in turn.

## Solution architecture / flow diagram

Upload `docs/submission/SETU_architecture.pdf` (or `.png`).

## Technologies used

Python 3.12, NumPy, pandas, SciPy, scikit-learn, CVXPY with HiGHS and
CLARABEL, Streamlit, Plotly, Matplotlib.

## Third-party integrations / APIs

None. The prototype is fully self-contained and runs offline.

## Data used

Fully simulated. Loads are synthesised bottom-up from appliance assumptions,
recalibrated against published Indian data (BEE/CLASP 2024 appliance
ownership survey, BEE fridge label energy, retail desert-cooler ratings).
Monthly Ahmedabad temperature normals drive the thermal models. Outages come
from a stochastic generator (about 2.9 scarcity hours a day, 60% total sheds,
evening onset) designed as a stress test. No real DISCOM data was used.

## Demo video (3–5 min)

To record. Suggested script in the last section of this file.

## Live demo link

Optional. The console runs locally with `streamlit run app/dashboard.py`.

## Source code repository

https://github.com/jashpasad/SETU_prototype_repo

## Presentation deck

Upload `docs/submission/SETU_deck.pdf` (14 slides).

## Screenshots

Upload `docs/submission/SETU_screenshots.zip` (five console views, also in
`docs/screenshots/`).

## The problem today, with numbers

A DISCOM's control over an LV feeder is binary. Facing a 30 kW deficit on a
220 kW transformer, it cannot ask for 30 kW; it opens the breaker and takes all
220. Every home, shop and clinic goes dark together, although most of that
load (pumps, geysers, ACs, chargers) could wait. Supply is still short in
many places: rural India averaged 22.6 hours a day in FY25 and urban India
23.4 hours (PIB, Ministry of Power), and several states were below 20 hours
in rural areas in FY24 (Rajya Sabha reply). Evening ramps on solar-heavy
feeders make the shortfall sharper. On our stress-test feeder, binary control
leaves the critical tier fully dark for 3.62 hours a day and loses 53.48 MWh a
year of critical energy.

## Results achieved, and how they were measured

Measured over one simulated year (35,040 fifteen-minute steps) on a feeder of
400 homes and 30 micro-enterprises, a 315 kVA DT, about 340 kWp of rooftop PV
and a 250 kWh / 125 kW battery. Baseline and SETU face the same loads,
weather and outages, each on its own model of the physical feeder.

- Unserved critical energy: 53.48 → 4.04 MWh/yr (−92.4%).
- Critical-supply availability: 67.26% → 97.53%.
- Full outage of the critical tier: 3.62 → 0.336 h/day.
- Across five independent years: reduction 93.2% ± 0.7%.
- Partial import caps and transformer overloads now cost no critical energy;
  everything that remains happens in long total sheds, when the battery runs
  out. A 500 kWh battery cuts it to 0.72 MWh/yr.
- Fairness: the Gini of curtailment burden falls from 0.387 (constraint off)
  to 0.297 (on), at a cost of 0.08 MWh/yr. Our target was 0.25, which we
  have not reached.
- With the stochastic planner, giving SETU the DISCOM's actual outage
  schedule improves the result only to 3.95 MWh/yr, so no schedule data feed
  is needed.

We audited our own Round-1 model. It had given the controller the real outage
schedule six hours ahead and reported the plan as the outcome. The figures
above are what remains after removing both, and they are lower than our
Round-1 claim on purpose.

## Key success metric and improvement

Unserved critical energy: 53.48 → 4.04 MWh/yr, −92.4% (93.2% ± 0.7% across
five simulated years). Critical-supply availability 67.3% → 97.5%.

## Cost to build the prototype, and to scale

Prototype: ₹0 direct cost, open-source stack, about three person-weeks.

At scale, per feeder: ₹37.27 lakh (₹8,667 per connection). That is a
250 kWh battery (₹22.5 lakh), a grid-forming 125 kW PCS (₹6 lakh), 430
relays (₹3.87 lakh), DT sensing and controller (₹1.5 lakh), and installation
(₹3.4 lakh). The avoided lost critical load is valued at ₹46.97 lakh a year
(a value to consumers, not a cash flow). Open risk: our ageing model, fitted
to LMO cells, projects a 4.3-year battery life; an LFP-specific fit is the
first next step.

## Business model

SETU is sold to DISCOMs per distribution transformer: controller, battery and
relays as capex, plus an annual software and monitoring fee. It turns a
breaker trip into targeted curtailment, cutting the interruption hours a
DISCOM reports in its reliability indices (SAIDI, SAIFI). It rides on
hardware DISCOMs are already installing. RDSS (outlay ₹3.04 lakh crore) has
sanctioned 20.33 crore smart meters, including 52.5 lakh at distribution
transformers (Lok Sabha replies, 2025). DT meters supply SETU's
measurements, and a smart meter's disconnect relay gives it a last-resort
rationing switch. Where a residents' cooperative owns the battery, a
subscription of ₹90 a month per home and ₹450 per enterprise raises
₹5.94 lakh a year per feeder towards operation and battery replacement. The
published fairness ledger is what keeps members consenting.

## Plan for next steps

1. Fit LFP battery-ageing coefficients and re-cost the battery.
2. Replay one real feeder's smart-meter and outage logs through the model to
   test the load synthesis against measurement.
3. Hardware-in-the-loop: controller, smart-meter relay and LoRaWAN multicast
   on a bench feeder.
4. Pilot one distribution transformer with a DISCOM and publish the fairness
   ledger monthly.
5. Close the fairness gap to the 0.25 target (longer ledger window, rotation
   rules) and optimise battery size per feeder.

## Broader impact

When supply falls short, the people hurt most are those who lose lights,
fans, phone charging and medicine refrigeration, not those whose geyser runs
an hour late. SETU protects that critical slice for every connection on the
feeder instead of none of them. In our simulation, critical-supply
availability rises from 67% to 98%. It lets a feeder with heavy rooftop solar
ride through evening shortfalls without a blackout. It also makes
curtailment accountable: the fairness ledger shows each household how much of
its flexible demand was deferred, which is the condition for a scheme like
this keeping public consent. Because the controller needs no outage schedule
from the DISCOM and runs on smart meters that are already being installed, it
can be deployed one transformer at a time.

---

## Demo video script (about 4 minutes)

1. **0:00–0:30 · The problem.** Slide 2: a DISCOM can only open the breaker.
   One sentence on SETU: shed appliances, not neighbourhoods.
2. **0:30–1:15 · Reliability tab.** 97.5% availability vs 67.3%; −92.4%
   unserved critical energy. Point to the monthly bars, then the panel
   explaining that caps cost nothing and the residual is long total sheds.
3. **1:15–2:00 · Evening replay.** Drag to a shed day (e.g. day 178). Show the
   import limit dropping to zero, flexible load curtailed in red, the battery
   carrying the green critical tier, and the battery running out late in a
   long shed: that is the honest residual.
4. **2:00–2:45 · Fairness ledger.** The controlled experiment: the same year
   with the constraint off (coral) and on (teal). Gini 0.387 → 0.297, cost
   0.08 MWh/yr, target 0.25 missed, and we say so.
5. **2:45–3:30 · How honest is this?** The ladder: Round 1 claimed 2.36; with
   foresight removed it rose to 4.73; the stochastic planner recovered most
   of it; real physics brings it to 4.04. Five independent years: 93.2% ±
   0.7%.
6. **3:30–4:00 · Close.** Battery size is the lever; next step is a pilot DT
   with a DISCOM. Team names and the repository link.
