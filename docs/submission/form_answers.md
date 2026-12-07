# SETU — Prototype-round form answers (Phase 2: Prototype Details)

In the order and wording of the YouNoodle form, ready to paste. Every result
figure traces to `results/summary.json`, `results/experiments.json` or
`docs/validation_output.txt`; external figures carry their source.

---

### Project Name

SETU — Neighbourhood Reliability Layer for Renewable-Heavy Feeders

### Prototype stage

Working Software

### What the prototype does, with the key features built

SETU is a control layer at the low-voltage distribution transformer (DT). When supply falls short, a DISCOM today can only open the feeder breaker, so every home goes dark. SETU splits each connection into a critical circuit (lights, fan, phone charging, medical devices) and a flexible circuit (AC, geyser, pump, EV charger, cooler). It then keeps the feeder inside its import limit by opening flexible circuits and discharging a shared battery, so the critical tier stays on.

Key features built:
- A full-year simulator of a 430-connection feeder at 15-minute resolution. The controller, the relay allocator and the physical feeder are separate models, and every result is measured on the feeder model, not read from the controller's plan.
- A controller with no foresight. It sees only the current import limit and plans over outages sampled from a prior learnt from outage history. A two-stage stochastic optimiser (minimising expected and tail (CVaR) loss of critical energy) chooses battery and curtailment every 15 minutes. A deterministic safety layer always has the last word.
- Rolling quantile load forecasting (gradient boosting, refitted weekly) with conformal calibration, plus a clear-sky solar forecast.
- Physical appliance models: ACs, fridges and geysers as thermal systems with comfort limits; deferred pump and charger energy is paid back after the event.
- A fairness ledger: whole circuits are opened lowest burden share first, and the Gini of burden share is published as an accountability metric.
- Three-phase LV power flow, battery ageing from rainflow counting, and an MILP variant with multicast relay groups and a voltage constraint.
- An operator console (Streamlit, five tabs) and a self-audit: an ablation ladder that switches on each modelling correction in turn.

### Solution architecture or flow diagram

Upload: `SETU_architecture.pdf` (or `SETU_architecture.png`)

### Technologies used: languages, frameworks, tools, hardware, AI/ML, cloud

Language: Python 3.12. Numerical: NumPy, pandas, SciPy. AI/ML: scikit-learn gradient-boosted quantile regression with conformal calibration. Optimisation: CVXPY with the HiGHS and CLARABEL solvers (two-stage stochastic LP/MILP). Interface: Streamlit and Plotly. Charts: Matplotlib. Hardware: none yet (software simulation). Cloud: none; runs fully offline on a laptop.

### Third-party integrations or APIs used, if any

None. The prototype is fully self-contained and uses only open-source libraries.

### Data used: source, and whether it's real, sample or simulated

Simulated. Household and enterprise loads are synthesised bottom-up from appliance assumptions recalibrated against published Indian data (BEE/CLASP 2024 appliance-ownership survey, BEE fridge label energy, retail desert-cooler ratings). Monthly Ahmedabad temperature normals drive the thermal appliance models. Outages come from a stochastic generator (about 2.9 scarcity hours a day, mostly evening, 60% total sheds) designed as a stress test. No real DISCOM data was used.

### Demo video link, 3–5 minutes

To add: upload the recording (YouTube unlisted or Google Drive, "anyone with the link") and paste the link. Script at the end of this file.

### Live demo, app or website link, if any

Leave blank, or: "Runs locally: `streamlit run app/dashboard.py` (instructions in the repository README)."

### Source code repository link

https://github.com/jashpasad/SETU_prototype_repo

### Presentation deck upload (PDF, max 15 slides)

Upload: `SETU_deck.pdf` (14 slides)

### Screenshots or photos of the prototype (Zip file)

Upload: `SETU_screenshots.zip` (five operator-console views)

### The problem today, with numbers or evidence where possible

A DISCOM's control over an LV feeder is binary. Facing a 30 kW deficit on a 220 kW transformer, it cannot ask for 30 kW; it opens the breaker and takes all 220. Every home, shop and clinic goes dark together, although most of that load (pumps, geysers, ACs, chargers) could wait. Only a small slice — lights, fans, phone charging, medical refrigeration — truly cannot. In our feeder model that critical slice is about 19% of energy.

Supply is still short in many places: rural India averaged 22.6 hours a day in FY25 and urban India 23.4 hours (PIB, Ministry of Power, Feb 2025), and several states were below 20 hours in rural areas in FY24 (Rajya Sabha reply). Evening ramps on solar-heavy feeders make the shortfall sharper. On our stress-test feeder, binary control leaves the critical tier fully dark for 3.62 hours a day and loses 53.48 MWh a year of critical energy.

### Results achieved or expected, and how they were measured (test, simulation, user trial)

Measured by simulation: one full year (35,040 fifteen-minute steps) on a feeder of 400 homes and 30 micro-enterprises, a 315 kVA transformer, about 340 kWp of rooftop solar and a 250 kWh / 125 kW community battery. Baseline (binary feeder control) and SETU face the same loads, weather and outages, each on its own model of the physical feeder.

- Unserved critical energy: 53.48 → 4.04 MWh/yr (−92.4%).
- Critical-supply availability: 67.26% → 97.53%.
- Full outage of the critical tier: 3.62 → 0.336 hours a day.
- Robustness: across five independent simulated years the reduction is 93.2% ± 0.7%.
- Partial import caps and transformer overloads now cost no critical energy. What remains comes from long total outages, when the battery runs out; a 500 kWh battery cuts it to 0.72 MWh/yr.
- Fairness: the Gini of curtailment burden falls from 0.387 (constraint off) to 0.297 (on), at a cost of 0.08 MWh/yr. Our target was 0.25, which we have not yet reached.
- With the stochastic planner, even giving SETU the DISCOM's actual outage schedule improves the result only to 3.95 MWh/yr, so no schedule data feed is needed.
- Each module is also validated on its own: power flow, appliance energy against BEE labels, emergent cold-load pickup, and outage-belief calibration (docs/validation_output.txt).

We audited our own Round-1 model. It had given the controller the real outage schedule six hours ahead and reported the plan as the outcome. These figures are what remains after removing both, so they are deliberately lower than our Round-1 claim.

### Key success metric and the improvement shown

Unserved critical energy (critical load that goes unserved, MWh per year): 53.48 → 4.04 MWh/yr, a 92.4% reduction (93.2% ± 0.7% across five simulated years). Critical-supply availability rises from 67.3% to 97.5%.

### Cost to build the prototype, and estimated cost to scale

Prototype: ₹0 direct cost — open-source stack on our own laptops, about three person-weeks of work.

At scale, per feeder (one distribution transformer, 430 connections): ₹37.27 lakh, or ₹8,667 per connection. Breakdown: 250 kWh battery ₹22.5 lakh; 125 kW grid-forming inverter ₹6 lakh; 430 relays ₹3.87 lakh; transformer sensing and controller ₹1.5 lakh; installation ₹3.4 lakh. The avoided loss of critical supply is valued at ₹46.97 lakh a year (value of lost load; a benefit to consumers, not a cash flow). Open risk: our ageing model, fitted to LMO cells, projects a 4.3-year battery life; an LFP-specific fit is the first next step.

### Business model or revenue/cost model, if any

SETU is sold to DISCOMs per distribution transformer: controller, battery and relays as capex, plus an annual software and monitoring fee. It turns a breaker trip into targeted curtailment, cutting the interruption hours a DISCOM reports in its reliability indices (SAIDI, SAIFI).

It rides on hardware DISCOMs are already installing: RDSS (outlay ₹3.04 lakh crore) has sanctioned 20.33 crore smart meters, including 52.5 lakh at distribution transformers (Lok Sabha replies, 2025). DT meters supply SETU's measurements, and a smart meter's disconnect relay gives it a last-resort rationing switch.

Community option: where a residents' cooperative owns the battery, a subscription of ₹90 a month per home and ₹450 per enterprise raises ₹5.94 lakh a year per feeder towards operation and battery replacement. The published fairness ledger is what keeps members consenting.

### Plan for next steps: who will use it and how it will be rolled out

Who will use it: DISCOM distribution engineers and control rooms run SETU at each transformer and use the console to see what was curtailed and why. Households and shops on the feeder see their own burden share in the monthly fairness ledger. Where a cooperative owns the battery, its committee uses the same ledger.

Rollout:
1. Months 0–3: fit LFP battery-ageing coefficients and re-cost the battery. With a partner DISCOM, replay one real feeder's smart-meter and outage logs through the model to test our load synthesis against measurement.
2. Months 3–6: hardware-in-the-loop bench — controller, smart-meter relay and LoRaWAN multicast switching real circuits.
3. Months 6–12: pilot at one distribution transformer on a solar-heavy feeder with frequent evening outages. Publish the fairness ledger monthly and compare interruption hours with neighbouring feeders.
4. After the pilot: scale feeder by feeder alongside RDSS smart-meter and DT-meter installation, starting with the feeders that have the most outage hours. In parallel, close the fairness gap to our 0.25 target and size the battery per feeder.

### Broader impact (social, environmental, or economic), if any

Social: when supply falls short, the people hurt most are those who lose lights, fans, phone charging and medicine refrigeration, not those whose geyser runs an hour late. SETU protects that critical slice for every connection on the feeder instead of none of them; in our simulation critical-supply availability rises from 67% to 98%. The fairness ledger makes curtailment accountable to the households who bear it, which is what keeps a scheme like this publicly acceptable.

Environmental: it lets feeders with heavy rooftop solar ride through evening shortfalls without blacking out homes, so more renewable capacity can be connected without sacrificing reliability.

Economic: the avoided loss of critical supply is valued at ₹46.97 lakh a year per feeder. Because SETU needs no outage schedule from the DISCOM and runs on smart meters already being installed, it can be deployed one transformer at a time.

### Schneider Electric Talent Community Registration

Each of you must register at https://careers.se.com/event-5999/talentcommunity/form?lang=en-US, then tick the confirmation box.

---

## Demo video script (about 4 minutes)

1. **0:00–0:30 · The problem.** Slide 2: a DISCOM can only open the breaker. One sentence on SETU: shed appliances, not neighbourhoods.
2. **0:30–1:15 · Reliability tab.** 97.5% availability vs 67.3%; −92.4% unserved critical energy. Point to the monthly bars, then the panel explaining that caps cost nothing and the residual is long total sheds.
3. **1:15–2:00 · Evening replay.** Drag to a shed day (for example day 178). Show the import limit dropping to zero, flexible load curtailed in red, the battery carrying the green critical tier, and the battery running out late in a long shed: that is the honest residual.
4. **2:00–2:45 · Fairness ledger.** The controlled experiment: the same year with the constraint off (coral) and on (teal). Gini 0.387 → 0.297, cost 0.08 MWh/yr, target 0.25 missed, and we say so.
5. **2:45–3:30 · How honest is this?** The ladder: Round 1 claimed 2.36; with foresight removed it rose to 4.73; the stochastic planner recovered most of it; real physics brings it to 4.04. Five independent years: 93.2% ± 0.7%.
6. **3:30–4:00 · Close.** Battery size is the lever; next step is a pilot transformer with a DISCOM. Team names and the repository link.
