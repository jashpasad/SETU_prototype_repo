"""Ablation ladder: from the v1 prototype to the honest model, one step at a time.

Each rung switches on exactly one correction relative to the rung before it,
on the same load, weather and outage realisation, so the effect of every
correction on the headline is measured rather than asserted.

    python scripts/ladder.py [--days 365] [--jobs 8] [--rungs L1,L5]

Writes results/ladder.json.
"""
from __future__ import annotations

import os
# one thread per worker: the histogram GBM and BLAS otherwise each spawn a
# thread per core and eight workers spend more time contending than working
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import dataclasses
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from setu.config import SimConfig, ModelConfig, v1_model     # noqa: E402

V1 = dataclasses.asdict(v1_model())

# (key, description, changes relative to the previous rung)
RUNGS = [
    ("L1", "v1 assumptions, re-run through the new plant: outcomes are "
           "measured against realised load, not read from the plan", {}),
    ("L2", "controller no longer sees future outages: assumes the limit it "
           "observes now persists", {"scarcity_info": "persist"}),
    ("L3", "scenario LP + CVaR over outages sampled from a prior learned "
           "from outage history", {"engine": "slp", "scarcity_info": "belief"}),
    ("L4", "realised loads and PV replaced by rolling conformal quantile "
           "forecasts", {"load_info": "forecast"}),
    ("L5", "one on/off relay per flexible circuit instead of fractional kW",
     {"binary_relays": True}),
    ("L6", "recalibrated appliance set (AC 17% not 40%, desert cooler "
           "190 W), still lumped", {"appliance_set": "v2"}),
    ("L7", "ETP thermal fleets: comfort limits, cold load pickup",
     {"thermal": True}),
    ("L8", "deferred pump/EV/machinery energy returns later",
     {"deferral": True}),
    ("L9", "sampled 3-phase power flow + rainflow degradation price "
           "(full honest model, LP engine)",
     {"network": True, "dynamic_cycling_cost": True}),
    ("L10", "MILP engine: multicast relay groups, OWA fairness, voltage "
            "constraint", {"engine": "milp"}),
]


def rung_models():
    cur = dict(V1)
    out = []
    for key, desc, ch in RUNGS:
        cur = {**cur, **ch}
        out.append((key, desc, dict(cur)))
    return out


def _run(args):
    key, desc, model, days, seed = args
    from setu.simulate import run, summarise
    cfg = SimConfig(days=days, seed=seed)
    cfg.model = ModelConfig(**model)
    t0 = time.time()
    res = run(cfg, progress=False)
    s = summarise(res)
    s["rung"], s["description"], s["runtime_s"] = key, desc, round(time.time() - t0, 1)
    return key, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=SimConfig().seed)
    ap.add_argument("--rungs", default="")
    ap.add_argument("--out", default="results/ladder.json")
    a = ap.parse_args()
    want = set(a.rungs.split(",")) if a.rungs else None
    jobs = [(k, d, m, a.days, a.seed) for k, d, m in rung_models()
            if want is None or k in want]
    out_p = Path(a.out)
    results = json.loads(out_p.read_text()) if out_p.exists() else {}
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for key, s in ex.map(_run, jobs):
            results[key] = s
            print(f"{key:4s} UCE {s['baseline_unserved_critical_mwh_yr']:6.2f} -> "
                  f"{s['setu_unserved_critical_mwh_yr']:6.2f} MWh/yr "
                  f"({s['unserved_critical_energy_reduction_pct']:5.1f}%)  "
                  f"full-outage {s['setu_full_outage_h_per_day']:.3f} h/d  "
                  f"gini {s['gini_mean']:.3f}  [{s['runtime_s']:.0f}s]", flush=True)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(dict(sorted(results.items(),
                                            key=lambda kv: int(kv[0][1:]))),
                                indent=2))
    print(f"saved {out_p}")


if __name__ == "__main__":
    main()
