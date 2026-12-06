"""Robustness and sensitivity experiments on the honest model.

  seeds     five independent realisations (loads, weather, outages) -> spread
  control   fairness constraint OFF (same realisation as seed 0)
  oracle    controller given the DISCOM's outage schedule in advance: the
            value of an outage-schedule data feed
  bat375 / bat500   larger community battery (capex scaled)
  overrides_all     comfort overrides honoured even when islanded
  graceful          ration early in a likely-long island (rejected default)

    python scripts/experiments.py [--engine slp|milp] [--days 365] [--jobs 8]

Writes results/experiments.json.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from setu.config import SimConfig                         # noqa: E402

SEEDS = (20261207, 11, 22, 33, 44)


def build(name, engine, days):
    cfg = SimConfig(days=days)
    cfg.model.engine = engine
    fair = True
    if name.startswith("seed"):
        cfg.seed = SEEDS[int(name[4:])]
    elif name == "control":
        fair = False
    elif name == "oracle":
        cfg.model.scarcity_info = "oracle"
    elif name.startswith("bat"):
        kwh = float(name[3:])
        f = kwh / cfg.battery.capacity_kwh
        cfg.battery.capacity_kwh = kwh
        cfg.battery.power_kw *= f
        cfg.economics.battery_cost_inr *= f
        cfg.economics.pcs_cost_inr *= f
    elif name == "graceful":
        cfg.model.graceful = True
    elif name == "overrides_all":
        cfg.loads.island_overrides = ("refrigerator", "air_conditioner",
                                      "water_heater")
    return cfg, fair


def _run(args):
    name, engine, days = args
    from setu.simulate import run, summarise
    cfg, fair = build(name, engine, days)
    t0 = time.time()
    res = run(cfg, enforce_fairness=fair, progress=False)
    s = summarise(res)
    g = res["daily_gini"][30:] if res["daily_gini"].size > 30 else res["daily_gini"]
    s["gini_mean_steady"] = round(float(g.mean()), 3)
    s["gini_p95_steady"] = round(float(np.percentile(g, 95)), 3)
    s["burden_share_max_pct"] = round(res["ledger"].summary()["burden_share_max_pct"], 1)
    s["experiment"], s["runtime_s"] = name, round(time.time() - t0, 1)
    return name, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="slp")
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="results/experiments.json")
    a = ap.parse_args()
    names = ([f"seed{i}" for i in range(len(SEEDS))]
             + ["control", "oracle", "bat375", "bat500", "overrides_all",
                "graceful"])
    if a.only:
        names = [n for n in names if n in a.only.split(",")]
    out_p = Path(a.out)
    results = json.loads(out_p.read_text()) if out_p.exists() else {}
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for name, s in ex.map(_run, [(n, a.engine, a.days) for n in names]):
            results[name] = s
            print(f"{name:14s} UCE {s['baseline_unserved_critical_mwh_yr']:6.2f} -> "
                  f"{s['setu_unserved_critical_mwh_yr']:6.2f} MWh/yr "
                  f"({s['unserved_critical_energy_reduction_pct']:5.1f}%)  "
                  f"avail {s['critical_energy_availability_pct']:.2f}%  "
                  f"gini {s['gini_mean_steady']:.3f}  [{s['runtime_s']:.0f}s]",
                  flush=True)
            out_p.write_text(json.dumps(results, indent=2))
    seeds = [results[k] for k in results if k.startswith("seed")]
    if len(seeds) > 1:
        agg = {}
        for key in ("setu_unserved_critical_mwh_yr", "baseline_unserved_critical_mwh_yr",
                    "unserved_critical_energy_reduction_pct",
                    "critical_energy_availability_pct",
                    "baseline_critical_energy_availability_pct",
                    "setu_full_outage_h_per_day", "baseline_outage_h_per_day",
                    "gini_mean_steady", "deferred_share_of_flexible_pct"):
            v = np.array([r[key] for r in seeds], dtype=float)
            agg[key] = {"mean": round(float(v.mean()), 3),
                        "sd": round(float(v.std(ddof=1)), 3),
                        "min": round(float(v.min()), 3),
                        "max": round(float(v.max()), 3)}
        results["_seed_aggregate"] = agg
        out_p.write_text(json.dumps(results, indent=2))
        for k, v in agg.items():
            print(f"  {k:45s} {v['mean']:8.3f} +/- {v['sd']:.3f}  [{v['min']}, {v['max']}]")
    print(f"saved {out_p}")


if __name__ == "__main__":
    main()
