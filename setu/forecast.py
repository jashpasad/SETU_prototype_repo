"""Scarcity-event generation and probabilistic net-load forecasting.

The dispatch optimiser is given distributions, not point estimates, because
the decision it makes is a risk decision: spend stored energy now, or hold it
against a deficit that may or may not arrive.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from .config import STEPS_PER_DAY, STEPS_PER_HOUR, ScarcityConfig

QUANTILES = (0.10, 0.50, 0.90)


def generate_scarcity(doy: int, cfg: ScarcityConfig,
                      rng: np.random.Generator) -> np.ndarray:
    """Import limit in kW for each step of the day.

    Normal operation sits at the full import limit. A scarcity event either
    drives it to zero ('shed' - the upstream breaker opens) or reduces it to
    a fraction of the limit ('cap').
    """
    limit = np.full(STEPS_PER_DAY, cfg.normal_import_limit_kw)
    month = min(11, int((doy - 1) / 30.5))
    p = cfg.daily_event_probability * cfg.seasonal_multiplier[month]
    if rng.random() > min(p, 0.99):
        return limit

    dur = float(np.clip(rng.normal(cfg.mean_duration_h, cfg.duration_sd_h),
                        cfg.min_duration_h, cfg.max_duration_h))
    start = rng.uniform(cfg.earliest_start_h, cfg.latest_start_h)
    i0 = int(start * STEPS_PER_HOUR)
    i1 = min(STEPS_PER_DAY, i0 + int(round(dur * STEPS_PER_HOUR)))

    if rng.random() < cfg.shed_probability:
        limit[i0:i1] = 0.0
    else:
        frac = rng.uniform(*cfg.cap_fraction_range)
        limit[i0:i1] = cfg.normal_import_limit_kw * frac
    return limit


# ----------------------------------------------------------------------
def _features(net_load: np.ndarray, pv: np.ndarray, doy_arr: np.ndarray) -> np.ndarray:
    """Build the feature matrix for the quantile forecaster."""
    n = net_load.size
    idx = np.arange(n)
    step = idx % STEPS_PER_DAY
    hour = step / STEPS_PER_HOUR
    lag1 = np.roll(net_load, 1)
    lag4 = np.roll(net_load, 4)
    lag_day = np.roll(net_load, STEPS_PER_DAY)
    return np.column_stack([
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * doy_arr / 365), np.cos(2 * np.pi * doy_arr / 365),
        lag1, lag4, lag_day, pv,
    ])


class QuantileNetLoadForecaster:
    """Gradient-boosted quantile regression on feeder net load.

    Trained on a warm-up history, then used to produce P10/P50/P90 net-load
    forecasts over the optimiser's horizon.
    """

    def __init__(self, quantiles=QUANTILES, n_estimators: int = 120):
        self.quantiles = quantiles
        self.models = {
            q: GradientBoostingRegressor(loss="quantile", alpha=q,
                                         n_estimators=n_estimators,
                                         max_depth=3, learning_rate=0.1,
                                         random_state=7)
            for q in quantiles
        }
        self.fitted = False

    def fit(self, net_load: np.ndarray, pv: np.ndarray, doy_arr: np.ndarray):
        X = _features(net_load, pv, doy_arr)
        valid = slice(STEPS_PER_DAY, None)
        for q, m in self.models.items():
            m.fit(X[valid], net_load[valid])
        self.fitted = True
        return self

    def predict(self, net_load: np.ndarray, pv: np.ndarray,
                doy_arr: np.ndarray) -> dict:
        X = _features(net_load, pv, doy_arr)
        return {q: m.predict(X) for q, m in self.models.items()}


def horizon_quantiles(forecaster: QuantileNetLoadForecaster,
                      history: np.ndarray, pv_fc: np.ndarray,
                      doy: int, k: int) -> dict:
    """P10/P50/P90 net load for the next k steps, given recent history."""
    if not forecaster.fitted:
        return {q: pv_fc * 0.0 for q in QUANTILES}
    pad = np.concatenate([history[-STEPS_PER_DAY:], np.repeat(history[-1], k)])
    pv_pad = np.concatenate([np.repeat(pv_fc[0], STEPS_PER_DAY), pv_fc])
    doy_pad = np.full(pad.size, doy)
    out = forecaster.predict(pad, pv_pad, doy_pad)
    return {q: v[-k:] for q, v in out.items()}


# ======================================================================
# v2: honest information model
# ======================================================================
class ScarcityBelief:
    """What a DT controller can actually know about upstream supply.

    v1 handed the optimiser the realised import limit for the next six hours:
    it knew when every outage would start, how long it would last and how
    deep it would be. No DISCOM provides that to a feeder controller, and it
    flattered the result more than any other assumption.

    This class observes only the limit at the current step. Everything else
    comes from a prior that a utility could estimate from its own outage
    logs: the seasonal probability of an event on a given day, the window in
    which events start, the duration distribution, and the shed/cap mix. The
    prior is assumed to be learned exactly; misestimating it would cost more.

    Within a day it updates on what it has seen: once an event is under way
    its type and depth are known and its remaining duration is conditioned
    on the time already elapsed; once it has ended, no second event is
    expected (the outage history shows at most one per day).
    """

    def __init__(self, cfg: ScarcityConfig, rng: np.random.Generator,
                 n_prior: int = 20000):
        self.cfg = cfg
        self.rng = rng
        self.normal = cfg.normal_import_limit_kw
        d = np.clip(rng.normal(cfg.mean_duration_h, cfg.duration_sd_h, n_prior),
                    cfg.min_duration_h, cfg.max_duration_h)
        self.dur_steps = np.round(d * STEPS_PER_HOUR).astype(int)
        self.onset_lo = int(cfg.earliest_start_h * STEPS_PER_HOUR)
        self.onset_hi = int(np.ceil(cfg.latest_start_h * STEPS_PER_HOUR)) - 1
        self.new_day(1)

    def new_day(self, doy: int):
        month = min(11, int((doy - 1) / 30.5))
        self.p_day = min(self.cfg.daily_event_probability
                         * self.cfg.seasonal_multiplier[month], 0.99)
        self.state = "none"           # none | active | ended
        self.start = None
        self.level = None

    def observe(self, s: int, limit_now: float):
        scarce = limit_now < self.normal - 1e-6
        if self.state == "none" and scarce:
            self.state, self.start, self.level = "active", s, float(limit_now)
        elif self.state == "active" and not scarce:
            self.state = "ended"

    def p_event_remaining(self, s: int) -> float:
        """Probability that an event is active now or still to start today."""
        if self.state == "active":
            return 1.0
        if self.state == "ended" or s >= self.onset_hi:
            return 0.0
        window = np.arange(self.onset_lo, self.onset_hi + 1)
        f = float((window <= s).mean())
        return self.p_day * (1 - f) / max(1 - self.p_day * f, 1e-9)

    def event_possible_within(self, s: int, k: int) -> bool:
        if self.state == "active":
            return True
        return self.state == "none" and s < self.onset_hi and s + k > self.onset_lo

    def sample(self, s: int, k: int, n: int) -> np.ndarray:
        """n sampled import-limit paths for steps s .. s+k-1, shape (n, k)."""
        paths = np.full((n, k), self.normal)
        steps = s + np.arange(k)
        in_day = steps < STEPS_PER_DAY          # events end at midnight
        if self.state == "ended":
            return paths
        if self.state == "active":
            elapsed = s - self.start + 1
            cand = self.dur_steps[self.dur_steps >= elapsed]
            if cand.size == 0:
                # already longer than anything in the prior: assume it ends
                # in one more step, the least pessimistic consistent guess
                cand = np.array([elapsed + 1])
            end = self.start + self.rng.choice(cand, n)
            mask = (steps[None, :] < end[:, None]) & in_day[None, :]
            paths[mask] = self.level
            return paths
        p_rem = self.p_event_remaining(s)
        later = np.arange(max(s + 1, self.onset_lo), self.onset_hi + 1)
        if later.size == 0 or p_rem <= 0:
            return paths
        has = self.rng.random(n) < p_rem
        onset = self.rng.choice(later, n)
        end = onset + self.rng.choice(self.dur_steps, n)
        shed = self.rng.random(n) < self.cfg.shed_probability
        level = np.where(shed, 0.0, self.normal
                         * self.rng.uniform(*self.cfg.cap_fraction_range, n))
        mask = (has[:, None] & (steps[None, :] >= onset[:, None])
                & (steps[None, :] < end[:, None]) & in_day[None, :])
        return np.where(mask, level[:, None], paths)


class LoadForecaster:
    """Direct multi-horizon quantile forecaster, retrained on a rolling window.

    v1 fitted a gradient-boosted model once, on the first fourteen days of
    January, and used it all year. A tree model cannot extrapolate: by May it
    was forecasting January. It also only ever fed the optimiser a P90/P50
    ratio while the optimiser read the realised loads directly.

    Here one model per (target, quantile) maps features of the issue time and
    the target time to the value h steps ahead, and the whole set is refitted
    weekly on the last four weeks. The last few days of each window are held
    out for split-conformal calibration (Romano, Patterson and Candes 2019),
    with a separate adjustment per horizon band because error grows with lead
    time.
    """

    QUANTILES = (0.10, 0.50, 0.90)
    BANDS = ((0, 3), (4, 11), (12, 99))        # horizon bands, steps

    def __init__(self, fcfg, targets=("critical", "flexible")):
        self.cfg = fcfg
        self.targets = targets
        self.models = {}
        self.adjust = {t: np.zeros(len(self.BANDS)) for t in targets}
        self.fitted = False
        self.fit_log: list[dict] = []

    # ------------------------------------------------------------------
    @staticmethod
    def _features(y, amb, g, h):
        """Feature rows for issue times g (array) and horizons h (array).
        y and amb are global series; the value at g-1 is the latest measured."""
        tau = g + h
        hour = (tau % STEPS_PER_DAY) / STEPS_PER_HOUR
        doy = (tau // STEPS_PER_DAY) % 365
        last = y[g - 1]
        recent = (y[g - 1] + y[g - 2] + y[g - 3] + y[g - 4]) / 4.0
        return np.column_stack([
            np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
            np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365),
            h, last, recent, y[tau - STEPS_PER_DAY], y[tau - 2 * STEPS_PER_DAY],
            amb[tau],
        ])

    def fit(self, series: dict, amb: np.ndarray, g_now: int):
        """Fit on data before g_now. series: target -> global array."""
        from sklearn.ensemble import HistGradientBoostingRegressor
        c = self.cfg
        lo = max(2 * STEPS_PER_DAY + 4,
                 g_now - c.train_window_days * STEPS_PER_DAY)
        split = g_now - c.calibration_days * STEPS_PER_DAY
        hs = np.array(c.horizons_trained) - 1        # 0-based lead
        hmax = hs.max()

        def rows(a, b, stride):
            g = np.arange(a, b - hmax, stride)
            G = np.repeat(g, hs.size)
            H = np.tile(hs, g.size)
            return G, H

        Gt, Ht = rows(lo, split, 2)
        Gc, Hc = rows(split, g_now, 1)
        log = {"g": int(g_now), "n_train": int(Gt.size), "n_cal": int(Gc.size)}
        for t in self.targets:
            y = series[t]
            Xt = self._features(y, amb, Gt, Ht)
            yt = y[Gt + Ht]
            Xc = self._features(y, amb, Gc, Hc)
            yc = y[Gc + Hc]
            preds = {}
            for q in self.QUANTILES:
                m = HistGradientBoostingRegressor(
                    loss="quantile", quantile=q, max_iter=c.hgb_max_iter,
                    max_leaf_nodes=15, learning_rate=0.1, random_state=7)
                m.fit(Xt, yt)
                self.models[(t, q)] = m
                preds[q] = m.predict(Xc)
            # split-conformal adjustment of the [P10, P90] interval, per band
            lo_q, hi_q = preds[0.10], preds[0.90]
            scores = np.maximum(lo_q - yc, yc - hi_q)
            for b, (a, z) in enumerate(self.BANDS):
                sel = (Hc >= a) & (Hc <= z)
                n = int(sel.sum())
                if n < 20:
                    continue
                level = min(np.ceil((n + 1) * (1 - c.conformal_alpha)) / n, 1.0)
                self.adjust[t][b] = float(np.quantile(scores[sel], level,
                                                      method="higher"))
            log[f"{t}_raw_cov"] = round(float(((yc >= lo_q) & (yc <= hi_q)).mean()), 3)
            log[f"{t}_adjust_kw"] = [round(v, 2) for v in self.adjust[t]]
        self.fitted = True
        self.fit_log.append(log)
        return self

    # ------------------------------------------------------------------
    def predict(self, series: dict, amb: np.ndarray, g: int, k: int) -> tuple:
        """Return (calibrated, raw): target -> {q: array(k)} for g .. g+k-1.
        One model evaluation; the conformal band is an additive adjustment."""
        H = np.arange(k)
        G = np.full(k, g)
        band = np.zeros(k, dtype=int)
        for b, (a, z) in enumerate(self.BANDS):
            band[(H >= a) & (H <= z)] = b
        cal, raw = {}, {}
        for t in self.targets:
            X = self._features(series[t], amb, G, H)
            q = {qq: self.models[(t, qq)].predict(X) for qq in self.QUANTILES}
            raw[t] = self._tidy(q[0.10], q[0.50], q[0.90])
            if self.cfg.conformal:
                adj = self.adjust[t][band]
                cal[t] = self._tidy(q[0.10] - adj, q[0.50], q[0.90] + adj)
            else:
                cal[t] = raw[t]
        return cal, raw

    @staticmethod
    def _tidy(lo, mid, hi):
        """Non-crossing quantiles, non-negative demand."""
        st = np.clip(np.sort(np.vstack([lo, mid, hi]), axis=0), 0.0, None)
        return {0.10: st[0], 0.50: st[1], 0.90: st[2]}
