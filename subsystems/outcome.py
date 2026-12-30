"""
Outcome monitor.

Compares what happened in the 14 days after a decision with what was expected
on the day of the decision, and says whether one result is clear evidence.
"""
import json
import os

import numpy as np

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
HORIZON = 14        # days an outcome is followed
LEVEL = 0.80        # share of results the likely range should hold
GAMMA = 0.05        # how fast the range reacts to misses
MIN_CASES = 20      # weekly cases needed before a week is used


def outcome_score(expected, observed):
    """From -1 to 1. Zero means no change from what was expected."""
    expected, observed = np.asarray(expected, float), np.asarray(observed, float)
    return (expected - observed) / np.maximum(expected + observed, 1)


def log_error(expected, observed):
    return np.log((np.asarray(observed, float) + 1) / (np.asarray(expected, float) + 1))


def conformal_quantile(errors, level):
    e = np.sort(errors)
    return float(e[min(len(e), max(1, int(np.ceil(level * (len(e) + 1))))) - 1])


def local_widths(weeks, errors, prior):
    """Width of the likely range for each week, learned from local errors.

    A width is a distance on the log scale. The range starts from `prior` and
    takes in local errors once their 14 days are over. The target level moves
    up after misses and down after hits (Gibbs and Candes, 2021).

    weeks   week number of each forecast
    errors  absolute log error of each forecast, nan if not known yet
    """
    weeks, errors = np.asarray(weeks), np.asarray(errors, float)
    level, inside, done, out = LEVEL, {}, None, np.empty(len(weeks))
    for now in np.unique(weeks):
        for w in sorted(k for k in inside if k <= now - 2 and (done is None or k > done)):
            level = min(0.98, max(0.5, level + GAMMA * (LEVEL - inside[w])))
            done = w
        width = conformal_quantile(np.concatenate([prior, errors[weeks <= now - 2]]), level)
        here = weeks == now
        out[here] = width
        if not np.isnan(errors[here]).any():
            inside[now] = (errors[here] <= width).mean()
    return out


def load_prior():
    with open(os.path.join(MODELS, "range_prior.json")) as f:
        return np.array(json.load(f))


class OutcomeMonitor:
    def __init__(self, forecaster):
        self.forecaster = forecaster
        self.prior = load_prior()

    def expect(self, region, series):
        """Expected cases in the next 14 days, with a likely range.

        series  daily new cases by region, oldest first and ending on the same
                day. All regions help to set the range.
        """
        daily = [max(0.0, float(x)) for x in series.get(region, [])]
        result = {"horizon_days": HORIZON, "expected": None, "low": None, "high": None,
                  "baseline": round(2 * sum(daily[-7:])) if len(daily) >= 7 else None,
                  "local_errors_used": 0}
        if len(daily) < self.forecaster.MIN_DAYS or sum(daily[-7:]) < MIN_CASES:
            return result

        windows, observed, weeks = [], [], []
        for counts in series.values():
            counts = [max(0.0, float(x)) for x in counts]
            for back in range(1, (len(counts) - self.forecaster.MIN_DAYS) // 7 + 1):
                end = len(counts) - 7 * back
                if back >= 2 and sum(counts[end-7:end]) >= MIN_CASES and sum(counts[end-14:end-7]) > 0:
                    windows.append(counts[end-self.forecaster.MIN_DAYS:end])
                    observed.append(sum(counts[end:end+HORIZON]))
                    weeks.append(-back)
        windows.append(daily[-self.forecaster.MIN_DAYS:])
        weeks.append(0)
        totals = self.forecaster.total(np.array(windows), HORIZON)
        errors = np.append(np.abs(log_error(totals[:-1], observed)), np.nan)
        width = local_widths(weeks, errors, self.prior)[-1]
        expected = float(totals[-1])
        result.update(
            expected=round(expected),
            low=max(0, round((expected + 1) * np.exp(-width) - 1)),
            high=round((expected + 1) * np.exp(width) - 1),
            local_errors_used=len(errors) - 1)
        return result

    def assess(self, outlook, observed):
        """Score the 14-day count and say whether this one result is clear evidence.

        The model learns from every result that can be compared with a forecast.
        Leaving out results inside the likely range made learning slower
        (evaluation/learning_study.py), so the range only guides the reader.
        """
        expected, baseline = outlook.get("expected"), outlook.get("baseline")
        if expected is None and baseline is None:
            return {"score": None, "learn": False,
                    "decision": "Not scored. No daily counts were given with the report."}
        reference = baseline if expected is None else expected
        score = round(float(outcome_score(reference, observed)), 3)
        if expected is None:
            return {"score": score, "learn": False,
                    "decision": "Compared with the last week only and not used for learning. "
                                "A forecast needs 13 daily counts."}
        if observed < outlook["low"]:
            verdict = "Clear result. Fewer cases than the likely range."
        elif observed > outlook["high"]:
            verdict = "Clear result. More cases than the likely range."
        else:
            verdict = "Not clear. The result is inside the likely range, so it may have happened without the action."
        return {"score": score, "learn": True, "decision": verdict}
