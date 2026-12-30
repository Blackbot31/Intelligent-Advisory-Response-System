import json
import os

import numpy as np
import torch
import torch.nn as nn

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


# ── RNN Model ─────────────────────────────────────────────────────────────────
class OutbreakRNN(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1):
        super(OutbreakRNN, self).__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers,
                          batch_first=True, nonlinearity="tanh")
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])


# ── Forecaster ────────────────────────────────────────────────────────────────
class Forecaster:
    """Trained once on COVID-19 curves (training/train_forecaster.py) and used as it is.

    It reads the last 7 values of the 7-day average, so it needs 13 daily counts.
    """
    WINDOW = 7
    MIN_DAYS = 13

    def __init__(self, path=os.path.join(MODELS, "rnn_forecaster.json")):
        with open(path) as f:
            w = {k: torch.tensor(v[1], dtype=torch.float64).reshape(v[0]) for k, v in json.load(f).items()}
        self.model = OutbreakRNN().double()
        zeros = torch.zeros(64, dtype=torch.float64)
        self.model.load_state_dict({
            "rnn.weight_ih_l0": w["W1"].T, "rnn.weight_hh_l0": w["U1"].T,
            "rnn.bias_ih_l0": w["b1"], "rnn.bias_hh_l0": zeros,
            "rnn.weight_ih_l1": w["W2"].T, "rnn.weight_hh_l1": w["U2"].T,
            "rnn.bias_ih_l1": w["b2"], "rnn.bias_hh_l1": zeros,
            "fc.weight": w["V"].T, "fc.bias": w["c"]
        })
        self.model.eval()

    @staticmethod
    def smooth(daily):
        """7-day trailing average. Accepts one series or a batch."""
        daily = np.atleast_2d(np.asarray(daily, float))
        total = np.cumsum(np.pad(daily, ((0, 0), (1, 0))), axis=1)
        return (total[:, 7:] - total[:, :-7]) / 7

    def roll(self, averages, days):
        """Continues a batch of 7-day averages for a number of days."""
        seq = np.asarray(averages, float)[:, -self.WINDOW:]
        with torch.no_grad():
            for _ in range(days):
                x = seq[:, -self.WINDOW:]
                scale = np.maximum(x.max(1, keepdims=True), 1)
                step = self.model(torch.from_numpy(x / scale).unsqueeze(-1)).numpy()
                seq = np.concatenate([seq, np.maximum(step, 0) * scale], axis=1)
        return seq[:, self.WINDOW:]

    @staticmethod
    def weekly_totals(rolled):
        """The 7-day average on day 7 times 7 is the total of that week."""
        return 7 * rolled[:, 6::7].sum(1)

    def total(self, daily, days=14):
        """Expected number of new cases over the next 7 or 14 days."""
        return self.weekly_totals(self.roll(self.smooth(daily), days))


# ── Outbreak Trend Predictor ──────────────────────────────────────────────────
class OutbreakTrendPredictor:
    def __init__(self, forecaster=None):
        self.forecaster = forecaster or Forecaster()
        self.case_history = []

    def predict_next(self, days_ahead=3):
        """Average daily cases expected on each coming day."""
        history = [max(0.0, float(x)) for x in self.case_history]
        if len(history) < self.forecaster.MIN_DAYS:
            recent = history[-7:] or [0]
            return [round(sum(recent) / len(recent))] * days_ahead
        rolled = self.forecaster.roll(self.forecaster.smooth(history), days_ahead)
        return [round(float(v)) for v in rolled[0]]

    def assess_trend(self):
        if len(self.case_history) < 3:
            return "insufficient data"
        recent = self.case_history[-3:]
        if len(self.case_history) >= 21:
            recent = [sum(self.case_history[-21:-14]), sum(self.case_history[-14:-7]), sum(self.case_history[-7:])]
        if recent[-1] > recent[-2] > recent[-3]:
            rate = (recent[-1] - recent[-3]) / max(recent[-3], 1) * 100
            if rate > 50:
                return "rapidly increasing"
            return "increasing"
        elif recent[-1] < recent[-2] < recent[-3]:
            return "decreasing"
        elif abs(recent[-1] - recent[-3]) < recent[-3] * 0.05:
            return "stable"
        return "fluctuating"

    def generate_written_report(self, predictions, trend, days_ahead=3):
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        history   = self.case_history

        lines = []
        lines.append("OUTBREAK TREND PREDICTION UNIT")
        lines.append("Recurrent Neural Network Trend Analysis Report")
        lines.append(f"Generated: {timestamp}")
        lines.append("")

        lines.append("HISTORICAL CASE TREND")
        lines.append("")
        lines.append(
            f"  The system has recorded a total of {len(history)} data point(s) "
            f"for this outbreak. The case counts recorded are as follows:"
        )
        lines.append("")
        for i, cases in enumerate(history, 1):
            lines.append(f"  Day {i:>2}: {cases} cases")
        lines.append("")

        lines.append("TREND ASSESSMENT")
        lines.append("")
        lines.append(
            f"  Based on the historical case data, the outbreak trend has been "
            f"assessed as: {trend.upper()}."
        )
        lines.append("")
        if trend == "rapidly increasing":
            lines.append(
                f"  The outbreak is escalating at a rapid pace. Immediate and "
                f"aggressive intervention is strongly recommended to prevent "
                f"the situation from spiralling beyond the capacity of the "
                f"health system to manage."
            )
        elif trend == "increasing":
            lines.append(
                f"  The outbreak is showing a steady upward trajectory. "
                f"Response teams should intensify surveillance and intervention "
                f"activities to bring the situation under control before it "
                f"reaches a critical threshold."
            )
        elif trend == "decreasing":
            lines.append(
                f"  The outbreak appears to be declining. Current interventions "
                f"may be having a positive effect. Response teams are advised to "
                f"maintain current measures and continue monitoring closely to "
                f"ensure the trend is sustained."
            )
        elif trend == "stable":
            lines.append(
                f"  Case counts have remained relatively stable over the recent "
                f"period. While this is a positive sign, sustained vigilance is "
                f"required to prevent a resurgence."
            )
        else:
            lines.append(
                f"  Case counts are fluctuating without a clear directional "
                f"trend. Response teams should maintain heightened surveillance "
                f"and be prepared to scale up interventions rapidly if needed."
            )
        lines.append("")

        lines.append(f"PREDICTED CASE COUNTS — NEXT {days_ahead} DAYS")
        lines.append("")
        lines.append(
            f"  Based on the pattern identified in the historical case data, "
            f"the system projects the following case counts for the next "
            f"{days_ahead} day(s):"
        )
        lines.append("")
        for i, pred in enumerate(predictions, 1):
            lines.append(f"  Day {len(history) + i:>2} (Projected): {pred} cases")
        lines.append("")
        lines.append(
            f"  These projections are estimates based on observed trends and "
            f"should be interpreted alongside current field intelligence and "
            f"epidemiological assessments. Actual case counts may vary depending "
            f"on the effectiveness of ongoing interventions."
        )
        lines.append("")
        lines.append("END OF REPORT")

        return "\n".join(lines)

    def run_full_analysis(self, case_history: list, days_ahead=3):
        self.case_history = case_history
        predictions = self.predict_next(days_ahead)
        trend       = self.assess_trend()
        return {
            "case_history":  case_history,
            "trend":         trend,
            "predictions":   predictions,
            "days_ahead":    days_ahead,
            "method":        "recurrent network" if len(case_history) >= self.forecaster.MIN_DAYS
                             else "recent average, because fewer than 13 days were given",
            "written_report": self.generate_written_report(predictions, trend, days_ahead)
        }


# ── Movement Pattern Recognition ──────────────────────────────────────────────
class MovementPatternRecognizer:
    def __init__(self, forecaster=None):
        self.predictor = OutbreakTrendPredictor(forecaster)

    def _assess_region_trend(self, cases):
        if len(cases) < 2:
            return "insufficient data"
        if len(cases) >= 14:
            cases = [sum(cases[-14:-7]), sum(cases[-7:])]
        recent = cases[-3:]
        if len(recent) >= 2:
            if recent[-1] > recent[-2]:
                growth = (recent[-1] - recent[-2]) / max(recent[-2], 1) * 100
                if growth > 50:
                    return "rapidly increasing"
                return "increasing"
            elif recent[-1] < recent[-2]:
                return "decreasing"
        return "stable"

    def analyze(self, region_data: dict, days_ahead=3):
        """
        region_data format:
        {
            "Region A": [10, 25, 60, 140],
            "Region B": [5, 12, 30, 80],
            "Region C": [2, 5, 10, 18]
        }
        Each list = daily case counts for that region
        """
        results     = {}
        totals      = {}
        trends      = {}
        predictions = {}

        for region, cases in region_data.items():
            totals[region]  = sum(cases)
            trends[region]  = self._assess_region_trend(cases)
            self.predictor.case_history = cases
            predictions[region] = self.predictor.predict_next(days_ahead)

            latest = cases[-1] if cases else 0
            prev   = cases[-2] if len(cases) >= 2 else 0
            results[region] = {
                "total_cases":   totals[region],
                "latest_cases":  latest,
                "previous_cases": prev,
                "trend":         trends[region],
                "predictions":   predictions[region],
                "case_history":  cases
            }

        # Identify epicentre
        epicentre = max(totals, key=totals.get)

        # Identify spreading regions
        spreading = [
            r for r, t in trends.items()
            if t in ("increasing", "rapidly increasing")
            and r != epicentre
        ]

        # Identify at-risk regions
        at_risk = [
            r for r, t in trends.items()
            if t == "stable" or t == "insufficient data"
        ]

        # Identify improving regions
        improving = [
            r for r, t in trends.items()
            if t == "decreasing"
        ]

        report = self.generate_written_report(
            results, epicentre, spreading,
            at_risk, improving, days_ahead
        )

        return {
            "regions":   results,
            "epicentre": epicentre,
            "spreading": spreading,
            "at_risk":   at_risk,
            "improving": improving,
            "written_report": report
        }

    def generate_written_report(
        self, results, epicentre,
        spreading, at_risk, improving, days_ahead
    ):
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        lines = []
        lines.append("OUTBREAK MOVEMENT PATTERN RECOGNITION UNIT")
        lines.append("Geographic Spread Analysis Report")
        lines.append(f"Generated: {timestamp}")
        lines.append("")

        lines.append("OVERVIEW")
        lines.append("")
        lines.append(
            f"  This report presents a geographic analysis of the current "
            f"outbreak across {len(results)} region(s). The analysis examines "
            f"how the outbreak is moving between regions, identifies the "
            f"primary epicentre, and provides case count projections for "
            f"each region over the next {days_ahead} day(s)."
        )
        lines.append("")

        lines.append("EPICENTRE IDENTIFICATION")
        lines.append("")
        lines.append(
            f"  The primary outbreak epicentre has been identified as "
            f"{epicentre}, which has recorded the highest cumulative case "
            f"count of {results[epicentre]['total_cases']} cases. Response "
            f"authorities should prioritise resource deployment and "
            f"intervention activities in this region above all others."
        )
        lines.append("")

        lines.append("REGIONAL TREND ANALYSIS")
        lines.append("")
        for region, data in results.items():
            trend = data["trend"]
            lines.append(f"  {region}:")
            lines.append(
                f"  Latest recorded cases: {data['latest_cases']}. "
                f"Trend: {trend.upper()}. "
                f"Total cumulative cases: {data['total_cases']}."
            )
            lines.append("")

        if spreading:
            lines.append("ACTIVE SPREAD REGIONS")
            lines.append("")
            lines.append(
                f"  The following region(s) are showing active upward "
                f"spread and require urgent attention alongside the "
                f"primary epicentre:"
            )
            for r in spreading:
                lines.append(f"  - {r} (Trend: {results[r]['trend'].upper()})")
            lines.append("")

        if at_risk:
            lines.append("AT-RISK REGIONS")
            lines.append("")
            lines.append(
                f"  The following region(s) currently show stable or "
                f"early-stage case counts but are considered at risk of "
                f"increased spread if interventions are not put in place:"
            )
            for r in at_risk:
                lines.append(f"  - {r}")
            lines.append("")

        if improving:
            lines.append("IMPROVING REGIONS")
            lines.append("")
            lines.append(
                f"  The following region(s) are showing declining case "
                f"counts, suggesting that current interventions may be "
                f"having a positive effect:"
            )
            for r in improving:
                lines.append(f"  - {r}")
            lines.append("")

        lines.append(f"PROJECTED CASE COUNTS — NEXT {days_ahead} DAYS")
        lines.append("")
        lines.append(
            f"  Based on observed movement patterns, the following case "
            f"count projections have been generated for each region:"
        )
        lines.append("")
        for region, data in results.items():
            lines.append(f"  {region}:")
            for i, pred in enumerate(data["predictions"], 1):
                day_num = len(data["case_history"]) + i
                lines.append(f"    Day {day_num} (Projected): {pred} cases")
            lines.append("")

        lines.append("RECOMMENDATIONS")
        lines.append("")
        lines.append(
            f"  Based on the movement pattern analysis, the following "
            f"actions are recommended:"
        )
        lines.append("")
        lines.append(
            f"  1. Concentrate maximum response resources in {epicentre} "
            f"as the confirmed primary epicentre."
        )
        if spreading:
            lines.append(
                f"  2. Deploy preventive interventions immediately to "
                f"{', '.join(spreading)} to slow active spread."
            )
        if at_risk:
            lines.append(
                f"  3. Establish surveillance outposts in "
                f"{', '.join(at_risk)} to monitor for early signs "
                f"of increased transmission."
            )
        if improving:
            lines.append(
                f"  4. Maintain current interventions in "
                f"{', '.join(improving)} and monitor closely to "
                f"ensure the declining trend is sustained."
            )
        lines.append("")
        lines.append(
            f"  These recommendations should be reviewed alongside "
            f"current field intelligence and updated as new case data "
            f"becomes available."
        )
        lines.append("")
        lines.append("END OF REPORT")

        return "\n".join(lines)
