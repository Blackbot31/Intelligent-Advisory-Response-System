"""Loads the four public datasets and picks the weeks to test."""
import csv
import datetime as dt
import os
import zlib

import numpy as np

from subsystems.rnn import Forecaster

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CUT = dt.date(2021, 6, 30)          # training uses COVID-19 up to this day
SKIP = {"Diamond Princess", "MS Zaandam", "Summer Olympics 2020", "Winter Olympics 2022", "Antarctica",
        "World", "Africa", "Asia", "Europe", "North America", "South America", "Oceania"}


def train_country(name):
    return zlib.crc32(name.encode()) % 2 == 0


def covid():
    with open(os.path.join(DATA, "time_series_covid19_confirmed_global.csv"), encoding="utf8") as f:
        rows = list(csv.reader(f))
    days, total = [dt.datetime.strptime(d, "%m/%d/%y").date() for d in rows[0][4:]], {}
    for r in rows[1:]:
        if r[1] not in SKIP:
            total[r[1]] = total.get(r[1], 0) + np.array([float(v or 0) for v in r[4:]])
    return {c: (days, np.maximum(np.diff(v, prepend=v[0]), 0)) for c, v in total.items()}


def mpox():
    found, out = {}, {}
    with open(os.path.join(DATA, "monkeypox.csv"), encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["country"] not in SKIP and not r["country"].startswith("World"):
                found.setdefault(r["country"], {})[dt.date.fromisoformat(r["date"])] = float(r["new_cases"] or 0)
    for c, v in found.items():
        days = [min(v) + dt.timedelta(i) for i in range((max(v) - min(v)).days + 1)]
        out[c] = (days, np.maximum([v.get(d, 0) for d in days], 0))
    return out


def cholera():
    out = {}
    with open(os.path.join(DATA, "choleramalawi.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["week"] not in ("", "NA"):
                out.setdefault(r["district"], {})[dt.date.fromisoformat(r["week"])] = \
                    float(r["cases"]) if r["cases"] not in ("", "NA") else np.nan
    return out


def influenza():
    """Weeks with no cases are left out of this file, so a missing week counts as zero."""
    with open(os.path.join(DATA, "IfSG_Influenzafaelle.tsv"), encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    monday = lambda w: dt.date.fromisocalendar(int(w[:4]), int(w[6:]), 1)
    weeks, out = sorted({monday(r["Meldewoche"]) for r in rows}), {}
    for r in rows:
        if r["Altersgruppe"] == "00+" and r["Region_Id"] != "00":
            out.setdefault(r["Region"], dict.fromkeys(weeks, 0.0))[monday(r["Meldewoche"])] = float(r["Fallzahl"])
    return out


def daily_weeks(series, keep, reports):
    """One test per country per week. Needs 20 cases in the last week and enough days with a report."""
    past, future, place, week = [], [], [], []
    for c, (days, x) in series.items():
        for n, i in enumerate(range(28, len(x) - 13, 7)):
            w = x[i-28:i]
            if keep(c, days[i]) and w[-7:].sum() >= 20 and (w[-14:] > 0).sum() >= reports and w[-14:-7].sum() > 0:
                past.append(w); future.append([x[i:i+7].sum(), x[i+7:i+14].sum()]); place.append(c); week.append(n)
    past = np.array(past)
    return (past[:, -14:-7].sum(1), past[:, -7:].sum(1), np.array(future),
            Forecaster.smooth(past), np.array(place), np.array(place), np.array(week))


def weekly_weeks(series, cluster):
    """One test per region per week. Daily averages between week ends are filled in with a straight line."""
    rows, group, week = [], [], []
    for place, v in series.items():
        for d in sorted(v):
            w = [v.get(d + dt.timedelta(7 * k), np.nan) for k in range(-2, 3)]
            if not np.isnan(w).any() and w[2] >= 20 and w[1] >= 1:
                rows.append(w); group.append(cluster(place, d)); week.append(d.toordinal() // 7)
    rows = np.array(rows)
    averages = np.array([np.interp(np.arange(-13, 1), [-14, -7, 0], w / 7) for w in rows[:, :3]])
    return rows[:, 1], rows[:, 2], rows[:, 3:], averages, np.array(group), np.zeros(len(rows), int), np.array(week)


def load(name):
    """Returns the week before last, last week, the next two weeks, 7-day averages,
    the group resampled for intervals, the area that shares errors, and the week number."""
    if name == "covid":
        return daily_weeks(covid(), lambda c, d: not train_country(c) and d > CUT, 10)
    if name == "covid_dev":
        return daily_weeks(covid(), lambda c, d: train_country(c) and d > CUT, 10)
    if name == "mpox":
        return daily_weeks(mpox(), lambda c, d: True, 2)
    if name == "cholera":
        return weekly_weeks(cholera(), lambda place, d: place)
    if name == "influenza":
        return weekly_weeks(influenza(), lambda place, d: d.year if d.month >= 7 else d.year - 1)
    raise SystemExit("Choose covid, mpox, cholera or influenza")
