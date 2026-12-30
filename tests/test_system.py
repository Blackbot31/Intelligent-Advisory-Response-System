import importlib
import os
import sys

import numpy as np
import pytest

DAILY = [5, 6, 6, 7, 8, 8, 9, 10, 10, 11, 12, 13, 13, 14, 15, 16, 17, 18, 19, 20, 21]
CASE = {
    "disease": "Cholera", "region": "North", "cases": 320, "deaths": 28, "fatality_rate": 0.0875,
    "spread_rate": 0.65, "risk_score": 0.8, "resource_level": 0.3, "resources": 0.4, "hospitals": 3,
    "personnel": 20, "days_active": 24, "population": 500000, "coordination_score": 0.5,
    "response_level": 0.6, "case_history": DAILY, "neighbour_regions": {"South": [2, 3, 5, 9] * 4}}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    folder = tmp_path_factory.mktemp("run")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.environ["IARMS_DATABASE"] = f"sqlite:///{(folder / 'test.db').as_posix()}"
    for role in ("ADMIN", "OFFICER", "ANALYST", "VIEWER"):
        os.environ[f"IARMS_{role}_PASSWORD"] = f"{role.lower()}-test"
    here = os.getcwd()
    for name in ("models", "templates"):                   # the test never touches the real models
        import shutil
        shutil.copytree(os.path.join(root, name), folder / name)
    os.chdir(folder)
    sys.path.insert(0, root)
    from fastapi.testclient import TestClient
    yield TestClient(importlib.import_module("main").app)
    os.chdir(here)


def sign_in(client, name, role):
    r = client.post("/srr/login", json={"username": name, "password": f"{role}-test"})
    assert r.status_code == 200
    return {"authorization": r.json()["session_token"]}


@pytest.fixture(scope="module")
def officer(client):
    return sign_in(client, "field_officer", "officer")


@pytest.fixture(scope="module")
def report(client, officer):
    r = client.post("/outbreak/analyse", json=CASE, headers=officer)
    assert r.status_code == 200, r.text
    return r.json()


def test_nothing_opens_without_signing_in(client):
    for route in client.app.routes:
        for method in getattr(route, "methods", []) - {"HEAD", "OPTIONS"}:
            if route.path.startswith(("/docs", "/redoc", "/openapi")) or route.path in ("/", "/dashboard", "/srr/login"):
                continue
            path = route.path.replace("{report_id}", "X")
            assert client.request(method, path, json={}).status_code == 401, route.path


def test_roles(client):
    viewer = sign_in(client, "viewer_user", "viewer")
    assert client.get("/reports/history", headers=viewer).status_code == 200
    assert client.post("/outbreak/analyse", json=CASE, headers=viewer).status_code == 403
    new = {"username": "intruder", "password": "x", "role": "admin"}
    assert client.post("/srr/register", json=new, headers=viewer).status_code == 403
    assert client.post("/srr/login", json={"username": "admin_user", "password": "wrong"}).status_code == 401


def test_full_report(report):
    assert report["state"] == [320, 28, 0.4, 3, 20, 0.8, 0.3, 0.5, 24, 0.6]
    assert report["severity"] == "CRITICAL"
    assert report["cce"]["recommendation"] == "Activate emergency coordination protocol"
    ids = [a["tracking_id"] for a in report["idru"]["allocations"]]
    assert len(ids) == len(set(ids)) == 2
    assert sum(a["quantity_allocated"] for a in report["idru"]["allocations"]) == 1000
    assert report["outlook"]["low"] < report["outlook"]["expected"] < report["outlook"]["high"]
    assert report["movement"]["epicentre"] == "North"


def test_report_is_encrypted_and_readable(client, officer, report):
    from database.models import OutbreakReport, SecuredRecord, SessionLocal
    db = SessionLocal()
    assert "Cholera" not in db.get(OutbreakReport, report["report_id"]).written_report
    assert "Cholera" not in db.query(SecuredRecord).first().encrypted_data
    db.close()
    saved = client.get(f"/reports/history/{report['report_id']}", headers=officer).json()
    assert saved["written_report"] == report["written_report"]
    pdf = client.get(f"/reports/export/{report['report_id']}", headers=officer)
    assert pdf.content[:4] == b"%PDF"


def test_model_learns_from_outcomes(client, officer, report):
    import main
    before = main.cce.q_values(report["state"])
    action = report["cce"]["recommendation"]
    index = main.ACTIONS.index(action)
    same = {"report_id": report["report_id"], "cases_after": report["outlook"]["expected"]}
    result = client.post("/outcomes/record", json=same, headers=officer).json()
    assert result["effectiveness_score"] == 0 and result["learned"]
    assert result["decision"].startswith("Not clear")
    after = main.cce.q_values(report["state"])
    assert abs(after[index]) < abs(before[index]) or after != before
    assert client.post("/outcomes/record", json=same, headers=officer).status_code == 409

    second = client.post("/outbreak/analyse", json=CASE, headers=officer).json()
    good = {"report_id": second["report_id"], "cases_after": 1}
    clear = client.post("/outcomes/record", json=good, headers=officer).json()
    assert clear["effectiveness_score"] > 0.9 and clear["decision"].startswith("Clear result. Fewer")
    assert main.kau.q_table


def test_repeated_bad_results_lower_an_action(client):
    import main
    state, action = [60, 3, 0.6, 5, 25, 0.35, 0.7, 0.6, 9, 0.4], 2
    start = main.cce.q_values(state)[action]
    for _ in range(40):
        main.cce.learn_from_outcome(state, action, -0.8)
    assert main.cce.q_values(state)[action] < start - 0.3


def test_log_keeps_refusals_and_is_for_admins(client, officer):
    admin = sign_in(client, "admin_user", "admin")
    ask = {"command": "show log"}
    assert "Only an administrator" in client.post("/srr/command", json=ask, headers=officer).json()["response"]
    client.post("/srr/command", json=ask, headers=admin)
    from database import crud
    actions = {e["action"] for e in crud.load_access_log()}
    assert {"LOGIN", "LOGIN DENIED", "DENIED", "WRITE", "READ", "EXPORT", "OUTCOME", "LOG DENIED"} <= actions


def test_delivery_status(client, officer, report):
    tracking = report["idru"]["allocations"][0]["tracking_id"]
    good = {"tracking_id": tracking, "status": "Delivered"}
    assert client.post("/idru/update-status", json=good, headers=officer).status_code == 200
    saved = client.get(f"/reports/history/{report['report_id']}", headers=officer).json()
    assert [a["status"] for a in saved["allocations"] if a["tracking_id"] == tracking] == ["Delivered"]
    assert client.post("/idru/update-status", json={**good, "status": "Eaten"}, headers=officer).status_code == 422


def test_short_history_gives_no_forecast(client, officer):
    short = {**CASE, "case_history": DAILY[:6], "neighbour_regions": {}}
    r = client.post("/outbreak/analyse", json=short, headers=officer).json()
    assert r["outlook"]["expected"] is None
    out = client.post("/outcomes/record", json={"report_id": r["report_id"], "cases_after": 0}, headers=officer).json()
    assert not out["learned"]


def test_low_risk_outbreak_is_never_told_to_declare_an_emergency():
    from subsystems.kau import KnowledgeAdvisoryUnit
    advice = KnowledgeAdvisoryUnit().generate_advisory({"risk_score": 0.2, "resource_level": 0.9, "days_active": 40})
    assert "Declare public health emergency" not in advice["contextual_recommendations"]


def test_score_and_range():
    from subsystems.outcome import local_widths, outcome_score
    assert outcome_score(100, 100) == 0 and outcome_score(100, 0) == 1 and outcome_score(100, 300) == -0.5
    prior = np.linspace(0.01, 0.6, 20)
    weeks, wide = np.repeat(np.arange(40), 5), np.full(200, 2.0)
    widths = local_widths(weeks, wide, prior)
    assert widths[0] < 0.6 and widths[-1] == 2.0            # grows when local errors are larger
    changed = wide.copy(); changed[weeks >= 20] = 9
    assert np.array_equal(widths[weeks < 22], local_widths(weeks, changed, prior)[weeks < 22])   # never uses the future
