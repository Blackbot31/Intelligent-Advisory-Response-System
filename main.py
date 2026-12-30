import os
import secrets
import uuid
from datetime import datetime
from typing import Optional

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from database import crud
from database.models import init_db
from orchestrator import IARMSOrchestrator
from pdf_generator import generate_report_pdf
from subsystems.cce import ACTIONS, CoordinationControlEngine
from subsystems.ceu import CollaborationEngagementUnit
from subsystems.cru import CommunicationResponseUnit
from subsystems.idru import IntelligentDistributionUnit
from subsystems.kau import KnowledgeAdvisoryUnit
from subsystems.rnn import MovementPatternRecognizer, OutbreakTrendPredictor
from subsystems.srr import SecuredResourceRepository

# ─── Initialise App & Subsystems ─────────────────────────────────────────────
init_db()
app = FastAPI(
    title="IARMS - Intelligent Advisory and Response Management System",
    description="A framework for intelligent advisory and response "
                "management for infectious disease outbreaks",
    version="2.0.0"
)

cce  = CoordinationControlEngine(state_size=10, action_size=4)
kau  = KnowledgeAdvisoryUnit()
cru  = CommunicationResponseUnit()
idru = IntelligentDistributionUnit()
ceu  = CollaborationEngagementUnit()
srr  = SecuredResourceRepository(on_log=crud.save_access_log, on_store=crud.save_record)
crud.encrypt, crud.decrypt = srr.encrypt_data, srr.decrypt_or_plain
orchestrator = IARMSOrchestrator(cce, kau, cru, idru, ceu, srr)

# ── Load saved models, records and users ─────────────────────────────────────
if not cce.load_model():
    raise SystemExit("models/cce_model.pt is missing. Run: python -m training.train_cce")
kau.load_model()
srr.resources  = crud.load_records()
srr.access_log = crud.load_access_log()
for saved in crud.load_all_stakeholders():
    ceu.stakeholders[saved["stakeholder_id"]] = {**saved, "engagements": 0}

srr.users = crud.load_all_users()
if not srr.users:
    for name, role in (("admin_user", "admin"), ("field_officer", "officer"),
                       ("analyst_user", "analyst"), ("viewer_user", "viewer")):
        password = os.environ.get(f"IARMS_{role.upper()}_PASSWORD") or secrets.token_urlsafe(9)
        srr.register_user(name, password, role)
        crud.save_user(srr.users[name])
        if f"IARMS_{role.upper()}_PASSWORD" not in os.environ:
            print(f"Account created: {name}  password: {password}")


# ─── Access control ───────────────────────────────────────────────────────────
def allow(permission):
    """Lets a request through only if the signed-in user has the permission."""
    def check(authorization: Optional[str] = Header(None)):
        session = srr.verify_session(authorization)
        if not session:
            raise HTTPException(status_code=401, detail="Please sign in")
        if permission not in session["permissions"]:
            srr.log_access(session["username"], "DENIED", "-", f"Needs permission to {permission}")
            raise HTTPException(status_code=403, detail="Your role does not allow this")
        return {**session, "token": authorization}
    return Depends(check)

READ, WRITE, ADMIN = allow("read"), allow("write"), allow("manage_users")


def find_report(report_id):
    for report in crud.load_all_reports():
        if report["report_id"] == report_id:
            report["allocations"] = crud.load_allocations_by_report(report_id)
            return report
    raise HTTPException(status_code=404, detail="Report not found")


# ─── Request Models ───────────────────────────────────────────────────────────
class OutbreakState(BaseModel):
    cases: float
    deaths: float
    resources: float
    hospitals: float
    personnel: float
    region_risk: float
    supply_level: float
    coordination_score: float
    days_since_outbreak: float
    response_level: float

class AdvisoryRequest(BaseModel):
    risk_score: float
    resource_level: float
    days_active: int
    cases: int
    deaths: int

class OutbreakData(BaseModel):
    disease: str
    region: str
    cases: int
    deaths: int
    fatality_rate: float
    spread_rate: float

class RegionData(BaseModel):
    region_id: str
    region_name: str
    population: int
    risk_score: float
    current_cases: int

class ResourceData(BaseModel):
    resource_type: str
    quantity: int
    source: str

class StakeholderData(BaseModel):
    name: str
    stakeholder_type: str
    region: str
    contact: str

class UserData(BaseModel):
    username: str
    password: str
    role: str

class LoginData(BaseModel):
    username: str
    password: str

class NLPCommand(BaseModel):
    command: str

class FeedbackData(BaseModel):
    stakeholder_id: str
    feedback_type: str
    message: str
    rating: float
    
class FullOutbreakInput(BaseModel):
    disease: str
    region: str
    cases: int
    deaths: int
    fatality_rate: float
    spread_rate: float
    risk_score: float
    resource_level: float
    resources: float
    hospitals: float
    personnel: float
    days_active: int
    population: int
    coordination_score: float
    response_level: float
    case_history: list[float] = []
    neighbour_regions: dict[str, list[float]] = {}
    
class RNNRequest(BaseModel):
    case_history: list[float]
    days_ahead: int = 3
    
class MovementRequest(BaseModel):
    region_data: dict[str, list[float]]
    days_ahead: int = 3
    
class OutcomeInput(BaseModel):
    report_id:      str
    action_taken:   str = ""       # the suggested action is used when empty
    cases_after:    int = Field(ge=0)
    deaths_after:   int = Field(default=0, ge=0)
    outcome_rating: str = "Unknown"
    notes:          str = ""

class EngagementData(BaseModel):
    stakeholder_id: str
    channel: str
    summary: str

class StatusData(BaseModel):
    tracking_id: str
    status: str

# ─── Pages ────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return RedirectResponse("/dashboard")

@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    with open("templates/dashboard.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

# ─── CCE Routes ───────────────────────────────────────────────────────────────
@app.post("/cce/recommend")
def cce_recommend(state: OutbreakState, user=READ):
    return cce.get_recommendation([
        state.cases, state.deaths, state.resources,
        state.hospitals, state.personnel, state.region_risk,
        state.supply_level, state.coordination_score,
        state.days_since_outbreak, state.response_level
    ])

# ─── KAU Routes ───────────────────────────────────────────────────────────────
@app.post("/kau/advisory")
def kau_advisory(request: AdvisoryRequest, user=READ):
    return kau.generate_advisory(request.model_dump())

# ─── CRU Routes ───────────────────────────────────────────────────────────────
@app.post("/cru/response")
def cru_response(data: OutbreakData, user=READ):
    return cru.generate_full_response(data.model_dump())

@app.post("/cru/hierarchy")
def cru_hierarchy(data: OutbreakData, user=READ):
    return cru.generate_full_response(data.model_dump()).get("coordination_hierarchy", {})

# ─── IDRU Routes ──────────────────────────────────────────────────────────────
@app.post("/idru/register-region")
def register_region(data: RegionData, user=WRITE):
    idru.register_region(
        data.region_id, data.region_name,
        data.population, data.risk_score, data.current_cases
    )
    return {"success": True, "message": f"Region {data.region_name} registered"}

@app.post("/idru/add-resource")
def add_resource(data: ResourceData, user=WRITE):
    resource_id = idru.add_resource(data.resource_type, data.quantity, data.source)
    return {"success": True, "resource_id": resource_id}

@app.post("/idru/update-status")
def update_status(data: StatusData, user=WRITE):
    result = idru.update_status(data.tracking_id, data.status)
    if "error" in result and result["error"] == "Unknown status":
        raise HTTPException(status_code=422, detail=result["error"])
    if not crud.update_allocation_status(data.tracking_id, data.status) and "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    srr.log_access(user["username"], "DELIVERY STATUS", data.tracking_id, data.status)
    return {"success": True, "tracking_id": data.tracking_id, "status": data.status}

@app.get("/idru/tracking-report")
def tracking_report(user=READ):
    return idru.get_tracking_report()

@app.get("/idru/visual-report")
def idru_visual_report(user=READ):
    regions = []
    for rid, region in idru.regions.items():
        total_allocated = sum(region["resources_allocated"].values())
        coverage = min(100, round(
            (total_allocated / max(region["population"] * 0.01, 1)) * 100, 1
        ))
        risk_level = "HIGH" if region["risk_score"] > 0.6 else \
                     "MODERATE" if region["risk_score"] > 0.3 else "LOW"
        regions.append({
            "region_id":        rid,
            "name":             region["name"],
            "population":       region["population"],
            "risk_score":       region["risk_score"],
            "risk_level":       risk_level,
            "current_cases":    region["current_cases"],
            "total_allocated":  total_allocated,
            "coverage_percent": coverage,
            "last_updated":     region["last_updated"]
        })

    resources = []
    for rid, resource in idru.resource_registry.items():
        resources.append({
            "resource_id":      rid,
            "type":             resource["type"],
            "total_quantity":   resource["total_quantity"],
            "available":        resource["available_quantity"],
            "distributed":      resource["total_quantity"] - resource["available_quantity"],
            "status":           resource["status"],
            "source":           resource["source"]
        })

    return {
        "regions":             regions,
        "resources":           resources,
        "total_regions":       len(regions),
        "total_resources":     len(resources),
        "total_distributed":   sum(
            r["distributed"] for r in resources
        ),
        "undersupplied_regions": [
            r["name"] for r in regions
            if r["coverage_percent"] < 30
        ]
    }

# ─── CEU Routes ───────────────────────────────────────────────────────────────
@app.post("/ceu/register-stakeholder")
def register_stakeholder(data: StakeholderData, user=WRITE):
    sid = ceu.register_stakeholder(
        data.name, data.stakeholder_type, data.region, data.contact
    )
    crud.save_stakeholder(ceu.stakeholders[sid])
    return {"success": True, "stakeholder_id": sid}

@app.post("/ceu/engagement")
def log_engagement(data: EngagementData, user=WRITE):
    record = ceu.log_engagement(data.stakeholder_id, data.channel, data.summary)
    if "error" in record:
        raise HTTPException(status_code=404, detail=record["error"])
    crud.save_engagement(record)
    return record

@app.post("/ceu/feedback")
def submit_feedback(data: FeedbackData, user=WRITE):
    return ceu.submit_feedback(
        data.stakeholder_id, data.feedback_type, data.message, data.rating
    )

@app.get("/ceu/engagement-summary")
def engagement_summary(user=READ):
    return ceu.get_engagement_summary()

# ─── SRR Routes ───────────────────────────────────────────────────────────────
@app.post("/srr/register")
def register_user(data: UserData, user=ADMIN):
    result = srr.register_user(data.username, data.password, data.role)
    if "error" not in result:
        crud.save_user(srr.users[data.username])
        srr.log_access(user["username"], "USER ADDED", "-", f"{data.username} as {data.role}")
    return result

@app.post("/srr/login")
def login(data: LoginData):
    result = srr.login(data.username, data.password)
    if "error" in result:
        raise HTTPException(status_code=401, detail=result["error"])
    return result

@app.post("/srr/command")
def nlp_command(data: NLPCommand, user=READ):
    return srr.process_nlp_command(user["token"], data.command)

# ─── Full analysis and reports ────────────────────────────────────────────────
@app.post("/outbreak/analyse")
def full_analysis(data: FullOutbreakInput, user=WRITE):
    result = orchestrator.run_full_analysis(data.model_dump(), srr_token=user["token"])
    crud.save_outbreak_report(result, data.model_dump())
    crud.save_allocations(result["idru"]["allocations"], result["report_id"])
    for stakeholder in ceu.stakeholders.values():
        crud.save_stakeholder(stakeholder)
    return result

@app.get("/reports/history")
def reports_history(user=READ):
    return crud.load_all_reports()

@app.get("/reports/history/{report_id}")
def get_report(report_id: str, user=READ):
    srr.log_access(user["username"], "READ", report_id, "Report opened")
    return find_report(report_id)

@app.get("/reports/export/{report_id}")
def export_report_pdf(report_id: str, user=READ):
    report = find_report(report_id)
    srr.log_access(user["username"], "EXPORT", report_id, "Report exported as PDF")
    return Response(
        content=generate_report_pdf(report),
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=IARMS_Report_{report_id}.pdf"}
    )

# ─── RNN Routes ───────────────────────────────────────────────────────────────
@app.post("/rnn/predict")
def rnn_predict(data: RNNRequest, user=READ):
    days = min(max(data.days_ahead, 1), 14)
    return OutbreakTrendPredictor(orchestrator.forecaster).run_full_analysis(data.case_history, days)

@app.post("/rnn/movement")
def rnn_movement(data: MovementRequest, user=READ):
    if len(data.region_data) < 2:
        raise HTTPException(status_code=422, detail="Counts from two or more regions are needed")
    return MovementPatternRecognizer(orchestrator.forecaster).analyze(data.region_data, data.days_ahead)

@app.get("/models/status")
def model_status(user=READ):
    size = lambda p: f"{round(os.path.getsize(p) / 1024, 2)} KB" if os.path.exists(p) else "0 KB"
    return {
        "cce": {
            "saved":       os.path.exists("models/cce_model.pt"),
            "file_size":   size("models/cce_model.pt"),
            "memory_size": len(cce.memory)
        },
        "kau": {
            "saved":          os.path.exists("models/kau_qtable.json"),
            "file_size":      size("models/kau_qtable.json"),
            "states_learned": len(kau.q_table)
        }
    }

# ─── Outcome feedback ─────────────────────────────────────────────────────────
@app.post("/outcomes/record")
def record_outcome(data: OutcomeInput, user=WRITE):
    report  = find_report(data.report_id)
    outlook = report["outlook"] or {}
    action  = data.action_taken or report["cce_recommendation"]
    if action not in ACTIONS:
        raise HTTPException(status_code=422, detail="Unknown action")
    if any(o["report_id"] == data.report_id for o in crud.load_all_outcomes()):
        raise HTTPException(status_code=409, detail="An outcome is already recorded for this report")
    result = orchestrator.monitor.assess(outlook, data.cases_after)

    outcome = {
        "outcome_id":          str(uuid.uuid4())[:8].upper(),
        "report_id":           data.report_id,
        "disease":             report["disease"],
        "region":              report["region"],
        "cce_recommendation":  action,
        "cases_before":        outlook.get("baseline"),
        "cases_after":         data.cases_after,
        "deaths_before":       report["deaths"],
        "deaths_after":        data.deaths_after,
        "outcome_rating":      data.outcome_rating,
        "effectiveness_score": result["score"],
        "notes":               data.notes,
        "recorded_by":         user["username"],
        "timestamp":           datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "expected_cases":      outlook.get("expected"),
        "learned":             result["learn"],
        "decision":            result["decision"]
    }
    crud.save_outcome(outcome)

    if result["learn"]:
        cce.learn_from_outcome(report["state"], ACTIONS.index(action), result["score"])
        kau.update_knowledge({
            "risk_score":     report["risk_score"],
            "resource_level": report["resource_level"],
            "days_active":    report["days_active"]
        }, report["kau_action"], result["score"])
        kau.save_model()
    srr.log_access(user["username"], "OUTCOME", data.report_id, result["decision"])
    return {"success": True, **outcome, "range": [outlook.get("low"), outlook.get("high")]}

@app.get("/outcomes/history")
def outcomes_history(user=READ):
    return crud.load_all_outcomes()

@app.get("/outcomes/summary")
def outcomes_summary(user=READ):
    outcomes = crud.load_all_outcomes()
    ratings, by_action = {}, {}
    for o in outcomes:
        ratings[o["outcome_rating"]] = ratings.get(o["outcome_rating"], 0) + 1
        if o["effectiveness_score"] is not None and o["expected_cases"] is not None:
            by_action.setdefault(o["cce_recommendation"], []).append(o["effectiveness_score"])
    scores = [x for v in by_action.values() for x in v]
    return {
        "total_outcomes":        len(outcomes),
        "used_for_learning":     sum(o["learned"] for o in outcomes),
        "average_effectiveness": round(sum(scores) / len(scores), 3) if scores else 0,
        "rating_distribution":   ratings,
        "most_effective_action": max(by_action, key=lambda a: sum(by_action[a]) / len(by_action[a]))
                                 if by_action else "No data yet",
        "recent_outcomes":       outcomes[:5]
    }

@app.get("/dashboard/summary")
def dashboard_summary(user=READ):
    reports   = crud.load_all_reports()
    resources = idru.resource_registry.values()
    return {
        "alert_level":           reports[0]["severity"] if reports else "None",
        "total_resources":       len(resources),
        "available_resources":   sum(r["available_quantity"] for r in resources),
        "distributed_resources": sum(r["total_quantity"] - r["available_quantity"] for r in resources),
        "total_stakeholders":    len(ceu.stakeholders)
    }

# ─── Run Server ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000)
