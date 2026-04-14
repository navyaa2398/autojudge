"""api/main.py — AutoJudge REST API"""
from fastapi import FastAPI
from api.routes import evaluate, calibrate

app = FastAPI(
    title="AutoJudge API",
    description="Scalable LLM-as-a-Judge evaluation service",
    version="0.1.0",
)

app.include_router(evaluate.router, prefix="/evaluate", tags=["evaluate"])
app.include_router(calibrate.router, prefix="/calibrate", tags=["calibrate"])


@app.get("/health")
def health():
    return {"status": "ok"}
