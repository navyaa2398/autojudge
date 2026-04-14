"""api/routes/calibrate.py"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from autojudge.calibration import JudgeCalibrator
from api.routes.evaluate import get_judge

router = APIRouter()

class CalibrateRequest(BaseModel):
    gold_label_path: str
    rubric: str = "default"
    n_samples: int = 100

@router.post("/")
def calibrate(request: CalibrateRequest):
    judge = get_judge(request.rubric)
    try:
        calibrator = JudgeCalibrator(gold_label_path=request.gold_label_path)
        report = calibrator.calibrate(judge, n_samples=request.n_samples)
        return report.to_dict()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
