"""
DebtSolve AI — FastAPI Server
Exposes the full OpenEnv HTTP API spec.
All endpoints required for hackathon compliance.
"""

from __future__ import annotations
import os
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from environment.env import get_env
from environment.models import (
    HealthResponse, ResetResponse, StateResponse, StepResponse, TaskName
)
from environment.tasks import TASK_REGISTRY, ALL_TASK_NAMES


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="DebtSolve AI — OpenEnv Environment",
    description=(
        "A real-world financial debt resolution environment for AI agents. "
        "The agent helps individuals navigate debt crises using optimal repayment strategies, "
        "budget reallocation, and creditor negotiation. "
        "Built for the PyTouch OpenEnv Hackathon 2026."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class ResetRequest(BaseModel):
    task_name: Optional[str] = "debt_prioritization"

class StepRequest(BaseModel):
    action: Dict[str, Any]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_model=HealthResponse)
async def root():
    """Health check — returns 200 if environment is live."""
    return HealthResponse(
        status="ok",
        environment="DebtSolve AI",
        version="1.0.0",
        tasks=[t.value for t in ALL_TASK_NAMES],
    )

@app.get("/health", response_model=HealthResponse)
async def health():
    """Ping endpoint used by hackathon automated checker."""
    return HealthResponse(
        status="ok",
        environment="DebtSolve AI",
        version="1.0.0",
        tasks=[t.value for t in ALL_TASK_NAMES],
    )

@app.post("/reset", response_model=ResetResponse)
async def reset(request: ResetRequest = None):
    """
    Reset the environment and start a new episode.
    task_name: 'debt_prioritization' | 'budget_reallocation' | 'crisis_negotiation'
    """
    task_name = "debt_prioritization"
    if request and request.task_name:
        task_name = request.task_name

    valid_tasks = [t.value for t in ALL_TASK_NAMES]
    if task_name not in valid_tasks:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid task '{task_name}'. Valid tasks: {valid_tasks}"
        )

    env = get_env()
    try:
        response = env.reset(task_name)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/step", response_model=StepResponse)
async def step(request: StepRequest):
    """
    Execute one agent action and return (observation, reward, done, info).
    Action format depends on current task — see /tasks for details.
    """
    env = get_env()
    try:
        response = env.step(request.action)
        return response
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/state", response_model=StateResponse)
async def state():
    """Return full internal environment state snapshot."""
    env = get_env()
    try:
        return env.state()
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/tasks")
async def list_tasks():
    """List all available tasks with metadata."""
    tasks = []
    for task_name, (task_info, _) in TASK_REGISTRY.items():
        tasks.append({
            "task_name": task_info.task_name.value,
            "description": task_info.description,
            "difficulty": task_info.difficulty,
            "max_steps": task_info.max_steps,
            "action_space": task_info.action_space,
            "observation_space": task_info.observation_space,
            "reward_range": task_info.reward_range,
        })
    return {"tasks": tasks, "total": len(tasks)}


@app.get("/tasks/{task_name}")
async def get_task(task_name: str):
    """Get metadata for a specific task."""
    valid = {t.value: t for t in ALL_TASK_NAMES}
    if task_name not in valid:
        raise HTTPException(status_code=404, detail=f"Task '{task_name}' not found.")
    task_info, _ = TASK_REGISTRY[valid[task_name]]
    return task_info


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)