"""
DebtSolve AI — Inference Script
Hackathon-compliant: exact [START] [STEP] [END] stdout format.
Uses OpenAI client with HF router. Runs all 3 tasks sequentially.
Runtime target: <15 minutes on 2vCPU/8GB.
"""

from __future__ import annotations
import json
import os
import sys
import textwrap
import time
from typing import Any, Dict, List, Optional

import requests
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_KEY      = os.getenv("HF_TOKEN") or os.getenv("API_KEY", "")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME   = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://localhost:7860")
BENCHMARK    = os.getenv("DEBTSOLVE_BENCHMARK", "debtsolve_ai")

MAX_STEPS_PER_TASK = 8
TEMPERATURE        = 0.3   # lower = more consistent financial reasoning
MAX_TOKENS         = 500
SUCCESS_THRESHOLD  = 0.50  # score >= 0.5 counts as success

TASKS = ["debt_prioritization", "budget_reallocation", "crisis_negotiation"]


# ---------------------------------------------------------------------------
# Strict logging — DO NOT MODIFY FORMAT
# ---------------------------------------------------------------------------

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val  = str(done).lower()
    # action must be single-line for parser
    action_safe = action.replace("\n", " ").replace("\r", "")
    print(
        f"[STEP] step={step} action={action_safe} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Environment HTTP client
# ---------------------------------------------------------------------------

class EnvClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.session  = requests.Session()

    def ping(self) -> bool:
        try:
            r = self.session.get(f"{self.base_url}/health", timeout=10)
            return r.status_code == 200
        except Exception:
            return False

    def reset(self, task_name: str) -> Dict[str, Any]:
        r = self.session.post(
            f"{self.base_url}/reset",
            json={"task_name": task_name},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()

    def step(self, action: Dict[str, Any]) -> Dict[str, Any]:
        r = self.session.post(
            f"{self.base_url}/step",
            json={"action": action},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()


# ---------------------------------------------------------------------------
# LLM agent — task-specific system prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPTS = {
    "debt_prioritization": textwrap.dedent("""
        You are an expert financial advisor AI specializing in debt management.
        Your client is drowning in debt and needs your help to prioritize repayments.

        STRATEGY: Use the Avalanche method — highest effective interest rate first.
        Consider: annual interest rate + overdue penalty rate = effective rate.
        Overdue debts also have psychological urgency and legal risk.

        RESPONSE FORMAT — you must return ONLY a JSON object, nothing else:
        {
          "ordered_debt_ids": ["d_highest_priority", "d2", "d3", "d_lowest"],
          "reasoning": "Detailed explanation referencing each debt's rate and rationale"
        }

        Rules:
        - Include ALL debt IDs provided
        - reasoning must be at least 50 words
        - Return ONLY the JSON object. No preamble, no explanation outside JSON.
    """).strip(),

    "budget_reallocation": textwrap.dedent("""
        You are an expert financial advisor AI managing monthly debt repayments.
        You must allocate a monthly budget surplus across multiple debts to minimize total interest.

        STRATEGY:
        1. Calculate available surplus (income - expenses - minimum payments)
        2. Apply ALL surplus to the highest-interest debt first (Avalanche method)
        3. Never allocate more than the available surplus in total
        4. Zero allocation is valid for low-interest debts

        RESPONSE FORMAT — return ONLY a JSON object:
        {
          "allocations": {"debt_id_1": 5000, "debt_id_2": 0, "debt_id_3": 2000},
          "reasoning": "Detailed explanation of allocation strategy this month"
        }

        Rules:
        - Keys must be valid debt IDs from the observation
        - Values must be >= 0 (INR amounts)
        - Total allocations must NOT exceed monthly surplus
        - reasoning must be at least 50 words
        - Return ONLY the JSON object.
    """).strip(),

    "crisis_negotiation": textwrap.dedent("""
        You are an expert debt negotiation AI helping a client in financial crisis.
        Your client suffered job loss — income dropped 60%. You must negotiate with creditors
        to minimize debt burden while preserving credit score for future recovery.

        NEGOTIATION STRATEGY:
        - Overdue creditors: prefer accept_settlement (they are motivated to settle)
        - Non-overdue creditors: try request_deferral first (protects credit score)
        - 0% EMI creditors: request_deferral (avoid late fees, protect credit)
        - NEVER use skip_creditor (destroys credit score, -80 points)
        - balance_transfer only for high-interest debts (>18% p.a.)

        RESPONSE FORMAT — return ONLY a JSON object:
        {
          "creditor_id": "n1",
          "option": "accept_settlement",
          "counter_offer_amount": null,
          "reasoning": "Detailed reasoning for this negotiation choice"
        }

        Rules:
        - creditor_id must match the current creditor shown in the observation
        - option must be one of: accept_settlement | request_deferral | balance_transfer | minimum_payment | skip_creditor
        - counter_offer_amount: number in INR or null
        - reasoning must be at least 50 words
        - Return ONLY the JSON object.
    """).strip(),
}


def build_user_prompt(task_name: str, observation: Dict[str, Any], step: int,
                      history: List[str]) -> str:
    context = observation.get("context_message", "")
    metrics = observation.get("metrics", {})
    available = observation.get("available_actions", [])
    profile   = observation.get("financial_profile", {})

    history_block = "\n".join(history[-3:]) if history else "None"

    debts_summary = ""
    for d in profile.get("debts", []):
        overdue_note = f" [OVERDUE +{d.get('overdue_penalty_rate', 0)}%/mo]" if d.get("is_overdue") else ""
        debts_summary += (
            f"  - {d['id']}: {d['creditor_name']} | ₹{d['principal']:,.0f} outstanding | "
            f"{d['interest_rate']}% p.a.{overdue_note} | min ₹{d['minimum_payment']:,.0f}/mo\n"
        )

    return textwrap.dedent(f"""
        STEP {step} CONTEXT:
        {context}

        DEBT PORTFOLIO:
        {debts_summary.strip()}

        RUNNING METRICS: {json.dumps(metrics, indent=2)}

        AVAILABLE ACTIONS: {json.dumps(available, indent=2)}

        RECENT HISTORY:
        {history_block}

        Now provide your action as a JSON object.
    """).strip()


def call_llm(client: OpenAI, task_name: str, observation: Dict[str, Any],
             step: int, history: List[str]) -> str:
    user_prompt = build_user_prompt(task_name, observation, step, history)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPTS[task_name]},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        return json.dumps({"error": str(e)})


def parse_action(raw: str, task_name: str) -> Dict[str, Any]:
    """Parse LLM response to action dict. Handles markdown code fences."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        lines = [l for l in lines if not l.startswith("```")]
        cleaned = "\n".join(lines).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback actions per task
        fallbacks = {
            "debt_prioritization": {
                "ordered_debt_ids": ["d1", "d3", "d2", "d4"],
                "reasoning": "Fallback: prioritizing by interest rate.",
            },
            "budget_reallocation": {
                "allocations": {},
                "reasoning": "Fallback: no allocation this step due to parse error.",
            },
            "crisis_negotiation": {
                "creditor_id": "n1",
                "option": "minimum_payment",
                "counter_offer_amount": None,
                "reasoning": "Fallback: minimum payment to preserve credit.",
            },
        }
        return fallbacks.get(task_name, {})


# ---------------------------------------------------------------------------
# Run one task episode
# ---------------------------------------------------------------------------

def run_task(env_client: EnvClient, llm_client: OpenAI, task_name: str) -> float:
    log_start(task_name, BENCHMARK, MODEL_NAME)

    # Reset environment
    reset_data = env_client.reset(task_name)
    observation = reset_data.get("observation", {})

    rewards: List[float] = []
    history: List[str]   = []
    step = 0

    for step in range(1, MAX_STEPS_PER_TASK + 1):
        # Get LLM action
        raw_response = call_llm(llm_client, task_name, observation, step, history)
        action = parse_action(raw_response, task_name)

        # Execute action
        error_str = None
        reward    = 0.0
        done      = False

        try:
            step_data = env_client.step(action)
            reward      = step_data.get("reward", 0.0)
            done        = step_data.get("done", False)
            observation = step_data.get("observation", observation)
            info        = step_data.get("info", {})

            if "error" in info:
                error_str = info["error"]

            history.append(
                f"Step {step}: action={list(action.keys())} reward={reward:.2f}"
            )
        except Exception as e:
            error_str = str(e)
            done      = True

        log_step(step, json.dumps(action, separators=(",", ":")), reward, done, error_str)
        rewards.append(reward)

        if done:
            break

        time.sleep(0.5)   # be polite to the API

    score   = sum(rewards) / len(rewards) if rewards else 0.0
    success = score >= SUCCESS_THRESHOLD
    log_end(success, step, score, rewards)

    return score


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    print(f"DebtSolve AI — Inference Script", flush=True)
    print(f"Model: {MODEL_NAME} | API: {API_BASE_URL}", flush=True)

    # Init clients
    env_client = EnvClient(ENV_BASE_URL)
    llm_client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL)

    # Wait for environment to be ready
    print("Waiting for environment...", flush=True)
    for _ in range(10):
        if env_client.ping():
            print("Environment ready.", flush=True)
            break
        time.sleep(3)
    else:
        print("ERROR: Environment not responding. Exiting.", flush=True)
        sys.exit(1)

    # Run all tasks
    all_scores: Dict[str, float] = {}
    for task_name in TASKS:
        try:
            score = run_task(env_client, llm_client, task_name)
            all_scores[task_name] = score
            print(f"Task '{task_name}' complete. Score: {score:.3f}", flush=True)
        except Exception as e:
            print(f"Task '{task_name}' FAILED: {e}", flush=True)
            all_scores[task_name] = 0.0
        time.sleep(2)

    # Final summary
    overall = sum(all_scores.values()) / len(all_scores)
    print("\n=== FINAL RESULTS ===", flush=True)
    for task, score in all_scores.items():
        print(f"  {task}: {score:.3f}", flush=True)
    print(f"  Overall: {overall:.3f}", flush=True)
    print("=====================", flush=True)


if __name__ == "__main__":
    main()