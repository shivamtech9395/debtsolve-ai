---
title: DebtSolve AI
emoji: 🏦
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
license: mit
---

# DebtSolve AI 🏦

> **A real-world financial debt resolution environment for LLM agents.**
> Built for the PyTouch OpenEnv Hackathon 2026.

---

## Problem Statement

Over **500 million Indians** carry active debt. Most lack access to expert financial advice when facing debt crises — job loss, overdue EMIs, spiraling credit card interest. DebtSolve AI creates an environment where an LLM agent acts as an AI financial advisor, helping individuals navigate three critical phases of debt management.

---

## Environment Overview

DebtSolve AI implements the full **OpenEnv specification** with three progressively harder tasks:

| Task | Difficulty | Steps | Real-World Analog |
|------|-----------|-------|-------------------|
| `debt_prioritization` | Easy | 4 | Avalanche/snowball strategy planning |
| `budget_reallocation` | Medium | 8 | Monthly budget optimization over time |
| `crisis_negotiation` | Hard | 8 | Creditor negotiation under income shock |

---

## Action & Observation Spaces

### Observation Space
Every step the agent receives:
```json
{
  "step": 3,
  "task_name": "budget_reallocation",
  "financial_profile": {
    "monthly_income": 85000,
    "credit_score": 720,
    "debts": [...],
    "expenses": [...]
  },
  "context_message": "Narrative guidance describing current situation",
  "available_actions": ["structured action descriptions"],
  "metrics": {
    "total_interest_accrued": 12400.0,
    "total_interest_saved": 3200.0
  }
}
```

### Action Spaces

**Task 1 — Debt Prioritization:**
```json
{
  "ordered_debt_ids": ["d3", "d1", "d2", "d4"],
  "reasoning": "Prioritizing d3 first due to 26% effective rate (24% + 2% overdue penalty)..."
}
```

**Task 2 — Budget Reallocation:**
```json
{
  "allocations": {"r1": 8000, "r2": 4000, "r3": 0, "r4": 0, "r5": 0},
  "reasoning": "Directing ₹12,000 surplus to highest-rate credit cards first..."
}
```

**Task 3 — Crisis Negotiation:**
```json
{
  "creditor_id": "n1",
  "option": "accept_settlement",
  "counter_offer_amount": null,
  "reasoning": "HDFC is overdue and penalty rate is highest. Settlement saves ₹45,000..."
}
```

---

## Reward Function

All graders emit **continuous partial-credit rewards** in `[0.0, 1.0]`:

- **Task 1:** Position accuracy (80%) + reasoning quality keywords (20%)
- **Task 2:** Interest saved vs minimum-only baseline (85%) + reasoning (15%)
- **Task 3:** Money saved (60%) + credit score preserved (25%) + reasoning (15%)

Reward is **never binary** — agents receive meaningful signal even for suboptimal actions, enabling genuine RL training.

---

## Setup & Installation

### Local development
```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/debtsolve-ai
cd debtsolve-ai
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 7860 --reload
```

### Run inference locally
```bash
export HF_TOKEN=your_token_here
export API_BASE_URL=https://router.huggingface.co/v1
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
export ENV_BASE_URL=http://localhost:7860
python inference.py
```

### Docker
```bash
docker build -t debtsolve-ai .
docker run -p 7860:7860 \
  -e HF_TOKEN=your_token \
  -e API_BASE_URL=https://router.huggingface.co/v1 \
  debtsolve-ai
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check — returns 200 if live |
| GET | `/` | Same as health |
| POST | `/reset` | Start new episode: `{"task_name": "..."}` |
| POST | `/step` | Execute action: `{"action": {...}}` |
| GET | `/state` | Full internal state snapshot |
| GET | `/tasks` | List all tasks with metadata |
| GET | `/tasks/{name}` | Single task metadata |
| GET | `/docs` | Interactive Swagger UI |

---

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `HF_TOKEN` | Hugging Face API token | Required |
| `API_BASE_URL` | LLM API endpoint | `https://router.huggingface.co/v1` |
| `MODEL_NAME` | Model identifier | `Qwen/Qwen2.5-72B-Instruct` |
| `ENV_BASE_URL` | Environment server URL | `http://localhost:7860` |

---

## Design Decisions

**Why financial debt resolution?**
Financial distress affects billions globally yet expert advice remains inaccessible. Unlike toy environments, every reward signal here maps to real INR (Indian Rupees) saved or credit points preserved — judges can immediately see the real-world value.

**Why partial-credit rewards?**
Binary rewards (0 or 1) provide no learning signal for near-optimal actions. Our graders reward every correct financial insight — choosing a slightly suboptimal debt order still earns 0.4+ if the reasoning is sound.

**Why stochastic creditor responses in Task 3?**
Real creditors respond unpredictably. Our stochastic acceptance probabilities force agents to reason about expected value under uncertainty — a core skill in real-world AI deployment.

---

## Infrastructure

- Runtime: Python 3.11 + FastAPI + Uvicorn
- Inference runtime: < 15 minutes (well within 20-minute limit)
- Memory: < 300MB (well within 8GB limit)
- CPU: Single-threaded inference, works on 2vCPU