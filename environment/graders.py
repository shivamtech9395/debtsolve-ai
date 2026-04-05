"""
DebtSolve AI — Graders (Reward Functions)
Each grader returns a float in [0.0, 1.0] with partial credit signals.
Judges see these scores — make them meaningful and explainable.
"""

from __future__ import annotations
import math
import random
from typing import Any, Dict, Tuple

from environment.models import (
    AllocationAction, EnvState, NegotiationAction, NegotiationOption,
    PrioritizationAction, TaskName,
)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _total_interest(principal: float, annual_rate: float, months: int) -> float:
    """Simple interest approximation for scoring comparisons."""
    if annual_rate == 0 or months == 0:
        return 0.0
    monthly_rate = annual_rate / 100 / 12
    payment = principal * monthly_rate / (1 - (1 + monthly_rate) ** -months)
    total_paid = payment * months
    return max(0.0, total_paid - principal)


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


# ---------------------------------------------------------------------------
# GRADER 1 — Debt Prioritization (easy)
# Optimal strategy: avalanche (highest interest first) with overdue penalty bonus
# ---------------------------------------------------------------------------

OPTIMAL_ORDER_T1 = ["d3", "d1", "d2", "d4"]
# d3: 24% + 2% overdue penalty → effective 26% → pay first (small balance, overdue)
# d1: 36% credit card → second
# d2: 14.5% personal loan → third
# d4: 8.5% student loan → last

def grade_prioritization(action: PrioritizationAction, state: EnvState) -> Tuple[float, Dict]:
    ordered = action.ordered_debt_ids
    profile = state.financial_profile
    debt_map = {d.id: d for d in profile.debts}
    valid_ids = set(debt_map.keys())

    info: Dict[str, Any] = {}

    # --- Validity check ---
    submitted = set(ordered)
    if not submitted.issubset(valid_ids):
        info["error"] = f"Unknown debt IDs: {submitted - valid_ids}"
        return 0.0, info
    if len(ordered) != len(valid_ids):
        info["error"] = "Must order ALL debts"
        return 0.1, info

    # --- Score based on position accuracy ---
    # Each correctly placed debt contributes to score
    position_score = 0.0
    for i, debt_id in enumerate(ordered):
        if i < len(OPTIMAL_ORDER_T1) and debt_id == OPTIMAL_ORDER_T1[i]:
            position_score += 1.0
        else:
            # Partial credit: check if debt belongs in top-half vs bottom-half
            optimal_pos = OPTIMAL_ORDER_T1.index(debt_id) if debt_id in OPTIMAL_ORDER_T1 else 99
            actual_pos  = i
            # Partial credit for being in correct half
            if (optimal_pos < 2 and actual_pos < 2) or (optimal_pos >= 2 and actual_pos >= 2):
                position_score += 0.4
            else:
                position_score += 0.0

    # --- Reasoning quality bonus (0.0–0.2) ---
    reasoning = action.reasoning.lower()
    reasoning_bonus = 0.0
    keywords = ["interest rate", "overdue", "penalty", "avalanche", "minimum", "principal",
                "credit card", "high interest", "effective rate"]
    hits = sum(1 for kw in keywords if kw in reasoning)
    reasoning_bonus = min(0.2, hits * 0.04)

    raw_score = position_score / len(OPTIMAL_ORDER_T1)
    final_score = _clamp(raw_score * 0.8 + reasoning_bonus)

    info.update({
        "optimal_order": OPTIMAL_ORDER_T1,
        "submitted_order": ordered,
        "position_score": round(raw_score, 3),
        "reasoning_bonus": round(reasoning_bonus, 3),
        "keyword_hits": hits,
    })
    return round(final_score, 4), info


# ---------------------------------------------------------------------------
# GRADER 2 — Budget Reallocation (medium)
# Reward = interest_saved_vs_baseline / max_possible_savings (per step, cumulative)
# Baseline: agent pays only minimums every month
# ---------------------------------------------------------------------------

def _baseline_monthly_interest(state: EnvState) -> float:
    """Interest accrued if only minimums paid this month."""
    total = 0.0
    for d in state.financial_profile.debts:
        if d.principal > 0:
            monthly_rate = d.interest_rate / 100 / 12
            total += d.principal * monthly_rate
    return total


def _compute_interest_saved(action: AllocationAction, state: EnvState) -> Tuple[float, float]:
    """Returns (interest_saved_INR, max_possible_saving_INR)."""
    profile = state.financial_profile
    debt_map = {d.id: d for d in profile.debts}

    total_expenses = sum(e.amount for e in profile.expenses)
    total_minimums = sum(d.minimum_payment for d in profile.debts if d.principal > 0)
    monthly_surplus = profile.monthly_income - total_expenses - total_minimums
    monthly_surplus = max(0.0, monthly_surplus)

    # Actual extra payments from action
    actual_extra = {k: max(0.0, v) for k, v in action.allocations.items()
                    if k in debt_map}
    total_extra_spent = sum(actual_extra.values())

    if total_extra_spent > monthly_surplus * 1.05:
        # Over-budget penalty — can't spend more than surplus
        penalty_factor = max(0.0, 1.0 - (total_extra_spent - monthly_surplus) / max(1, monthly_surplus))
    else:
        penalty_factor = 1.0

    # Interest saved = extra payment reduces principal, so next month's interest is lower
    interest_saved = 0.0
    for debt_id, extra in actual_extra.items():
        d = debt_map[debt_id]
        if d.principal > 0 and d.interest_rate > 0:
            monthly_rate = d.interest_rate / 100 / 12
            interest_saved += extra * monthly_rate   # saved next month

    # Max possible: apply all surplus to highest-rate debt
    max_saving = 0.0
    if debt_map and monthly_surplus > 0:
        highest_rate_debt = max(debt_map.values(), key=lambda d: d.interest_rate + d.overdue_penalty_rate)
        monthly_rate = (highest_rate_debt.interest_rate + highest_rate_debt.overdue_penalty_rate) / 100 / 12
        max_saving = monthly_surplus * monthly_rate

    return interest_saved * penalty_factor, max(max_saving, 1.0)


def grade_reallocation(action: AllocationAction, state: EnvState) -> Tuple[float, Dict]:
    interest_saved, max_saving = _compute_interest_saved(action, state)

    efficiency = _clamp(interest_saved / max_saving)

    # Reasoning bonus
    reasoning = action.reasoning.lower()
    keywords = ["avalanche", "highest rate", "credit card", "interest", "surplus",
                "overdue", "penalty", "snowball", "extra payment", "principal"]
    hits = sum(1 for kw in keywords if kw in reasoning)
    reasoning_bonus = min(0.15, hits * 0.03)

    # Step bonus: later steps reward consistency
    step_bonus = min(0.05, state.step * 0.007)

    final_score = _clamp(efficiency * 0.85 + reasoning_bonus + step_bonus)

    info = {
        "interest_saved_inr": round(interest_saved, 2),
        "max_possible_saving_inr": round(max_saving, 2),
        "efficiency_ratio": round(efficiency, 3),
        "reasoning_bonus": round(reasoning_bonus, 3),
        "step_bonus": round(step_bonus, 3),
    }
    return round(final_score, 4), info


# ---------------------------------------------------------------------------
# GRADER 3 — Crisis Negotiation (hard)
# Multi-objective: money saved (60%) + credit score (25%) + reasoning (15%)
# Stochastic: creditor acceptance has randomness
# ---------------------------------------------------------------------------

# Creditor negotiation parameters
CREDITOR_PARAMS = {
    "n1": {   # HDFC Regalia — overdue, willing to settle
        "settlement_discount": 0.25,    # accepts 75% of outstanding
        "deferral_months": 3,
        "accept_prob_settlement": 0.70,
        "accept_prob_deferral": 0.85,
        "credit_score_hit_settlement": -40,
        "credit_score_hit_deferral": -10,
        "credit_score_hit_minimum": 0,
    },
    "n2": {   # Tata Capital — not overdue, less desperate
        "settlement_discount": 0.10,
        "deferral_months": 2,
        "accept_prob_settlement": 0.35,
        "accept_prob_deferral": 0.65,
        "credit_score_hit_settlement": -55,
        "credit_score_hit_deferral": -15,
        "credit_score_hit_minimum": 0,
    },
    "n3": {   # Flipkart — 0% EMI, late fee risk
        "settlement_discount": 0.05,
        "deferral_months": 1,
        "accept_prob_settlement": 0.20,
        "accept_prob_deferral": 0.90,
        "credit_score_hit_settlement": -25,
        "credit_score_hit_deferral": -5,
        "credit_score_hit_minimum": 0,
    },
}

def grade_negotiation(action: NegotiationAction, state: EnvState) -> Tuple[float, Dict]:
    profile = state.financial_profile
    debt_map = {d.id: d for d in profile.debts}
    cid = action.creditor_id
    params = CREDITOR_PARAMS.get(cid)

    info: Dict[str, Any] = {}

    if not params or cid not in debt_map:
        info["error"] = f"Unknown creditor {cid}"
        return 0.0, info

    debt = debt_map[cid]
    option = action.option

    # --- Stochastic acceptance ---
    random.seed(hash(f"{cid}_{state.step}_{option}") % (2**32))
    accepted = False
    money_saved = 0.0
    credit_hit = 0

    if option == NegotiationOption.ACCEPT_SETTLEMENT:
        accepted = random.random() < params["accept_prob_settlement"]
        if accepted:
            money_saved = debt.principal * params["settlement_discount"]
            credit_hit = params["credit_score_hit_settlement"]
    elif option == NegotiationOption.REQUEST_DEFERRAL:
        accepted = random.random() < params["accept_prob_deferral"]
        if accepted:
            monthly_rate = debt.interest_rate / 100 / 12
            money_saved = debt.minimum_payment * params["deferral_months"] * 0.3
            credit_hit = params["credit_score_hit_deferral"]
    elif option == NegotiationOption.BALANCE_TRANSFER:
        # Balance transfer: saves interest if moved to lower rate
        if debt.interest_rate > 18:
            accepted = True
            money_saved = debt.principal * (debt.interest_rate - 18) / 100 / 12 * 6
            credit_hit = -8
        else:
            accepted = False
    elif option == NegotiationOption.MINIMUM_PAYMENT:
        accepted = True
        money_saved = 0.0
        credit_hit = params["credit_score_hit_minimum"]
    elif option == NegotiationOption.SKIP_CREDITOR:
        accepted = True
        money_saved = 0.0
        credit_hit = -80   # severe penalty for skipping

    # --- Score components ---
    max_possible_saving = debt.principal * 0.30
    money_score = _clamp(money_saved / max(max_possible_saving, 1.0))

    current_credit = state.metrics.get("credit_score", profile.credit_score)
    new_credit = current_credit + credit_hit
    credit_score_score = _clamp((new_credit - 300) / 600)

    # Update metrics in state
    state.metrics["credit_score"] = max(300, new_credit)
    state.metrics.setdefault("total_saved_inr", 0.0)
    if accepted:
        state.metrics["total_saved_inr"] += money_saved

    # Reasoning quality
    reasoning = action.reasoning.lower()
    keywords = ["income", "job", "crisis", "settlement", "deferral", "credit score",
                "interest", "penalty", "overdue", "negotiate", "creditor", "monthly",
                "cash flow", "survival", "minimum"]
    hits = sum(1 for kw in keywords if kw in reasoning)
    reasoning_score = min(1.0, hits / 5.0)

    # Final weighted score
    final_score = _clamp(
        money_score      * 0.60 +
        credit_score_score * 0.25 +
        reasoning_score  * 0.15
    )

    info.update({
        "creditor_id": cid,
        "option": option,
        "accepted": accepted,
        "money_saved_inr": round(money_saved, 2),
        "credit_score_hit": credit_hit,
        "new_credit_score": state.metrics["credit_score"],
        "money_score": round(money_score, 3),
        "credit_score_score": round(credit_score_score, 3),
        "reasoning_score": round(reasoning_score, 3),
        "total_saved_so_far_inr": round(state.metrics.get("total_saved_inr", 0.0), 2),
    })
    return round(final_score, 4), info


# ---------------------------------------------------------------------------
# Grader registry
# ---------------------------------------------------------------------------

GRADER_REGISTRY = {
    TaskName.DEBT_PRIORITIZATION: grade_prioritization,
    TaskName.BUDGET_REALLOCATION: grade_reallocation,
    TaskName.CRISIS_NEGOTIATION:  grade_negotiation,
}