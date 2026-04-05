"""
DebtSolve AI — Core Environment
Implements the full OpenEnv spec: step() / reset() / state()
"""

from __future__ import annotations
import json
from typing import Any, Dict, Optional

from environment.models import (
    AgentAction, AllocationAction, EnvState, NegotiationAction,
    Observation, PrioritizationAction, ResetResponse, StateResponse,
    StepResponse, TaskName,
)
from environment.tasks import TASK_REGISTRY, ALL_TASK_NAMES
from environment.graders import GRADER_REGISTRY


# ---------------------------------------------------------------------------
# Context messages shown to LLM agent at each step
# ---------------------------------------------------------------------------

def _make_context(state: EnvState) -> str:
    task = state.task_name
    step = state.step
    profile = state.financial_profile
    metrics = state.metrics

    total_debt = sum(d.principal for d in profile.debts)
    total_monthly_obligations = sum(d.minimum_payment for d in profile.debts)
    monthly_surplus = profile.monthly_income - sum(e.amount for e in profile.expenses) - total_monthly_obligations

    if task == TaskName.DEBT_PRIORITIZATION:
        overdue_debts = [d for d in profile.debts if d.is_overdue]
        overdue_note = f" NOTE: {len(overdue_debts)} debt(s) are currently OVERDUE — these incur extra penalty interest." if overdue_debts else ""
        return (
            f"[Step {step + 1}] DEBT PRIORITIZATION TASK\n"
            f"Client: Raj Kumar | Monthly income: ₹{profile.monthly_income:,.0f} | "
            f"Credit score: {profile.credit_score}\n"
            f"Total debt outstanding: ₹{total_debt:,.0f} across {len(profile.debts)} accounts.\n"
            f"Monthly surplus after expenses: ₹{max(0, monthly_surplus):,.0f}\n"
            f"{overdue_note}\n"
            f"Your task: Order all debt IDs from highest to lowest repayment priority. "
            f"Consider interest rates, overdue penalties, and psychological wins. "
            f"Provide clear financial reasoning."
        )

    elif task == TaskName.BUDGET_REALLOCATION:
        month_num = step + 1
        total_interest_accrued = metrics.get("total_interest_accrued", 0.0)
        interest_saved = metrics.get("total_interest_saved", 0.0)
        return (
            f"[Month {month_num}/8] BUDGET REALLOCATION TASK\n"
            f"Client: Priya Sharma | Monthly income: ₹{profile.monthly_income:,.0f} | "
            f"Credit score: {profile.credit_score}\n"
            f"Monthly surplus (after expenses + minimums): ₹{max(0, monthly_surplus):,.0f}\n"
            f"Total interest accrued so far: ₹{total_interest_accrued:,.0f}\n"
            f"Total interest saved vs baseline: ₹{interest_saved:,.0f}\n"
            f"Your task: Allocate this month's surplus across debts to minimize total interest. "
            f"You CANNOT spend more than your surplus. Show allocation as debt_id -> extra_INR. "
            f"Use avalanche method (highest interest first) for optimal results."
        )

    elif task == TaskName.CRISIS_NEGOTIATION:
        credit_score = metrics.get("credit_score", profile.credit_score)
        total_saved = metrics.get("total_saved_inr", 0.0)
        creditor_queue = state.creditor_queue
        current_creditor_id = creditor_queue[0] if creditor_queue else "none"
        debt_map = {d.id: d for d in profile.debts}
        current_debt = debt_map.get(current_creditor_id)

        creditor_info = ""
        if current_debt:
            creditor_info = (
                f"\nCURRENT CREDITOR: {current_debt.creditor_name}\n"
                f"  Outstanding: ₹{current_debt.principal:,.0f} | "
                f"Rate: {current_debt.interest_rate}% p.a. | "
                f"Overdue: {'YES - penalty {:.1f}%/month'.format(current_debt.overdue_penalty_rate) if current_debt.is_overdue else 'No'}\n"
                f"  Options: accept_settlement | request_deferral | balance_transfer | minimum_payment | skip_creditor"
            )

        return (
            f"[Step {step + 1}/8] CRISIS NEGOTIATION TASK\n"
            f"Client: Vikram Mehta | Income dropped to ₹{profile.monthly_income:,.0f}/month (was ₹55,000)\n"
            f"Emergency fund: ₹{profile.emergency_fund:,.0f} | Current credit score: {credit_score}\n"
            f"Total saved through negotiation so far: ₹{total_saved:,.0f}\n"
            f"Creditors remaining: {len(creditor_queue)}"
            f"{creditor_info}\n"
            f"Strategy hint: Overdue creditors are more willing to settle. "
            f"Protecting credit score matters for future financial recovery."
        )

    return f"[Step {step + 1}] Task: {task.value}"


def _make_available_actions(state: EnvState) -> list[str]:
    task = state.task_name
    if task == TaskName.DEBT_PRIORITIZATION:
        debt_ids = [d.id for d in state.financial_profile.debts]
        return [
            f"Submit ordered_debt_ids as a JSON list from {debt_ids}",
            "Include your reasoning string explaining the prioritization logic",
        ]
    elif task == TaskName.BUDGET_REALLOCATION:
        debt_ids = [d.id for d in state.financial_profile.debts if d.principal > 0]
        return [
            f"Submit allocations as a JSON dict: {{debt_id: extra_INR_to_pay}}",
            f"Valid debt IDs: {debt_ids}",
            "Include reasoning string",
        ]
    elif task == TaskName.CRISIS_NEGOTIATION:
        creditor_id = state.creditor_queue[0] if state.creditor_queue else "none"
        return [
            f"Submit negotiation action for creditor_id: '{creditor_id}'",
            "Options: accept_settlement | request_deferral | balance_transfer | minimum_payment | skip_creditor",
            "Include counter_offer_amount (INR) if relevant",
            "Include reasoning string",
        ]
    return []


# ---------------------------------------------------------------------------
# Main environment class
# ---------------------------------------------------------------------------

class DebtSolveEnv:

    def __init__(self) -> None:
        self._state: Optional[EnvState] = None

    # ------------------------------------------------------------------
    # reset() — start fresh episode for a given task
    # ------------------------------------------------------------------
    def reset(self, task_name: str = "debt_prioritization") -> ResetResponse:
        try:
            task_enum = TaskName(task_name)
        except ValueError:
            task_enum = TaskName.DEBT_PRIORITIZATION

        task_info, make_profile = TASK_REGISTRY[task_enum]
        profile = make_profile()

        # Set up creditor queue for negotiation task
        creditor_queue = []
        if task_enum == TaskName.CRISIS_NEGOTIATION:
            creditor_queue = [d.id for d in profile.debts]

        self._state = EnvState(
            task_name=task_enum,
            step=0,
            max_steps=task_info.max_steps,
            done=False,
            financial_profile=profile,
            cumulative_reward=0.0,
            reward_history=[],
            action_history=[],
            metrics={"credit_score": profile.credit_score},
            creditor_queue=creditor_queue,
        )

        obs = Observation(
            step=0,
            task_name=task_enum,
            financial_profile=profile,
            available_actions=_make_available_actions(self._state),
            context_message=_make_context(self._state),
            metrics=self._state.metrics,
        )
        return ResetResponse(observation=obs, info={"task": task_enum.value, "max_steps": task_info.max_steps})

    # ------------------------------------------------------------------
    # step() — execute one agent action
    # ------------------------------------------------------------------
    def step(self, action_data: Dict[str, Any]) -> StepResponse:
        if self._state is None:
            raise RuntimeError("Call reset() before step()")
        if self._state.done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")

        state = self._state
        task = state.task_name
        info: Dict[str, Any] = {}
        reward = 0.0

        try:
            if task == TaskName.DEBT_PRIORITIZATION:
                action = PrioritizationAction(**action_data)
            elif task == TaskName.BUDGET_REALLOCATION:
                action = AllocationAction(**action_data)
            elif task == TaskName.CRISIS_NEGOTIATION:
                action = NegotiationAction(**action_data)
            else:
                raise ValueError(f"Unknown task: {task}")

            grader = GRADER_REGISTRY[task]
            reward, grade_info = grader(action, state)
            info.update(grade_info)

            # Update running metrics for reallocation task
            if task == TaskName.BUDGET_REALLOCATION:
                monthly_rate_map = {d.id: d.interest_rate / 100 / 12 for d in state.financial_profile.debts}
                baseline_interest = sum(
                    d.principal * monthly_rate_map[d.id]
                    for d in state.financial_profile.debts if d.principal > 0
                )
                state.metrics.setdefault("total_interest_accrued", 0.0)
                state.metrics["total_interest_accrued"] += baseline_interest
                state.metrics.setdefault("total_interest_saved", 0.0)
                state.metrics["total_interest_saved"] += grade_info.get("interest_saved_inr", 0.0)

            # Advance creditor queue for negotiation task
            if task == TaskName.CRISIS_NEGOTIATION and state.creditor_queue:
                state.creditor_queue.pop(0)

            state.action_history.append({"step": state.step, "action": action_data, "reward": reward})

        except Exception as exc:
            info["error"] = str(exc)
            reward = 0.0

        state.cumulative_reward += reward
        state.reward_history.append(reward)
        state.step += 1

        # Check terminal conditions
        done = (
            state.step >= state.max_steps
            or (task == TaskName.CRISIS_NEGOTIATION and len(state.creditor_queue) == 0)
        )
        state.done = done

        info["step"] = state.step
        info["cumulative_reward"] = round(state.cumulative_reward, 4)
        info["average_reward"] = round(state.cumulative_reward / state.step, 4)

        obs = Observation(
            step=state.step,
            task_name=task,
            financial_profile=state.financial_profile,
            available_actions=_make_available_actions(state) if not done else [],
            context_message=_make_context(state) if not done else f"Episode complete. Final score: {round(state.cumulative_reward / state.step, 4)}",
            metrics=state.metrics,
        )

        return StepResponse(observation=obs, reward=reward, done=done, info=info)

    # ------------------------------------------------------------------
    # state() — return full internal state snapshot
    # ------------------------------------------------------------------
    def state(self) -> StateResponse:
        if self._state is None:
            raise RuntimeError("Call reset() first")
        return StateResponse(
            state=self._state,
            info={"version": "1.0.0", "environment": "DebtSolve AI"},
        )


# Module-level singleton
_env_instance: Optional[DebtSolveEnv] = None

def get_env() -> DebtSolveEnv:
    global _env_instance
    if _env_instance is None:
        _env_instance = DebtSolveEnv()
    return _env_instance