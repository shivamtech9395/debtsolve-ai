"""
DebtSolve AI — Typed Models
All state, action, observation, and response types for OpenEnv compliance.
"""

from __future__ import annotations
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class TaskName(str, Enum):
    DEBT_PRIORITIZATION = "debt_prioritization"
    BUDGET_REALLOCATION = "budget_reallocation"
    CRISIS_NEGOTIATION  = "crisis_negotiation"


class DebtType(str, Enum):
    CREDIT_CARD  = "credit_card"
    PERSONAL_LOAN = "personal_loan"
    HOME_LOAN    = "home_loan"
    CAR_LOAN     = "car_loan"
    STUDENT_LOAN = "student_loan"
    EMI          = "emi"


class NegotiationOption(str, Enum):
    ACCEPT_SETTLEMENT  = "accept_settlement"
    REQUEST_DEFERRAL   = "request_deferral"
    BALANCE_TRANSFER   = "balance_transfer"
    MINIMUM_PAYMENT    = "minimum_payment"
    SKIP_CREDITOR      = "skip_creditor"


# ---------------------------------------------------------------------------
# Core domain models
# ---------------------------------------------------------------------------

class Debt(BaseModel):
    id: str                          = Field(..., description="Unique debt identifier")
    debt_type: DebtType
    principal: float                 = Field(..., ge=0, description="Outstanding principal in INR")
    interest_rate: float             = Field(..., ge=0, le=100, description="Annual interest rate %")
    minimum_payment: float           = Field(..., ge=0, description="Minimum monthly payment in INR")
    months_remaining: int            = Field(..., ge=0, description="Months until loan term ends")
    creditor_name: str
    is_overdue: bool                 = False
    overdue_penalty_rate: float      = 0.0   # additional % per month if overdue


class Expense(BaseModel):
    category: str
    amount: float = Field(..., ge=0)
    is_fixed: bool = True            # fixed = rent/EMI; variable = food/entertainment


class FinancialProfile(BaseModel):
    monthly_income: float            = Field(..., ge=0)
    debts: List[Debt]
    expenses: List[Expense]
    credit_score: int                = Field(..., ge=300, le=900)
    emergency_fund: float            = Field(0.0, ge=0)
    savings_goal: float              = Field(0.0, ge=0)


# ---------------------------------------------------------------------------
# Task-specific action models
# ---------------------------------------------------------------------------

class PrioritizationAction(BaseModel):
    """Action for Task 1: order debts by payment priority."""
    ordered_debt_ids: List[str]      = Field(..., min_length=1,
                                            description="Debt IDs ordered highest to lowest priority")
    reasoning: str                   = Field(..., min_length=10,
                                            description="Agent's explanation for this ordering")


class AllocationAction(BaseModel):
    """Action for Task 2: allocate extra monthly budget across debts."""
    allocations: Dict[str, float]    = Field(...,
                                            description="debt_id -> extra INR to pay this month")
    reasoning: str                   = Field(..., min_length=10)


class NegotiationAction(BaseModel):
    """Action for Task 3: respond to a creditor's offer."""
    creditor_id: str
    option: NegotiationOption
    counter_offer_amount: Optional[float] = Field(None, ge=0,
                                            description="Counter-offer INR if applicable")
    reasoning: str                   = Field(..., min_length=10)


# Union type for all actions
AgentAction = PrioritizationAction | AllocationAction | NegotiationAction


# ---------------------------------------------------------------------------
# Observation model (what the agent sees each step)
# ---------------------------------------------------------------------------

class Observation(BaseModel):
    step: int
    task_name: TaskName
    financial_profile: FinancialProfile
    available_actions: List[str]     = Field(..., description="Human-readable action descriptions")
    context_message: str             = Field(..., description="Narrative context for the agent")
    metrics: Dict[str, Any]          = Field(default_factory=dict,
                                            description="Running metrics: total_interest, credit_score, etc.")


# ---------------------------------------------------------------------------
# Environment state (internal — not exposed directly to agent)
# ---------------------------------------------------------------------------

class EnvState(BaseModel):
    task_name: TaskName
    step: int                        = 0
    max_steps: int                   = 8
    done: bool                       = False
    financial_profile: FinancialProfile
    cumulative_reward: float         = 0.0
    reward_history: List[float]      = Field(default_factory=list)
    action_history: List[Dict]       = Field(default_factory=list)
    metrics: Dict[str, Any]          = Field(default_factory=dict)
    # Task-3 specific
    creditor_queue: List[str]        = Field(default_factory=list)
    negotiation_results: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# API response models (OpenEnv spec)
# ---------------------------------------------------------------------------

class StepResponse(BaseModel):
    observation: Observation
    reward: float                    = Field(..., ge=0.0, le=1.0)
    done: bool
    info: Dict[str, Any]             = Field(default_factory=dict)


class ResetResponse(BaseModel):
    observation: Observation
    info: Dict[str, Any]             = Field(default_factory=dict)


class StateResponse(BaseModel):
    state: EnvState
    info: Dict[str, Any]             = Field(default_factory=dict)


class TaskInfo(BaseModel):
    task_name: TaskName
    description: str
    difficulty: str
    max_steps: int
    action_space: str
    observation_space: str
    reward_range: str                = "0.0 to 1.0"


class HealthResponse(BaseModel):
    status: str                      = "ok"
    environment: str                 = "DebtSolve AI"
    version: str                     = "1.0.0"
    tasks: List[str]                 = Field(default_factory=list)