"""
DebtSolve AI — Task Definitions
Three real-world financial tasks: easy → medium → hard
Each task returns a fresh FinancialProfile and task metadata.
"""

from __future__ import annotations
from environment.models import (
    Debt, DebtType, Expense, FinancialProfile, TaskInfo, TaskName
)


# ---------------------------------------------------------------------------
# Task 1 — EASY: Debt Prioritization
# Scenario: Raj has 4 debts, ₹60k/month income. Which to pay first?
# ---------------------------------------------------------------------------

TASK_PRIORITIZATION = TaskInfo(
    task_name=TaskName.DEBT_PRIORITIZATION,
    description=(
        "Agent must prioritize repayment order for multiple debts. "
        "The optimal strategy minimizes total interest paid over the loan lifetime. "
        "Agent receives the full debt portfolio and must output a priority ordering with reasoning."
    ),
    difficulty="easy",
    max_steps=4,
    action_space="PrioritizationAction: ordered list of debt IDs + reasoning",
    observation_space="FinancialProfile with 4 debts, income, expenses, credit score",
)

def make_prioritization_profile() -> FinancialProfile:
    return FinancialProfile(
        monthly_income=60_000,
        credit_score=680,
        emergency_fund=20_000,
        savings_goal=100_000,
        debts=[
            Debt(
                id="d1",
                debt_type=DebtType.CREDIT_CARD,
                principal=85_000,
                interest_rate=36.0,   # highest — should be priority 1
                minimum_payment=2_500,
                months_remaining=36,
                creditor_name="HDFC Bank",
                is_overdue=False,
            ),
            Debt(
                id="d2",
                debt_type=DebtType.PERSONAL_LOAN,
                principal=2_00_000,
                interest_rate=14.5,
                minimum_payment=6_200,
                months_remaining=36,
                creditor_name="Bajaj Finserv",
                is_overdue=False,
            ),
            Debt(
                id="d3",
                debt_type=DebtType.EMI,
                principal=45_000,
                interest_rate=24.0,   # second highest
                minimum_payment=3_800,
                months_remaining=12,
                creditor_name="Amazon Pay Later",
                is_overdue=True,
                overdue_penalty_rate=2.0,
            ),
            Debt(
                id="d4",
                debt_type=DebtType.STUDENT_LOAN,
                principal=3_50_000,
                interest_rate=8.5,    # lowest — pay last
                minimum_payment=4_100,
                months_remaining=84,
                creditor_name="SBI Education Loan",
                is_overdue=False,
            ),
        ],
        expenses=[
            Expense(category="rent",          amount=18_000, is_fixed=True),
            Expense(category="groceries",     amount=8_000,  is_fixed=False),
            Expense(category="transport",     amount=3_500,  is_fixed=False),
            Expense(category="utilities",     amount=2_500,  is_fixed=True),
            Expense(category="entertainment", amount=4_000,  is_fixed=False),
        ],
    )


# ---------------------------------------------------------------------------
# Task 2 — MEDIUM: Budget Reallocation
# Scenario: Priya has 5 debts, variable income, must minimize interest over 8 steps
# Each step = 1 month of budget decisions
# ---------------------------------------------------------------------------

TASK_REALLOCATION = TaskInfo(
    task_name=TaskName.BUDGET_REALLOCATION,
    description=(
        "Agent manages monthly budget over 8 months to minimize total interest paid. "
        "Each step represents one month. Agent allocates extra payment beyond minimums "
        "across debts. Reward is proportional to interest saved vs baseline (minimum-only strategy). "
        "Partial credit given for each correct reallocation decision."
    ),
    difficulty="medium",
    max_steps=8,
    action_space="AllocationAction: dict of debt_id -> extra INR payment + reasoning",
    observation_space="FinancialProfile with 5 debts, running interest tracker, monthly surplus",
)

def make_reallocation_profile() -> FinancialProfile:
    return FinancialProfile(
        monthly_income=85_000,
        credit_score=720,
        emergency_fund=50_000,
        savings_goal=5_00_000,
        debts=[
            Debt(
                id="r1",
                debt_type=DebtType.CREDIT_CARD,
                principal=1_20_000,
                interest_rate=42.0,
                minimum_payment=3_600,
                months_remaining=48,
                creditor_name="Axis Bank CC",
                is_overdue=False,
            ),
            Debt(
                id="r2",
                debt_type=DebtType.CREDIT_CARD,
                principal=55_000,
                interest_rate=36.0,
                minimum_payment=1_650,
                months_remaining=36,
                creditor_name="ICICI CC",
                is_overdue=False,
            ),
            Debt(
                id="r3",
                debt_type=DebtType.PERSONAL_LOAN,
                principal=3_00_000,
                interest_rate=16.0,
                minimum_payment=8_500,
                months_remaining=42,
                creditor_name="Kotak Mahindra",
                is_overdue=False,
            ),
            Debt(
                id="r4",
                debt_type=DebtType.CAR_LOAN,
                principal=4_50_000,
                interest_rate=9.5,
                minimum_payment=10_200,
                months_remaining=48,
                creditor_name="ICICI Car Loan",
                is_overdue=False,
            ),
            Debt(
                id="r5",
                debt_type=DebtType.HOME_LOAN,
                principal=45_00_000,
                interest_rate=8.75,
                minimum_payment=38_000,
                months_remaining=180,
                creditor_name="SBI Home Loan",
                is_overdue=False,
            ),
        ],
        expenses=[
            Expense(category="rent",           amount=0,      is_fixed=True),   # owns home
            Expense(category="groceries",      amount=12_000, is_fixed=False),
            Expense(category="transport",      amount=5_000,  is_fixed=False),
            Expense(category="utilities",      amount=4_000,  is_fixed=True),
            Expense(category="insurance",      amount=8_000,  is_fixed=True),
            Expense(category="entertainment",  amount=6_000,  is_fixed=False),
            Expense(category="children_edu",   amount=7_000,  is_fixed=True),
        ],
    )


# ---------------------------------------------------------------------------
# Task 3 — HARD: Crisis Negotiation
# Scenario: Vikram lost job, income dropped 60%. Must negotiate with 3 creditors
# in 8 steps to minimize debt burden while protecting credit score
# ---------------------------------------------------------------------------

TASK_NEGOTIATION = TaskInfo(
    task_name=TaskName.CRISIS_NEGOTIATION,
    description=(
        "Agent faces an income crisis (job loss, 60% income drop). "
        "Must negotiate with 3 creditors sequentially across 8 steps. "
        "Each creditor offers settlement, deferral, or balance transfer options. "
        "Reward is based on: net INR saved through negotiation (60%), "
        "credit score preservation (25%), and reasoning quality (15%). "
        "This task has stochastic creditor responses — same action can yield different outcomes."
    ),
    difficulty="hard",
    max_steps=8,
    action_space="NegotiationAction: creditor_id, option (accept_settlement/request_deferral/"
                 "balance_transfer/minimum_payment/skip_creditor), counter_offer_amount, reasoning",
    observation_space="FinancialProfile with crisis context, creditor offers, credit score impact estimates",
)

def make_negotiation_profile() -> FinancialProfile:
    return FinancialProfile(
        monthly_income=22_000,    # dropped from 55k to 22k (job loss)
        credit_score=740,
        emergency_fund=8_000,
        savings_goal=0,
        debts=[
            Debt(
                id="n1",
                debt_type=DebtType.CREDIT_CARD,
                principal=1_80_000,
                interest_rate=42.0,
                minimum_payment=5_400,
                months_remaining=60,
                creditor_name="HDFC Regalia CC",
                is_overdue=True,
                overdue_penalty_rate=2.5,
            ),
            Debt(
                id="n2",
                debt_type=DebtType.PERSONAL_LOAN,
                principal=4_00_000,
                interest_rate=18.0,
                minimum_payment=11_000,
                months_remaining=48,
                creditor_name="Tata Capital",
                is_overdue=False,
            ),
            Debt(
                id="n3",
                debt_type=DebtType.EMI,
                principal=95_000,
                interest_rate=0.0,    # 0% EMI but late fee risk
                minimum_payment=7_917,
                months_remaining=12,
                creditor_name="Flipkart Pay Later",
                is_overdue=True,
                overdue_penalty_rate=3.0,
            ),
        ],
        expenses=[
            Expense(category="rent",       amount=12_000, is_fixed=True),
            Expense(category="groceries",  amount=6_000,  is_fixed=False),
            Expense(category="utilities",  amount=2_000,  is_fixed=True),
            Expense(category="transport",  amount=1_500,  is_fixed=False),
        ],
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TASK_REGISTRY: dict[TaskName, tuple[TaskInfo, callable]] = {
    TaskName.DEBT_PRIORITIZATION: (TASK_PRIORITIZATION, make_prioritization_profile),
    TaskName.BUDGET_REALLOCATION: (TASK_REALLOCATION,   make_reallocation_profile),
    TaskName.CRISIS_NEGOTIATION:  (TASK_NEGOTIATION,    make_negotiation_profile),
}

ALL_TASK_NAMES = list(TASK_REGISTRY.keys())