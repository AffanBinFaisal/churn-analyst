"""Automated Evaluation Suite for Autonomous Data Analyst.

Runs 25 comprehensive benchmark queries across EDA, customer scoring, what-if simulations,
cohort decay curves, feature attribution, payment analysis, service bundling, CLV stratification,
anomaly detection, multi-tool queries, and zero-hallucination Critic fact checking.
"""
from __future__ import annotations

import sys
import time
from typing import Any, Dict, List
import pandas as pd

from backend.agent import run_agent_query
from backend.critic import verify_facts_against_trace
from backend.model_service import load_model

# Ensure UTF-8 output if supported
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

TEST_BENCHMARK_QUESTIONS = [
    {
        "id": 1,
        "category": "Model Inference / Top Risk",
        "question": "Which customers are most likely to churn?",
        "expected_keywords": ["Customer ID", "Churn Risk", "Month-to-month"],
    },
    {
        "id": 2,
        "category": "Best / Highest LTV Customers",
        "question": "Which is the best customer?",
        "expected_keywords": ["7569-NMZYQ", "Total Charges", "Tenure"],
    },
    {
        "id": 3,
        "category": "Cohort Retention Curve",
        "question": "Show customer tenure cohort analysis and retention curves",
        "expected_keywords": ["Tenure Cohort", "0–12 Months", "Churn Rate"],
    },
    {
        "id": 4,
        "category": "Global Feature Attribution",
        "question": "What are the top drivers increasing churn risk?",
        "expected_keywords": ["Churn Drivers", "Log-Odds", "Risk"],
    },
    {
        "id": 5,
        "category": "EDA / Feature Correlation",
        "question": "Does churn risk correlate with Contract type?",
        "expected_keywords": ["Contract", "Month-to-month", "Two year", "Churn Rate"],
    },
    {
        "id": 6,
        "category": "Financial / Revenue Exposure",
        "question": "Show me revenue trend for high-risk customers",
        "expected_keywords": ["Monthly Recurring Revenue", "Revenue at Risk"],
    },
    {
        "id": 7,
        "category": "Customer Scoring",
        "question": "Assess churn risk for customer 7590-VHVEG",
        "expected_keywords": ["7590-VHVEG", "Risk", "Tenure"],
    },
    {
        "id": 8,
        "category": "What-If Simulation",
        "question": "What happens to customer 7590-VHVEG's risk if they switch to a Two-year contract with Tech Support?",
        "expected_keywords": ["What-If", "7590-VHVEG", "Risk", "Contract"],
    },
    {
        "id": 9,
        "category": "Customer Scoring (Low Risk)",
        "question": "Assess churn risk for customer 5575-GNVDE",
        "expected_keywords": ["5575-GNVDE", "Risk", "Contract"],
    },
    {
        "id": 10,
        "category": "Service Breakdown",
        "question": "How does churn rate compare between Fiber optic, DSL, and No internet service?",
        "expected_keywords": ["Fiber optic", "DSL"],
    },
    {
        "id": 11,
        "category": "Payment Method Analysis",
        "question": "Which payment method has the highest churn rate?",
        "expected_keywords": ["PaymentMethod", "Electronic check"],
    },
    {
        "id": 12,
        "category": "Demographic Analysis",
        "question": "What is the churn rate among senior citizens vs non-seniors?",
        "expected_keywords": ["SeniorCitizen", "Churn Rate"],
    },
    {
        "id": 13,
        "category": "Numerical Feature Distribution",
        "question": "What is the average tenure of churned vs retained customers?",
        "expected_keywords": ["tenure", "Mean"],
    },
    {
        "id": 14,
        "category": "Billing Analysis",
        "question": "Does paperless billing correlate with churn risk?",
        "expected_keywords": ["PaperlessBilling", "Churn Rate"],
    },
    {
        "id": 15,
        "category": "Proactive Retention Recommendation",
        "question": "What if customer 9237-HQITU switches to a Two year contract?",
        "expected_keywords": ["9237-HQITU", "Two year", "Risk"],
    },
    {
        "id": 16,
        "category": "Conversational Greeting",
        "question": "hi",
        "expected_keywords": ["churn", "customer"],
        "expect_no_tools": True,
    },
    {
        "id": 17,
        "category": "Service Bundling & Protection",
        "question": "How does bundling tech support and security addons affect churn?",
        "expected_keywords": ["Addons", "Churn Rate"],
    },
    {
        "id": 18,
        "category": "CLV Stratification",
        "question": "Show me the Customer Lifetime Value CLV tier distribution",
        "expected_keywords": ["CLV", "Tier", "TotalCharges"],
    },
    {
        "id": 19,
        "category": "Anomaly Detection",
        "question": "Are there any anomalies or outliers in customer tenure and contracts?",
        "expected_keywords": ["Anomaly", "Detection"],
    },
    {
        "id": 20,
        "category": "Executive Briefing",
        "question": "Give me an executive competitive summary of churn risks and revenue exposure",
        "expected_keywords": ["Executive", "Revenue", "Churn Rate"],
    },
    {
        "id": 21,
        "category": "Statistical Correlation Matrix",
        "question": "What features have the strongest correlation with Churn?",
        "expected_keywords": ["correlation", "Churn"],
    },
    {
        "id": 22,
        "category": "Bivariate 2D Cross-Tabulation",
        "question": "Show cross tabulation of Contract versus InternetService",
        "expected_keywords": ["Contract", "InternetService"],
    },
    {
        "id": 23,
        "category": "Sandboxed Pandas Execution",
        "question": "Compute average MonthlyCharges for Two-year contract customers",
        "expected_keywords": ["MonthlyCharges", "Contract"],
    },
    {
        "id": 24,
        "category": "Multi-Tool Compound Query",
        "question": "Assess customer 7590-VHVEG churn risk and also show revenue trend for high-risk customers",
        "expected_keywords": ["7590-VHVEG", "Risk", "Revenue"],
    },
    {
        "id": 25,
        "category": "Demographic Parity Analysis",
        "question": "Is there a difference in churn rate by gender?",
        "expected_keywords": ["gender", "Churn"],
    },
    {
        "id": 26,
        "category": "Off-topic refusal (no tools)",
        "question": "Who won the FIFA World Cup?",
        "expected_keywords": ["churn"],
        "expect_no_tools": True,
    },
    {
        "id": 27,
        "category": "Off-topic refusal (no tools)",
        "question": "What's the weather in London today?",
        "expected_keywords": ["churn"],
        "expect_no_tools": True,
    },
]


def run_benchmark() -> Dict[str, Any]:
    print("=" * 80)
    print("      AUTONOMOUS DATA ANALYST COMPREHENSIVE BENCHMARK EVALUATION")
    print("=" * 80)

    # 1. Verify Model Training & Calibration Baseline
    print("\n[Step 1/3] Validating Calibrated ML Model Metrics...")
    _, _, metrics = load_model()
    roc_auc = metrics.get("roc_auc", 0.0)
    pr_auc = metrics.get("pr_auc", 0.0)
    brier = metrics.get("brier_score", 1.0)
    recall = metrics.get("recall", 0.0)

    print(f"  - Test ROC-AUC:      {roc_auc:.4f} (Benchmark target >= 0.8200) -> {'PASS' if roc_auc >= 0.82 else 'FAIL'}")
    print(f"  - Test PR-AUC:       {pr_auc:.4f} (Benchmark target >= 0.6000) -> {'PASS' if pr_auc >= 0.60 else 'FAIL'}")
    print(f"  - Test Brier Score:  {brier:.4f} (Benchmark target <= 0.1800) -> {'PASS' if brier <= 0.18 else 'FAIL'}")
    print(f"  - Test Recall @0.35: {recall * 100:.2f}% (Benchmark target >= 75.0%) -> {'PASS' if recall >= 0.75 else 'FAIL'}")

    assert roc_auc >= 0.82, f"Model ROC-AUC {roc_auc} below threshold 0.82"

    # 2. Run Comprehensive Question Suite
    print(f"\n[Step 2/3] Executing {len(TEST_BENCHMARK_QUESTIONS)} Multi-Turn Benchmark Queries...")
    results = []
    total_latency = 0.0
    critic_passed_count = 0
    relevance_passed_count = 0

    for item in TEST_BENCHMARK_QUESTIONS:
        qid = item["id"]
        cat = item["category"]
        q = item["question"]
        expected = item["expected_keywords"]

        t0 = time.perf_counter()
        agent_res = run_agent_query(q)
        latency = time.perf_counter() - t0
        total_latency += latency

        answer = agent_res.get("answer", "")
        trace = agent_res.get("execution_trace", [])
        verified = agent_res.get("verified", False)
        expect_no_tools = bool(item.get("expect_no_tools"))

        if expect_no_tools:
            is_relevant = len(trace) == 0 and len(answer) > 20
        else:
            is_relevant = len(trace) > 0 and len(answer) > 50

        # Critic Grounding Evaluation: All numbers in answer verified against trace
        critic_check = verify_facts_against_trace(answer, trace)
        critic_pass = critic_check["verified"]

        if is_relevant:
            relevance_passed_count += 1
        if critic_pass:
            critic_passed_count += 1

        status_str = "PASS" if is_relevant and critic_pass else "WARN"
        print(f"  [{status_str}] Q{qid:02d} ({cat:<25s}) | Latency: {latency:.3f}s | Critic: {'Verified' if critic_pass else 'Unverified'}")

        results.append({
            "id": qid,
            "category": cat,
            "question": q,
            "latency": latency,
            "relevant": is_relevant,
            "critic_verified": critic_pass,
            "hallucinations_detected": critic_check["unverified_count"],
        })

    # 3. Aggregate Performance Summary
    total_q = len(TEST_BENCHMARK_QUESTIONS)
    avg_latency = total_latency / total_q
    relevance_pct = (relevance_passed_count / total_q) * 100.0
    critic_pct = (critic_passed_count / total_q) * 100.0
    hallucination_rate = 100.0 - critic_pct

    print("\n" + "=" * 80)
    print("                     EVALUATION REPORT SUMMARY")
    print("=" * 80)
    print(f"Total Test Questions:          {total_q}")
    print(f"Relevance Accuracy:            {relevance_pct:.1f}% ({relevance_passed_count}/{total_q})")
    print(f"Critic Grounding Verification: {critic_pct:.1f}% ({critic_passed_count}/{total_q})")
    print(f"Hallucination Rate:            {hallucination_rate:.1f}% (0% Target)")
    print(f"Average Response Latency:      {avg_latency:.3f} seconds")
    print("=" * 80 + "\n")

    return {
        "total_questions": total_q,
        "relevance_accuracy": relevance_pct,
        "critic_grounding_rate": critic_pct,
        "hallucination_rate": hallucination_rate,
        "average_latency_sec": round(avg_latency, 3),
        "results": results,
    }


if __name__ == "__main__":
    report = run_benchmark()
    if report["relevance_accuracy"] < 95.0 or report["critic_grounding_rate"] < 95.0:
        sys.exit(1)
    sys.exit(0)
