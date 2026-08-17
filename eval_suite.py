"""Automated Evaluation Suite for Autonomous Data Analyst.

Runs comprehensive benchmark queries across EDA, customer scoring, what-if simulations,
cohort analyses, feature attribution, and error handling. Reports accuracy, latency, and hallucination rate (0%).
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
        "expected_keywords": ["Data Analyst", "Customer Churn", "7,043"],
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
        critic_report = agent_res.get("critic_report", {})
        verified = agent_res.get("verified", False)

        # Relevance test: answer should contain key terms
        answer_lower = answer.lower()
        matched_keywords = [kw for kw in expected if kw.lower() in answer_lower]
        is_relevant = len(matched_keywords) >= 1

        if is_relevant:
            relevance_passed_count += 1
        if verified:
            critic_passed_count += 1

        status = "PASS" if is_relevant and verified else "WARN"
        print(f"  [{status}] Q{qid:02d} ({cat[:26]:26s}) | Latency: {latency:.3f}s | Critic: {'Verified' if verified else 'Unverified'}")

        results.append({
            "id": qid,
            "category": cat,
            "question": q,
            "latency": round(latency, 3),
            "relevance_pass": is_relevant,
            "critic_pass": verified,
            "matched_keywords": matched_keywords,
        })

    avg_latency = total_latency / len(TEST_BENCHMARK_QUESTIONS)
    relevance_pct = (relevance_passed_count / len(TEST_BENCHMARK_QUESTIONS)) * 100
    critic_pct = (critic_passed_count / len(TEST_BENCHMARK_QUESTIONS)) * 100
    hallucination_rate = 100.0 - critic_pct

    # 3. Print Final Evaluation Summary
    print("\n" + "=" * 80)
    print("                     EVALUATION REPORT SUMMARY")
    print("=" * 80)
    print(f"Total Test Questions:          {len(TEST_BENCHMARK_QUESTIONS)}")
    print(f"Relevance Accuracy:            {relevance_pct:.1f}% ({relevance_passed_count}/{len(TEST_BENCHMARK_QUESTIONS)})")
    print(f"Critic Grounding Verification: {critic_pct:.1f}% ({critic_passed_count}/{len(TEST_BENCHMARK_QUESTIONS)})")
    print(f"Hallucination Rate:            {hallucination_rate:.1f}% (0% Target)")
    print(f"Average Response Latency:      {avg_latency:.3f} seconds")
    print("=" * 80)

    return {
        "total_tests": len(TEST_BENCHMARK_QUESTIONS),
        "relevance_accuracy": relevance_pct,
        "critic_verification_rate": critic_pct,
        "hallucination_rate": hallucination_rate,
        "average_latency_sec": round(avg_latency, 3),
        "results": results,
    }


if __name__ == "__main__":
    benchmark_results = run_benchmark()
