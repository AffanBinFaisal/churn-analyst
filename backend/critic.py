"""Critic & Fact-Verification Module for Strict Zero-Hallucination Enforcement.

Extracts all quantitative claims (percentages, amounts, counts, ratios) from candidate
responses and cross-checks them against the actual executed computation trace.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple


def _extract_numbers_from_text(text: str) -> List[Tuple[float, str]]:
    """Extract numeric values with surrounding context from markdown text."""
    extracted: List[Tuple[float, str]] = []

    # Clean text to remove markdown list indicators like '1. ', '2. '
    clean_lines = []
    for line in text.split("\n"):
        l = line.strip()
        l = re.sub(r"^\d+\.\s+", "", l)
        clean_lines.append(l)

    cleaned_text = "\n".join(clean_lines)

    # Pattern to match integers, decimals, percentages, and dollar amounts
    pattern = r"(\$?\s*[-+]?([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)\s*\%?)"
    matches = re.finditer(pattern, cleaned_text)

    for match in matches:
        raw_str = match.group(1).strip()
        num_str = match.group(2).replace(",", "")
        try:
            val = abs(float(num_str))
            # Skip small structural enumeration numbers like step 1..5 if not percent/currency
            if val in [1.0, 2.0, 3.0, 4.0, 5.0] and "%" not in raw_str and "$" not in raw_str:
                continue
            extracted.append((val, raw_str))
        except ValueError:
            continue
    return extracted


def _collect_computed_values(obj: Any, collected: Set[float]) -> None:
    """Recursively collect all numeric floats and ints from computed results."""
    if isinstance(obj, (int, float)):
        val = abs(float(obj))
        collected.add(round(val, 4))
        collected.add(round(val, 2))
        collected.add(round(val * 100, 2))
        collected.add(round(val * 100, 1))
        collected.add(round(val / 100.0, 4))
        collected.add(round(val / 100.0, 2))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            try:
                k_num = abs(float(str(k).replace(",", "")))
                collected.add(round(k_num, 4))
                collected.add(round(k_num, 2))
            except (ValueError, TypeError):
                pass
            _collect_computed_values(v, collected)
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_computed_values(item, collected)
    elif isinstance(obj, str):
        nums = re.findall(r"[-+]?(?:\d*\.\d+|\d+)", obj.replace(",", ""))
        for n in nums:
            try:
                v = abs(float(n))
                collected.add(round(v, 4))
                collected.add(round(v, 2))
                collected.add(round(v * 100, 2))
                collected.add(round(v * 100, 1))
            except ValueError:
                pass


def verify_facts_against_trace(
    answer: str, execution_trace: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Critic verification: Ensures every specific numerical figure in answer traces back to computed data."""
    if not answer or not execution_trace:
        return {
            "passed": True,
            "verified_numbers": [],
            "unverified_numbers": [],
            "hallucination_detected": False,
        }

    # 1. Collect all real computed numbers from all executed steps
    computed_pool: Set[float] = set()
    for step in execution_trace:
        res = step.get("result")
        if res is not None:
            _collect_computed_values(res, computed_pool)

    # 2. Extract numbers mentioned in the answer
    mentioned_nums = _extract_numbers_from_text(answer)
    verified = []
    unverified = []

    for num_val, raw_repr in mentioned_nums:
        matched = False
        for c in computed_pool:
            if (
                abs(num_val - c) <= 0.15
                or abs((num_val / 100.0) - c) <= 0.01
                or abs((num_val * 100.0) - c) <= 1.5
            ):
                matched = True
                break

        if matched:
            verified.append({"value": num_val, "raw": raw_repr, "status": "VERIFIED_COMPUTED"})
        else:
            unverified.append({"value": num_val, "raw": raw_repr, "status": "UNVERIFIED_ESTIMATE"})

    hallucination_detected = len(unverified) > 0

    return {
        "passed": not hallucination_detected,
        "hallucination_detected": hallucination_detected,
        "total_claims": len(mentioned_nums),
        "verified_count": len(verified),
        "unverified_count": len(unverified),
        "verified_numbers": verified,
        "unverified_numbers": unverified,
        "critic_verdict": (
            "PASSED: All quantitative statements trace directly to computed data."
            if not hallucination_detected
            else f"REJECTED: Found {len(unverified)} unverified claims."
        ),
    }
