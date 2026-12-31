"""
A/B Testing Framework for RAG Pipeline

Compares different pipeline configurations (e.g., with/without reranking)
using the RAGAS evaluation framework.

Usage:
    python -m src.evaluation.ab_test --test-cases tests/evaluation/test_cases.json
"""

import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime

import structlog

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evaluation.ragas_eval import EvalReport, RAGASEvaluator

logger = structlog.get_logger(__name__)


@dataclass
class ABTestResult:
    """Result of an A/B test between two configurations."""
    timestamp: str
    variant_a_name: str
    variant_b_name: str
    variant_a_report: dict
    variant_b_report: dict
    comparison: dict
    recommendation: str


class ABTester:
    """
    A/B testing framework for comparing RAG configurations.

    Runs the same test cases through two pipeline variants
    and produces a side-by-side comparison.
    """

    METRICS = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
    ]

    def __init__(self, test_cases_path: str):
        self.test_cases_path = test_cases_path

    def run_variant(
        self,
        name: str,
        use_reranking: bool = False,
        reranker=None,
        llm_provider: str = "openai",
        llm_model: str = "gpt-4o-mini",
        top_k: int = 5,
    ) -> EvalReport:
        """Run evaluation for a single variant."""
        logger.info(f"Running variant: {name}", reranking=use_reranking)

        evaluator = RAGASEvaluator(
            use_reranking=use_reranking,
            reranker=reranker,
            llm_provider=llm_provider,
            llm_model=llm_model,
            top_k=top_k,
        )

        return evaluator.run_evaluation(self.test_cases_path)

    def compare(
        self,
        report_a: EvalReport,
        report_b: EvalReport,
        name_a: str = "baseline",
        name_b: str = "variant",
        improvement_threshold: float = 0.10,
    ) -> ABTestResult:
        """
        Compare two evaluation reports.

        Args:
            report_a: Baseline report
            report_b: Variant report
            name_a: Name for variant A
            name_b: Name for variant B
            improvement_threshold: Minimum improvement to recommend variant B (10% default)
        """
        comparison = {}
        total_improvement = 0.0

        for metric in self.METRICS:
            a_score = getattr(report_a, f"avg_{metric}")
            b_score = getattr(report_b, f"avg_{metric}")
            delta = b_score - a_score
            pct_change = ((b_score - a_score) / a_score * 100) if a_score > 0 else 0.0

            comparison[metric] = {
                name_a: round(a_score, 4),
                name_b: round(b_score, 4),
                "delta": round(delta, 4),
                "improvement_pct": round(pct_change, 2),
                "winner": name_b if delta > 0 else name_a if delta < 0 else "tie",
            }
            total_improvement += pct_change

        # Timing comparison
        comparison["timing"] = {
            f"{name_a}_avg_ms": round(report_a.avg_total_time_ms, 1),
            f"{name_b}_avg_ms": round(report_b.avg_total_time_ms, 1),
            "latency_delta_ms": round(report_b.avg_total_time_ms - report_a.avg_total_time_ms, 1),
        }

        # By-type comparison
        comparison["by_type"] = {}
        all_types = set(report_a.scores_by_type.keys()) | set(report_b.scores_by_type.keys())
        for rtype in all_types:
            a_type = report_a.scores_by_type.get(rtype, {})
            b_type = report_b.scores_by_type.get(rtype, {})
            comparison["by_type"][rtype] = {
                f"{name_a}_correctness": a_type.get("answer_correctness", 0),
                f"{name_b}_correctness": b_type.get("answer_correctness", 0),
                "delta": round(
                    b_type.get("answer_correctness", 0) - a_type.get("answer_correctness", 0),
                    4,
                ),
            }

        # Recommendation
        avg_improvement = total_improvement / len(self.METRICS)
        if avg_improvement >= improvement_threshold * 100:
            recommendation = (
                f"ADOPT {name_b}: Average improvement of {avg_improvement:.1f}% "
                f"exceeds {improvement_threshold*100:.0f}% threshold."
            )
        elif avg_improvement > 0:
            recommendation = (
                f"MARGINAL: {name_b} shows {avg_improvement:.1f}% average improvement, "
                f"below {improvement_threshold*100:.0f}% threshold. "
                f"Consider cost/latency tradeoff before adopting."
            )
        else:
            recommendation = (
                f"REJECT {name_b}: No improvement over {name_a}. "
                f"Average change: {avg_improvement:.1f}%. Remove the variant."
            )

        return ABTestResult(
            timestamp=datetime.utcnow().isoformat(),
            variant_a_name=name_a,
            variant_b_name=name_b,
            variant_a_report={
                "scores": {m: round(getattr(report_a, f"avg_{m}"), 4) for m in self.METRICS},
                "total_cases": report_a.total_cases,
                "successful_cases": report_a.successful_cases,
            },
            variant_b_report={
                "scores": {m: round(getattr(report_b, f"avg_{m}"), 4) for m in self.METRICS},
                "total_cases": report_b.total_cases,
                "successful_cases": report_b.successful_cases,
            },
            comparison=comparison,
            recommendation=recommendation,
        )

    def run_ab_test(
        self,
        reranker=None,
        llm_provider: str = "openai",
        llm_model: str = "gpt-4o-mini",
        top_k: int = 5,
        output_path: str | None = None,
    ) -> ABTestResult:
        """
        Run a complete A/B test: baseline vs reranking.

        This is the main entry point for comparing configurations.
        """
        logger.info("Starting A/B test: baseline vs reranking")

        # Variant A: Baseline (no reranking)
        report_a = self.run_variant(
            name="baseline",
            use_reranking=False,
            llm_provider=llm_provider,
            llm_model=llm_model,
            top_k=top_k,
        )

        # Variant B: With reranking
        report_b = self.run_variant(
            name="with_reranking",
            use_reranking=True,
            reranker=reranker,
            llm_provider=llm_provider,
            llm_model=llm_model,
            top_k=top_k,
        )

        # Compare
        result = self.compare(report_a, report_b, "baseline", "with_reranking")

        # Save
        if output_path:
            output = {
                "timestamp": result.timestamp,
                "variant_a": result.variant_a_report,
                "variant_b": result.variant_b_report,
                "comparison": result.comparison,
                "recommendation": result.recommendation,
            }
            with open(output_path, "w") as f:
                json.dump(output, f, indent=2)
            logger.info("A/B test results saved", path=output_path)

        return result


def print_ab_results(result: ABTestResult):
    """Pretty-print A/B test results."""
    print("\n" + "=" * 70)
    print("A/B TEST RESULTS")
    print(f"  {result.variant_a_name} vs {result.variant_b_name}")
    print("=" * 70)

    print(f"\n{'Metric':<25} {'Baseline':>10} {'Variant':>10} {'Delta':>10} {'Change':>10}")
    print("-" * 70)

    for metric, data in result.comparison.items():
        if metric in ("timing", "by_type"):
            continue
        baseline = data[result.variant_a_name]
        variant = data[result.variant_b_name]
        delta = data["delta"]
        pct = data["improvement_pct"]
        arrow = "+" if pct > 0 else ""
        print(f"  {metric:<23} {baseline:>10.4f} {variant:>10.4f} {delta:>+10.4f} {arrow}{pct:>8.1f}%")

    timing = result.comparison.get("timing", {})
    if timing:
        print(f"\n  {'Avg Latency (ms)':<23} {timing.get(f'{result.variant_a_name}_avg_ms', 0):>10.1f} {timing.get(f'{result.variant_b_name}_avg_ms', 0):>10.1f} {timing.get('latency_delta_ms', 0):>+10.1f}")

    by_type = result.comparison.get("by_type", {})
    if by_type:
        print(f"\nBy Reasoning Type (Answer Correctness):")
        for rtype, data in by_type.items():
            a_val = data.get(f"{result.variant_a_name}_correctness", 0)
            b_val = data.get(f"{result.variant_b_name}_correctness", 0)
            delta = data.get("delta", 0)
            print(f"  {rtype:<23} {a_val:>10.4f} {b_val:>10.4f} {delta:>+10.4f}")

    print(f"\nRECOMMENDATION: {result.recommendation}")
    print("=" * 70)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run A/B test on RAG pipeline")
    parser.add_argument(
        "--test-cases",
        default="tests/evaluation/test_cases.json",
        help="Path to test cases JSON",
    )
    parser.add_argument(
        "--output",
        default="tests/evaluation/ab_results.json",
        help="Path to save results",
    )
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--reranker", default="local", choices=["local", "cohere", "jina"])
    parser.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()

    # Initialize reranker
    try:
        from reranker import create_reranker
        reranker = create_reranker(args.reranker)
    except Exception as e:
        logger.warning(f"Could not initialize reranker: {e}")
        reranker = None

    tester = ABTester(args.test_cases)
    result = tester.run_ab_test(
        reranker=reranker,
        llm_provider=args.provider,
        llm_model=args.model,
        top_k=args.top_k,
        output_path=args.output,
    )

    print_ab_results(result)
