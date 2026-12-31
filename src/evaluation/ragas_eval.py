"""
RAGAS Evaluation Runner for Enterprise RAG Pipeline

Runs standardized evaluation using RAGAS metrics:
- Faithfulness: Is the answer grounded in retrieved context?
- Answer Relevancy: Does the answer address the question?
- Context Precision: Are the retrieved contexts relevant?
- Context Recall: Did retrieval find all needed contexts?
- Answer Correctness: Does the answer match ground truth?

Usage:
    python -m src.evaluation.ragas_eval --test-cases tests/evaluation/test_cases.json
"""

import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import structlog

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

logger = structlog.get_logger(__name__)


@dataclass
class EvalResult:
    """Result for a single test case."""
    test_id: str
    question: str
    ground_truth: str
    generated_answer: str
    retrieved_contexts: list[str]
    reasoning_type: str
    # RAGAS scores
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    answer_correctness: float | None = None
    # Metadata
    search_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    total_time_ms: float = 0.0
    error: str | None = None


@dataclass
class EvalReport:
    """Aggregate evaluation report."""
    timestamp: str
    total_cases: int
    successful_cases: int
    failed_cases: int
    # Aggregate RAGAS scores
    avg_faithfulness: float = 0.0
    avg_answer_relevancy: float = 0.0
    avg_context_precision: float = 0.0
    avg_context_recall: float = 0.0
    avg_answer_correctness: float = 0.0
    # Breakdown by reasoning type
    scores_by_type: dict = field(default_factory=dict)
    # Failure analysis
    failure_modes: list[dict] = field(default_factory=list)
    # Timing
    avg_search_time_ms: float = 0.0
    avg_generation_time_ms: float = 0.0
    avg_total_time_ms: float = 0.0
    # Config
    config: dict = field(default_factory=dict)
    # Individual results
    results: list[dict] = field(default_factory=list)


class RAGASEvaluator:
    """
    RAGAS-based evaluation runner for the RAG pipeline.

    Runs test cases through the full pipeline and computes
    standardized quality metrics.
    """

    def __init__(
        self,
        rag_pipeline=None,
        retriever=None,
        use_reranking: bool = False,
        reranker=None,
        llm_provider: str = "openai",
        llm_model: str = "gpt-4o-mini",
        top_k: int = 5,
        allow_heuristic: bool = False,
    ):
        self.use_reranking = use_reranking
        self.reranker = reranker
        self.top_k = top_k
        self.llm_provider = llm_provider
        self.llm_model = llm_model
        self.allow_heuristic = allow_heuristic

        # Initialize pipeline components if not provided
        if retriever is None:
            from retriever import HybridRetriever
            self.retriever = HybridRetriever()
        else:
            self.retriever = retriever

        if rag_pipeline is None:
            from llm_service import create_rag_service
            self.rag_service = create_rag_service(
                provider=llm_provider,
                model=llm_model,
            )
        else:
            self.rag_service = rag_pipeline

    def load_test_cases(self, path: str) -> list[dict]:
        """Load test cases from JSON file."""
        with open(path) as f:
            data = json.load(f)
        return data["test_cases"]

    def run_single(self, test_case: dict) -> EvalResult:
        """Run evaluation on a single test case."""
        start = time.time()
        question = test_case["question"]
        ground_truth = test_case["ground_truth"]

        try:
            # Stage 1: Retrieve
            search_start = time.time()
            from retriever import SearchMode
            search_response = self.retriever.search(
                query=question,
                top_k=self.top_k * 4 if self.use_reranking else self.top_k,
                mode=SearchMode.HYBRID,
            )
            search_time = (time.time() - search_start) * 1000

            # Extract contexts
            contexts = [r.text for r in search_response.results]
            sources = [
                {"text": r.text, "score": r.score, "metadata": r.metadata}
                for r in search_response.results
            ]

            # Stage 1.5: Rerank (if enabled), preserving original metadata and scores
            if self.use_reranking and self.reranker and contexts:
                if hasattr(self.reranker, "rerank_with_scores"):
                    reranked = self.reranker.rerank_with_scores(
                        query=question,
                        documents=contexts,
                        top_k=self.top_k,
                    )
                    sources = [
                        {
                            "text": sources[item.index]["text"],
                            "score": item.relevance_score,
                            "metadata": dict(sources[item.index]["metadata"]),
                        }
                        for item in reranked
                        if 0 <= item.index < len(sources)
                    ]
                    contexts = [s["text"] for s in sources]
                else:
                    rerank_result = self.reranker.rerank(
                        query=question,
                        documents=contexts,
                        top_k=self.top_k,
                    )
                    reordered = []
                    used_idx: set[int] = set()
                    for text in rerank_result:
                        for idx, src in enumerate(sources):
                            if idx not in used_idx and src["text"] == text:
                                used_idx.add(idx)
                                reordered.append(src)
                                break
                    sources = reordered
                    contexts = [s["text"] for s in sources]

            # Stage 2: Generate
            gen_start = time.time()
            llm_response = self.rag_service.generate(
                query=question,
                sources=sources,
                temperature=0.1,
                verify=False,
            )
            gen_time = (time.time() - gen_start) * 1000

            total_time = (time.time() - start) * 1000

            return EvalResult(
                test_id=test_case["id"],
                question=question,
                ground_truth=ground_truth,
                generated_answer=llm_response.answer,
                retrieved_contexts=contexts[:self.top_k],
                reasoning_type=test_case["reasoning_type"],
                search_time_ms=search_time,
                generation_time_ms=gen_time,
                total_time_ms=total_time,
            )

        except Exception as e:
            logger.error("Evaluation failed", test_id=test_case["id"], error=str(e))
            return EvalResult(
                test_id=test_case["id"],
                question=question,
                ground_truth=ground_truth,
                generated_answer="",
                retrieved_contexts=[],
                reasoning_type=test_case["reasoning_type"],
                error=str(e),
                total_time_ms=(time.time() - start) * 1000,
            )

    def compute_ragas_scores(self, results: list[EvalResult]) -> list[EvalResult]:
        """
        Compute RAGAS metrics for all results.

        Raises ImportError if ``ragas`` is not installed unless ``allow_heuristic=True``
        is explicitly set (avoids silently reporting word-overlap numbers as RAGAS).
        """
        try:
            return self._compute_ragas_native(results)
        except ImportError:
            if not self.allow_heuristic:
                raise ImportError(
                    "ragas is not installed. Install ragas for LLM-judged metrics, "
                    "run src.evaluation.ir_eval for deterministic retrieval metrics, "
                    "or pass allow_heuristic=True explicitly."
                )
            logger.warning("ragas library not installed, using explicit heuristic fallback")
            return self._compute_heuristic_scores(results)

    def _compute_ragas_native(self, results: list[EvalResult]) -> list[EvalResult]:
        """Compute scores using the ragas library."""
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_correctness,
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        # Build dataset for ragas
        data = {
            "question": [],
            "answer": [],
            "contexts": [],
            "ground_truth": [],
        }

        valid_indices = []
        for i, result in enumerate(results):
            if result.error:
                continue
            data["question"].append(result.question)
            data["answer"].append(result.generated_answer)
            data["contexts"].append(result.retrieved_contexts)
            data["ground_truth"].append(result.ground_truth)
            valid_indices.append(i)

        if not valid_indices:
            return results

        dataset = Dataset.from_dict(data)

        scores = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
                answer_correctness,
            ],
        )

        # Map scores back to results
        scores_df = scores.to_pandas()
        for j, idx in enumerate(valid_indices):
            if j < len(scores_df):
                row = scores_df.iloc[j]
                results[idx].faithfulness = float(row.get("faithfulness", 0))
                results[idx].answer_relevancy = float(row.get("answer_relevancy", 0))
                results[idx].context_precision = float(row.get("context_precision", 0))
                results[idx].context_recall = float(row.get("context_recall", 0))
                results[idx].answer_correctness = float(row.get("answer_correctness", 0))

        return results

    def _compute_heuristic_scores(self, results: list[EvalResult]) -> list[EvalResult]:
        """
        Fallback heuristic scoring when ragas is not available.

        Uses simple text overlap and keyword matching.
        Not a replacement for RAGAS — install ragas for real metrics.
        """
        for result in results:
            if result.error:
                continue

            answer_lower = result.generated_answer.lower()
            truth_lower = result.ground_truth.lower()
            contexts_lower = " ".join(result.retrieved_contexts).lower()

            # Faithfulness: how much of the answer is in the contexts
            answer_words = set(answer_lower.split())
            context_words = set(contexts_lower.split())
            if answer_words:
                result.faithfulness = len(answer_words & context_words) / len(answer_words)
            else:
                result.faithfulness = 0.0

            # Answer relevancy: overlap between answer and question
            question_words = set(result.question.lower().split()) - {"what", "how", "when", "where", "who", "is", "the", "a", "an", "are", "does", "do", "can", "at"}
            if question_words:
                result.answer_relevancy = len(answer_words & question_words) / len(question_words)
                result.answer_relevancy = min(1.0, result.answer_relevancy)
            else:
                result.answer_relevancy = 0.5

            # Context precision: are retrieved contexts relevant to the question
            if context_words:
                result.context_precision = len(context_words & question_words) / max(len(question_words), 1)
                result.context_precision = min(1.0, result.context_precision)
            else:
                result.context_precision = 0.0

            # Context recall: does the context contain the ground truth info
            truth_words = set(truth_lower.split()) - {"the", "a", "an", "is", "are", "was", "were"}
            if truth_words:
                result.context_recall = len(truth_words & context_words) / len(truth_words)
            else:
                result.context_recall = 0.0

            # Answer correctness: overlap between answer and ground truth
            if truth_words:
                result.answer_correctness = len(answer_words & truth_words) / len(truth_words)
                result.answer_correctness = min(1.0, result.answer_correctness)
            else:
                result.answer_correctness = 0.0

        return results

    def generate_report(self, results: list[EvalResult]) -> EvalReport:
        """Generate aggregate evaluation report."""
        successful = [r for r in results if not r.error]
        failed = [r for r in results if r.error]

        def safe_avg(values: list[float | None]) -> float:
            valid = [v for v in values if v is not None]
            return sum(valid) / len(valid) if valid else 0.0

        # Aggregate scores
        report = EvalReport(
            timestamp=datetime.utcnow().isoformat(),
            total_cases=len(results),
            successful_cases=len(successful),
            failed_cases=len(failed),
            avg_faithfulness=safe_avg([r.faithfulness for r in successful]),
            avg_answer_relevancy=safe_avg([r.answer_relevancy for r in successful]),
            avg_context_precision=safe_avg([r.context_precision for r in successful]),
            avg_context_recall=safe_avg([r.context_recall for r in successful]),
            avg_answer_correctness=safe_avg([r.answer_correctness for r in successful]),
            avg_search_time_ms=safe_avg([r.search_time_ms for r in successful]),
            avg_generation_time_ms=safe_avg([r.generation_time_ms for r in successful]),
            avg_total_time_ms=safe_avg([r.total_time_ms for r in successful]),
            config={
                "llm_provider": self.llm_provider,
                "llm_model": self.llm_model,
                "top_k": self.top_k,
                "use_reranking": self.use_reranking,
            },
        )

        # Breakdown by reasoning type
        types = set(r.reasoning_type for r in successful)
        for rtype in types:
            typed = [r for r in successful if r.reasoning_type == rtype]
            report.scores_by_type[rtype] = {
                "count": len(typed),
                "faithfulness": safe_avg([r.faithfulness for r in typed]),
                "answer_relevancy": safe_avg([r.answer_relevancy for r in typed]),
                "context_precision": safe_avg([r.context_precision for r in typed]),
                "context_recall": safe_avg([r.context_recall for r in typed]),
                "answer_correctness": safe_avg([r.answer_correctness for r in typed]),
            }

        # Failure analysis
        low_faith = [r for r in successful if r.faithfulness is not None and r.faithfulness < 0.5]
        low_recall = [r for r in successful if r.context_recall is not None and r.context_recall < 0.5]
        low_correct = [r for r in successful if r.answer_correctness is not None and r.answer_correctness < 0.5]

        if low_faith:
            report.failure_modes.append({
                "mode": "low_faithfulness",
                "count": len(low_faith),
                "description": "Answer contains claims not supported by retrieved context",
                "examples": [{"id": r.test_id, "question": r.question, "score": r.faithfulness} for r in low_faith[:3]],
            })

        if low_recall:
            report.failure_modes.append({
                "mode": "low_context_recall",
                "count": len(low_recall),
                "description": "Retriever failed to find relevant context for the question",
                "examples": [{"id": r.test_id, "question": r.question, "score": r.context_recall} for r in low_recall[:3]],
            })

        if low_correct:
            report.failure_modes.append({
                "mode": "low_answer_correctness",
                "count": len(low_correct),
                "description": "Generated answer does not match ground truth",
                "examples": [{"id": r.test_id, "question": r.question, "score": r.answer_correctness} for r in low_correct[:3]],
            })

        if failed:
            report.failure_modes.append({
                "mode": "pipeline_error",
                "count": len(failed),
                "description": "Pipeline threw an exception during evaluation",
                "examples": [{"id": r.test_id, "question": r.question, "error": r.error} for r in failed[:3]],
            })

        # Individual results
        report.results = [
            {
                "test_id": r.test_id,
                "question": r.question,
                "reasoning_type": r.reasoning_type,
                "faithfulness": r.faithfulness,
                "answer_relevancy": r.answer_relevancy,
                "context_precision": r.context_precision,
                "context_recall": r.context_recall,
                "answer_correctness": r.answer_correctness,
                "total_time_ms": r.total_time_ms,
                "error": r.error,
            }
            for r in results
        ]

        return report

    def run_evaluation(
        self,
        test_cases_path: str,
        output_path: str | None = None,
    ) -> EvalReport:
        """
        Run full evaluation pipeline.

        1. Load test cases
        2. Run each through RAG pipeline
        3. Compute RAGAS scores
        4. Generate report
        5. Save results
        """
        logger.info("Starting RAGAS evaluation", test_cases=test_cases_path)

        # Load
        test_cases = self.load_test_cases(test_cases_path)
        logger.info("Loaded test cases", count=len(test_cases))

        # Run
        results = []
        for i, tc in enumerate(test_cases):
            logger.info(f"Running test case {i+1}/{len(test_cases)}", test_id=tc["id"])
            result = self.run_single(tc)
            results.append(result)

        # Score
        results = self.compute_ragas_scores(results)

        # Report
        report = self.generate_report(results)

        # Save
        if output_path:
            report_dict = {
                "timestamp": report.timestamp,
                "total_cases": report.total_cases,
                "successful_cases": report.successful_cases,
                "failed_cases": report.failed_cases,
                "aggregate_scores": {
                    "faithfulness": report.avg_faithfulness,
                    "answer_relevancy": report.avg_answer_relevancy,
                    "context_precision": report.avg_context_precision,
                    "context_recall": report.avg_context_recall,
                    "answer_correctness": report.avg_answer_correctness,
                },
                "scores_by_type": report.scores_by_type,
                "failure_modes": report.failure_modes,
                "timing": {
                    "avg_search_time_ms": report.avg_search_time_ms,
                    "avg_generation_time_ms": report.avg_generation_time_ms,
                    "avg_total_time_ms": report.avg_total_time_ms,
                },
                "config": report.config,
                "results": report.results,
            }
            with open(output_path, "w") as f:
                json.dump(report_dict, f, indent=2)
            logger.info("Report saved", path=output_path)

        # Log summary
        logger.info(
            "Evaluation complete",
            total=report.total_cases,
            successful=report.successful_cases,
            faithfulness=f"{report.avg_faithfulness:.3f}",
            answer_relevancy=f"{report.avg_answer_relevancy:.3f}",
            context_precision=f"{report.avg_context_precision:.3f}",
            context_recall=f"{report.avg_context_recall:.3f}",
            answer_correctness=f"{report.avg_answer_correctness:.3f}",
        )

        return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run RAGAS evaluation")
    parser.add_argument(
        "--test-cases",
        default="tests/evaluation/test_cases.json",
        help="Path to test cases JSON",
    )
    parser.add_argument(
        "--output",
        default="tests/evaluation/results.json",
        help="Path to save results",
    )
    parser.add_argument(
        "--provider",
        default="openai",
        help="LLM provider (openai, ollama)",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="LLM model name",
    )
    parser.add_argument(
        "--allow-heuristic",
        action="store_true",
        help="Allow word-overlap fallback if ragas is not installed",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of retrieved contexts",
    )
    parser.add_argument(
        "--reranking",
        action="store_true",
        help="Enable reranking",
    )

    args = parser.parse_args()

    evaluator = RAGASEvaluator(
        llm_provider=args.provider,
        llm_model=args.model,
        top_k=args.top_k,
        use_reranking=args.reranking,
        allow_heuristic=args.allow_heuristic,
    )

    report = evaluator.run_evaluation(
        test_cases_path=args.test_cases,
        output_path=args.output,
    )

    print("\n" + "=" * 60)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total cases:        {report.total_cases}")
    print(f"Successful:         {report.successful_cases}")
    print(f"Failed:             {report.failed_cases}")
    print()
    print("Aggregate Scores:")
    print(f"  Faithfulness:       {report.avg_faithfulness:.3f}")
    print(f"  Answer Relevancy:   {report.avg_answer_relevancy:.3f}")
    print(f"  Context Precision:  {report.avg_context_precision:.3f}")
    print(f"  Context Recall:     {report.avg_context_recall:.3f}")
    print(f"  Answer Correctness: {report.avg_answer_correctness:.3f}")
    print()
    print("Scores by Reasoning Type:")
    for rtype, scores in report.scores_by_type.items():
        print(f"  {rtype} (n={scores['count']}):")
        print(f"    Faithfulness: {scores['faithfulness']:.3f}")
        print(f"    Correctness:  {scores['answer_correctness']:.3f}")
    print()
    if report.failure_modes:
        print("Failure Modes:")
        for mode in report.failure_modes:
            print(f"  {mode['mode']}: {mode['count']} cases")
            print(f"    {mode['description']}")
    print("=" * 60)
