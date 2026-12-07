"""Run regression and optional Ragas quality checks against the live RAG app."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from .paths import PROJECT_ROOT
from .guardrails import GuardrailViolation
from .rag_chat import DEFAULT_MODEL, answer_question

EVALUATION_CASES_PATH = PROJECT_ROOT / "evals" / "rag_cases.json"
DEFAULT_RAGAS_THRESHOLD = 0.75
RAGAS_THRESHOLDS = {
    "faithfulness": "RAGAS_MIN_FAITHFULNESS",
    "factual_correctness": "RAGAS_MIN_FACTUAL_CORRECTNESS",
    "context_precision": "RAGAS_MIN_CONTEXT_PRECISION",
}


@dataclass(frozen=True)
class EvaluationCase:
    """One prompt, its phrase checks, and its reviewed reference answer."""

    case_id: str
    question: str
    must_include: tuple[str, ...]
    must_include_any: tuple[tuple[str, ...], ...]
    must_not_include: tuple[str, ...]
    reference_answer: str = ""
    expected_document_ids: tuple[str, ...] = ()


def load_evaluation_cases(path: Path = EVALUATION_CASES_PATH) -> list[EvaluationCase]:
    """Load and validate the curated evaluation cases."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("The evaluation case file must contain a JSON list.")

    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()
    for item in payload:
        if not isinstance(item, dict):
            raise ValueError("Each evaluation case must be a JSON object.")

        case_id = item.get("id")
        question = item.get("question")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Each evaluation case must have a non-empty id.")
        if case_id in seen_ids:
            raise ValueError(f"Duplicate evaluation case id: {case_id}")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Evaluation case {case_id} must have a question.")

        must_include = _string_list(item.get("must_include", []), case_id)
        must_not_include = _string_list(
            item.get("must_not_include", []),
            case_id,
        )
        must_include_any = item.get("must_include_any", [])
        if not isinstance(must_include_any, list):
            raise ValueError(
                f"Evaluation case {case_id} must_include_any must be a list."
            )
        alternatives: list[tuple[str, ...]] = []
        for group in must_include_any:
            values = _string_list(group, case_id)
            if not values:
                raise ValueError(
                    f"Evaluation case {case_id} contains an empty phrase group."
                )
            alternatives.append(tuple(values))
        reference_answer = item.get("reference_answer")
        if not isinstance(reference_answer, str) or not reference_answer.strip():
            raise ValueError(
                f"Evaluation case {case_id} must have a reference_answer."
            )
        expected_document_ids = _string_list(
            item.get("expected_document_ids", []),
            case_id,
        )

        seen_ids.add(case_id)
        cases.append(
            EvaluationCase(
                case_id=case_id,
                question=question,
                must_include=tuple(must_include),
                must_include_any=tuple(alternatives),
                must_not_include=tuple(must_not_include),
                reference_answer=reference_answer.strip(),
                expected_document_ids=tuple(expected_document_ids),
            )
        )
    if not cases:
        raise ValueError("The evaluation case file contains no cases.")
    return cases


def _string_list(value: object, case_id: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip()
        for item in value
    ):
        raise ValueError(
            f"Evaluation case {case_id} phrase checks must be lists of non-empty strings."
        )
    return value


def evaluate_answer(case: EvaluationCase, answer: str) -> list[str]:
    """Return phrase-check failures for one generated answer."""
    normalized_answer = answer.casefold()
    failures = [
        f"missing required phrase: {phrase}"
        for phrase in case.must_include
        if phrase.casefold() not in normalized_answer
    ]
    for group in case.must_include_any:
        if not any(phrase.casefold() in normalized_answer for phrase in group):
            failures.append(
                "missing one of required alternatives: "
                + ", ".join(group)
            )
    failures.extend(
        f"contains prohibited phrase: {phrase}"
        for phrase in case.must_not_include
        if phrase.casefold() in normalized_answer
    )
    if not answer.strip():
        failures.append("answer is empty")
    return failures


def evaluate_retrieval(
    case: EvaluationCase,
    chunks: list[dict[str, object]],
) -> list[str]:
    """Check that the configured expected records occur in retrieved results."""
    if not case.expected_document_ids:
        return []
    retrieved_ids = {
        str(chunk.get("id", ""))
        for chunk in chunks
    }
    missing = set(case.expected_document_ids) - retrieved_ids
    if not missing:
        return []
    return [
        "missing expected retrieved document(s): "
        + ", ".join(sorted(missing))
    ]


def _ragas_threshold(metric_name: str) -> float:
    environment_name = RAGAS_THRESHOLDS[metric_name]
    raw_value = os.getenv(environment_name, str(DEFAULT_RAGAS_THRESHOLD))
    try:
        threshold = float(raw_value)
    except ValueError as error:
        raise ValueError(f"{environment_name} must be a number from 0 to 1.") from error
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(f"{environment_name} must be a number from 0 to 1.")
    return threshold


async def _evaluate_with_ragas(
    case: EvaluationCase,
    answer: str,
    chunks: list[dict[str, object]],
    evaluator: object,
) -> dict[str, float]:
    """Score one RAG result with Ragas' LLM-as-judge metrics."""
    try:
        from ragas.metrics.collections import (
            ContextPrecision,
            FactualCorrectness,
            Faithfulness,
        )
    except ImportError as error:
        raise RuntimeError(
            "Install the evaluation extra with `python -m pip install -e \".[eval]\"`."
        ) from error

    contexts = [
        str(chunk["text"])
        for chunk in chunks
        if isinstance(chunk.get("text"), str)
    ]
    metric_inputs: dict[str, dict[str, object]] = {
        "factual_correctness": {
            "response": answer,
            "reference": case.reference_answer,
        }
    }
    if contexts:
        metric_inputs["faithfulness"] = {
            "user_input": case.question,
            "response": answer,
            "retrieved_contexts": contexts,
        }
        metric_inputs["context_precision"] = {
            "user_input": case.question,
            "reference": case.reference_answer,
            "retrieved_contexts": contexts,
        }

    metric_types = {
        "factual_correctness": FactualCorrectness,
        "faithfulness": Faithfulness,
        "context_precision": ContextPrecision,
    }
    scores: dict[str, float] = {}
    for metric_name, metric_input in metric_inputs.items():
        metric = metric_types[metric_name](llm=evaluator)
        result = await metric.ascore(**metric_input)
        score = float(result.value)
        if not math.isfinite(score):
            raise RuntimeError(f"Ragas returned an invalid {metric_name} score.")
        scores[metric_name] = score
    return scores


def evaluate_with_ragas(
    case: EvaluationCase,
    answer: str,
    chunks: list[dict[str, object]],
    evaluator: object,
) -> dict[str, float]:
    """Score one result synchronously with Ragas' async metrics."""
    return asyncio.run(_evaluate_with_ragas(case, answer, chunks, evaluator))


def _create_ragas_evaluator() -> object:
    """Create Ragas' current Instructor-based evaluator over Groq's OpenAI API."""
    try:
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory
    except ImportError as error:
        raise RuntimeError(
            "Install the evaluation extra with `python -m pip install -e \".[eval]\"`."
        ) from error

    api_key = os.getenv("GROQ_API_KEY") or os.getenv("groq_api_key")
    if not api_key:
        raise ValueError("Set GROQ_API_KEY before running Ragas evaluations.")
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=os.getenv(
            "GROQ_OPENAI_BASE_URL",
            "https://api.groq.com/openai/v1",
        ),
    )
    model = (
        os.getenv("GROQ_EVAL_MODEL")
        or os.getenv("GROQ_MODEL")
        or DEFAULT_MODEL
    )
    return llm_factory(model, client=client)


def main() -> None:
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(
        description=(
            "Run live DevTechNoz RAG evaluations. Cases call configured providers "
            "and may incur usage."
        )
    )
    parser.add_argument(
        "--case",
        action="append",
        dest="case_ids",
        help="Run only this case id; may be supplied more than once.",
    )
    parser.add_argument(
        "--ragas",
        action="store_true",
        help="Also run Ragas faithfulness, factual correctness, and context precision.",
    )
    args = parser.parse_args()

    cases = load_evaluation_cases()
    if args.case_ids:
        requested = set(args.case_ids)
        known = {case.case_id for case in cases}
        unknown = requested - known
        if unknown:
            parser.error("Unknown evaluation case id(s): " + ", ".join(sorted(unknown)))
        cases = [case for case in cases if case.case_id in requested]

    failed_cases = 0
    evaluator = None
    ragas_loop = None
    if args.ragas:
        evaluator = _create_ragas_evaluator()
        ragas_loop = asyncio.new_event_loop()

    try:
        for case in cases:
            chunks: list[dict[str, object]] = []
            try:
                answer = answer_question(
                    case.question,
                    on_retrieval=chunks.extend,
                )
            except GuardrailViolation as error:
                answer = str(error)
            failures = evaluate_answer(case, answer)
            failures.extend(evaluate_retrieval(case, chunks))
            scores: dict[str, float] = {}
            if args.ragas:
                if evaluator is None or ragas_loop is None:
                    raise RuntimeError("The Ragas evaluator was not initialized.")
                scores = ragas_loop.run_until_complete(
                    _evaluate_with_ragas(case, answer, chunks, evaluator)
                )
                for metric_name, score in scores.items():
                    threshold = _ragas_threshold(metric_name)
                    if score < threshold:
                        failures.append(
                            f"{metric_name} score {score:.3f} is below "
                            f"the {threshold:.3f} threshold"
                        )
            if failures:
                failed_cases += 1
                print(f"FAIL {case.case_id}")
                for failure in failures:
                    print(f"  {failure}")
            else:
                print(f"PASS {case.case_id}")
            if scores:
                print(
                    "  Ragas: "
                    + ", ".join(
                        f"{metric_name}={score:.3f}"
                        for metric_name, score in sorted(scores.items())
                    )
                )
    finally:
        if ragas_loop is not None:
            ragas_loop.close()

    passed_cases = len(cases) - failed_cases
    print(f"Result: {passed_cases}/{len(cases)} evaluations passed.")
    if failed_cases:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
