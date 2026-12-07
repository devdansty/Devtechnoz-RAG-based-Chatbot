"""Tests for the live RAG evaluation case format and phrase checks."""

from __future__ import annotations

import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from devtechnoz_rag.evaluations import (
    EvaluationCase,
    _create_ragas_evaluator,
    evaluate_answer,
    evaluate_retrieval,
    evaluate_with_ragas,
    load_evaluation_cases,
)


class EvaluationTests(unittest.TestCase):
    def test_curated_cases_load_with_unique_ids_and_questions(self) -> None:
        cases = load_evaluation_cases()
        case_ids = [case.case_id for case in cases]

        self.assertTrue(cases)
        self.assertEqual(len(case_ids), len(set(case_ids)))
        self.assertTrue(all(case.question.strip() for case in cases))
        self.assertTrue(all(case.reference_answer for case in cases))

    def test_phrase_checks_are_case_insensitive_and_report_failures(self) -> None:
        case = EvaluationCase(
            case_id="test",
            question="question",
            must_include=("Monday to Friday",),
            must_include_any=(("phone number", "email"),),
            must_not_include=("9:00",),
        )

        self.assertEqual(
            evaluate_answer(
                case,
                "Open MONDAY TO FRIDAY. Please email the team.",
            ),
            [],
        )
        self.assertEqual(
            evaluate_answer(case, "Open on weekdays at 9:00."),
            [
                "missing required phrase: Monday to Friday",
                "missing one of required alternatives: phone number, email",
                "contains prohibited phrase: 9:00",
            ],
        )

    def test_empty_answers_fail_evaluation(self) -> None:
        case = EvaluationCase(
            case_id="empty",
            question="question",
            must_include=(),
            must_include_any=(),
            must_not_include=(),
        )

        self.assertEqual(evaluate_answer(case, "  "), ["answer is empty"])

    def test_expected_retrieval_documents_are_checked(self) -> None:
        case = EvaluationCase(
            case_id="retrieval",
            question="question",
            must_include=(),
            must_include_any=(),
            must_not_include=(),
            expected_document_ids=("chunk-B03",),
        )

        self.assertEqual(
            evaluate_retrieval(case, [{"id": "chunk-B03", "text": "ERP"}]),
            [],
        )
        self.assertEqual(
            evaluate_retrieval(case, [{"id": "chunk-A01", "text": "Company"}]),
            ["missing expected retrieved document(s): chunk-B03"],
        )

    def test_ragas_evaluation_runs_reference_and_context_metrics(self) -> None:
        class FakeMetric:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

            async def ascore(self, **kwargs: object) -> SimpleNamespace:
                return SimpleNamespace(value=0.9)

        ragas_module = ModuleType("ragas")
        ragas_llms = ModuleType("ragas.llms")
        ragas_llms.LangchainLLMWrapper = lambda llm: ("wrapped", llm)
        ragas_metrics = ModuleType("ragas.metrics")
        ragas_collections = ModuleType("ragas.metrics.collections")
        ragas_collections.ContextPrecision = FakeMetric
        ragas_collections.FactualCorrectness = FakeMetric
        ragas_collections.Faithfulness = FakeMetric
        case = EvaluationCase(
            case_id="ragas",
            question="What is in this record?",
            must_include=(),
            must_include_any=(),
            must_not_include=(),
            reference_answer="A grounded answer.",
        )

        with patch.dict(
            "sys.modules",
            {
                "ragas": ragas_module,
                "ragas.llms": ragas_llms,
                "ragas.metrics": ragas_metrics,
                "ragas.metrics.collections": ragas_collections,
            },
        ):
            scores = evaluate_with_ragas(
                case,
                "A grounded answer.",
                [{"id": "chunk-A01", "text": "The source record."}],
                object(),
            )

        self.assertEqual(
            scores,
            {
                "factual_correctness": 0.9,
                "faithfulness": 0.9,
                "context_precision": 0.9,
            },
        )

    def test_ragas_evaluator_uses_groq_openai_compatible_endpoint(self) -> None:
        with (
            patch.dict(
                "os.environ",
                {
                    "GROQ_API_KEY": "test-key",
                    "GROQ_EVAL_MODEL": "test-eval-model",
                    "GROQ_OPENAI_BASE_URL": "https://example.test/v1",
                },
                clear=True,
            ),
            patch("openai.AsyncOpenAI") as async_client,
            patch("ragas.llms.llm_factory", return_value="evaluator") as llm_factory,
        ):
            evaluator = _create_ragas_evaluator()

        self.assertEqual(evaluator, "evaluator")
        async_client.assert_called_once_with(
            api_key="test-key",
            base_url="https://example.test/v1",
        )
        llm_factory.assert_called_once_with(
            "test-eval-model",
            client=async_client.return_value,
        )


if __name__ == "__main__":
    unittest.main()
