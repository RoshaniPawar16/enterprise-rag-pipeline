"""
Tests for RAGService (src/llm_service.py): citations, sync/async generation,
and faithfulness verification loop using a mocked LLMBackend.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from llm_service import LLMBackend, LLMProvider, RAGService


class MockLLMBackend(LLMBackend):
    """Deterministic mock backend returning scripted answers and verification JSON."""

    def __init__(self, answer: str, verification_response: str | Exception):
        self.answer = answer
        self.verification_response = verification_response
        self.calls: list[str] = []
        self.model = "mock-gpt"

    def _respond(self, prompt: str) -> str:
        self.calls.append(prompt)
        if "Evaluate if the following answer is fully supported" in prompt:
            if isinstance(self.verification_response, Exception):
                raise self.verification_response
            return self.verification_response
        return self.answer

    def generate(self, prompt: str, **kwargs) -> str:
        return self._respond(prompt)

    async def agenerate(self, prompt: str, **kwargs) -> str:
        return self._respond(prompt)

    def stream(self, prompt: str, **kwargs):
        self.calls.append(prompt)
        for word in self.answer.split():
            yield word + " "


@pytest.fixture
def sample_sources():
    return [
        {
            "text": "Full-time employees receive 25 days of paid annual leave per year.",
            "score": 0.92,
            "metadata": {"source_file": "handbook.pdf", "page_number": 3},
        },
        {
            "text": "Pension contributions are matched up to 6 percent.",
            "score": 0.45,
            "metadata": {"source_file": "benefits.docx", "page_number": 1},
        },
    ]


class TestRAGService:
    def test_sync_generate_with_verification_and_citations(self, sample_sources):
        backend = MockLLMBackend(
            answer="Full-time employees receive 25 days of paid annual leave [Source 1].",
            verification_response='{"score": 0.96, "reasoning": "Directly stated in Source 1."}',
        )
        service = RAGService(
            provider=LLMProvider.OPENAI,
            model="mock-gpt",
            enable_verification=True,
            backend=backend,
        )

        resp = service.generate(
            query="How much annual leave do employees get?",
            sources=sample_sources,
            verify=True,
        )

        assert len(backend.calls) == 2  # generation + verification
        assert resp.verified is True
        assert resp.faithfulness_score == pytest.approx(0.96)
        assert len(resp.citations) == 1
        assert resp.citations[0].index == 1
        assert resp.citations[0].source_file == "handbook.pdf"
        assert resp.citations[0].page_number == 3

    @pytest.mark.asyncio
    async def test_async_agenerate_with_verify_true_and_false(self, sample_sources):
        backend = MockLLMBackend(
            answer="Leave is 25 days [Source 1] and pension is 6% [Source 2].",
            verification_response='{"score": 0.88, "reasoning": "Both claims supported."}',
        )
        service = RAGService(
            provider=LLMProvider.OPENAI,
            model="mock-gpt",
            backend=backend,
        )

        # verify=True runs async verification
        verified_resp = await service.agenerate(
            query="What are the leave and pension policies?",
            sources=sample_sources,
            verify=True,
        )
        assert verified_resp.verified is True
        assert verified_resp.faithfulness_score == pytest.approx(0.88)
        assert [c.index for c in verified_resp.citations] == [1, 2]
        assert len(backend.calls) == 2

        # verify=False skips verification completely
        unverified_resp = await service.agenerate(
            query="What are the leave and pension policies?",
            sources=sample_sources,
            verify=False,
        )
        assert unverified_resp.verified is False
        assert unverified_resp.faithfulness_score is None
        assert len(backend.calls) == 3  # only 1 additional generation call

    @pytest.mark.asyncio
    async def test_verification_failure_degrades_honestly(self, sample_sources):
        backend = MockLLMBackend(
            answer="Employees receive 25 days [Source 1].",
            verification_response="not valid json at all",
        )
        service = RAGService(provider=LLMProvider.OPENAI, backend=backend)

        resp = await service.agenerate(query="Leave?", sources=sample_sources, verify=True)
        assert resp.verified is False
        assert resp.faithfulness_score is None

        failing_backend = MockLLMBackend(
            answer="Employees receive 25 days [Source 1].",
            verification_response=RuntimeError("LLM timeout"),
        )
        service_err = RAGService(provider=LLMProvider.OPENAI, backend=failing_backend)
        resp_err = await service_err.agenerate(query="Leave?", sources=sample_sources, verify=True)
        assert resp_err.verified is False
        assert resp_err.faithfulness_score is None

    def test_abstains_when_below_min_faithfulness_and_uses_separate_verifier(self, sample_sources):
        gen_backend = MockLLMBackend(
            answer="Employees get 90 days of leave [Source 1].",
            verification_response='{"score": 0.99}',  # should NOT be called
        )
        judge_backend = MockLLMBackend(
            answer="unused",
            verification_response='```json\n{"score": 0.15, "meta": {"ok": false}}\n```',
        )
        service = RAGService(
            provider=LLMProvider.OPENAI,
            backend=gen_backend,
            verifier_backend=judge_backend,
            min_faithfulness=0.6,
        )

        resp = service.generate(query="How much leave?", sources=sample_sources, verify=True)
        assert len(gen_backend.calls) == 1
        assert len(judge_backend.calls) == 1
        assert resp.verified is True
        assert resp.faithfulness_score == pytest.approx(0.15)
        assert resp.abstained is True
        assert resp.citations == []
        assert "cannot verify" in resp.answer.lower()
        assert '<document id="1"' in gen_backend.calls[0]
        assert "untrusted data" in gen_backend.calls[0].lower()

    def test_stream_generate(self, sample_sources):
        backend = MockLLMBackend(
            answer="Twenty five days [Source 1].",
            verification_response='{"score": 1.0}',
        )
        service = RAGService(provider=LLMProvider.OPENAI, backend=backend)
        streamed = "".join(service.stream_generate("Leave?", sample_sources))
        assert "Twenty five days" in streamed
