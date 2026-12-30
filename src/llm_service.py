"""
LLM Service for Enterprise RAG Pipeline

Provides the ``RAGService`` class and pluggable ``LLMBackend`` implementations:
- Supported backends: Ollama, OpenAI, Azure OpenAI (or custom injected backend)
- Grounded answer generation with ``[Source N]`` citation extraction
- Optional LLM-based faithfulness verification loop (sync and async)
"""

import json
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterator

import structlog

logger = structlog.get_logger(__name__)


class LLMProvider(Enum):
    """Supported LLM providers."""
    OLLAMA = "ollama"
    OPENAI = "openai"
    AZURE_OPENAI = "azure_openai"


@dataclass
class Citation:
    """A citation reference to a retrieved source chunk."""
    index: int
    source_file: str
    page_number: int | None
    text_snippet: str
    relevance_score: float


@dataclass
class LLMResponse:
    """Complete RAG generation response with citations and verification metadata."""
    answer: str
    citations: list[Citation] = field(default_factory=list)
    model: str = ""
    provider: str = ""
    tokens_used: int = 0
    generation_time_ms: float = 0.0
    faithfulness_score: float | None = None
    verified: bool = False

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "citations": [
                {
                    "index": c.index,
                    "source_file": c.source_file,
                    "page_number": c.page_number,
                    "text_snippet": c.text_snippet[:200],
                    "relevance_score": c.relevance_score,
                }
                for c in self.citations
            ],
            "model": self.model,
            "provider": self.provider,
            "tokens_used": self.tokens_used,
            "generation_time_ms": self.generation_time_ms,
            "faithfulness_score": self.faithfulness_score,
            "verified": self.verified,
        }


class LLMBackend(ABC):
    """Abstract base class for LLM backends."""

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Synchronously generate a text completion."""

    @abstractmethod
    async def agenerate(self, prompt: str, **kwargs) -> str:
        """Asynchronously generate a text completion."""

    @abstractmethod
    def stream(self, prompt: str, **kwargs) -> Iterator[str]:
        """Stream completion chunks."""


class OllamaBackend(LLMBackend):
    """Ollama backend for local LLM inference."""

    def __init__(
        self,
        model: str = "llama3.2:1b",
        host: str | None = None,
    ):
        self.model = model
        self.host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        logger.info("Initializing Ollama backend", model=model, host=self.host)

    def generate(self, prompt: str, **kwargs) -> str:
        import ollama

        response = ollama.Client(host=self.host).generate(
            model=self.model,
            prompt=prompt,
            options={
                "temperature": kwargs.get("temperature", 0.1),
                "num_predict": kwargs.get("max_tokens", 1024),
            },
        )
        return response["response"]

    async def agenerate(self, prompt: str, **kwargs) -> str:
        import ollama

        response = await ollama.AsyncClient(host=self.host).generate(
            model=self.model,
            prompt=prompt,
            options={
                "temperature": kwargs.get("temperature", 0.1),
                "num_predict": kwargs.get("max_tokens", 1024),
            },
        )
        return response["response"]

    def stream(self, prompt: str, **kwargs) -> Iterator[str]:
        import ollama

        stream = ollama.Client(host=self.host).generate(
            model=self.model,
            prompt=prompt,
            stream=True,
            options={
                "temperature": kwargs.get("temperature", 0.1),
                "num_predict": kwargs.get("max_tokens", 1024),
            },
        )
        for chunk in stream:
            yield chunk["response"]


class OpenAIBackend(LLMBackend):
    """OpenAI backend for cloud LLM inference."""

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        api_key: str | None = None,
    ):
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")

        if not self.api_key:
            raise ValueError("OpenAI API key required")

        from openai import OpenAI
        self.client = OpenAI(api_key=self.api_key)
        logger.info("Initializing OpenAI backend", model=model)

    def generate(self, prompt: str, **kwargs) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=kwargs.get("temperature", 0.1),
            max_tokens=kwargs.get("max_tokens", 1024),
        )
        return response.choices[0].message.content or ""

    async def agenerate(self, prompt: str, **kwargs) -> str:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=self.api_key)

        response = await client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=kwargs.get("temperature", 0.1),
            max_tokens=kwargs.get("max_tokens", 1024),
        )
        return response.choices[0].message.content or ""

    def stream(self, prompt: str, **kwargs) -> Iterator[str]:
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=kwargs.get("temperature", 0.1),
            max_tokens=kwargs.get("max_tokens", 1024),
            stream=True,
        )
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class AzureOpenAIBackend(LLMBackend):
    """Azure OpenAI backend for cloud inference."""

    def __init__(
        self,
        deployment: str | None = None,
        api_key: str | None = None,
        endpoint: str | None = None,
    ):
        self.deployment = deployment or os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4")
        self.api_key = api_key or os.getenv("AZURE_OPENAI_KEY")
        self.endpoint = endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")

        if not all([self.api_key, self.endpoint]):
            raise ValueError("Azure OpenAI credentials required")

        from openai import AzureOpenAI
        self.client = AzureOpenAI(
            api_key=self.api_key,
            api_version="2024-02-01",
            azure_endpoint=self.endpoint,
        )
        logger.info("Initializing Azure OpenAI backend", deployment=self.deployment)

    def generate(self, prompt: str, **kwargs) -> str:
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=[{"role": "user", "content": prompt}],
            temperature=kwargs.get("temperature", 0.1),
            max_tokens=kwargs.get("max_tokens", 1024),
        )
        return response.choices[0].message.content or ""

    async def agenerate(self, prompt: str, **kwargs) -> str:
        from openai import AsyncAzureOpenAI
        client = AsyncAzureOpenAI(
            api_key=self.api_key,
            api_version="2024-02-01",
            azure_endpoint=self.endpoint,
        )

        response = await client.chat.completions.create(
            model=self.deployment,
            messages=[{"role": "user", "content": prompt}],
            temperature=kwargs.get("temperature", 0.1),
            max_tokens=kwargs.get("max_tokens", 1024),
        )
        return response.choices[0].message.content or ""

    def stream(self, prompt: str, **kwargs) -> Iterator[str]:
        stream = self.client.chat.completions.create(
            model=self.deployment,
            messages=[{"role": "user", "content": prompt}],
            temperature=kwargs.get("temperature", 0.1),
            max_tokens=kwargs.get("max_tokens", 1024),
            stream=True,
        )
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class RAGService:
    """
    RAG generation service with citation extraction and faithfulness verification.

    Pipeline:
    1. Format retrieved chunks with ``[Source N]`` markers
    2. Generate grounded answer via configured ``LLMBackend``
    3. Extract cited sources from the answer
    4. Optionally verify faithfulness against retrieved context (score in [0.0, 1.0])
    """

    SYSTEM_PROMPT = """You are a helpful assistant that answers questions based ONLY on the provided context.

IMPORTANT RULES:
1. Answer ONLY using information from the context below
2. If the answer is not in the context, say "I cannot find this information in the provided documents"
3. Always cite your sources using [Source N] format where N is the source number
4. Be concise and direct in your answers
5. If multiple sources support your answer, cite all of them

CONTEXT:
{context}

USER QUESTION: {question}

Provide a clear, grounded answer with citations:"""

    VERIFICATION_PROMPT = """Evaluate if the following answer is fully supported by the given context.

CONTEXT:
{context}

ANSWER:
{answer}

Score the answer from 0.0 to 1.0 based on:
- 1.0: Completely supported by context, all claims have citations
- 0.7-0.9: Mostly supported, minor unsupported details
- 0.4-0.6: Partially supported, some claims lack evidence
- 0.1-0.3: Poorly supported, most claims are not in context
- 0.0: Not supported or contradicts context

Return ONLY a JSON object: {{"score": <float>, "reasoning": "<brief explanation>"}}"""

    def __init__(
        self,
        provider: LLMProvider = LLMProvider.OLLAMA,
        model: str | None = None,
        enable_verification: bool = True,
        backend: LLMBackend | None = None,
        **kwargs,
    ):
        """
        Initialize RAGService.

        Args:
            provider: LLMProvider enum value
            model: Model name or deployment name
            enable_verification: Default setting for answer verification
            backend: Optional pre-initialized LLMBackend (for DI/testing)
            **kwargs: Additional provider-specific arguments
        """
        self.provider = provider
        self.enable_verification = enable_verification

        if backend is not None:
            self.backend = backend
            self.model = model or getattr(backend, "model", "custom")
        elif provider == LLMProvider.OLLAMA:
            self.model = model or "llama3.2:1b"
            self.backend = OllamaBackend(model=self.model, **kwargs)
        elif provider == LLMProvider.OPENAI:
            self.model = model or "gpt-3.5-turbo"
            self.backend = OpenAIBackend(model=self.model, **kwargs)
        elif provider == LLMProvider.AZURE_OPENAI:
            self.model = model or os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4")
            self.backend = AzureOpenAIBackend(deployment=self.model, **kwargs)
        else:
            raise ValueError(f"Unsupported provider: {provider}")

        logger.info(
            "RAGService initialized",
            provider=provider.value,
            model=self.model,
            verification=enable_verification,
        )

    @staticmethod
    def _format_context(sources: list[dict]) -> tuple[str, list[Citation]]:
        """Format retrieved sources into prompt context text and Citation objects."""
        context_parts: list[str] = []
        citations: list[Citation] = []

        for i, source in enumerate(sources, 1):
            metadata = source.get("metadata") or {}
            source_file = metadata.get("source_file", "Unknown")
            page = metadata.get("page_number")
            text = source.get("text", "")
            score = float(source.get("score", 0.0))

            page_str = f", Page {page}" if page else ""
            context_parts.append(f"[Source {i}] ({source_file}{page_str}):\n{text}\n")

            citations.append(
                Citation(
                    index=i,
                    source_file=source_file,
                    page_number=page,
                    text_snippet=text[:500],
                    relevance_score=score,
                )
            )

        return "\n".join(context_parts), citations

    @staticmethod
    def _extract_used_citations(
        answer: str,
        all_citations: list[Citation],
    ) -> list[Citation]:
        """Extract citations explicitly referenced in the answer via ``[Source N]``."""
        used: list[Citation] = []
        for citation in all_citations:
            pattern = rf"\[Source\s*{citation.index}\]"
            if re.search(pattern, answer, re.IGNORECASE):
                used.append(citation)
        return used if used else all_citations[:3]

    @staticmethod
    def _parse_verification_score(raw_result: str) -> float | None:
        """Parse and clamp a ``{"score": <float>}`` verification response."""
        json_match = re.search(r"\{.*?\}", raw_result, re.DOTALL)
        if not json_match:
            return None
        parsed = json.loads(json_match.group())
        if "score" not in parsed:
            return None
        score = float(parsed["score"])
        return round(min(1.0, max(0.0, score)), 4)

    def _verify_answer(self, context: str, answer: str) -> tuple[float | None, bool]:
        """Synchronously verify answer faithfulness against retrieved context."""
        try:
            prompt = self.VERIFICATION_PROMPT.format(context=context, answer=answer)
            result = self.backend.generate(prompt, temperature=0.0)
            score = self._parse_verification_score(result)
            if score is not None:
                return score, True
            logger.warning("Verification returned unparseable response")
        except Exception as exc:
            logger.warning("Verification failed", error=str(exc))
        return None, False

    async def _averify_answer(self, context: str, answer: str) -> tuple[float | None, bool]:
        """Asynchronously verify answer faithfulness against retrieved context."""
        try:
            prompt = self.VERIFICATION_PROMPT.format(context=context, answer=answer)
            result = await self.backend.agenerate(prompt, temperature=0.0)
            score = self._parse_verification_score(result)
            if score is not None:
                return score, True
            logger.warning("Async verification returned unparseable response")
        except Exception as exc:
            logger.warning("Async verification failed", error=str(exc))
        return None, False

    def generate(
        self,
        query: str,
        sources: list[dict],
        temperature: float = 0.1,
        verify: bool | None = None,
    ) -> LLMResponse:
        """Generate a grounded answer with citations and optional verification."""
        start_time = time.time()

        context, all_citations = self._format_context(sources)
        prompt = self.SYSTEM_PROMPT.format(context=context, question=query)
        answer = self.backend.generate(prompt, temperature=temperature)
        used_citations = self._extract_used_citations(answer, all_citations)

        should_verify = verify if verify is not None else self.enable_verification
        faithfulness_score: float | None = None
        verified = False
        if should_verify and sources:
            faithfulness_score, verified = self._verify_answer(context, answer)

        generation_time = (time.time() - start_time) * 1000

        response = LLMResponse(
            answer=answer,
            citations=used_citations,
            model=self.model,
            provider=self.provider.value,
            generation_time_ms=generation_time,
            faithfulness_score=faithfulness_score,
            verified=verified,
        )

        logger.info(
            "Answer generated",
            query=query[:50],
            citations=len(used_citations),
            verified=verified,
            faithfulness=faithfulness_score,
            time_ms=f"{generation_time:.1f}",
        )
        return response

    async def agenerate(
        self,
        query: str,
        sources: list[dict],
        temperature: float = 0.1,
        verify: bool | None = None,
    ) -> LLMResponse:
        """Asynchronously generate a grounded answer with optional async verification."""
        start_time = time.time()

        context, all_citations = self._format_context(sources)
        prompt = self.SYSTEM_PROMPT.format(context=context, question=query)
        answer = await self.backend.agenerate(prompt, temperature=temperature)
        used_citations = self._extract_used_citations(answer, all_citations)

        should_verify = verify if verify is not None else self.enable_verification
        faithfulness_score: float | None = None
        verified = False
        if should_verify and sources:
            faithfulness_score, verified = await self._averify_answer(context, answer)

        generation_time = (time.time() - start_time) * 1000

        return LLMResponse(
            answer=answer,
            citations=used_citations,
            model=self.model,
            provider=self.provider.value,
            generation_time_ms=generation_time,
            faithfulness_score=faithfulness_score,
            verified=verified,
        )

    def stream_generate(
        self,
        query: str,
        sources: list[dict],
        temperature: float = 0.1,
    ) -> Iterator[str]:
        """Stream answer tokens from the configured backend."""
        context, _ = self._format_context(sources)
        prompt = self.SYSTEM_PROMPT.format(context=context, question=query)
        yield from self.backend.stream(prompt, temperature=temperature)


def create_rag_service(
    provider: str = "ollama",
    model: str | None = None,
    **kwargs,
) -> RAGService:
    """
    Factory function to create a ``RAGService`` instance.

    Args:
        provider: ``"ollama"``, ``"openai"``, or ``"azure_openai"``
        model: Model name
        **kwargs: Additional provider or service arguments
    """
    provider_enum = LLMProvider(provider.lower())
    return RAGService(provider=provider_enum, model=model, **kwargs)
