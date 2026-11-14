"""Evidence providers (`src/providers/search.ts`)."""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import quote, urlparse

import httpx

from .config import DebateRuntimeConfig, EvidenceProviderName, load_debate_runtime_config
from .types import EvidenceSource, TopicKind


class EvidenceProvider(Protocol):
    name: str

    async def search(self, subject: str, topic_kind: TopicKind) -> list[EvidenceSource]: ...


class EvidenceSearchError(Exception):
    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


def _hostname(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


class BraveEvidenceProvider:
    name = "brave"

    def __init__(self, api_key: str | None = None, transport: httpx.AsyncBaseTransport | None = None):
        self.api_key = api_key if api_key is not None else os.environ.get("BRAVE_SEARCH_API_KEY")
        self.transport = transport

    async def search(self, subject: str, topic_kind: TopicKind) -> list[EvidenceSource]:
        if not self.api_key:
            return []
        query = quote(f"{subject} evidence analysis {topic_kind}", safe="")
        async with httpx.AsyncClient(transport=self.transport, timeout=30) as client:
            try:
                response = await client.get(
                    f"https://api.search.brave.com/res/v1/web/search?q={query}&count=8",
                    headers={"Accept": "application/json", "X-Subscription-Token": self.api_key},
                )
            except httpx.TimeoutException as error:
                raise TimeoutError("Brave Search timed out") from error
        if response.status_code < 200 or response.status_code >= 300:
            raise EvidenceSearchError(f"Brave Search failed with {response.status_code}", response.status_code)
        payload = response.json()
        results = ((payload.get("web") or {}).get("results")) or []
        sources: list[EvidenceSource] = []
        for result in results:
            if not (result.get("title") and result.get("url")):
                continue
            sources.append(
                EvidenceSource(
                    id=f"src-live-{len(sources) + 1}",
                    title=result["title"],
                    url=result["url"],
                    publisher=(result.get("profile") or {}).get("name")
                    or re.sub(r"^www\.", "", _hostname(result["url"])),
                    published_at=result.get("age"),
                    snippet=result.get("description") or "Search result selected as contextual evidence.",
                    quality=infer_source_quality(result["url"]),
                    retrieved_via="brave",
                    status="accepted",
                )
            )
        return sources


class TavilyEvidenceProvider:
    name = "tavily"

    def __init__(self, api_key: str | None = None, transport: httpx.AsyncBaseTransport | None = None):
        self.api_key = api_key if api_key is not None else os.environ.get("TAVILY_API_KEY")
        self.transport = transport

    async def search(self, subject: str, topic_kind: TopicKind) -> list[EvidenceSource]:
        if not self.api_key:
            return []
        async with httpx.AsyncClient(transport=self.transport, timeout=30) as client:
            try:
                response = await client.post(
                    "https://api.tavily.com/search",
                    headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                    json={
                        "query": f"{subject} evidence analysis {topic_kind}",
                        "search_depth": "basic",
                        "max_results": 8,
                        "include_answer": False,
                        "include_raw_content": False,
                    },
                )
            except httpx.TimeoutException as error:
                raise TimeoutError("Tavily Search timed out") from error
        if response.status_code < 200 or response.status_code >= 300:
            raise EvidenceSearchError(f"Tavily Search failed with {response.status_code}", response.status_code)
        results = response.json().get("results") or []
        sources: list[EvidenceSource] = []
        for result in results:
            if not (result.get("title") and result.get("url")):
                continue
            sources.append(
                EvidenceSource(
                    id=f"src-tavily-{len(sources) + 1}",
                    title=result["title"],
                    url=result["url"],
                    publisher=re.sub(r"^www\.", "", _hostname(result["url"])),
                    published_at=result.get("published_date"),
                    snippet=result.get("content") or "Search result selected as contextual evidence.",
                    quality=infer_source_quality(result["url"]),
                    retrieved_via="tavily",
                    status="accepted",
                )
            )
        return sources


class MockEvidenceProvider:
    name = "mock"

    async def search(self, subject: str, topic_kind: TopicKind) -> list[EvidenceSource]:
        return [
            EvidenceSource(id=f"src-mock-{index + 1}", retrieved_via="mock", status="accepted", **source)
            for index, source in enumerate(_select_mock_catalog(subject, topic_kind))
        ]


@dataclass
class EvidenceCollectionResult:
    sources: list[EvidenceSource]
    diagnostic: str | None = None


async def collect_evidence(
    subject: str, topic_kind: TopicKind, config_or_provider: DebateRuntimeConfig | EvidenceProviderName | None = None
) -> list[EvidenceSource]:
    return (await collect_evidence_with_diagnostics(subject, topic_kind, config_or_provider)).sources


async def collect_evidence_with_diagnostics(
    subject: str, topic_kind: TopicKind, config_or_provider: DebateRuntimeConfig | EvidenceProviderName | None = None
) -> EvidenceCollectionResult:
    if config_or_provider is None:
        config = load_debate_runtime_config()
    elif isinstance(config_or_provider, str):
        config = load_debate_runtime_config().with_(evidence_provider=config_or_provider)
    else:
        config = config_or_provider
    preferred = config.evidence_provider

    if preferred == "mock":
        return EvidenceCollectionResult(
            sources=await MockEvidenceProvider().search(subject, topic_kind),
            diagnostic="Configured evidence provider is mock.",
        )

    provider: EvidenceProvider = TavilyEvidenceProvider() if preferred == "tavily" else BraveEvidenceProvider()
    missing_key = _missing_evidence_api_key(preferred)
    diagnostic = (
        f"{provider.name} evidence search skipped because {missing_key} is not configured." if missing_key else None
    )

    try:
        live = await _search_with_retry(provider, subject, topic_kind, config)
        if live:
            return EvidenceCollectionResult(sources=normalize_sources(live)[:8])
        diagnostic = f"{provider.name} evidence search returned no usable sources."
    except Exception as error:  # noqa: BLE001
        if not config.allow_deterministic_fallbacks:
            raise
        diagnostic = f"{provider.name} evidence search failed: {error or 'unknown provider error'}"
        # Fall through to deterministic references so local development remains reliable.

    if not config.allow_deterministic_fallbacks:
        raise RuntimeError("Live evidence search did not return usable sources.")

    return EvidenceCollectionResult(
        sources=await MockEvidenceProvider().search(subject, topic_kind), diagnostic=diagnostic
    )


async def _search_with_retry(
    provider: EvidenceProvider, subject: str, topic_kind: TopicKind, config: DebateRuntimeConfig
) -> list[EvidenceSource]:
    last_error: Exception | None = None
    for attempt in range(1, config.llm_max_attempts + 1):
        try:
            return await provider.search(subject, topic_kind)
        except Exception as error:  # noqa: BLE001
            last_error = error
            if attempt >= config.llm_max_attempts or not _is_retriable_search_error(error):
                break
            await asyncio.sleep(config.api_retry_base_delay_ms * attempt / 1000)
    assert last_error is not None
    raise last_error


def _is_retriable_search_error(error: Exception) -> bool:
    if isinstance(error, EvidenceSearchError):
        return error.status in (408, 409, 429) or error.status >= 500
    return isinstance(error, (httpx.TransportError, asyncio.TimeoutError, TimeoutError))


def _missing_evidence_api_key(provider: EvidenceProviderName) -> str | None:
    if provider == "brave" and not os.environ.get("BRAVE_SEARCH_API_KEY"):
        return "BRAVE_SEARCH_API_KEY"
    if provider == "tavily" and not os.environ.get("TAVILY_API_KEY"):
        return "TAVILY_API_KEY"
    return None


def normalize_sources(sources: list[EvidenceSource]) -> list[EvidenceSource]:
    """Deduplicate by URL (ignoring a trailing slash and case) and trim fields."""
    seen: set[str] = set()
    normalized: list[EvidenceSource] = []
    for source in sources:
        key = re.sub(r"/$", "", source.url).lower()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(
            source.model_copy(
                update={
                    "title": source.title.strip(),
                    "publisher": source.publisher.strip(),
                    "snippet": source.snippet.strip(),
                    "status": "needs_review" if source.status == "rejected" else source.status,
                }
            )
        )
    return normalized


def infer_source_quality(url: str) -> str:
    hostname = _hostname(url)
    if re.search(r"\.(gov|edu)$", hostname) or "who.int" in hostname or "oecd.org" in hostname:
        return "primary"
    if "openai.com" in hostname or "mit.edu" in hostname or "nature.com" in hostname:
        return "expert"
    return "context"


def _select_mock_catalog(subject: str, topic_kind: TopicKind) -> list[dict]:
    text = subject.lower()

    if "nuclear" in text:
        return [
            {
                "title": "Nuclear Power in a Clean Energy System",
                "url": "https://www.iea.org/reports/nuclear-power-in-a-clean-energy-system",
                "publisher": "International Energy Agency",
                "snippet": "Analyzes nuclear power's role in reliability, emissions reduction, and energy system planning.",
                "quality": "expert",
            },
            {
                "title": "AR6 Synthesis Report: Climate Change 2023",
                "url": "https://www.ipcc.ch/report/ar6/syr/",
                "publisher": "IPCC",
                "snippet": "Summarizes mitigation pathways, technology tradeoffs, and climate-risk evidence.",
                "quality": "primary",
            },
        ]

    if "remote" in text or "hybrid" in text:
        return [
            {
                "title": "How Hybrid Working From Home Works Out",
                "url": "https://www.nber.org/papers/w30292",
                "publisher": "National Bureau of Economic Research",
                "snippet": "Reports evidence on hybrid work outcomes, retention, productivity, and employee preferences.",
                "quality": "expert",
            },
            {
                "title": "Work Trend Index",
                "url": "https://www.microsoft.com/en-us/worklab/work-trend-index",
                "publisher": "Microsoft WorkLab",
                "snippet": "Surveys work patterns and management tradeoffs in hybrid and remote work.",
                "quality": "context",
            },
        ]

    if "school" in text and "phone" in text:
        return [
            {
                "title": "Global Education Monitoring Report 2023",
                "url": "https://www.unesco.org/gem-report/en/technology",
                "publisher": "UNESCO",
                "snippet": "Reviews education technology tradeoffs, distraction risks, and policy considerations.",
                "quality": "expert",
            },
            {
                "title": "Student Mobile Phone Use in Schools",
                "url": "https://www.oecd.org/education/",
                "publisher": "OECD",
                "snippet": "Provides education-system context for student technology policies and outcomes.",
                "quality": "context",
            },
        ]

    if "ai" in text or "model" in text or "automation" in text:
        return [
            {
                "title": "Artificial Intelligence Risk Management Framework",
                "url": "https://www.nist.gov/itl/ai-risk-management-framework",
                "publisher": "NIST",
                "snippet": "Defines risk-management practices for trustworthy AI systems.",
                "quality": "primary",
            },
            {
                "title": "Business Blog: AI and the claims you make",
                "url": "https://www.ftc.gov/business-guidance/blog/2023/02/keep-your-ai-claims-check",
                "publisher": "Federal Trade Commission",
                "snippet": "Warns businesses to substantiate AI claims and consider consumer protection risks.",
                "quality": "primary",
            },
        ]

    return [
        {
            "title": "Kialo Edu: Argument Mapping",
            "url": "https://www.kialo-edu.com/advantages",
            "publisher": "Kialo",
            "snippet": "Shows how argument trees help users inspect supporting and opposing reasons.",
            "quality": "methodology",
        },
        {
            "title": "Modified Oxford-Style Debate Format",
            "url": "https://www.uscourts.gov/about-federal-courts/educational-resources/about-educational-outreach/activity-resources/oxford-style-debate",
            "publisher": "United States Courts",
            "snippet": "Outlines opening arguments, rebuttals, and audience-oriented debate structure.",
            "quality": "methodology",
        },
        {
            "title": "AI Safety via Debate",
            "url": "https://openai.com/index/debate/",
            "publisher": "OpenAI",
            "snippet": "Explains adversarial debate as a way to expose weaknesses in model-generated answers.",
            "quality": "methodology",
        },
        {
            "title": "Multi-AI Collaboration Helps Reasoning and Factual Accuracy",
            "url": "https://news.mit.edu/2023/multi-ai-collaboration-helps-reasoning-factual-accuracy-language-models-0918",
            "publisher": "MIT News",
            "snippet": "Covers research showing multiple AI agents can improve reasoning through collaboration.",
            "quality": "expert",
        },
        {
            "title": "Citizens' Assembly",
            "url": "https://democracyinstitute.osu.edu/citizens-assembly",
            "publisher": "Ohio State Democracy Institute",
            "snippet": "Describes deliberative assembly practices for weighing diverse perspectives.",
            "quality": "methodology",
        },
        {
            "title": f"Evidence search placeholder for {topic_kind} topics",
            "url": "https://example.com/evidence-provider-required",
            "publisher": "Internal reference",
            "snippet": "Configure BRAVE_SEARCH_API_KEY to replace this development reference with live topic-specific source retrieval.",
            "quality": "context",
        },
    ]
