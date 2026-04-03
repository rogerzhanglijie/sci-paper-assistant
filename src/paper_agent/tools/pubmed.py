"""PubMed API integration tool (public access, no API key required).

This module provides async access to the NCBI E-utilities APIs for searching
biomedical literature and converting records into CitationCard objects.
"""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass
from typing import Any, Optional

import aiohttp
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from paper_agent.models.citations import CitationCard, CitationCollection, VerificationStatus


@dataclass
class PubMedConfig:
    """Configuration for PubMed E-utilities client."""

    base_url: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    proxy_url: Optional[str] = None
    timeout: int = 30
    max_retries: int = 3
    requests_per_second: float = 3.0

    @classmethod
    def from_env(cls) -> "PubMedConfig":
        proxy_url = (
            os.getenv("HTTP_PROXY")
            or os.getenv("http_proxy")
            or os.getenv("HTTPS_PROXY")
            or os.getenv("https_proxy")
        )
        return cls(
            base_url=os.getenv("PUBMED_BASE_URL", cls.base_url),
            proxy_url=proxy_url,
            requests_per_second=float(os.getenv("PUBMED_RATE_LIMIT", "3")),
        )


class PubMedTool:
    """Tool for interacting with PubMed E-utilities APIs."""

    def __init__(self, config: Optional[PubMedConfig] = None):
        self.config = config or PubMedConfig.from_env()
        self._session: Optional[aiohttp.ClientSession] = None
        self._last_request_time: float = 0
        self._rate_limit_lock = asyncio.Lock()

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            headers = {
                "Accept": "application/json",
                "User-Agent": "PaperIntroductionAgent/0.1.0",
            }
            self._session = aiohttp.ClientSession(
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=self.config.timeout),
            )
        return self._session

    async def _rate_limited_request(self) -> None:
        async with self._rate_limit_lock:
            import time

            now = time.time()
            elapsed = now - self._last_request_time
            min_interval = 1.0 / self.config.requests_per_second
            if elapsed < min_interval:
                await asyncio.sleep(min_interval - elapsed)
            self._last_request_time = time.time()

    @retry(
        retry=retry_if_exception_type((aiohttp.ClientError, asyncio.TimeoutError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    async def _get_json(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        await self._rate_limited_request()
        session = self._get_session()
        url = f"{self.config.base_url}/{endpoint}"

        async with session.get(url, params=params) as response:
            response.raise_for_status()
            return await response.json()

    @staticmethod
    def _extract_year(pubdate: Optional[str]) -> Optional[int]:
        if not pubdate:
            return None
        match = re.search(r"(19|20)\d{2}", pubdate)
        if not match:
            return None
        return int(match.group(0))

    @staticmethod
    def _extract_doi(summary: dict[str, Any]) -> Optional[str]:
        article_ids = summary.get("articleids", [])
        for item in article_ids:
            if isinstance(item, dict) and item.get("idtype") == "doi" and item.get("value"):
                return str(item["value"])
        return None

    @staticmethod
    def _summary_to_citation(summary: dict[str, Any], pmid: str) -> CitationCard:
        authors_raw = summary.get("authors", [])
        authors: list[str] = []
        for author in authors_raw:
            if isinstance(author, dict):
                name = author.get("name")
                if name:
                    authors.append(str(name))
            elif isinstance(author, str):
                authors.append(author)

        doi = PubMedTool._extract_doi(summary)
        external_ids: dict[str, Any] = {"PubMed": pmid}
        if doi:
            external_ids["DOI"] = doi

        return CitationCard(
            paper_id=f"PMID:{pmid}",
            external_ids=external_ids,
            title=summary.get("title", "") or "",
            authors=authors,
            year=PubMedTool._extract_year(summary.get("pubdate")),
            venue=summary.get("fulljournalname") or summary.get("source"),
            abstract=None,
            tldr=None,
            citation_count=0,
            reference_count=0,
            influential_citation_count=0,
            url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            pdf_url=None,
            is_open_access=False,
            verification_status=VerificationStatus.UNVERIFIED,
            validation_errors=[],
            is_valid_for_use=True,
        )

    async def search_papers(
        self,
        query: str,
        limit: int = 10,
        sort: Optional[str] = None,
    ) -> CitationCollection:
        """Search PubMed and return CitationCollection."""
        search_params = {
            "db": "pubmed",
            "term": query,
            "retmode": "json",
            "retmax": min(max(limit, 1), 100),
        }
        if sort in {"relevance", "pub_date"}:
            search_params["sort"] = sort

        search_data = await self._get_json("esearch.fcgi", search_params)
        idlist = search_data.get("esearchresult", {}).get("idlist", [])
        if not idlist:
            return CitationCollection(citations=[], query=query, total_results=0)

        summary_data = await self._get_json(
            "esummary.fcgi",
            {
                "db": "pubmed",
                "id": ",".join(idlist),
                "retmode": "json",
            },
        )
        result_block = summary_data.get("result", {})
        uids = result_block.get("uids", [])

        citations: list[CitationCard] = []
        for uid in uids:
            summary = result_block.get(uid)
            if isinstance(summary, dict):
                citations.append(self._summary_to_citation(summary, uid))

        return CitationCollection(
            citations=citations,
            query=query,
            total_results=len(citations),
        )

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    async def __aenter__(self) -> "PubMedTool":
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()
