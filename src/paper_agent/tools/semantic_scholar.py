"""Semantic Scholar API integration tool.

This module provides async access to the Semantic Scholar API for searching
and retrieving academic papers. It supports proxy configuration for network
restrictions and includes rate limiting and retry logic.

API Documentation: https://api.semanticscholar.org/api-docs/
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple, Union
from urllib.parse import urljoin

import aiohttp
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from paper_agent.models.citations import CitationCard, CitationCollection, VerificationStatus


@dataclass
class SemanticScholarConfig:
    """Configuration for Semantic Scholar API client.

    Attributes:
        api_key: Optional API key for higher rate limits
        base_url: API base URL (default: https://api.semanticscholar.org)
        proxy_url: Proxy URL (e.g., "http://proxy.example.com:8080")
        timeout: Request timeout in seconds
        max_retries: Maximum number of retry attempts
        requests_per_second: Rate limit for API calls
    """

    api_key: Optional[str] = None
    base_url: str = "https://api.semanticscholar.org"
    proxy_url: Optional[str] = None
    timeout: int = 30
    max_retries: int = 3
    requests_per_second: float = 10.0  # Default rate limit without API key

    @classmethod
    def from_env(cls) -> SemanticScholarConfig:
        """Create configuration from environment variables.

        Environment variables:
            SEMANTIC_SCHOLAR_API_KEY: API key for higher rate limits
            HTTP_PROXY / http_proxy: Proxy URL
            HTTPS_PROXY / https_proxy: HTTPS proxy URL
        """
        api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY")

        # Try various proxy environment variables
        proxy_url = (
            os.getenv("HTTP_PROXY")
            or os.getenv("http_proxy")
            or os.getenv("HTTPS_PROXY")
            or os.getenv("https_proxy")
        )

        # Get custom base URL if provided
        base_url = os.getenv("SEMANTIC_SCHOLAR_BASE_URL", "https://api.semanticscholar.org")

        # Get rate limit from env or use API key rate limit
        if api_key:
            requests_per_second = float(
                os.getenv("SEMANTIC_SCHOLAR_RATE_LIMIT", "100")
            )
        else:
            requests_per_second = float(
                os.getenv("SEMANTIC_SCHOLAR_RATE_LIMIT", "10")
            )

        return cls(
            api_key=api_key,
            base_url=base_url,
            proxy_url=proxy_url,
            requests_per_second=requests_per_second,
        )


class SemanticScholarTool:
    """Tool for interacting with Semantic Scholar API.

    This tool provides methods to search papers and retrieve paper details
    from Semantic Scholar. It handles rate limiting, retries, and proxy
    configuration automatically.

    Example:
        ```python
        config = SemanticScholarConfig.from_env()
        tool = SemanticScholarTool(config)

        # Search for papers
        results = await tool.search_papers(
            query="machine learning in drug discovery",
            limit=10
        )

        # Get specific paper
        paper = await tool.get_paper_by_id("CorpusId:12345678")
        ```
    """

    # Default fields to retrieve for paper search
    DEFAULT_FIELDS = [
        "paperId",
        "externalIds",
        "title",
        "authors",
        "year",
        "venue",
        "abstract",
        "tldr",
        "citationCount",
        "referenceCount",
        "influentialCitationCount",
        "openAccessPdf",
        "isOpenAccess",
        "url",
    ]

    def __init__(self, config: Optional[SemanticScholarConfig] = None):
        """Initialize the Semantic Scholar tool.

        Args:
            config: Configuration object. If None, loads from environment.
        """
        self.config = config or SemanticScholarConfig.from_env()
        self._session: Optional[aiohttp.ClientSession] = None
        self._last_request_time: float = 0
        self._rate_limit_lock = asyncio.Lock()

    def _get_session(self) -> "aiohttp.ClientSession":
        """Get or create aiohttp session with proxy support."""
        if self._session is None or self._session.closed:
            # Configure proxy if provided
            connector = None
            if self.config.proxy_url:
                from aiohttp_socks import ProxyConnector

                connector = ProxyConnector.from_url(self.config.proxy_url)

            # Configure headers
            headers = {
                "Accept": "application/json",
                "User-Agent": "PaperIntroductionAgent/0.1.0",
            }
            if self.config.api_key:
                headers["x-api-key"] = self.config.api_key

            self._session = aiohttp.ClientSession(
                connector=connector,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=self.config.timeout),
            )

        return self._session

    async def _rate_limited_request(self) -> None:
        """Enforce rate limiting between requests."""
        async with self._rate_limit_lock:
            import time

            current_time = time.time()
            time_since_last = current_time - self._last_request_time
            min_interval = 1.0 / self.config.requests_per_second

            if time_since_last < min_interval:
                await asyncio.sleep(min_interval - time_since_last)

            self._last_request_time = time.time()

    @retry(
        retry=retry_if_exception_type((aiohttp.ClientError, asyncio.TimeoutError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    async def _make_request(self, endpoint: str, params: Optional[dict[str, Any]] = None) -> Any:
        """Make rate-limited API request with retries.

        Args:
            endpoint: API endpoint path
            params: Query parameters

        Returns:
            JSON response data

        Raises:
            aiohttp.ClientResponseError: On HTTP error responses
            aiohttp.ClientError: On connection errors
        """
        await self._rate_limited_request()

        session = self._get_session()
        url = urljoin(self.config.base_url, endpoint)

        async with session.get(url, params=params or {}) as response:
            response.raise_for_status()
            return await response.json()

    def _paper_to_citation(
        self,
        paper_data: dict[str, Any],
        strict_validation: bool = False,
    ) -> CitationCard:
        """Convert Semantic Scholar paper data to CitationCard.

        Args:
            paper_data: Raw paper data from API
            strict_validation: If True, validate and mark citations without stable IDs

        Returns:
            Standardized CitationCard
        """
        # Extract authors
        authors = []
        for author in paper_data.get("authors", []):
            if isinstance(author, dict):
                name = author.get("name")
                if name:
                    authors.append(name)
            elif isinstance(author, str):
                authors.append(author)

        # Extract external IDs - ensure all values are strings
        external_ids_raw = paper_data.get("externalIds", {})
        external_ids = {}
        if isinstance(external_ids_raw, dict):
            # Convert all values to strings (API may return integers)
            for key, value in external_ids_raw.items():
                if value is not None:
                    external_ids[key] = str(value)

        # Extract PDF URL
        pdf_url = None
        open_access_pdf = paper_data.get("openAccessPdf")
        if isinstance(open_access_pdf, dict):
            pdf_url = open_access_pdf.get("url")

        # Check for stable identifier (HARD RULE for zero-hallucination)
        has_stable_id = bool(
            external_ids.get("DOI") or external_ids.get("PubMed")
        )

        # Build validation errors list
        validation_errors = []
        is_valid = True

        if strict_validation:
            if not paper_data.get("title"):
                validation_errors.append("Missing title")
                is_valid = False
            if not authors:
                validation_errors.append("Missing authors")
                is_valid = False
            if not paper_data.get("year"):
                validation_errors.append("Missing year")
                is_valid = False
            if not has_stable_id:
                validation_errors.append(
                    "Missing stable identifier (DOI or PMID) - "
                    "citation cannot be verified"
                )
                is_valid = False

        return CitationCard(
            paper_id=paper_data.get("paperId", ""),
            external_ids=external_ids,
            title=paper_data.get("title", ""),
            authors=authors,
            year=paper_data.get("year"),
            venue=paper_data.get("venue"),
            abstract=paper_data.get("abstract"),
            tldr=paper_data.get("tldr", {}).get("text") if isinstance(paper_data.get("tldr"), dict) else None,
            citation_count=paper_data.get("citationCount", 0),
            reference_count=paper_data.get("referenceCount", 0),
            influential_citation_count=paper_data.get("influentialCitationCount", 0),
            url=paper_data.get("url"),
            pdf_url=pdf_url,
            is_open_access=paper_data.get("isOpenAccess", False),
            verification_status=VerificationStatus.UNVERIFIED,
            validation_errors=validation_errors,
            is_valid_for_use=is_valid,
        )

    async def search_papers(
        self,
        query: str,
        fields: Optional[list[str]] = None,
        limit: int = 10,
        offset: int = 0,
        year_start: Optional[int] = None,
        year_end: Optional[int] = None,
        publication_types: Optional[list[str]] = None,
        open_access_pdf: Optional[bool] = None,
        sort: Optional[str] = None,
        strict_validation: bool = True,  # Default to strict for zero-hallucination
    ) -> CitationCollection:
        """Search for papers using Semantic Scholar API.

        Args:
            query: Search query string
            fields: Fields to retrieve (defaults to DEFAULT_FIELDS)
            limit: Maximum results (1-100, default 10)
            offset: Pagination offset
            year_start: Filter by minimum publication year
            year_end: Filter by maximum publication year
            publication_types: Filter by publication type
            open_access_pdf: Filter for open access PDFs only
            sort: Sort order ("relevance", "citationCount:desc", etc.)

        Returns:
            CitationCollection with search results

        Example:
            ```python
            results = await tool.search_papers(
                query="CRISPR gene editing",
                year_start=2020,
                limit=20,
                sort="citationCount:desc"
            )
            ```
        """
        fields = fields or self.DEFAULT_FIELDS

        # Build query parameters
        params: dict[str, Any] = {
            "query": query,
            "fields": ",".join(fields),
            "limit": min(max(limit, 1), 100),  # Clamp between 1-100
            "offset": max(offset, 0),
        }

        # Add year filter if specified
        if year_start is not None or year_end is not None:
            if year_start and year_end:
                params["year"] = f"{year_start}-{year_end}"
            elif year_start:
                params["year"] = f"{year_start}-"
            elif year_end:
                params["year"] = f"-{year_end}"

        # Add publication type filter
        if publication_types:
            params["publicationTypes"] = ",".join(publication_types)

        # Add open access filter
        if open_access_pdf:
            params["openAccessPdf"] = "true"

        # Add sort
        if sort:
            params["sort"] = sort

        # Make request
        data = await self._make_request("/graph/v1/paper/search", params)

        # Parse results
        papers = data.get("data", [])
        total = data.get("total", 0)

        citations = [self._paper_to_citation(paper, strict_validation=strict_validation) for paper in papers]

        return CitationCollection(
            citations=citations,
            query=query,
            total_results=total,
        )

    async def get_paper_by_id(
        self,
        paper_id: str,
        fields: Optional[list[str]] = None,
        strict_validation: bool = True,
    ) -> Optional[CitationCard]:
        """Retrieve a specific paper by ID.

        Args:
            paper_id: Paper ID (e.g., "CorpusId:12345678", "DOI:10.1234/...")
            fields: Fields to retrieve
            strict_validation: If True, validate citation has stable identifiers

        Returns:
            CitationCard if found, None otherwise

        Example:
            ```python
            paper = await tool.get_paper_by_id("CorpusId:12345678")
            paper = await tool.get_paper_by_id("DOI:10.1038/s41586-021-03819-2")
            ```
        """
        fields = fields or self.DEFAULT_FIELDS

        # URL-encode paper ID
        encoded_id = paper_id.replace("/", "%2F")

        try:
            data = await self._make_request(
                f"/graph/v1/paper/{encoded_id}",
                params={"fields": ",".join(fields)},
            )
            return self._paper_to_citation(data, strict_validation=strict_validation)
        except aiohttp.ClientResponseError as e:
            if e.status == 404:
                return None
            raise

    async def get_papers_by_ids(
        self,
        paper_ids: list[str],
        fields: Optional[list[str]] = None,
    ) -> list[CitationCard]:
        """Retrieve multiple papers by their IDs.

        This method includes built-in rate limiting and batching.

        Args:
            paper_ids: List of paper IDs
            fields: Fields to retrieve

        Returns:
            List of CitationCards (missing papers are skipped)
        """
        fields = fields or self.DEFAULT_FIELDS
        citations = []

        # Process in batches to respect rate limits
        batch_size = 3  # Conservative batch size

        for i in range(0, len(paper_ids), batch_size):
            batch = paper_ids[i : i + batch_size]

            # Fetch papers concurrently with semaphore
            semaphore = asyncio.Semaphore(3)

            async def fetch_with_limit(paper_id: str) -> Optional[CitationCard]:
                async with semaphore:
                    return await self.get_paper_by_id(paper_id, fields)

            tasks = [fetch_with_limit(pid) for pid in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for result in results:
                if isinstance(result, CitationCard):
                    citations.append(result)
                # Skip exceptions and None results

            # Small delay between batches
            if i + batch_size < len(paper_ids):
                await asyncio.sleep(0.5)

        return citations

    async def get_citations_for_paper(
        self,
        paper_id: str,
        limit: int = 100,
    ) -> CitationCollection:
        """Get papers that cite the given paper.

        Args:
            paper_id: Paper ID
            limit: Maximum number of citing papers

        Returns:
            CitationCollection of citing papers
        """
        encoded_id = paper_id.replace("/", "%2F")

        params = {
            "fields": ",".join(self.DEFAULT_FIELDS),
            "limit": min(limit, 1000),
        }

        data = await self._make_request(
            f"/graph/v1/paper/{encoded_id}/citations",
            params,
        )

        papers = [item.get("citingPaper", {}) for item in data.get("data", [])]
        total = data.get("total", 0)

        citations = [self._paper_to_citation(paper) for paper in papers if paper]

        return CitationCollection(
            citations=citations,
            query=f"citations_for:{paper_id}",
            total_results=total,
        )

    async def get_references_for_paper(
        self,
        paper_id: str,
        limit: int = 100,
    ) -> CitationCollection:
        """Get papers referenced by the given paper.

        Args:
            paper_id: Paper ID
            limit: Maximum number of references

        Returns:
            CitationCollection of referenced papers
        """
        encoded_id = paper_id.replace("/", "%2F")

        params = {
            "fields": ",".join(self.DEFAULT_FIELDS),
            "limit": min(limit, 1000),
        }

        data = await self._make_request(
            f"/graph/v1/paper/{encoded_id}/references",
            params,
        )

        papers = [item.get("citedPaper", {}) for item in data.get("data", [])]
        total = data.get("total", 0)

        citations = [self._paper_to_citation(paper) for paper in papers if paper]

        return CitationCollection(
            citations=citations,
            query=f"references_for:{paper_id}",
            total_results=total,
        )

    async def close(self) -> None:
        """Close the HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    async def __aenter__(self) -> "SemanticScholarTool":
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.close()
