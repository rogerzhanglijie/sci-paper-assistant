"""Citation validation tool for zero-hallucination guarantee.

This module provides strict validation of citation data against trusted sources.
It ensures all citation information is verified and marks missing fields explicitly.

Hard Rules:
1. NEVER hallucinate DOI, page numbers, or author information
2. ALWAYS verify against trusted sources (PubMed, Crossref, Semantic Scholar)
3. Mark missing fields as "MISSING" rather than guessing
4. Reject citations that fail basic authenticity checks
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

import aiohttp
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)


class ValidationStatus(Enum):
    """Validation status for a citation field."""
    VERIFIED = "verified"      # Confirmed against trusted source
    PROVIDED = "provided"      # From API but not independently verified
    MISSING = "missing"        # Field is missing (not guessed)
    MISMATCH = "mismatch"      # Data mismatch between sources


class TrustLevel(Enum):
    """Trust level for a citation source."""
    HIGH = "high"      # PubMed, Crossref, official journal APIs
    MEDIUM = "medium"  # Semantic Scholar, other aggregators
    LOW = "low"        # Unverified or incomplete data
    UNTRUSTED = "untrusted"  # Should not be used


@dataclass
class FieldValidation:
    """Validation result for a single field."""
    value: Optional[Any]
    status: ValidationStatus
    source: str  # Where this field came from
    note: Optional[str] = None  # Additional info (e.g., "DOI not found in PubMed")


@dataclass
class CitationValidationResult:
    """Complete validation result for a citation."""
    paper_id: str
    is_valid: bool
    trust_level: TrustLevel
    title: FieldValidation
    authors: FieldValidation
    year: FieldValidation
    venue: FieldValidation
    doi: FieldValidation
    pmid: FieldValidation
    validation_errors: list[str]
    raw_data: dict[str, Any]  # Original data for debugging

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "paper_id": self.paper_id,
            "is_valid": self.is_valid,
            "trust_level": self.trust_level.value,
            "title": {
                "value": self.title.value,
                "status": self.title.status.value,
                "source": self.title.source,
            },
            "authors": {
                "value": self.authors.value,
                "status": self.authors.status.value,
                "source": self.authors.source,
            },
            "year": {
                "value": self.year.value,
                "status": self.year.status.value,
                "source": self.year.source,
            },
            "venue": {
                "value": self.venue.value,
                "status": self.venue.status.value,
                "source": self.venue.source,
            },
            "doi": {
                "value": self.doi.value,
                "status": self.doi.status.value,
                "source": self.doi.source,
            },
            "pmid": {
                "value": self.pmid.value,
                "status": self.pmid.status.value,
                "source": self.pmid.source,
            },
            "validation_errors": self.validation_errors,
        }


class CitationValidator:
    """Validator for academic citations.

    Performs strict validation against multiple trusted sources:
    - PubMed (for biomedical literature)
    - Crossref (for DOI resolution)
    - Semantic Scholar (as primary aggregator)

    Hard Rule: Missing data is marked as MISSING, never guessed.
    """

    # Trusted source URLs
    PUBMED_API = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    CROSSREF_API = "https://api.crossref.org/works"

    def __init__(self, timeout: int = 30):
        """Initialize validator.

        Args:
            timeout: Request timeout in seconds
        """
        self.timeout = timeout
        self._session: Optional[aiohttp.ClientSession] = None

    def _get_session(self) -> aiohttp.ClientSession:
        """Get or create HTTP session."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout),
                headers={"Accept": "application/json"},
            )
        return self._session

    @retry(
        retry=retry_if_exception_type((aiohttp.ClientError, asyncio.TimeoutError)),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
    )
    async def _fetch_pubmed(self, pmid: str) -> Optional[dict[str, Any]]:
        """Fetch paper data from PubMed by PMID.

        Args:
            pmid: PubMed ID

        Returns:
            Paper data if found, None otherwise
        """
        session = self._get_session()
        url = f"{self.PUBMED_API}/esummary.fcgi"
        params = {
            "db": "pubmed",
            "id": pmid,
            "retmode": "json",
        }

        try:
            async with session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    result = data.get("result", {})
                    if pmid in result and pmid != "uids":
                        return result[pmid]
                return None
        except Exception:
            return None

    @retry(
        retry=retry_if_exception_type((aiohttp.ClientError, asyncio.TimeoutError)),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
    )
    async def _fetch_crossref(self, doi: str) -> Optional[dict[str, Any]]:
        """Fetch paper data from Crossref by DOI.

        Args:
            doi: DOI string

        Returns:
            Paper data if found, None otherwise
        """
        session = self._get_session()
        url = f"{self.CROSSREF_API}/{doi}"

        try:
            async with session.get(url) as response:
                if response.status == 200:
                    data = await response.json()
                    return data.get("message", {})
                return None
        except Exception:
            return None

    async def validate_citation(
        self,
        paper_data: dict[str, Any],
        verify_against: list[str] = None,
        require_verified_identifier: bool = True,
    ) -> CitationValidationResult:
        """Validate citation data against trusted sources.

        This method applies the HARD RULE: never guess missing information.
        Missing fields are explicitly marked as MISSING.

        Args:
            paper_data: Raw paper data (e.g., from Semantic Scholar)
            verify_against: List of sources to verify against ("pubmed", "crossref")

        Returns:
            CitationValidationResult with validation status
        """
        verify_against = verify_against or []
        paper_id = paper_data.get("paperId", "unknown")
        external_ids = paper_data.get("externalIds", {}) or {}

        # Extract basic info from primary source
        title = paper_data.get("title", "").strip()
        authors = []
        for author in paper_data.get("authors", []):
            if isinstance(author, dict):
                name = author.get("name", "").strip()
                if name:
                    authors.append(name)
            elif isinstance(author, str):
                authors.append(author.strip())

        year = paper_data.get("year")
        venue = paper_data.get("venue", "").strip() if paper_data.get("venue") else None
        doi = external_ids.get("DOI", "").strip() if external_ids.get("DOI") else None
        pmid = external_ids.get("PubMed", "").strip() if external_ids.get("PubMed") else None

        # Initialize validation fields
        title_field = FieldValidation(
            value=title if title else None,
            status=ValidationStatus.PROVIDED if title else ValidationStatus.MISSING,
            source="semantic_scholar"
        )
        authors_field = FieldValidation(
            value=authors if authors else None,
            status=ValidationStatus.PROVIDED if authors else ValidationStatus.MISSING,
            source="semantic_scholar"
        )
        year_field = FieldValidation(
            value=year,
            status=ValidationStatus.PROVIDED if year else ValidationStatus.MISSING,
            source="semantic_scholar"
        )
        venue_field = FieldValidation(
            value=venue if venue else None,
            status=ValidationStatus.PROVIDED if venue else ValidationStatus.MISSING,
            source="semantic_scholar"
        )
        doi_field = FieldValidation(
            value=doi,
            status=ValidationStatus.PROVIDED if doi else ValidationStatus.MISSING,
            source="semantic_scholar"
        )
        pmid_field = FieldValidation(
            value=pmid,
            status=ValidationStatus.PROVIDED if pmid else ValidationStatus.MISSING,
            source="semantic_scholar"
        )

        validation_errors = []

        # Verify against PubMed if PMID available
        if pmid and "pubmed" in verify_against:
            pubmed_data = await self._fetch_pubmed(pmid)
            if pubmed_data:
                pmid_field.status = ValidationStatus.VERIFIED
                pmid_field.source = "pubmed"
                # Verify title matches
                pubmed_title = pubmed_data.get("title", "").strip()
                if pubmed_title and title:
                    # Allow for minor differences (case, whitespace)
                    if self._normalize_title(pubmed_title) != self._normalize_title(title):
                        validation_errors.append(
                            f"Title mismatch: Semantic Scholar vs PubMed"
                        )
                        title_field.status = ValidationStatus.MISMATCH
                    else:
                        title_field.status = ValidationStatus.VERIFIED
                        title_field.source = "pubmed"

                # Verify year matches
                pubmed_year = pubmed_data.get("pubdate", "")[:4]
                if pubmed_year.isdigit() and year:
                    if int(pubmed_year) != year:
                        validation_errors.append(
                            f"Year mismatch: SS={year}, PubMed={pubmed_year}"
                        )
                        year_field.status = ValidationStatus.MISMATCH
                    else:
                        year_field.status = ValidationStatus.VERIFIED
                        year_field.source = "pubmed"

                # Verify authors
                pubmed_authors = pubmed_data.get("authors", [])
                if pubmed_authors and authors:
                    # Check if at least one author matches
                    has_match = any(
                        any(pa.get("name", "").lower() in a.lower() for a in authors)
                        for pa in pubmed_authors[:3]
                    )
                    if not has_match:
                        validation_errors.append("Author mismatch with PubMed")
                        authors_field.status = ValidationStatus.MISMATCH
                    else:
                        authors_field.status = ValidationStatus.VERIFIED
                        authors_field.source = "pubmed"
            else:
                pmid_field.note = "PMID not found in PubMed"

        # Verify against Crossref if DOI available
        if doi and "crossref" in verify_against:
            crossref_data = await self._fetch_crossref(doi)
            if crossref_data:
                doi_field.status = ValidationStatus.VERIFIED
                doi_field.source = "crossref"
                # Verify title
                cr_title_list = crossref_data.get("title") or []
                cr_title = cr_title_list[0] if cr_title_list else None
                if cr_title and title:
                    if self._normalize_title(cr_title) != self._normalize_title(title):
                        if title_field.status != ValidationStatus.MISMATCH:
                            validation_errors.append("Title mismatch with Crossref")
                            title_field.status = ValidationStatus.MISMATCH
                    elif title_field.status == ValidationStatus.PROVIDED:
                        title_field.status = ValidationStatus.VERIFIED
                        title_field.source = "crossref"

                # Verify year
                cr_year = crossref_data.get("published-print", {}).get("date-parts", [[]])[0]
                if not cr_year:
                    cr_year = crossref_data.get("published-online", {}).get("date-parts", [[]])[0]
                if cr_year and year:
                    if cr_year[0] != year:
                        if year_field.status != ValidationStatus.MISMATCH:
                            validation_errors.append(f"Year mismatch with Crossref")
                            year_field.status = ValidationStatus.MISMATCH
                    elif year_field.status == ValidationStatus.PROVIDED:
                        year_field.status = ValidationStatus.VERIFIED
                        year_field.source = "crossref"

                # Verify venue
                cr_venue_list = crossref_data.get("container-title") or []
                cr_venue = cr_venue_list[0] if cr_venue_list else None
                if cr_venue and not venue:
                    # Only update if we had no venue before
                    venue_field.value = cr_venue
                    venue_field.status = ValidationStatus.VERIFIED
                    venue_field.source = "crossref"
            else:
                doi_field.note = "DOI not found in Crossref"

        # Determine trust level
        has_verified_id = (
            doi_field.status == ValidationStatus.VERIFIED or
            pmid_field.status == ValidationStatus.VERIFIED
        )
        has_mismatch = any(
            f.status == ValidationStatus.MISMATCH
            for f in [title_field, authors_field, year_field]
        )

        if has_mismatch:
            trust_level = TrustLevel.UNTRUSTED
        elif has_verified_id:
            trust_level = TrustLevel.HIGH
        elif doi or pmid:
            trust_level = TrustLevel.MEDIUM
        else:
            trust_level = TrustLevel.LOW

        # Determine if citation is valid
        # Minimum requirements: title, authors, year, stable identifier.
        # In strict mode, identifier must be verified against trusted sources.
        has_title = title_field.value is not None
        has_authors = authors_field.value is not None and len(authors_field.value) > 0
        has_year = year_field.value is not None
        has_identifier = doi_field.value is not None or pmid_field.value is not None
        has_verified_identifier = (
            doi_field.status == ValidationStatus.VERIFIED
            or pmid_field.status == ValidationStatus.VERIFIED
        )

        is_valid = (
            has_title and
            has_authors and
            has_year and
            has_identifier and
            (has_verified_identifier if require_verified_identifier else True) and
            trust_level != TrustLevel.UNTRUSTED
        )

        if not has_identifier:
            validation_errors.append("Missing stable identifier (DOI or PMID)")
        elif require_verified_identifier and not has_verified_identifier:
            validation_errors.append(
                "Identifier could not be verified against trusted sources"
            )

        return CitationValidationResult(
            paper_id=paper_id,
            is_valid=is_valid,
            trust_level=trust_level,
            title=title_field,
            authors=authors_field,
            year=year_field,
            venue=venue_field,
            doi=doi_field,
            pmid=pmid_field,
            validation_errors=validation_errors,
            raw_data=paper_data,
        )

    def _normalize_title(self, title: str) -> str:
        """Normalize title for comparison.

        Removes case, whitespace, and punctuation differences.
        """
        # Lowercase and remove extra whitespace
        normalized = title.lower().strip()
        # Remove common punctuation for comparison
        normalized = re.sub(r'[^\w\s]', '', normalized)
        # Normalize whitespace
        normalized = re.sub(r'\s+', ' ', normalized)
        return normalized

    async def validate_collection(
        self,
        papers_data: list[dict[str, Any]],
        verify_against: list[str] = None,
        require_verified_identifier: bool = True,
    ) -> list[CitationValidationResult]:
        """Validate multiple citations concurrently.

        Args:
            papers_data: List of paper data dictionaries
            verify_against: Sources to verify against

        Returns:
            List of validation results
        """
        semaphore = asyncio.Semaphore(3)  # Limit concurrent requests

        async def validate_one(paper: dict[str, Any]) -> CitationValidationResult:
            async with semaphore:
                return await self.validate_citation(
                    paper,
                    verify_against,
                    require_verified_identifier=require_verified_identifier,
                )

        tasks = [validate_one(paper) for paper in papers_data]
        return await asyncio.gather(*tasks)

    async def close(self) -> None:
        """Close the HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    async def __aenter__(self) -> "CitationValidator":
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.close()
