"""Citation data models for zero-hallucination paper generation.

This module defines the core data structures for storing and validating academic
citations. All citation data must be sourced from real APIs (Semantic Scholar)
and stored in these structured formats before being used in text generation.

HARD RULES - Zero Hallucination Guarantee:
1. NEVER hallucinate DOI, PMID, page numbers, or author information
2. ALWAYS verify against trusted sources when possible
3. Mark missing fields explicitly rather than guessing
4. Only use citations that pass validation checks
"""

from __future__ import annotations

import json
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Union

from pydantic import BaseModel, Field, field_validator


class VerificationStatus(str, Enum):
    """Verification status for citation data."""
    VERIFIED = "verified"      # Confirmed against trusted source (PubMed/Crossref)
    UNVERIFIED = "unverified"  # From API but not independently verified
    MISSING = "missing"        # Field is explicitly missing (not guessed)
    INVALID = "invalid"        # Failed validation check


class CitationCard(BaseModel):
    """Standardized citation card for academic papers.

    This model ensures all citation information is structured and traceable
    to its source. Zero-hallucination guarantee: all fields must be
    populated from actual API responses, never LLM-generated.

    HARD RULES:
    - NEVER hallucinate DOI, PMID, page numbers, or author information
    - Mark missing fields explicitly (verification_status)
    - Only use citations with verified identifiers

    Attributes:
        paper_id: Semantic Scholar paper ID (e.g., "CorpusId:12345678")
        title: Paper title
        authors: List of author names
        year: Publication year
        venue: Publication venue (journal/conference)
        abstract: Full paper abstract from source
        tldr: Semantic Scholar's auto-generated TLDR summary
        citation_count: Number of citations (for relevance assessment)
        url: Link to paper (Semantic Scholar or external)
        external_ids: Dictionary of external IDs (DOI, PubMed, arXiv)
        key_contribution: Extracted core contribution (populated by LLM analysis)
        relevance_score: Relevance to topic (0.0-1.0, computed or assigned)
        verification_status: Whether citation data has been verified
        validation_errors: List of validation issues found
        is_valid_for_use: Whether this citation passes all validation checks
    """

    # Core identification
    paper_id: str = Field(..., description="Semantic Scholar paper ID")
    external_ids: dict[str, Any] = Field(
        default_factory=dict,
        description="External IDs: DOI, PubMed, arXiv, etc."
    )

    # Bibliographic info (from API)
    title: str = Field(..., description="Paper title")
    authors: list[str] = Field(default_factory=list, description="Author names")
    year: Optional[int] = Field(None, description="Publication year")
    venue: Optional[str] = Field(None, description="Journal or conference name")

    # Content (from API)
    abstract: Optional[str] = Field(None, description="Full paper abstract")
    tldr: Optional[str] = Field(None, description="Semantic Scholar TLDR summary")

    # Metadata (from API)
    citation_count: int = Field(0, description="Number of citations")
    reference_count: int = Field(0, description="Number of references")
    influential_citation_count: int = Field(0, description="Influential citations")
    url: Optional[str] = Field(None, description="URL to paper")
    pdf_url: Optional[str] = Field(None, description="Direct PDF URL if available")
    is_open_access: bool = Field(False, description="Whether paper is open access")

    # Analysis fields (populated during workflow)
    key_contribution: Optional[str] = Field(
        None,
        description="Core contribution extracted from abstract"
    )
    relevance_score: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Relevance score (0.0-1.0)"
    )

    # Validation fields (zero-hallucination guarantee)
    verification_status: VerificationStatus = Field(
        default=VerificationStatus.UNVERIFIED,
        description="Verification status of citation data"
    )
    validation_errors: list[str] = Field(
        default_factory=list,
        description="List of validation issues"
    )
    is_valid_for_use: bool = Field(
        default=True,
        description="Whether citation passes validation checks"
    )

    @field_validator("year")
    @classmethod
    def validate_year(cls, v: Optional[int]) -> Optional[int]:
        """Validate year is reasonable."""
        if v is not None:
            current_year = datetime.now().year
            if v < 1800 or v > current_year + 1:
                raise ValueError(f"Year {v} is out of reasonable range")
        return v

    @field_validator("relevance_score")
    @classmethod
    def validate_relevance(cls, v: Optional[float]) -> Optional[float]:
        """Ensure relevance score is in valid range."""
        if v is not None and (v < 0.0 or v > 1.0):
            raise ValueError("Relevance score must be between 0.0 and 1.0")
        return v

    def to_citation_string(self, style: str = "apa", number: Optional[int] = None) -> str:
        """Generate formatted citation string.

        Args:
            style: Citation style ("apa", "mla", "ieee", "sci")
            number: Citation number for SCI format

        Returns:
            Formatted citation string
        """
        authors_str = ", ".join(self.authors[:3])
        if len(self.authors) > 3:
            authors_str += " et al."

        if style == "apa":
            return f"{authors_str} ({self.year}). {self.title}. {self.venue or ''}."
        elif style == "ieee":
            return f"[{self.paper_id}] {authors_str}, \"{self.title},\" {self.venue or ''}, {self.year}."
        elif style == "sci" and number is not None:
            # SCI format: [number] Authors. Title. Journal, Year, Volume, Pages.
            return f"[{number}] {authors_str}. {self.title}. {self.venue or ''}, {self.year}."
        else:
            return f"{authors_str}. \"{self.title}.\" {self.venue or ''}, {self.year}."

    def get_best_summary(self) -> str:
        """Get best available summary for this paper.

        Returns TLDR if available, otherwise abstract, otherwise title.
        """
        if self.tldr:
            return self.tldr
        if self.abstract:
            return self.abstract
        return self.title

    def model_dump_json_pretty(self) -> str:
        """Export as pretty-printed JSON."""
        return json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False)

    def get_stable_identifier(self) -> Optional[str]:
        """Get the most stable identifier available.

        Returns DOI if available, then PMID, then paper_id.
        Returns None if no stable identifier exists.
        """
        doi = self.external_ids.get("DOI")
        pmid = self.external_ids.get("PubMed")

        if doi:
            return f"DOI:{str(doi)}"
        if pmid:
            return f"PMID:{str(pmid)}"
        # CorpusId is less stable but better than nothing
        if self.paper_id.startswith("CorpusId:"):
            return self.paper_id
        return None

    def has_verified_identifier(self) -> bool:
        """Check if citation has a verified stable identifier.

        Returns True if DOI or PMID is present.
        """
        doi = self.external_ids.get("DOI")
        pmid = self.external_ids.get("PubMed")
        return bool(doi) or bool(pmid)

    def get_missing_fields(self) -> list[str]:
        """Return list of missing critical fields.

        Hard Rule: Missing fields are reported, never guessed.
        """
        missing = []
        if not self.title:
            missing.append("title")
        if not self.authors:
            missing.append("authors")
        if not self.year:
            missing.append("year")
        if not self.has_verified_identifier():
            missing.append("stable_identifier (DOI or PMID)")
        return missing

    def mark_invalid(self, reason: str) -> None:
        """Mark this citation as invalid with reason."""
        self.is_valid_for_use = False
        self.validation_errors.append(reason)
        self.verification_status = VerificationStatus.INVALID

    def can_be_used(self) -> bool:
        """Check if this citation can be safely used.

        Returns True only if:
        - Has title, authors, year
        - Has verified identifier (DOI or PMID)
        - No validation errors
        - Not marked as invalid
        """
        if not self.is_valid_for_use:
            return False
        if self.validation_errors:
            return False
        if not self.title or not self.authors or not self.year:
            return False
        return self.has_verified_identifier()


class CitationCollection(BaseModel):
    """Collection of citations with metadata and validation.

    This class manages a set of citations retrieved for a specific topic,
    providing methods for validation, serialization, and cross-referencing.

    Attributes:
        citations: List of CitationCard objects
        query: Original search query or topic
        retrieved_at: Timestamp when citations were retrieved
        total_results: Total number of results available from API
    """

    citations: list[CitationCard] = Field(default_factory=list)
    query: str = Field(default="", description="Original search query")
    retrieved_at: datetime = Field(
        default_factory=datetime.now,
        description="Retrieval timestamp"
    )
    total_results: Optional[int] = Field(None, description="Total API results available")

    def add_citation(self, citation: CitationCard) -> None:
        """Add a citation to the collection."""
        self.citations.append(citation)

    def get_by_id(self, paper_id: str) -> Optional[CitationCard]:
        """Get citation by paper ID."""
        for citation in self.citations:
            if citation.paper_id == paper_id:
                return citation
        return None

    def get_by_doi(self, doi: str) -> Optional[CitationCard]:
        """Get citation by DOI."""
        for citation in self.citations:
            if citation.external_ids.get("DOI") == doi:
                return citation
        return None

    def validate_completeness(self) -> dict[str, Any]:
        """Validate that all citations have required fields.

        Returns:
            Dictionary with validation results
        """
        issues = []
        valid_count = 0

        for i, citation in enumerate(self.citations):
            citation_issues = []

            if not citation.title:
                citation_issues.append("missing title")
            if not citation.authors:
                citation_issues.append("missing authors")
            if not citation.abstract and not citation.tldr:
                citation_issues.append("missing abstract/tldr")

            if citation_issues:
                issues.append({
                    "index": i,
                    "paper_id": citation.paper_id,
                    "issues": citation_issues
                })
            else:
                valid_count += 1

        return {
            "valid": len(issues) == 0,
            "total": len(self.citations),
            "valid_count": valid_count,
            "issues": issues
        }

    def get_citation_ids(self) -> set[str]:
        """Get set of all citation IDs for cross-validation."""
        return {c.paper_id for c in self.citations}

    def get_valid_citations(self) -> list[CitationCard]:
        """Get only citations that pass validation checks."""
        return [c for c in self.citations if c.can_be_used()]

    def get_invalid_citations(self) -> list[CitationCard]:
        """Get citations that failed validation."""
        return [c for c in self.citations if not c.can_be_used()]

    def filter_valid_only(self) -> "CitationCollection":
        """Return new collection with only valid citations."""
        valid = self.get_valid_citations()
        return CitationCollection(
            citations=valid,
            query=f"{self.query} (valid only)",
            retrieved_at=self.retrieved_at,
            total_results=len(valid),
        )

    def validate_strict(self) -> dict[str, Any]:
        """Strict validation with zero-hallucination rules.

        Returns:
            Dictionary with validation results
        """
        issues = []
        valid_count = 0
        invalid_count = 0

        for i, citation in enumerate(self.citations):
            citation_issues = []

            # Check critical fields (HARD RULE: must not hallucinate)
            if not citation.title:
                citation_issues.append("missing title - CRITICAL")
            if not citation.authors:
                citation_issues.append("missing authors - CRITICAL")
            if not citation.year:
                citation_issues.append("missing year - CRITICAL")

            # Check for stable identifier (HARD RULE: must have DOI or PMID)
            if not citation.has_verified_identifier():
                citation_issues.append("missing stable identifier (DOI or PMID) - CRITICAL")

            # Check for validation errors
            if citation.validation_errors:
                citation_issues.extend(citation.validation_errors)

            if citation_issues:
                issues.append({
                    "index": i,
                    "paper_id": citation.paper_id,
                    "title": citation.title[:50] + "..." if citation.title else "N/A",
                    "issues": citation_issues,
                })
                invalid_count += 1
            else:
                valid_count += 1

        return {
            "valid": invalid_count == 0,
            "total": len(self.citations),
            "valid_count": valid_count,
            "invalid_count": invalid_count,
            "issues": issues,
            "zero_hallucination_pass": invalid_count == 0,
        }

    def filter_by_year(
        self, min_year: Optional[int] = None, max_year: Optional[int] = None
    ) -> CitationCollection:
        """Filter citations by publication year range."""
        filtered = [
            c
            for c in self.citations
            if (min_year is None or (c.year and c.year >= min_year))
            and (max_year is None or (c.year and c.year <= max_year))
        ]
        return CitationCollection(
            citations=filtered,
            query=f"{self.query} (filtered {min_year}-{max_year})",
            total_results=len(filtered),
        )

    def sort_by_citations(self, descending: bool = True) -> CitationCollection:
        """Sort citations by citation count."""
        sorted_citations = sorted(
            self.citations,
            key=lambda c: c.citation_count,
            reverse=descending
        )
        return CitationCollection(
            citations=sorted_citations,
            query=self.query,
            retrieved_at=self.retrieved_at,
            total_results=self.total_results
        )

    def to_json_file(self, path: "Union[str, Path]") -> None:
        """Export collection to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "query": self.query,
            "retrieved_at": self.retrieved_at.isoformat(),
            "total_results": self.total_results,
            "citations": [c.model_dump(mode="json") for c in self.citations]
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def from_json_file(cls, path: "Union[str, Path]") -> "CitationCollection":
        """Load collection from JSON file."""
        path = Path(path)

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        citations = [CitationCard(**c) for c in data["citations"]]
        return cls(
            citations=citations,
            query=data.get("query", ""),
            retrieved_at=datetime.fromisoformat(data["retrieved_at"]),
            total_results=data.get("total_results")
        )

    def __len__(self) -> int:
        return len(self.citations)

    def __iter__(self):
        return iter(self.citations)

    def __getitem__(self, index: int) -> CitationCard:
        return self.citations[index]
