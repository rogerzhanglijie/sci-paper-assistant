"""SCI paper format formatter.

Generates SCI-style introduction with numbered citations and references.
"""

import re
from pathlib import Path
from typing import Optional

from paper_agent.models.citations import CitationCard, CitationCollection


class SCIFormatter:
    """Formatter for SCI paper introduction format.

    Generates:
    1. Introduction with numbered citations [1], [2], etc.
    2. References section at the end

    Example:
        >>> formatter = SCIFormatter()
        >>> result = formatter.format(introduction, citations)
        >>> print(result.introduction_with_citations)
        >>> print(result.references)
    """

    def __init__(self, citation_style: str = "sci"):
        """Initialize formatter.

        Args:
            citation_style: Style for formatting citations
        """
        self.citation_style = citation_style

    def format(
        self,
        introduction: str,
        citations: CitationCollection,
        custom_outline: Optional[list[str]] = None
    ) -> "SCIFormattedResult":
        """Format introduction and generate references.

        Args:
            introduction: Raw introduction text with paper_ids
            citations: Collection of citations
            custom_outline: Optional custom outline to include

        Returns:
            Formatted result with introduction and references
        """
        # Extract citations from text and assign numbers
        citation_map = self._build_citation_map(introduction, citations)

        # Replace paper_ids with numbered citations
        intro_with_numbers = self._replace_with_numbers(introduction, citation_map)

        # Generate references section
        references = self._generate_references(citations, citation_map)

        # Generate outline section if provided
        outline_section = ""
        if custom_outline:
            outline_section = self._format_outline(custom_outline)

        return SCIFormattedResult(
            introduction_raw=introduction,
            introduction_with_citations=intro_with_numbers,
            references=references,
            outline=outline_section,
            citation_map=citation_map,
            citation_count=len(citation_map),
        )

    def _build_citation_map(
        self,
        introduction: str,
        citations: CitationCollection
    ) -> dict[str, int]:
        """Build mapping from paper_id to citation number.

        Numbers are assigned based on first appearance in text.

        Args:
            introduction: Introduction text
            citations: Citation collection

        Returns:
            Dictionary mapping paper_id to citation number
        """
        # Find all citation references in order of appearance
        # Pattern matches [CorpusId:XXX] or [DOI:XXX] etc.
        pattern = r'\[([^\]]+)\]'
        matches = re.findall(pattern, introduction)

        citation_map = {}
        current_number = 1

        for match in matches:
            # Check if this is a valid citation ID
            citation = citations.get_by_id(match)
            if not citation:
                # Try external IDs (DOI, etc.)
                for c in citations.citations:
                    if match in c.external_ids.values():
                        citation = c
                        break

            if citation and citation.paper_id not in citation_map:
                citation_map[citation.paper_id] = current_number
                current_number += 1

        return citation_map

    def _replace_with_numbers(
        self,
        introduction: str,
        citation_map: dict[str, int]
    ) -> str:
        """Replace paper_ids with numbered citations.

        Args:
            introduction: Original introduction
            citation_map: Mapping from paper_id to number

        Returns:
            Introduction with numbered citations
        """
        result = introduction

        # Sort by value (number) in reverse to avoid replacement issues
        for paper_id, number in sorted(citation_map.items(), key=lambda x: x[1], reverse=True):
            # Replace the full citation reference
            pattern = rf'\[{re.escape(paper_id)}\]'
            result = re.sub(pattern, f'[{number}]', result)

        return result

    def _generate_references(
        self,
        citations: CitationCollection,
        citation_map: dict[str, int]
    ) -> str:
        """Generate formatted references section.

        Args:
            citations: Citation collection
            citation_map: Mapping from paper_id to number

        Returns:
            Formatted references section
        """
        if not citation_map:
            return ""

        # Sort by citation number
        sorted_citations = sorted(citation_map.items(), key=lambda x: x[1])

        lines = ["References", "=" * 50, ""]

        for paper_id, number in sorted_citations:
            citation = citations.get_by_id(paper_id)
            if citation:
                ref_line = citation.to_citation_string(style="sci", number=number)
                lines.append(ref_line)

        return "\n".join(lines)

    def _format_outline(self, outline: list[str]) -> str:
        """Format outline section.

        Args:
            outline: List of outline points

        Returns:
            Formatted outline string
        """
        lines = ["Outline", "=" * 50, ""]
        for i, point in enumerate(outline, 1):
            lines.append(f"{i}. {point}")
        return "\n".join(lines)


class SCIFormattedResult:
    """Result of SCI formatting.

    Attributes:
        introduction_raw: Original introduction with paper_ids
        introduction_with_citations: Introduction with numbered citations
        references: Formatted references section
        outline: Formatted outline section
        citation_map: Mapping from paper_id to citation number
        citation_count: Number of citations used
    """

    def __init__(
        self,
        introduction_raw: str,
        introduction_with_citations: str,
        references: str,
        outline: str,
        citation_map: dict[str, int],
        citation_count: int,
    ):
        self.introduction_raw = introduction_raw
        self.introduction_with_citations = introduction_with_citations
        self.references = references
        self.outline = outline
        self.citation_map = citation_map
        self.citation_count = citation_count

    def get_full_text(self) -> str:
        """Get complete formatted text including all sections."""
        sections = []

        if self.outline:
            sections.append(self.outline)
            sections.append("")

        sections.append("Introduction")
        sections.append("=" * 50)
        sections.append("")
        sections.append(self.introduction_with_citations)
        sections.append("")
        sections.append(self.references)

        return "\n".join(sections)

    def get_endnote_text(self, citations: CitationCollection) -> str:
        """Get EndNote tagged text (.enw style) for used citations only."""
        if not self.citation_map:
            return ""

        # Sort by citation order in text
        sorted_citations = sorted(self.citation_map.items(), key=lambda x: x[1])
        entries: list[str] = []

        for paper_id, _number in sorted_citations:
            citation = citations.get_by_id(paper_id)
            if not citation:
                continue

            lines = ["%0 Journal Article"]

            for author in citation.authors:
                if author:
                    lines.append(f"%A {author}")

            if citation.year:
                lines.append(f"%D {citation.year}")
            if citation.title:
                lines.append(f"%T {citation.title}")
            if citation.venue:
                lines.append(f"%J {citation.venue}")
            if citation.url:
                lines.append(f"%U {citation.url}")

            doi = citation.external_ids.get("DOI")
            pmid = citation.external_ids.get("PubMed")
            if doi:
                lines.append(f"%R {doi}")
            if pmid:
                lines.append(f"%M {pmid}")

            # EndNote record separator
            lines.append("")
            entries.append("\n".join(lines))

        return "\n".join(entries).strip() + ("\n" if entries else "")

    def save_endnote_file(self, filepath: str, citations: CitationCollection) -> None:
        """Save EndNote file for the citations referenced in introduction."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = self.get_endnote_text(citations)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

    def save_to_file(self, filepath: str) -> None:
        """Save formatted result to file.

        Args:
            filepath: Path to save file
        """
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(self.get_full_text())
