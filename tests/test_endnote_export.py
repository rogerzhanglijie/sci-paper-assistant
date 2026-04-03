"""Minimal EndNote export tests."""

from pathlib import Path

from paper_agent.formatters.sci_formatter import SCIFormatter
from paper_agent.models.citations import CitationCard, CitationCollection


def _sample_citations() -> CitationCollection:
    return CitationCollection(
        citations=[
            CitationCard(
                paper_id="PMID:999",
                external_ids={"PubMed": "999", "DOI": "10.1000/nine"},
                title="EndNote Test Paper",
                authors=["Alice Smith", "Bob Lee"],
                year=2024,
                venue="Nature Medicine",
                url="https://pubmed.ncbi.nlm.nih.gov/999/",
            )
        ]
    )


def test_endnote_export_text_and_file(tmp_path: Path):
    citations = _sample_citations()
    formatter = SCIFormatter()
    result = formatter.format(
        introduction="A key finding is reported [PMID:999].",
        citations=citations,
        custom_outline=["Background"],
    )

    endnote_text = result.get_endnote_text(citations)
    assert "%0 Journal Article" in endnote_text
    assert "%A Alice Smith" in endnote_text
    assert "%T EndNote Test Paper" in endnote_text
    assert "%M 999" in endnote_text

    out_file = tmp_path / "refs.enw"
    result.save_endnote_file(str(out_file), citations)
    assert out_file.exists()
    assert "%T EndNote Test Paper" in out_file.read_text(encoding="utf-8")
