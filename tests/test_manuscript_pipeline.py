"""Tests for 11-agent manuscript pipeline (Nature Medicine example)."""

import zipfile
from pathlib import Path

import pytest

from paper_agent.manuscript.pipeline import Manuscript11AgentPipeline, ResultMetric, StudySpec
from paper_agent.models.citations import CitationCard, CitationCollection, VerificationStatus
from paper_agent.workflow.state import AgentState


def _make_verified_citations(n: int) -> CitationCollection:
    citations = []
    for i in range(1, n + 1):
        pmid = str(100000 + i)
        citations.append(
            CitationCard(
                paper_id=f"PMID:{pmid}",
                external_ids={"PubMed": pmid, "DOI": f"10.1000/test-{i}"},
                title=f"Test Clinical Paper {i}",
                authors=[f"Author {i}"],
                year=2020 + (i % 5),
                venue="Nature Medicine",
                abstract=f"Key finding {i} for clinical decision support.",
                verification_status=VerificationStatus.VERIFIED,
                is_valid_for_use=True,
            )
        )
    return CitationCollection(citations=citations, query="test", total_results=n)


async def _fake_evidence_provider(_topic: str, _outline: list[str], max_citations: int) -> CitationCollection:
    # Return extra citations so the pipeline can choose/replace as needed.
    return _make_verified_citations(max(max_citations + 2, 12))


async def _fake_intro_writer(state: AgentState, required_count: int) -> str:
    ids = [c.paper_id for c in state.citations.citations[:required_count]]
    return " ".join(
        f"Evidence block {i + 1} supports the hypothesis [{cid}]."
        for i, cid in enumerate(ids)
    )


@pytest.mark.asyncio
async def test_nature_medicine_pipeline_end_to_end():
    pipeline = Manuscript11AgentPipeline(
        evidence_provider=_fake_evidence_provider,
        introduction_writer=_fake_intro_writer,
    )
    spec = StudySpec(
        topic="foundation models for clinical decision support",
        journal="Nature Medicine",
        max_citations=6,
        objective="To evaluate clinical utility and safety characteristics.",
        result_metrics=[
            ResultMetric(
                endpoint="Primary endpoint (AUROC)",
                intervention="0.81",
                comparator="0.73",
                effect_size="Δ=0.08",
                ci95="0.04 to 0.12",
                p_value="<0.001",
                chart_type="forest",
            )
        ],
        key_results=[
            "Primary endpoint improved compared with baseline workflow.",
            "Calibration remained stable across sensitivity analyses.",
        ],
        limitations=[
            "Single-country deployment",
            "Retrospective design in part of the cohort",
        ],
    )

    package = await pipeline.build(spec)

    assert package.journal == "Nature Medicine"
    assert len(package.citation_map) == 6
    assert "## Introduction" in package.get_full_text()
    assert "%0 Journal Article" in package.endnote_text
    assert "Background:" in package.abstract
    assert "Display order and in-text linking strategy" in package.results_display_logic
    assert "Figure 1" in package.figure_plan
    assert "Table 1" in package.table_plan
    assert "Dear Editor" in package.cover_letter
    assert "Submission Checklist" in package.submission_checklist
    assert package.qa_issues == []


@pytest.mark.asyncio
async def test_unknown_journal_falls_back_to_nature_medicine_template():
    pipeline = Manuscript11AgentPipeline(
        evidence_provider=_fake_evidence_provider,
        introduction_writer=_fake_intro_writer,
    )
    spec = StudySpec(
        topic="clinical AI safety",
        journal="Unknown Journal",
        max_citations=4,
    )

    package = await pipeline.build(spec)

    assert package.journal == "Nature Medicine"
    assert len(package.citation_map) == 4
    assert package.qa_issues == []


@pytest.mark.asyncio
async def test_nature_communications_template_works():
    pipeline = Manuscript11AgentPipeline(
        evidence_provider=_fake_evidence_provider,
        introduction_writer=_fake_intro_writer,
    )
    spec = StudySpec(
        topic="AIDD for kinase inhibitors",
        journal="Nature Communications",
        max_citations=5,
    )
    package = await pipeline.build(spec)

    assert package.journal == "Nature Communications"
    assert "Summary:" in package.abstract
    assert "Figure Assets" in package.get_full_text()
    assert package.qa_issues == []


@pytest.mark.asyncio
async def test_manuscript_package_save_outputs(tmp_path: Path):
    pipeline = Manuscript11AgentPipeline(
        evidence_provider=_fake_evidence_provider,
        introduction_writer=_fake_intro_writer,
    )
    spec = StudySpec(
        topic="clinical decision support deployment",
        journal="Nature Medicine",
        max_citations=5,
    )
    package = await pipeline.build(spec)
    files = package.save(str(tmp_path))

    assert Path(files["manuscript"]).exists()
    assert Path(files["manuscript_docx"]).exists()
    assert Path(files["endnote"]).exists()
    assert Path(files["citations"]).exists()
    assert Path(files["qa_report"]).exists()
    assert Path(files["results_display_logic"]).exists()
    assert Path(files["figure_plan"]).exists()
    assert Path(files["table_plan"]).exists()
    assert Path(files["figure_assets"]).exists()
    assert Path(files["generated_result_charts"]).exists()
    assert Path(files["cover_letter"]).exists()
    assert Path(files["highlights"]).exists()
    assert Path(files["submission_checklist"]).exists()

    endnote_content = Path(files["endnote"]).read_text(encoding="utf-8")
    assert "%0 Journal Article" in endnote_content
    generated_chart_text = Path(files["generated_result_charts"]).read_text(encoding="utf-8")
    assert "Figure R1." in generated_chart_text
    assert "95% confidence intervals" in generated_chart_text

    with zipfile.ZipFile(files["manuscript_docx"], "r") as zf:
        names = set(zf.namelist())
    assert "[Content_Types].xml" in names
    assert "word/document.xml" in names
    assert "word/_rels/document.xml.rels" in names
    assert any(name.startswith("word/media/") for name in names)
