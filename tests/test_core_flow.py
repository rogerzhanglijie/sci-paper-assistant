"""Minimal core-flow tests for strict user-specified citation count behavior."""

import pytest

from paper_agent.models.citations import CitationCard, CitationCollection, VerificationStatus
from paper_agent.workflow.nodes import write_introduction
from paper_agent.workflow.state import AgentState


class _MockResponse:
    def __init__(self, content: str):
        self.content = content


class _MockLLM:
    def __init__(self, content: str):
        self._content = content

    async def ainvoke(self, _prompt: str):
        return _MockResponse(self._content)


def _make_verified_collection() -> CitationCollection:
    return CitationCollection(
        citations=[
            CitationCard(
                paper_id="PMID:111",
                external_ids={"PubMed": "111", "DOI": "10.1000/one"},
                title="Paper One",
                authors=["Alice"],
                year=2020,
                venue="Journal A",
                verification_status=VerificationStatus.VERIFIED,
            ),
            CitationCard(
                paper_id="PMID:222",
                external_ids={"PubMed": "222", "DOI": "10.1000/two"},
                title="Paper Two",
                authors=["Bob"],
                year=2021,
                venue="Journal B",
                verification_status=VerificationStatus.VERIFIED,
            ),
        ]
    )


@pytest.mark.asyncio
async def test_write_introduction_strict_citation_count_success(monkeypatch):
    import paper_agent.workflow.nodes as nodes

    mock_draft = (
        "Clinical use is growing [PMID:111]. "
        "Safety evidence is also reported [PMID:222]."
    )
    monkeypatch.setattr(nodes, "get_llm", lambda temperature=0.4: _MockLLM(mock_draft))

    state = AgentState(
        topic="test topic",
        outline=["background", "safety"],
        citations=_make_verified_collection(),
    )

    result = await write_introduction(
        state,
        required_citation_count=2,
    )

    assert "errors" not in result
    assert "draft" in result


@pytest.mark.asyncio
async def test_write_introduction_strict_citation_count_mismatch_auto_fill(monkeypatch):
    import paper_agent.workflow.nodes as nodes

    mock_draft = "Only one citation appears [PMID:111]."
    monkeypatch.setattr(nodes, "get_llm", lambda temperature=0.4: _MockLLM(mock_draft))

    state = AgentState(
        topic="test topic",
        outline=["background", "safety"],
        citations=_make_verified_collection(),
    )

    result = await write_introduction(
        state,
        required_citation_count=2,
    )

    assert "errors" not in result
    draft = result["draft"]
    assert "[PMID:111]" in draft
    assert "[PMID:222]" in draft
    assert "Additional validated evidence is reported in" not in draft
    assert "Related evidence further indicates that" not in draft
    assert "Validated studies further reinforce these themes" in draft
    assert "Paper Two" in draft


@pytest.mark.asyncio
async def test_write_introduction_strict_count_more_than_available_no_failure(monkeypatch):
    import paper_agent.workflow.nodes as nodes

    mock_draft = "Evidence summary [PMID:111] [PMID:222]."
    monkeypatch.setattr(nodes, "get_llm", lambda temperature=0.4: _MockLLM(mock_draft))

    state = AgentState(
        topic="test topic",
        outline=["background", "safety"],
        citations=_make_verified_collection(),
    )

    result = await write_introduction(
        state,
        required_citation_count=10,
    )

    assert "errors" not in result
    assert "draft" in result
