"""LangGraph workflow nodes for paper introduction generation.

This module defines the individual nodes of the workflow graph:
1. plan_outline - Generate research outline from topic
2. retrieve_citations - Search and retrieve papers from Semantic Scholar
3. extract_key_contributions - Extract key contributions using LLM
4. write_introduction - Generate introduction based on citations
5. validate_citations - Cross-validate citations in the draft

Each node is a pure function that takes the current state and returns updates.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

from langchain_openai import ChatOpenAI

from paper_agent.models.citations import CitationCard, CitationCollection
from paper_agent.models.citations import VerificationStatus
from paper_agent.tools.citation_validator import CitationValidator
from paper_agent.tools.pubmed import PubMedConfig, PubMedTool
from paper_agent.workflow.state import AgentState


# LLM Configuration
# Supports: OpenAI, Moonshot (Kimi), Anthropic, and other compatible APIs
# Supports proxy configuration via HTTP_PROXY environment variable
#
# Environment variables for OpenAI format:
# - OPENAI_API_KEY: API key
# - OPENAI_BASE_URL: API base URL
# - OPENAI_MODEL: Model name
#
# Environment variables for Anthropic format:
# - ANTHROPIC_AUTH_TOKEN: API key
# - ANTHROPIC_BASE_URL: API base URL
# - ANTHROPIC_MODEL: Model name
def get_llm(temperature: float = 0.3):
    """Get configured LLM instance.

    Supports OpenAI, Moonshot (Kimi), Anthropic, and other compatible APIs.

    Examples:
        # OpenAI (default)
        OPENAI_API_KEY=sk-...
        OPENAI_MODEL=gpt-4o-mini

        # Moonshot (Kimi) - OpenAI format
        OPENAI_API_KEY=your-moonshot-key
        OPENAI_BASE_URL=https://api.moonshot.cn/v1
        OPENAI_MODEL=kimi-k2.5

        # Moonshot (Kimi) - Anthropic format
        ANTHROPIC_AUTH_TOKEN=your-moonshot-key
        ANTHROPIC_BASE_URL=https://api.moonshot.cn/anthropic
        ANTHROPIC_MODEL=kimi-k2.5
    """
    # Check for Anthropic format first
    anthropic_token = os.getenv("ANTHROPIC_AUTH_TOKEN")
    anthropic_base_url = os.getenv("ANTHROPIC_BASE_URL")
    anthropic_model = os.getenv("ANTHROPIC_MODEL")

    if anthropic_token and anthropic_base_url:
        # Use Anthropic format (supports Moonshot via Anthropic API)
        try:
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(
                model=anthropic_model or "claude-3-sonnet-20240229",
                temperature=temperature,
                anthropic_api_url=anthropic_base_url,
                anthropic_api_key=anthropic_token,
            )
        except ImportError:
            raise ImportError(
                "Using ANTHROPIC_* environment variables requires langchain-anthropic. "
                "Install it with: pip install langchain-anthropic"
            )

    # Use OpenAI format (default)
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    base_url = os.getenv("OPENAI_BASE_URL")
    api_key = os.getenv("OPENAI_API_KEY")

    return ChatOpenAI(
        model=model,
        temperature=temperature,
        base_url=base_url,
        api_key=api_key,
    )


async def plan_outline(state: AgentState) -> dict[str, Any]:
    """Generate a structured outline for the introduction.

    This node uses an LLM to analyze the topic and create a research outline
    that will guide the citation retrieval process.

    Args:
        state: Current workflow state with topic

    Returns:
        Updates to state with outline
    """
    if not state.topic:
        return {"errors": ["No topic provided"]}

    llm = get_llm(temperature=0.3)

    prompt = f"""You are an expert academic researcher. Given a research topic,
create a structured outline for a paper introduction.

Topic: {state.topic}

Create 3-5 key points that should be covered in the introduction. Each point
should represent a distinct aspect or theme that needs supporting citations.

Respond ONLY with a JSON array of strings, where each string is a key point.
Example: ["Background on topic X", "Current challenges in Y", "Recent advances in Z"]

Output:"""

    try:
        response = await llm.ainvoke(prompt)
        content = response.content

        # Extract JSON from response
        # Handle potential markdown code blocks
        content = content.strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        outline = json.loads(content.strip())

        if not isinstance(outline, list):
            raise ValueError("Response is not a list")

        return {
            "outline": outline,
            "metadata": {**state.metadata, "outline_generated": True},
        }

    except json.JSONDecodeError as e:
        return {"errors": [f"Failed to parse outline JSON: {e}"]}
    except Exception as e:
        return {"errors": [f"Error generating outline: {e}"]}


async def retrieve_citations(
    state: AgentState,
    require_stable_ids: bool = True,
    verify_authenticity: bool = True,
) -> dict[str, Any]:
    """Retrieve relevant citations from PubMed.

    This node searches for papers matching the topic and outline points,
    then retrieves their full details.

    ZERO-HALLUCINATION GUARANTEE:
    - Only retrieves papers with stable identifiers (DOI or PMID)
    - Validates all critical fields (title, authors, year)
    - Rejects citations that cannot be verified

    Args:
        state: Current workflow state with topic and outline
        require_stable_ids: If True (default), only accept citations with DOI or PMID

    Returns:
        Updates to state with citation collection
    """
    if not state.topic:
        return {"errors": ["No topic provided for citation retrieval"]}

    config = PubMedConfig.from_env()
    all_citations: list[CitationCard] = []
    seen_ids: set[str] = set()

    async with PubMedTool(config) as tool:
        # Search for topic
        try:
            topic_results = await tool.search_papers(
                query=state.topic,
                limit=15,  # Request more to account for filtering
                sort="relevance",
            )

            for citation in topic_results.citations:
                if citation.paper_id not in seen_ids:
                    # HARD RULE: Skip citations without stable identifiers
                    if require_stable_ids and not citation.has_verified_identifier():
                        continue
                    # Skip invalid citations
                    if require_stable_ids and not citation.is_valid_for_use:
                        continue
                    all_citations.append(citation)
                    seen_ids.add(citation.paper_id)

        except Exception as e:
            return {"errors": [f"Error searching topic: {e}"]}

        # Search for each outline point
        for point in state.outline:
            try:
                # Create focused query combining topic and point
                query = f"{state.topic} {point}"
                point_results = await tool.search_papers(
                    query=query,
                    limit=8,  # Request more to account for filtering
                    sort="relevance",
                )

                for citation in point_results.citations:
                    if citation.paper_id not in seen_ids:
                        # HARD RULE: Skip citations without stable identifiers
                        if require_stable_ids and not citation.has_verified_identifier():
                            continue
                        # Skip invalid citations
                        if require_stable_ids and not citation.is_valid_for_use:
                            continue
                        all_citations.append(citation)
                        seen_ids.add(citation.paper_id)

            except Exception as e:
                # Continue with other points if one fails
                continue

    if not all_citations:
        return {"errors": [
            "No valid citations retrieved. "
            "This may be due to strict validation requirements. "
            "Try disabling require_stable_ids or checking API connectivity."
        ]}

    # Verify citation authenticity against trusted sources (Crossref/PubMed)
    verified_count = 0
    rejected_by_authenticity = 0
    if verify_authenticity and all_citations:
        async with CitationValidator() as validator:
            for citation in all_citations:
                verify_against: list[str] = []
                if citation.external_ids.get("DOI"):
                    verify_against.append("crossref")
                if citation.external_ids.get("PubMed"):
                    verify_against.append("pubmed")

                # Require trusted-source verification to keep zero-hallucination guarantee.
                result = await validator.validate_citation(
                    paper_data={
                        "paperId": citation.paper_id,
                        "externalIds": citation.external_ids,
                        "title": citation.title,
                        "authors": [{"name": name} for name in citation.authors],
                        "year": citation.year,
                        "venue": citation.venue,
                    },
                    verify_against=verify_against,
                    require_verified_identifier=True,
                )

                if result.is_valid:
                    citation.verification_status = VerificationStatus.VERIFIED
                    citation.validation_errors = []
                    citation.is_valid_for_use = True
                    verified_count += 1
                else:
                    citation.mark_invalid(
                        "; ".join(result.validation_errors)
                        if result.validation_errors
                        else "Failed trusted-source authenticity verification"
                    )
                    rejected_by_authenticity += 1

        all_citations = [c for c in all_citations if c.is_valid_for_use]

    if not all_citations:
        return {"errors": [
            "No valid citations after authenticity verification. "
            "All candidates failed trusted-source checks (Crossref/PubMed), "
            "or APIs were unavailable."
        ]}

    # Run strict validation on collection
    collection = CitationCollection(
        citations=all_citations,
        query=state.topic,
        total_results=len(all_citations),
    )
    validation_result = collection.validate_strict()

    return {
        "citations": collection,
        "metadata": {
            **state.metadata,
            "citations_retrieved": len(all_citations),
            "citations_verified": verified_count if verify_authenticity else None,
            "citations_rejected_by_authenticity": (
                rejected_by_authenticity if verify_authenticity else None
            ),
            "citation_source": "pubmed",
            "zero_hallucination_validation": validation_result,
        },
    }


async def extract_key_contributions(state: AgentState) -> dict[str, Any]:
    """Extract key contributions from citations using LLM.

    This node analyzes each citation's abstract/TLDR to extract the key
    contribution and assign a relevance score.

    Args:
        state: Current workflow state with citations

    Returns:
        Updates to state with processed citations
    """
    if not state.citations or not state.citations.citations:
        return {"errors": ["No citations to process"]}

    llm = get_llm(temperature=0.2)
    processed_citations: list[CitationCard] = []

    for citation in state.citations.citations:
        summary = citation.get_best_summary()

        prompt = f"""Analyze this academic paper and extract its key contribution.

Title: {citation.title}
Abstract/Summary: {summary[:1000]}

Topic Context: {state.topic}

Respond with ONLY a JSON object in this format:
{{
    "key_contribution": "One-sentence description of the main contribution",
    "relevance_score": 0.85
}}

The relevance_score should be 0.0-1.0 based on how relevant this paper is to the topic.

JSON:"""

        try:
            response = await llm.ainvoke(prompt)
            content = response.content

            # Extract JSON
            content = content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            result = json.loads(content.strip())

            # Update citation with extracted info
            citation.key_contribution = result.get("key_contribution")
            citation.relevance_score = result.get("relevance_score", 0.5)

        except Exception:
            # If extraction fails, use defaults
            citation.key_contribution = None
            citation.relevance_score = 0.5

        processed_citations.append(citation)

    # Sort by relevance
    processed_citations.sort(key=lambda c: c.relevance_score or 0, reverse=True)

    collection = CitationCollection(
        citations=processed_citations,
        query=state.citations.query,
        retrieved_at=state.citations.retrieved_at,
        total_results=len(processed_citations),
    )

    return {
        "citations": collection,
        "metadata": {
            **state.metadata,
            "contributions_extracted": True,
        },
    }


async def store_citations_to_json(
    state: AgentState, output_path: Optional[str] = None
) -> dict[str, Any]:
    """Store citations to JSON file for persistence and verification.

    This is an optional node that saves the citation collection to disk
    before writing, ensuring a complete record of sources.

    Args:
        state: Current workflow state with citations
        output_path: Optional path to save JSON (default: auto-generated)

    Returns:
        Updates to state with file path
    """
    if not state.citations:
        return {"errors": ["No citations to store"]}

    if output_path is None:
        # Generate filename from topic
        safe_topic = re.sub(r'[^\w\s-]', '', state.topic)[:50]
        output_path = f"citations_{safe_topic.replace(' ', '_')}.json"

    try:
        state.citations.to_json_file(output_path)
        return {
            "metadata": {
                **state.metadata,
                "citations_saved_to": output_path,
            },
        }
    except Exception as e:
        return {"errors": [f"Failed to save citations: {e}"]}


async def write_introduction(
    state: AgentState,
    max_citations: Optional[int] = None,
    required_citation_count: Optional[int] = None,
) -> dict[str, Any]:
    """Generate the introduction based on structured citations.

    This node creates the actual introduction text, using ONLY information
    from the citation collection. This is the zero-hallucination guarantee.

    HARD RULES:
    1. Only use citations that pass validation (is_valid_for_use=True)
    2. Only use citations with stable identifiers (DOI or PMID)
    3. Never hallucinate missing information - use [MISSING] placeholder

    Args:
        state: Current workflow state with citations and outline
        max_citations: Maximum number of citations to use (default: 10)
        required_citation_count: If provided, enforce strict citation count:
            exactly this number of unique citation IDs must appear in text.

    Returns:
        Updates to state with draft introduction
    """
    if not state.citations or not state.citations.citations:
        return {"errors": ["No citations available for writing"]}

    # Select top citations (up to max_citations, default 10)
    limit = max_citations or 10

    # HARD RULE: Filter to only valid citations with stable identifiers
    valid_citations = [
        c for c in state.citations.citations
        if (
            c.can_be_used()
            and c.has_verified_identifier()
            and c.verification_status == VerificationStatus.VERIFIED
        )
    ]

    if not valid_citations:
        return {"errors": [
            "No valid citations available for writing. "
            "All citations failed validation, lack stable identifiers (DOI/PMID), "
            "or are not trusted-source verified."
        ]}

    strict_required_count = required_citation_count or 0
    target_count = strict_required_count if strict_required_count > 0 else limit
    if target_count > len(valid_citations):
        target_count = len(valid_citations)
    if target_count <= 0:
        return {"errors": ["No valid citations available after filtering."]}

    # Keep a larger pool for automatic replacements when model misses citations.
    candidate_pool = valid_citations
    selected_citations = candidate_pool[:target_count]
    llm = get_llm(temperature=0.4)
    draft = ""
    max_attempts = 3 if strict_required_count > 0 else 1
    auto_replacements = 0

    def _build_citation_context(citations_subset: list[CitationCard]) -> list[dict[str, Any]]:
        context: list[dict[str, Any]] = []
        for i, citation in enumerate(citations_subset, 1):
            context.append({
                "index": i,
                "id": citation.paper_id,
                "title": citation.title if citation.title else "[MISSING: Title not available]",
                "authors": citation.authors if citation.authors else ["[MISSING: Authors not available]"],
                "year": citation.year if citation.year else "[MISSING: Year not available]",
                "venue": citation.venue if citation.venue else "[MISSING: Venue not available]",
                "doi": citation.external_ids.get("DOI", "[MISSING: DOI not available]"),
                "pmid": citation.external_ids.get("PubMed", "[MISSING: PMID not available]"),
                "contribution": citation.key_contribution or citation.get_best_summary()[:300],
                "validation_status": citation.verification_status.value,
            })
        return context

    def _build_prompt(citation_context: list[dict[str, Any]]) -> str:
        strict_rule_block = ""
        if strict_required_count > 0:
            strict_rule_block = """

5. STRICT USER-SPECIFIED CITATION COUNT
   - You MUST cite EXACTLY the provided number of unique citation IDs
   - You MUST cite EVERY provided citation ID at least once
   - You MUST NOT use any citation ID outside this list"""

        return f"""Write an academic paper introduction based on the following structured citation data.

================================================================================
ZERO HALLUCINATION POLICY - MANDATORY RULES
================================================================================

VIOLATION OF THESE RULES WILL RESULT IN REJECTION:

1. USE ONLY PROVIDED CITATION IDs
   - You MUST ONLY use the EXACT citation IDs listed below
   - You MUST NOT invent, create, or use any citation IDs not in the list
   - Available IDs: {', '.join(c['id'] for c in citation_context)}

2. NO HALLUCINATION OF INFORMATION
   - You MUST NOT invent authors, titles, years, or any bibliographic data
   - If a field is marked [MISSING], do not make up data for it
   - Use ONLY the information explicitly provided in the citation context

3. CITATION FORMAT
   - Use format [paper_id] exactly as provided
   - Example: [CorpusId:12345] or [DOI:10.xxxx/xxxxx]

4. IF UNSURE, OMIT
   - If you need to cite something not in the provided data, do not cite it
   - Better to have fewer citations than hallucinated ones
{strict_rule_block}

================================================================================
CITATION DATA (USE ONLY THIS - NO EXCEPTIONS)
================================================================================

{json.dumps(citation_context, indent=2, ensure_ascii=False)}

================================================================================
WRITING TASK
================================================================================

TOPIC: {state.topic}

OUTLINE POINTS TO COVER:
{chr(10).join(f"- {point}" for point in state.outline)}

REQUIREMENTS:
1. Write a coherent academic introduction (400-800 words)
2. Cover all outline points
3. Cite sources using [paper_id] format
4. Use ONLY the citation IDs and data listed above
5. Synthesize information rather than listing papers
6. Use formal academic tone

Write the introduction:"""

    def _build_citation_statement(citation: CitationCard) -> str:
        summary = (citation.key_contribution or citation.get_best_summary() or citation.title).strip()
        summary = re.sub(r"\s+", " ", summary)
        summary = summary.rstrip(".")
        if len(summary) > 220:
            summary = summary[:217].rstrip() + "..."
        if not summary:
            summary = citation.title or "A validated study reported relevant findings"

        venue_parts: list[str] = []
        if citation.venue:
            venue_parts.append(citation.venue)
        if citation.year:
            venue_parts.append(str(citation.year))
        venue_suffix = f" ({', '.join(venue_parts)})" if venue_parts else ""
        return f"{summary}{venue_suffix} [{citation.paper_id}]."

    def _build_evidence_synthesis_paragraph(citations_subset: list[CitationCard]) -> str:
        if not citations_subset:
            return ""
        statements = [_build_citation_statement(citation) for citation in citations_subset]
        return (
            "Validated studies further reinforce these themes with specific findings: "
            + " ".join(statements)
        )

    try:
        # Try several times; if a citation is missed, replace with another verified one.
        for _ in range(max_attempts):
            citation_context = _build_citation_context(selected_citations)
            selected_ids = [c.paper_id for c in selected_citations]
            selected_id_set = set(selected_ids)

            prompt = _build_prompt(citation_context)
            response = await llm.ainvoke(prompt)
            draft = response.content

            citation_pattern = r"\[([^\]]+)\]"
            found_refs = set(re.findall(citation_pattern, draft))
            invalid_refs = []
            for ref in found_refs:
                if ref not in selected_id_set:
                    if not ref.isdigit() and ref not in ["MISSING", "Figure", "Table", "Appendix"]:
                        invalid_refs.append(ref)

            if invalid_refs:
                # Strip invalid references instead of failing hard.
                for bad_ref in invalid_refs:
                    draft = re.sub(rf"\[{re.escape(bad_ref)}\]", "", draft)
                found_refs = set(re.findall(citation_pattern, draft))

            if strict_required_count > 0:
                found_valid = found_refs & selected_id_set
                missing = [cid for cid in selected_ids if cid not in found_valid]
                if not missing and len(found_valid) == len(selected_id_set):
                    break

                # Replace missed citations with other verified candidates and retry.
                used_ids = set(selected_ids)
                replacements: list[CitationCard] = []
                pool_iter = iter([c for c in candidate_pool if c.paper_id not in used_ids])
                for citation in selected_citations:
                    if citation.paper_id in missing:
                        replacement = next(pool_iter, None)
                        if replacement is not None:
                            replacements.append(replacement)
                            auto_replacements += 1
                        else:
                            replacements.append(citation)
                    else:
                        replacements.append(citation)
                selected_citations = replacements
    except Exception as e:
        return {"errors": [f"Error writing introduction: {e}"]}

    # Final safety: enforce strict count by adding evidence-content statements for any missed IDs.
    selected_ids = [c.paper_id for c in selected_citations]
    selected_id_set = set(selected_ids)
    citation_pattern = r"\[([^\]]+)\]"
    found_refs = set(re.findall(citation_pattern, draft))
    invalid_refs = [
        ref for ref in found_refs
        if ref not in selected_id_set and not ref.isdigit() and ref not in ["MISSING", "Figure", "Table", "Appendix"]
    ]
    for bad_ref in invalid_refs:
        draft = re.sub(rf"\[{re.escape(bad_ref)}\]", "", draft)
    found_refs = set(re.findall(citation_pattern, draft))

    if strict_required_count > 0:
        missing_after_retry = [cid for cid in selected_ids if cid not in found_refs]
        if missing_after_retry:
            citation_by_id = {c.paper_id: c for c in selected_citations}
            missing_cards = [
                citation_by_id[cid] for cid in missing_after_retry if cid in citation_by_id
            ]
            synthesis_paragraph = _build_evidence_synthesis_paragraph(missing_cards)
            if synthesis_paragraph:
                draft = draft.strip() + "\n\n" + synthesis_paragraph

    return {
        "draft": draft,
        "metadata": {
            **state.metadata,
            "draft_generated": True,
            "citations_used": len(selected_citations),
            "citations_available": len(valid_citations),
            "citations_filtered_out": len(state.citations.citations) - len(valid_citations),
            "zero_hallucination_enforced": True,
            "strict_citation_count_requested": strict_required_count if strict_required_count > 0 else None,
            "strict_citation_count_effective": len(selected_citations),
            "auto_replacements_applied": auto_replacements,
        },
    }


async def validate_citations(state: AgentState) -> dict[str, Any]:
    """Validate that all citations in the draft exist in the citation collection.

    This node performs the zero-hallucination validation, ensuring every
    citation reference in the text corresponds to a real retrieved paper.

    Args:
        state: Current workflow state with draft and citations

    Returns:
        Updates to state with validation report
    """
    if not state.draft:
        return {"errors": ["No draft to validate"]}

    if not state.citations:
        return {"errors": ["No citation collection for validation"]}

    # Extract citation references from draft
    # Pattern matches [CorpusId:12345] or [DOI:10.xxx] etc.
    citation_pattern = r'\[([^\]]+)\]'
    found_refs = set(re.findall(citation_pattern, state.draft))

    # Get valid citation IDs
    valid_ids = state.citations.get_citation_ids()

    # Check each reference
    unknown_refs = []
    known_refs = []

    for ref in found_refs:
        # Direct ID match
        if ref in valid_ids:
            known_refs.append(ref)
        # Check if it's a CorpusId format
        elif ref.startswith("CorpusId:") and ref in valid_ids:
            known_refs.append(ref)
        # Check external IDs
        elif any(ref == ext_id for c in state.citations.citations for ext_id in c.external_ids.values()):
            known_refs.append(ref)
        else:
            unknown_refs.append(ref)

    # Build validation report
    report = {
        "valid": len(unknown_refs) == 0,
        "total_citations_in_text": len(found_refs),
        "known_citations": len(known_refs),
        "unknown_citations": unknown_refs,
        "available_citations": list(valid_ids),
        "coverage_score": len(known_refs) / len(found_refs) if found_refs else 0,
    }

    return {
        "validation_report": report,
        "metadata": {
            **state.metadata,
            "validation_passed": report["valid"],
        },
    }


# Conditional routing functions
def should_continue_on_error(state: AgentState) -> str:
    """Determine if workflow should continue after errors.

    Args:
        state: Current state

    Returns:
        "continue" or "stop"
    """
    if not state.errors:
        return "continue"

    # Critical errors that stop workflow
    critical_errors = ["No topic provided", "No citations retrieved"]
    for error in state.errors:
        if any(critical in error for critical in critical_errors):
            return "stop"

    return "continue"


def should_retry_retrieval(state: AgentState) -> str:
    """Determine if citation retrieval should be retried.

    Args:
        state: Current state

    Returns:
        "retry" or "proceed"
    """
    if not state.citations or len(state.citations) < 3:
        return "retry"
    return "proceed"
