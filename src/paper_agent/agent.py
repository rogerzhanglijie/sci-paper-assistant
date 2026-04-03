"""Main agent for generating paper introductions with zero-hallucination citations.

This module provides the high-level interface for the paper introduction agent,
including the compiled LangGraph workflow and convenience methods.

Example:
    ```python
    from paper_agent.agent import PaperIntroductionAgent

    agent = PaperIntroductionAgent()
    result = await agent.generate("CRISPR gene therapy applications")

    print(result.introduction)
    print(result.citations)
    print(result.validation_report)
    ```
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from paper_agent.formatters.sci_formatter import SCIFormatter, SCIFormattedResult
from paper_agent.models.citations import CitationCollection
from paper_agent.workflow.nodes import (
    extract_key_contributions,
    plan_outline,
    retrieve_citations,
    should_continue_on_error,
    validate_citations,
    write_introduction,
)
from paper_agent.workflow.state import AgentState


@dataclass
class AgentResult:
    """Result from paper introduction generation.

    Attributes:
        topic: Original research topic
        introduction: Generated introduction text
        citations: Collection of all citations used
        validation_report: Citation validation results
        outline: Generated outline
        metadata: Additional execution metadata
    """

    topic: str
    introduction: str
    citations: CitationCollection
    validation_report: dict[str, Any]
    outline: list[str]
    metadata: dict[str, Any]

    @property
    def is_valid(self) -> bool:
        """Check if all citations in the introduction are valid."""
        return self.validation_report.get("valid", False)

    @property
    def citation_count(self) -> int:
        """Number of citations used in the introduction."""
        return self.validation_report.get("total_citations_in_text", 0)


@dataclass
class SCIAgentResult:
    """Result with SCI-format introduction and references.

    Attributes:
        topic: Original research topic
        introduction_raw: Original introduction with paper_ids
        introduction_with_citations: Introduction with numbered citations [1], [2], etc.
        references: Formatted references section
        outline: Outline used for generation
        citations: Collection of all citations used
        validation_report: Citation validation results
        citation_map: Mapping from paper_id to citation number
        sci_result: Underlying SCIFormattedResult
    """

    topic: str
    introduction_raw: str
    introduction_with_citations: str
    references: str
    outline: list[str]
    citations: CitationCollection
    validation_report: dict[str, Any]
    citation_map: dict[str, int]
    sci_result: SCIFormattedResult

    @property
    def is_valid(self) -> bool:
        """Check if all citations in the introduction are valid."""
        return self.validation_report.get("valid", False)

    @property
    def citation_count(self) -> int:
        """Number of citations used in the introduction."""
        return len(self.citation_map)

    def get_full_text(self) -> str:
        """Get complete formatted text including outline, introduction and references."""
        return self.sci_result.get_full_text()

    def save_to_file(self, filepath: str) -> None:
        """Save complete result to file."""
        self.sci_result.save_to_file(filepath)

    def save_endnote_file(self, filepath: str) -> None:
        """Save citations used in this result to an EndNote file."""
        self.sci_result.save_endnote_file(filepath, self.citations)


class PaperIntroductionAgent:
    """Agent for generating academic paper introductions.

    This agent uses a multi-step workflow to:
    1. Plan an outline for the topic
    2. Retrieve real papers from Semantic Scholar
    3. Extract key contributions
    4. Write an introduction based solely on the retrieved citations
    5. Validate that all citations are real

    The zero-hallucination guarantee is ensured by:
    - All citation data comes from Semantic Scholar API
    - Writing node only uses provided citation JSON
    - Validation node cross-checks every citation reference

    Example:
        ```python
        agent = PaperIntroductionAgent()

        # Simple usage
        result = await agent.generate("machine learning in drug discovery")

        # With options
        result = await agent.generate(
            topic="CRISPR applications",
            save_citations_path="crispr_citations.json",
            max_citations=15
        )

        print(result.introduction)
        print(f"Valid: {result.is_valid}")
        ```
    """

    def __init__(self):
        """Initialize the agent with compiled workflow graph."""
        self.workflow = self._build_workflow()

    def _build_workflow(self) -> CompiledStateGraph:
        """Build and compile the LangGraph workflow.

        The workflow graph:

        ```
        start -> plan -> retrieve -> extract -> write -> validate -> end
                    \         /
                     \   [retry if needed]
        ```

        Returns:
            Compiled workflow graph ready for execution
        """
        # Create graph
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("plan", plan_outline)
        workflow.add_node("retrieve", retrieve_citations)
        workflow.add_node("extract", extract_key_contributions)
        workflow.add_node("write", write_introduction)
        workflow.add_node("validate", validate_citations)

        # Add edges
        workflow.set_entry_point("plan")
        workflow.add_edge("plan", "retrieve")
        workflow.add_edge("retrieve", "extract")
        workflow.add_edge("extract", "write")
        workflow.add_edge("write", "validate")
        workflow.add_edge("validate", END)

        # Compile
        return workflow.compile()

    async def generate(
        self,
        topic: str,
        save_citations_path: Optional[str] = None,
        max_citations: int = 15,
    ) -> AgentResult:
        """Generate a paper introduction for the given topic.

        Args:
            topic: Research topic for the introduction
            save_citations_path: Optional path to save citation JSON
            max_citations: Maximum number of citations to use

        Returns:
            AgentResult with introduction, citations, and validation

        Raises:
            ValueError: If topic is empty
            RuntimeError: If workflow execution fails critically

        Example:
            ```python
            agent = PaperIntroductionAgent()
            result = await agent.generate(
                topic="machine learning in drug discovery",
                save_citations_path="ml_drug_citations.json"
            )

            if result.is_valid:
                print(result.introduction)
            else:
                print("Validation failed:", result.validation_report)
            ```
        """
        if not topic or not topic.strip():
            raise ValueError("Topic cannot be empty")

        # Initialize state
        initial_state = AgentState(topic=topic.strip())

        # Run workflow
        try:
            final_state_dict = await self.workflow.ainvoke(initial_state.to_dict())
            final_state = AgentState.from_dict(final_state_dict)
        except Exception as e:
            raise RuntimeError(f"Workflow execution failed: {e}") from e

        # Save citations if requested
        if save_citations_path and final_state.citations:
            try:
                final_state.citations.to_json_file(save_citations_path)
            except Exception as e:
                # Non-critical error, just log it
                print(f"Warning: Failed to save citations: {e}")

        # Build result
        return AgentResult(
            topic=final_state.topic,
            introduction=final_state.draft,
            citations=final_state.citations,
            validation_report=final_state.validation_report,
            outline=final_state.outline,
            metadata=final_state.metadata,
        )

    async def generate_stream(
        self,
        topic: str,
    ) -> Any:
        """Stream workflow execution for progress monitoring.

        This is an advanced method that yields state updates as the
        workflow progresses through each node.

        Args:
            topic: Research topic

        Yields:
            State updates at each workflow step

        Example:
            ```python
            async for state in agent.generate_stream("topic"):
                print(f"Current step: {state.get('metadata', {})}")
            ```
        """
        initial_state = AgentState(topic=topic.strip())

        async for state in self.workflow.astream(initial_state.to_dict()):
            yield state

    async def generate_sci_format(
        self,
        topic: str,
        custom_outline: Optional[list[str]] = None,
        max_citations: int = 10,
        save_citations_path: Optional[str] = None,
        save_output_path: Optional[str] = None,
        save_endnote_path: Optional[str] = None,
    ) -> "SCIAgentResult":
        """Generate SCI-format introduction with references.

        This method generates a complete SCI-style paper introduction with:
        - Introduction section with numbered citations [1], [2], etc.
        - References section at the end
        - Optional custom outline (auto-generated if not provided)
        - Configurable maximum number of citations

        Args:
            topic: Research topic
            custom_outline: Optional custom outline points
            max_citations: Number of citations required in output (default: 10)
            save_citations_path: Optional path to save citation JSON
            save_output_path: Optional path to save formatted output
            save_endnote_path: Optional path to save EndNote (.enw) references.
                If not provided but save_output_path is set, an .enw file will
                be auto-generated next to the output text.

        Returns:
            SCIAgentResult with formatted introduction and references

        Example:
            ```python
            # Auto-generate outline with default 10 citations
            result = await agent.generate_sci_format(
                topic="machine learning in drug discovery"
            )

            # Use custom outline and limit to 5 citations
            result = await agent.generate_sci_format(
                topic="CRISPR applications",
                custom_outline=[
                    "Background of CRISPR technology",
                    "Therapeutic applications",
                    "Challenges and ethical considerations"
                ],
                max_citations=5,
                save_output_path="output/paper.txt"
            )

            print(result.introduction_with_citations)
            print(result.references)
            print(result.get_full_text())
            ```
        """
        if not topic or not topic.strip():
            raise ValueError("Topic cannot be empty")

        from paper_agent.workflow.nodes import (
            plan_outline,
            retrieve_citations,
            extract_key_contributions,
            write_introduction,
            validate_citations,
        )

        # Step 1: Plan outline
        state = AgentState(topic=topic.strip())
        if custom_outline:
            state.outline = custom_outline
        else:
            result = await plan_outline(state)
            state.outline = result.get("outline", [])

        # Step 2: Retrieve citations
        result = await retrieve_citations(state)
        state.citations = result.get("citations")

        # Limit citations to max_citations
        if state.citations and len(state.citations.citations) > max_citations:
            state.citations.citations = state.citations.citations[:max_citations]
            state.citations.total_results = max_citations

        # Step 3: Extract key contributions
        result = await extract_key_contributions(state)
        state.citations = result.get("citations")

        # Step 4: Write introduction with limited citations
        result = await write_introduction(
            state,
            max_citations=max_citations,
            required_citation_count=max_citations,
        )
        if "errors" in result:
            raise RuntimeError(f"Writing failed: {result['errors']}")
        state.draft = result.get("draft", "")

        # Step 5: Validate citations
        result = await validate_citations(state)
        state.validation_report = result.get("validation_report", {})

        # Use custom outline if user provided one
        outline_to_use = custom_outline if custom_outline else state.outline

        # Format in SCI style
        formatter = SCIFormatter()
        sci_result = formatter.format(
            introduction=state.draft,
            citations=state.citations,
            custom_outline=outline_to_use,
        )

        # Save citations if requested
        if save_citations_path and state.citations:
            try:
                state.citations.to_json_file(save_citations_path)
            except Exception as e:
                print(f"Warning: Failed to save citations: {e}")

        # Save full output if requested
        if save_output_path:
            try:
                sci_result.save_to_file(save_output_path)
            except Exception as e:
                print(f"Warning: Failed to save output: {e}")

        # Save EndNote output (always when output file is requested, or explicit path provided)
        resolved_endnote_path = save_endnote_path
        if not resolved_endnote_path and save_output_path:
            resolved_endnote_path = str(Path(save_output_path).with_suffix(".enw"))

        if resolved_endnote_path:
            try:
                sci_result.save_endnote_file(resolved_endnote_path, state.citations)
            except Exception as e:
                print(f"Warning: Failed to save EndNote output: {e}")

        return SCIAgentResult(
            topic=topic,
            introduction_raw=sci_result.introduction_raw,
            introduction_with_citations=sci_result.introduction_with_citations,
            references=sci_result.references,
            outline=outline_to_use,
            citations=state.citations,
            validation_report=state.validation_report,
            citation_map=sci_result.citation_map,
            sci_result=sci_result,
        )


def run_agent(topic: str, save_citations: Optional[str] = None) -> AgentResult:
    """Synchronous wrapper for running the agent.

    Convenience function for simple use cases without async/await.

    Args:
        topic: Research topic
        save_citations: Optional path to save citation JSON

    Returns:
        AgentResult with generated introduction

    Example:
        ```python
        from paper_agent.agent import run_agent

        result = run_agent("CRISPR gene editing", "citations.json")
        print(result.introduction)
        ```
    """
    agent = PaperIntroductionAgent()
    return asyncio.run(agent.generate(topic, save_citations))
