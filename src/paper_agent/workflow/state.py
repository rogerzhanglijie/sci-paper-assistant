"""State definitions for the paper introduction workflow.

This module defines the state structure used by LangGraph nodes.
Each node receives the current state and returns updates to the state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from paper_agent.models.citations import CitationCollection


@dataclass
class AgentState:
    """State object passed between workflow nodes.

    This dataclass tracks the entire state of the paper generation process,
    from initial topic through final validated draft.

    Attributes:
        topic: The research topic for the introduction
        outline: Planned structure/outline for the introduction
        citations: Retrieved and processed citation collection
        draft: Generated introduction text
        validation_report: Results of citation validation
        errors: List of error messages from any step
        metadata: Additional metadata from workflow execution
    """

    topic: str = ""
    outline: list[str] = field(default_factory=list)
    citations: CitationCollection = field(default_factory=CitationCollection)
    draft: str = ""
    validation_report: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert state to dictionary for LangGraph."""
        return {
            "topic": self.topic,
            "outline": self.outline,
            "citations": self.citations,
            "draft": self.draft,
            "validation_report": self.validation_report,
            "errors": self.errors,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentState":
        """Create state from dictionary."""
        citations_data = data.get("citations", {})
        if isinstance(citations_data, dict):
            citations = CitationCollection(**citations_data)
        else:
            citations = citations_data

        return cls(
            topic=data.get("topic", ""),
            outline=data.get("outline", []),
            citations=citations,
            draft=data.get("draft", ""),
            validation_report=data.get("validation_report", {}),
            errors=data.get("errors", []),
            metadata=data.get("metadata", {}),
        )
