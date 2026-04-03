"""11-agent manuscript orchestration for full SCI drafts."""

from paper_agent.manuscript.pipeline import (
    FigureAsset,
    JournalTemplate,
    Manuscript11AgentPipeline,
    ManuscriptPackage,
    ResultMetric,
    StudySpec,
    get_journal_template,
)

__all__ = [
    "FigureAsset",
    "StudySpec",
    "ResultMetric",
    "JournalTemplate",
    "ManuscriptPackage",
    "Manuscript11AgentPipeline",
    "get_journal_template",
]
