"""Paper Introduction Agent and manuscript pipeline toolkit."""

from paper_agent.agent import (
    AgentResult,
    PaperIntroductionAgent,
    SCIAgentResult,
    run_agent,
)
from paper_agent.formatters.sci_formatter import SCIFormattedResult, SCIFormatter
from paper_agent.manuscript import (
    FigureAsset,
    JournalTemplate,
    Manuscript11AgentPipeline,
    ManuscriptPackage,
    ResultMetric,
    StudySpec,
    get_journal_template,
)
from paper_agent.models.citations import CitationCard, CitationCollection
from paper_agent.tools.pubmed import PubMedTool
from paper_agent.tools.semantic_scholar import SemanticScholarTool

__version__ = "0.1.0"
__all__ = [
    "CitationCard",
    "CitationCollection",
    "PubMedTool",
    "SemanticScholarTool",
    "PaperIntroductionAgent",
    "AgentResult",
    "SCIAgentResult",
    "SCIFormatter",
    "SCIFormattedResult",
    "StudySpec",
    "FigureAsset",
    "ResultMetric",
    "JournalTemplate",
    "ManuscriptPackage",
    "Manuscript11AgentPipeline",
    "get_journal_template",
    "run_agent",
]
