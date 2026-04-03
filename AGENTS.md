# AGENTS.md

This file provides guidance to Codex (Codex.ai/code) when working with code in this repository.

## Project Overview

This is a **Paper Introduction Agent** - a Python-based AI Agent for writing academic paper introductions with zero-hallucination citations using Semantic Scholar API.

## Common Commands

### Development Setup
```bash
# Install dependencies (editable mode with dev tools)
pip install -e ".[dev]"

# Or install without dev dependencies
pip install -e .
```

### Running Tests
```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_citations.py
pytest tests/test_semantic_scholar.py

# Run with coverage
pytest --cov=src/paper_agent
```

### Code Quality
```bash
# Format code with black
black src/ tests/

# Lint with ruff
ruff check src/ tests/

# Type checking
mypy src/
```

### Running Examples
```bash
# Set environment variables first
cp .env.example .env
# Edit .env with your API keys

# Run example
python examples/example_usage.py
```

## Environment Variables

Required:
- `OPENAI_API_KEY` - OpenAI API key for text generation

Optional but recommended:
- `SEMANTIC_SCHOLAR_API_KEY` - API key for higher rate limits (100 req/s vs 10 req/s)
- `HTTP_PROXY` / `HTTPS_PROXY` - Proxy configuration for network access

## High-Level Architecture

### Zero-Hallucination Design

The core guarantee is implemented through these layers:

1. **CitationCard (Pydantic)** - All citation data is structured and sourced from Semantic Scholar API
2. **CitationCollection** - Manages a set of citations with validation and JSON persistence
3. **Writing Constraint** - The write_introduction node only receives JSON-serialized citation data
4. **Validation Node** - Cross-checks every citation reference in the output against the collection
5. **Strict Validation (NEW)** - Enforces hard rules for citation acceptance

### Strict Validation Rules (Zero-Hallucination Guarantee)

**Hard Rules:**
1. **NEVER hallucinate** - DOI, PMID, page numbers, or author information cannot be invented
2. **Stable identifiers required** - All citations must have DOI or PMID for verification
3. **Mark missing fields explicitly** - Use `[MISSING]` placeholder instead of guessing
4. **Reject invalid citations** - Citations without required fields are filtered out

**Implementation:**
- `CitationValidator` (`src/paper_agent/tools/citation_validator.py`) - Validates against PubMed/Crossref
- `strict_validation` parameter - Enabled by default in `search_papers()`
- `CitationCard.is_valid_for_use` - Only valid citations are used in writing
- `CitationCollection.validate_strict()` - Collection-level validation

**Validation Requirements:**
- Title must be present
- At least one author must be present
- Publication year must be present
- **DOI or PMID must be present** (critical for verification)

### Workflow Graph (LangGraph)

```
start -> plan -> retrieve -> extract -> write -> validate -> end
```

Nodes in `src/paper_agent/workflow/nodes.py`:
- `plan_outline`: Uses LLM to generate outline from topic
- `retrieve_citations`: Searches Semantic Scholar for papers
- `extract_key_contributions`: Uses LLM to analyze each citation
- `write_introduction`: Generates text using ONLY provided citation JSON
- `validate_citations`: Cross-references all citation IDs in the output

### Key Files

| File | Purpose |
|------|---------|
| `src/paper_agent/models/citations.py` | CitationCard and CitationCollection data models with verification status |
| `src/paper_agent/tools/semantic_scholar.py` | Semantic Scholar API client with proxy support |
| `src/paper_agent/tools/citation_validator.py` | Citation validation against PubMed/Crossref |
| `src/paper_agent/workflow/nodes.py` | LangGraph workflow nodes with strict validation |
| `src/paper_agent/agent.py` | Main PaperIntroductionAgent class |
| `examples/zero_hallucination_strict_demo.py` | Demonstrates strict validation features |

### Proxy Support

The Semantic Scholar tool supports HTTP/HTTPS/SOCKS proxies via:
1. `SemanticScholarConfig.proxy_url` direct setting
2. Environment variables: `HTTP_PROXY`, `http_proxy`, `HTTPS_PROXY`, `https_proxy`

Uses `aiohttp-socks` for SOCKS proxy support.

### Semantic Scholar API

- Base URL: https://api.semanticscholar.org/graph/v1/
- Rate limits: 10 req/s (no key), 100 req/s (with key)
- Documentation: https://api.semanticscholar.org/api-docs/

## Testing

Tests use `respx` for mocking HTTP requests to Semantic Scholar API.

Key test files:
- `tests/test_citations.py` - Data model validation and serialization
- `tests/test_semantic_scholar.py` - API client with mocked responses
