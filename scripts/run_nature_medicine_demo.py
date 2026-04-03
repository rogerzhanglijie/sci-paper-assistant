#!/usr/bin/env python3
"""CLI entrypoint for 11-agent Nature Medicine manuscript demo.

Usage:
    python scripts/run_nature_medicine_demo.py
    python scripts/run_nature_medicine_demo.py --topic "clinical AI safety" --max-citations 12
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from dotenv import load_dotenv

from paper_agent.manuscript import Manuscript11AgentPipeline, ResultMetric, StudySpec


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(
        description="Run the 11-agent manuscript pipeline with Nature Medicine template."
    )
    parser.add_argument(
        "--topic",
        default="foundation models for clinical decision support",
        help="Research topic for manuscript generation.",
    )
    parser.add_argument(
        "--title",
        default="",
        help="Optional manuscript title. Auto-generated if omitted.",
    )
    parser.add_argument(
        "--objective",
        default="To evaluate clinical utility, safety and deployment readiness.",
        help="Study objective used by protocol and abstract agents.",
    )
    parser.add_argument(
        "--max-citations",
        type=int,
        default=10,
        help="Target citation count in manuscript text.",
    )
    parser.add_argument(
        "--output-dir",
        default="output/nature_medicine_demo",
        help="Directory to save generated manuscript artifacts.",
    )
    parser.add_argument(
        "--key-result",
        action="append",
        default=[],
        help="Key result statement (repeatable).",
    )
    parser.add_argument(
        "--metric",
        action="append",
        default=[],
        help=(
            "Endpoint metric in format "
            "'endpoint|intervention|comparator|effect_size|ci95|p_value|chart_type'. "
            "Repeatable."
        ),
    )
    return parser


def parse_metrics(metric_args: list[str]) -> list[ResultMetric]:
    """Parse CLI metrics into ResultMetric objects."""
    metrics: list[ResultMetric] = []
    for raw in metric_args:
        parts = [p.strip() for p in raw.split("|")]
        if len(parts) < 6:
            raise ValueError(
                "--metric requires at least 6 fields: "
                "endpoint|intervention|comparator|effect_size|ci95|p_value|[chart_type]"
            )
        chart_type = parts[6] if len(parts) > 6 and parts[6] else "forest"
        metrics.append(
            ResultMetric(
                endpoint=parts[0],
                intervention=parts[1],
                comparator=parts[2],
                effect_size=parts[3],
                ci95=parts[4],
                p_value=parts[5],
                chart_type=chart_type,
            )
        )
    return metrics


async def run(args: argparse.Namespace) -> int:
    """Execute pipeline and save output files."""
    if args.max_citations <= 0:
        print("Error: --max-citations must be > 0", file=sys.stderr)
        return 2

    load_dotenv()

    try:
        metrics = parse_metrics(args.metric)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if not metrics:
        # Provide a complete default demo set suitable for figure/table planning.
        metrics = [
            ResultMetric(
                endpoint="Primary endpoint (AUROC)",
                intervention="0.81",
                comparator="0.73",
                effect_size="Δ=0.08",
                ci95="0.04 to 0.12",
                p_value="<0.001",
                chart_type="forest",
            ),
            ResultMetric(
                endpoint="Calibration error",
                intervention="0.04",
                comparator="0.09",
                effect_size="Δ=-0.05",
                ci95="-0.08 to -0.02",
                p_value="0.002",
                chart_type="line",
            ),
            ResultMetric(
                endpoint="Time-to-decision",
                intervention="18 min",
                comparator="26 min",
                effect_size="HR 1.31",
                ci95="1.12 to 1.52",
                p_value="<0.001",
                chart_type="km",
            ),
        ]

    spec = StudySpec(
        topic=args.topic,
        journal="Nature Medicine",
        title=args.title,
        objective=args.objective,
        max_citations=args.max_citations,
        key_results=args.key_result,
        result_metrics=metrics,
    )
    pipeline = Manuscript11AgentPipeline()

    try:
        package = await pipeline.build(spec)
    except Exception as exc:
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        return 1

    paths = package.save(args.output_dir)

    print("Done.")
    print(f"Journal: {package.journal}")
    print(f"Title: {package.title}")
    print(f"Citations in text: {len(package.citation_map)}")
    print(f"QA issues: {len(package.qa_issues)}")
    for name, path in paths.items():
        print(f"{name}: {path}")

    return 0


def main() -> None:
    """Program entrypoint."""
    parser = build_parser()
    args = parser.parse_args()
    code = asyncio.run(run(args))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
