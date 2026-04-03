#!/usr/bin/env python3
"""CLI entrypoint for Nature Communications AIDD full manuscript demo.

This demo produces a more submission-oriented package with:
- manuscript.txt + manuscript.docx
- citations.json + references.enw
- results/figure/table display logic docs
- submission bundle (cover letter/highlights/checklist)
- optional download of real image assets used in figure planning
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import aiohttp
from dotenv import load_dotenv

from paper_agent.manuscript import FigureAsset, Manuscript11AgentPipeline, ResultMetric, StudySpec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Nature Communications AIDD demo with 35 citations and real image assets."
    )
    parser.add_argument(
        "--topic",
        default="AI-driven drug discovery for kinase inhibitor optimization",
        help="Research topic for manuscript generation.",
    )
    parser.add_argument(
        "--title",
        default="",
        help="Optional manuscript title (auto-generated if omitted).",
    )
    parser.add_argument(
        "--max-citations",
        type=int,
        default=35,
        help="Target citation count in manuscript text.",
    )
    parser.add_argument(
        "--output-dir",
        default="output/nature_communications_aidd_demo",
        help="Output directory for generated artifacts.",
    )
    parser.add_argument(
        "--no-download-images",
        action="store_true",
        help="Disable downloading image assets listed in figure plan.",
    )
    return parser


def _default_metrics() -> list[ResultMetric]:
    return [
        ResultMetric(
            endpoint="Prospective hit rate",
            intervention="18.4%",
            comparator="10.1%",
            effect_size="RR 1.82",
            ci95="1.35 to 2.45",
            p_value="<0.001",
            chart_type="forest",
            interpretation="Hit discovery efficiency improved under AIDD ranking.",
        ),
        ResultMetric(
            endpoint="Median IC50 (nM)",
            intervention="38",
            comparator="71",
            effect_size="Δ=-33",
            ci95="-46 to -20",
            p_value="<0.001",
            chart_type="box",
            interpretation="Lead potency improved in the intervention arm.",
        ),
        ResultMetric(
            endpoint="Top-10 ADMET pass rate",
            intervention="70%",
            comparator="49%",
            effect_size="RR 1.43",
            ci95="1.08 to 1.88",
            p_value="0.01",
            chart_type="bar",
            interpretation="AIDD selections retained stronger developability characteristics.",
        ),
        ResultMetric(
            endpoint="Time-to-lead nomination",
            intervention="9.2 weeks",
            comparator="14.6 weeks",
            effect_size="HR 1.41",
            ci95="1.12 to 1.77",
            p_value="0.003",
            chart_type="km",
            interpretation="Lead nomination timeline was shortened with AIDD support.",
        ),
    ]


def _default_figure_assets() -> list[FigureAsset]:
    return [
        FigureAsset(
            figure_label="Figure 1A",
            title="Target protein complex structure (PDB 1HSG)",
            image_url="https://cdn.rcsb.org/images/structures/1hsg_assembly-1.jpeg",
            source="RCSB Protein Data Bank",
            license="RCSB PDB Usage Policy",
            usage_note="Structural context panel for target-binding rationale.",
        ),
        FigureAsset(
            figure_label="Figure 2A",
            title="Reference ligand 2D structure (PubChem CID 2244)",
            image_url="https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/2244/PNG",
            source="PubChem PUG REST",
            license="U.S. Government Work / Public domain data resource",
            usage_note="Medicinal chemistry visualization template.",
        ),
        FigureAsset(
            figure_label="Figure 2B",
            title="Comparator ligand 2D structure (PubChem CID 3672)",
            image_url="https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/3672/PNG",
            source="PubChem PUG REST",
            license="U.S. Government Work / Public domain data resource",
            usage_note="Comparator chemistry panel.",
        ),
    ]


def _safe_filename(label: str, url: str) -> str:
    parsed = urlparse(url)
    basename = Path(parsed.path).name
    ext = Path(basename).suffix.lower()
    if ext not in {".png", ".jpg", ".jpeg", ".webp", ".svg"}:
        ext = ".img"
    safe_label = re.sub(r"[^a-zA-Z0-9_-]+", "_", label.strip())
    return f"{safe_label}{ext}"


async def _download_images(assets: list[FigureAsset], output_dir: str) -> dict[str, str]:
    images_dir = Path(output_dir) / "figures" / "source_assets"
    images_dir.mkdir(parents=True, exist_ok=True)
    for old_file in images_dir.glob("*"):
        if old_file.is_file():
            old_file.unlink()
    downloaded: dict[str, str] = {}

    timeout = aiohttp.ClientTimeout(total=40)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for asset in assets:
            filename = _safe_filename(asset.figure_label, asset.image_url)
            path = images_dir / filename
            try:
                async with session.get(asset.image_url) as resp:
                    if resp.status == 200:
                        data = await resp.read()
                        if path.suffix == ".img":
                            content_type = (resp.headers.get("Content-Type") or "").lower()
                            if "png" in content_type:
                                path = path.with_suffix(".png")
                            elif "jpeg" in content_type or "jpg" in content_type:
                                path = path.with_suffix(".jpg")
                            elif "webp" in content_type:
                                path = path.with_suffix(".webp")
                        path.write_bytes(data)
                        downloaded[asset.figure_label] = str(path)
                    else:
                        downloaded[asset.figure_label] = f"download_failed_status_{resp.status}"
            except Exception as exc:  # noqa: BLE001
                downloaded[asset.figure_label] = f"download_failed_{exc}"

    return downloaded


async def run(args: argparse.Namespace) -> int:
    if args.max_citations <= 0:
        print("Error: --max-citations must be > 0", file=sys.stderr)
        return 2

    load_dotenv()

    spec = StudySpec(
        topic=args.topic,
        journal="Nature Communications",
        title=args.title,
        max_citations=args.max_citations,
        objective=(
            "To evaluate whether AIDD-assisted ranking improves hit quality, "
            "developability, and cycle-time efficiency."
        ),
        key_results=[
            "Prospective screening showed higher hit yield under AIDD prioritization.",
            "Lead optimization exhibited improved potency-developability balance.",
            "Decision latency to lead nomination was reduced.",
        ],
        limitations=[
            "Validation remains limited to selected target families.",
            "Wet-lab replication across independent sites is still required.",
        ],
        keywords=["AIDD", "drug discovery", "foundation models", "medicinal chemistry"],
        result_metrics=_default_metrics(),
        figure_assets=_default_figure_assets(),
    )

    pipeline = Manuscript11AgentPipeline()
    try:
        package = await pipeline.build(spec)
    except Exception as exc:  # noqa: BLE001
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

    if not args.no_download_images:
        downloaded = await _download_images(spec.figure_assets, args.output_dir)
        print("Downloaded images:")
        for label, path in downloaded.items():
            print(f"{label}: {path}")

    return 0


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    code = asyncio.run(run(args))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
