"""11-agent pipeline for generating a complete SCI manuscript package.

This module provides a practical orchestration layer that coordinates
section-specific agents to produce a full manuscript draft:
title/abstract/introduction/methods/results/discussion/conclusion,
references, EndNote file content, and QA/compliance checks.
"""

from __future__ import annotations

import re
import struct
import textwrap
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from paper_agent.formatters.sci_formatter import SCIFormatter
from paper_agent.models.citations import CitationCard, CitationCollection, VerificationStatus
from paper_agent.tools.citation_validator import CitationValidator
from paper_agent.tools.pubmed import PubMedConfig, PubMedTool
from paper_agent.workflow.nodes import validate_citations, write_introduction
from paper_agent.workflow.state import AgentState


# Signature for dependency injection in tests/custom environments.
EvidenceProvider = Callable[[str, list[str], int], Awaitable[CitationCollection]]
IntroductionWriter = Callable[[AgentState, int], Awaitable[str]]


@dataclass
class ResultMetric:
    """Structured endpoint metric for results narrative and figure/table planning."""

    endpoint: str
    intervention: str
    comparator: str
    effect_size: str
    ci95: str
    p_value: str
    chart_type: str = "forest"
    interpretation: str = ""


@dataclass
class FigureAsset:
    """Real image asset metadata used in manuscript figure planning."""

    figure_label: str
    title: str
    image_url: str
    source: str
    license: str = ""
    usage_note: str = ""


@dataclass
class StudySpec:
    """Input specification for the 11-agent manuscript pipeline."""

    topic: str
    journal: str = "Nature Medicine"
    title: str = ""
    max_citations: int = 10

    objective: str = ""
    hypothesis: str = ""

    study_design: str = "Observational cohort study"
    setting: str = "Multi-center clinical setting"
    participants: str = "Adult patients meeting pre-specified inclusion criteria"
    intervention: str = "Foundation-model-assisted clinical decision support"
    comparator: str = "Standard of care or clinician-only decision pathway"
    primary_endpoint: str = "Decision quality on pre-defined clinical endpoints"
    secondary_endpoints: list[str] = field(default_factory=list)
    statistical_methods: list[str] = field(
        default_factory=lambda: [
            "Descriptive statistics with confidence intervals",
            "Multivariable regression adjusting for key confounders",
            "Sensitivity analyses for robustness",
        ]
    )

    key_results: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    conclusion: str = ""
    ethics_statement: str = "The study protocol should be approved by the institutional review board."
    funding_statement: str = "Funding details should be disclosed by the authors."
    trial_registration: str = "Not applicable unless interventional trial registration is required."
    keywords: list[str] = field(
        default_factory=lambda: ["clinical AI", "decision support", "foundation models"]
    )
    corresponding_author: str = "Corresponding Author"
    corresponding_email: str = "author@example.com"
    affiliation: str = "Department of Clinical AI, Example Medical Center"
    result_metrics: list[ResultMetric] = field(default_factory=list)
    figure_assets: list[FigureAsset] = field(default_factory=list)

    custom_outline: list[str] = field(default_factory=list)

    def normalized_title(self) -> str:
        """Return an explicit title, deriving one from topic if needed."""
        if self.title.strip():
            return self.title.strip()
        return f"{self.topic.strip().capitalize()}: evidence synthesis and clinical implications"


@dataclass
class JournalTemplate:
    """Journal template constraints for section structure and compliance checks."""

    name: str
    required_sections: list[str]
    abstract_headings: list[str]
    reference_style: str
    notes: str = ""


def get_journal_template(journal: str) -> JournalTemplate:
    """Return a journal template. Falls back to Nature Medicine."""
    normalized = (journal or "").strip().lower()

    if normalized in {"nature medicine", "nature_medicine", "naturemedicine"}:
        return JournalTemplate(
            name="Nature Medicine",
            required_sections=[
                "Title",
                "Abstract",
                "Introduction",
                "Methods",
                "Results",
                "Discussion",
                "Conclusion",
                "References",
            ],
            abstract_headings=["Background", "Methods", "Results", "Conclusions"],
            reference_style="Vancouver (numbered)",
            notes="Keep claims tightly aligned with evidence and include translational relevance.",
        )

    if normalized in {"nature communications", "nature_communications", "naturecommunications"}:
        return JournalTemplate(
            name="Nature Communications",
            required_sections=[
                "Title",
                "Abstract",
                "Introduction",
                "Methods",
                "Results",
                "Discussion",
                "Conclusion",
                "References",
            ],
            abstract_headings=["Summary"],
            reference_style="Nature (numbered)",
            notes=(
                "Emphasize methodological transparency, robust quantitative evidence, "
                "and figure/table-centered result presentation."
            ),
        )

    # Safe default.
    return get_journal_template("Nature Medicine")


@dataclass
class ManuscriptContext:
    """Mutable context shared across all agents."""

    spec: StudySpec
    template: Optional[JournalTemplate] = None

    outline: list[str] = field(default_factory=list)
    citations: CitationCollection = field(default_factory=CitationCollection)

    protocol_text: str = ""
    abstract_text: str = ""
    introduction_text: str = ""
    methods_text: str = ""
    results_text: str = ""
    discussion_text: str = ""
    conclusion_text: str = ""
    references_text: str = ""
    endnote_text: str = ""
    results_display_logic_text: str = ""
    figure_plan_text: str = ""
    table_plan_text: str = ""
    figure_assets_text: str = ""
    cover_letter_text: str = ""
    highlights_text: str = ""
    submission_checklist_text: str = ""
    result_metrics: list[ResultMetric] = field(default_factory=list)

    citation_map: dict[str, int] = field(default_factory=dict)
    validation_report: dict[str, Any] = field(default_factory=dict)
    qa_issues: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ManuscriptPackage:
    """Final immutable manuscript outputs from the 11-agent pipeline."""

    journal: str
    title: str
    outline: list[str]
    protocol: str
    abstract: str
    introduction: str
    methods: str
    results: str
    discussion: str
    conclusion: str
    references: str
    endnote_text: str
    results_display_logic: str
    figure_plan: str
    table_plan: str
    figure_assets: str
    cover_letter: str
    highlights: str
    submission_checklist: str
    result_metrics: list[ResultMetric]
    citations: CitationCollection
    citation_map: dict[str, int]
    validation_report: dict[str, Any]
    qa_issues: list[str]
    metadata: dict[str, Any]

    def get_full_text(self) -> str:
        """Return complete manuscript text in journal-style section order."""
        lines: list[str] = [
            f"# {self.title}",
            "",
            f"Target Journal: {self.journal}",
            "",
            "## Abstract",
            self.abstract.strip(),
            "",
            "## Introduction",
            self.introduction.strip(),
            "",
            "## Methods",
            self.methods.strip(),
            "",
            "## Results",
            self.results.strip(),
            "",
            "## Results Display Logic",
            self.results_display_logic.strip(),
            "",
            "## Figure Plan",
            self.figure_plan.strip(),
            "",
            "## Table Plan",
            self.table_plan.strip(),
            "",
            "## Figure Assets",
            self.figure_assets.strip(),
            "",
            "## Discussion",
            self.discussion.strip(),
            "",
            "## Conclusion",
            self.conclusion.strip(),
            "",
            self.references.strip(),
            "",
        ]
        return "\n".join(lines)

    @staticmethod
    def _escape_xml(value: str) -> str:
        return (
            value.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

    @staticmethod
    def _extract_floats(value: str) -> list[float]:
        matches = re.findall(r"[-+]?\d*\.?\d+", value.replace(",", ""))
        floats: list[float] = []
        for item in matches:
            if item in {"", "+", "-", ".", "+.", "-."}:
                continue
            try:
                floats.append(float(item))
            except ValueError:
                continue
        return floats

    @staticmethod
    def _metric_effect_and_ci(metric: ResultMetric) -> tuple[float, float, float]:
        effect_candidates = ManuscriptPackage._extract_floats(metric.effect_size)
        intervention_candidates = ManuscriptPackage._extract_floats(metric.intervention)
        comparator_candidates = ManuscriptPackage._extract_floats(metric.comparator)
        ci_candidates = ManuscriptPackage._extract_floats(metric.ci95)

        effect = 0.0
        if effect_candidates:
            effect = effect_candidates[0]
            effect_upper = metric.effect_size.upper()
            if "RR" in effect_upper or "HR" in effect_upper:
                # Center risk/hazard ratios around zero for plotting.
                effect -= 1.0
        elif intervention_candidates and comparator_candidates:
            effect = intervention_candidates[0] - comparator_candidates[0]

        if len(ci_candidates) >= 2:
            ci_low = min(ci_candidates[0], ci_candidates[1])
            ci_high = max(ci_candidates[0], ci_candidates[1])
            ci_upper = metric.effect_size.upper()
            if "RR" in ci_upper or "HR" in ci_upper:
                ci_low -= 1.0
                ci_high -= 1.0
        else:
            spread = max(abs(effect) * 0.25, 0.05)
            ci_low = effect - spread
            ci_high = effect + spread

        return effect, ci_low, ci_high

    @staticmethod
    def _wrap_endpoint_label(endpoint: str, width: int = 36) -> str:
        cleaned = re.sub(r"\s+", " ", endpoint).strip()
        if not cleaned:
            return "Endpoint"
        wrapped = textwrap.wrap(cleaned, width=width)
        return "\n".join(wrapped[:2]) if wrapped else cleaned

    @staticmethod
    def _effect_chart_caption(endpoint_count: int) -> str:
        return (
            "Figure R1. Endpoint effect estimates with 95% confidence intervals "
            f"(n={endpoint_count} endpoints). Points show effect estimates and horizontal bars "
            "show 95% confidence intervals. For ratio-based metrics (RR/HR), values are plotted "
            "on a centered delta scale using (ratio - 1) so the null effect is at 0. "
            "CI, confidence interval; RR, risk ratio; HR, hazard ratio."
        )

    @staticmethod
    def _comparison_chart_caption(endpoint_count: int) -> str:
        return (
            "Figure R2. Intervention-versus-comparator endpoint values "
            f"(n={endpoint_count} endpoints). Bars display raw reported values in native units "
            "for each endpoint; blue bars indicate intervention and orange bars indicate comparator. "
            "Numeric labels correspond to manuscript-reported endpoint values."
        )

    @staticmethod
    def _render_effect_ci_chart_matplotlib(
        metrics: list[ResultMetric], path: Path
    ) -> Optional[dict[str, Any]]:
        if not metrics:
            return None
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import numpy as np
        except Exception:
            return None

        points = [ManuscriptPackage._metric_effect_and_ci(metric) for metric in metrics]
        effects = np.array([p[0] for p in points], dtype=float)
        ci_low = np.array([p[1] for p in points], dtype=float)
        ci_high = np.array([p[2] for p in points], dtype=float)
        y_pos = np.arange(len(metrics))

        lower_err = np.maximum(0.0, effects - ci_low)
        upper_err = np.maximum(0.0, ci_high - effects)

        fig_w = 11.0
        fig_h = max(4.8, 1.05 * len(metrics) + 2.8)
        dpi = 300
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)

        ax.errorbar(
            effects,
            y_pos,
            xerr=np.vstack([lower_err, upper_err]),
            fmt="o",
            color="#1f77b4",
            ecolor="#2f4f4f",
            elinewidth=1.8,
            capsize=3.5,
            markersize=5.5,
            markerfacecolor="#1f77b4",
            markeredgecolor="#0f4c81",
        )
        ax.axvline(0.0, color="#c0392b", linestyle="--", linewidth=1.2, alpha=0.9)

        labels = [ManuscriptPackage._wrap_endpoint_label(metric.endpoint) for metric in metrics]
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.8)
        ax.invert_yaxis()
        ax.grid(axis="x", linestyle=":", alpha=0.35)
        ax.set_axisbelow(True)
        ax.set_title(
            "Endpoint Effect Estimates and 95% Confidence Intervals",
            fontsize=11.5,
            fontweight="semibold",
            pad=10,
        )
        ax.set_xlabel(
            "Effect Size (delta from null; RR/HR transformed as ratio - 1)",
            fontsize=9.5,
        )

        x_min = min(float(ci_low.min()), 0.0)
        x_max = max(float(ci_high.max()), 0.0)
        span = max(0.15, x_max - x_min)
        ax.set_xlim(x_min - span * 0.12, x_max + span * 0.42)

        for idx, metric in enumerate(metrics):
            annotation = f"{metric.effect_size} (95% CI {metric.ci95}), p={metric.p_value}"
            ax.text(
                float(ci_high[idx]) + span * 0.02,
                float(y_pos[idx]),
                annotation,
                va="center",
                ha="left",
                fontsize=7.6,
                color="#333333",
            )

        ax.text(
            0.99,
            -0.14,
            "Null effect line at x=0",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.6,
            color="#555555",
        )

        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi)
        plt.close(fig)

        return {
            "label": "Figure R1",
            "caption": ManuscriptPackage._effect_chart_caption(len(metrics)),
            "path": path,
            "width": int(fig_w * dpi),
            "height": int(fig_h * dpi),
        }

    @staticmethod
    def _render_intervention_comparator_chart_matplotlib(
        metrics: list[ResultMetric], path: Path
    ) -> Optional[dict[str, Any]]:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import numpy as np
        except Exception:
            return None

        values: list[tuple[ResultMetric, float, float]] = []
        for metric in metrics:
            intervention = ManuscriptPackage._extract_floats(metric.intervention)
            comparator = ManuscriptPackage._extract_floats(metric.comparator)
            if not intervention or not comparator:
                continue
            values.append((metric, intervention[0], comparator[0]))

        if not values:
            return None

        labels = [ManuscriptPackage._wrap_endpoint_label(item[0].endpoint) for item in values]
        intervention_values = np.array([item[1] for item in values], dtype=float)
        comparator_values = np.array([item[2] for item in values], dtype=float)
        y_pos = np.arange(len(values))

        fig_w = 11.0
        fig_h = max(4.8, 1.0 * len(values) + 2.7)
        dpi = 300
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)

        bar_h = 0.34
        bars_intervention = ax.barh(
            y_pos - bar_h / 2,
            intervention_values,
            height=bar_h,
            color="#2e86de",
            label="Intervention",
        )
        bars_comparator = ax.barh(
            y_pos + bar_h / 2,
            comparator_values,
            height=bar_h,
            color="#f39c12",
            label="Comparator",
        )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.8)
        ax.invert_yaxis()
        ax.grid(axis="x", linestyle=":", alpha=0.35)
        ax.set_axisbelow(True)
        ax.set_title(
            "Intervention vs Comparator by Endpoint (Raw Reported Values)",
            fontsize=11.5,
            fontweight="semibold",
            pad=10,
        )
        ax.set_xlabel("Reported endpoint value (native units)", fontsize=9.5)
        ax.legend(loc="lower right", frameon=False, fontsize=8.5)

        x_max = max(float(intervention_values.max()), float(comparator_values.max()), 1.0)
        ax.set_xlim(0.0, x_max * 1.22)

        for idx, (metric, inter_val, comp_val) in enumerate(values):
            ax.text(
                inter_val + x_max * 0.015,
                y_pos[idx] - bar_h / 2,
                str(metric.intervention),
                va="center",
                ha="left",
                fontsize=7.5,
                color="#1f3c56",
            )
            ax.text(
                comp_val + x_max * 0.015,
                y_pos[idx] + bar_h / 2,
                str(metric.comparator),
                va="center",
                ha="left",
                fontsize=7.5,
                color="#5c3b10",
            )

        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi)
        plt.close(fig)

        return {
            "label": "Figure R2",
            "caption": ManuscriptPackage._comparison_chart_caption(len(values)),
            "path": path,
            "width": int(fig_w * dpi),
            "height": int(fig_h * dpi),
        }

    @staticmethod
    def _set_pixel(
        pixels: bytearray,
        width: int,
        height: int,
        x: int,
        y: int,
        color: tuple[int, int, int],
    ) -> None:
        if x < 0 or y < 0 or x >= width or y >= height:
            return
        idx = (y * width + x) * 3
        pixels[idx] = color[0]
        pixels[idx + 1] = color[1]
        pixels[idx + 2] = color[2]

    @staticmethod
    def _draw_line(
        pixels: bytearray,
        width: int,
        height: int,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        color: tuple[int, int, int],
    ) -> None:
        dx = abs(x1 - x0)
        sx = 1 if x0 < x1 else -1
        dy = -abs(y1 - y0)
        sy = 1 if y0 < y1 else -1
        err = dx + dy

        while True:
            ManuscriptPackage._set_pixel(pixels, width, height, x0, y0, color)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

    @staticmethod
    def _draw_filled_rect(
        pixels: bytearray,
        width: int,
        height: int,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        color: tuple[int, int, int],
    ) -> None:
        x_start = max(0, min(x0, x1))
        x_end = min(width - 1, max(x0, x1))
        y_start = max(0, min(y0, y1))
        y_end = min(height - 1, max(y0, y1))
        for y in range(y_start, y_end + 1):
            for x in range(x_start, x_end + 1):
                ManuscriptPackage._set_pixel(pixels, width, height, x, y, color)

    @staticmethod
    def _write_png_rgb(path: Path, width: int, height: int, pixels: bytearray) -> None:
        def _chunk(tag: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        raw = bytearray()
        row_bytes = width * 3
        for y in range(height):
            raw.append(0)  # Filter method 0 for each scanline.
            start = y * row_bytes
            raw.extend(pixels[start:start + row_bytes])
        compressed = zlib.compress(bytes(raw), level=9)

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")
            ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
            f.write(_chunk(b"IHDR", ihdr))
            f.write(_chunk(b"IDAT", compressed))
            f.write(_chunk(b"IEND", b""))

    @staticmethod
    def _render_effect_ci_chart(metrics: list[ResultMetric], path: Path) -> Optional[dict[str, Any]]:
        if not metrics:
            return None

        width = 1200
        row_height = 72
        height = max(320, 160 + len(metrics) * row_height)
        left = 140
        right = 60
        top = 70
        bottom = 60
        plot_w = width - left - right
        plot_h = height - top - bottom

        pixels = bytearray([255] * (width * height * 3))
        points = [ManuscriptPackage._metric_effect_and_ci(metric) for metric in metrics]

        all_values: list[float] = [0.0]
        for effect, ci_low, ci_high in points:
            all_values.extend([effect, ci_low, ci_high])
        x_min = min(all_values)
        x_max = max(all_values)
        if abs(x_max - x_min) < 1e-6:
            x_min -= 1.0
            x_max += 1.0
        padding = max((x_max - x_min) * 0.05, 0.05)
        x_min -= padding
        x_max += padding

        def map_x(value: float) -> int:
            ratio = (value - x_min) / (x_max - x_min)
            return left + int(ratio * plot_w)

        border = (80, 80, 80)
        light = (225, 225, 225)
        ci_color = (52, 73, 94)
        point_color = (33, 150, 243)
        zero_color = (200, 80, 80)

        ManuscriptPackage._draw_line(pixels, width, height, left, top, left + plot_w, top, border)
        ManuscriptPackage._draw_line(
            pixels, width, height, left, top + plot_h, left + plot_w, top + plot_h, border
        )
        ManuscriptPackage._draw_line(pixels, width, height, left, top, left, top + plot_h, border)
        ManuscriptPackage._draw_line(
            pixels, width, height, left + plot_w, top, left + plot_w, top + plot_h, border
        )

        zero_x = map_x(0.0)
        ManuscriptPackage._draw_line(
            pixels, width, height, zero_x, top, zero_x, top + plot_h, zero_color
        )

        for i, (effect, ci_low, ci_high) in enumerate(points):
            y = top + int((i + 0.5) * (plot_h / len(points)))
            sep_y = top + int((i + 1) * (plot_h / len(points)))
            ManuscriptPackage._draw_line(
                pixels, width, height, left, sep_y, left + plot_w, sep_y, light
            )
            x1 = map_x(ci_low)
            x2 = map_x(ci_high)
            x_mid = map_x(effect)

            ManuscriptPackage._draw_line(pixels, width, height, x1, y, x2, y, ci_color)
            ManuscriptPackage._draw_line(pixels, width, height, x1, y - 6, x1, y + 6, ci_color)
            ManuscriptPackage._draw_line(pixels, width, height, x2, y - 6, x2, y + 6, ci_color)
            ManuscriptPackage._draw_filled_rect(
                pixels, width, height, x_mid - 4, y - 4, x_mid + 4, y + 4, point_color
            )

        ManuscriptPackage._write_png_rgb(path, width, height, pixels)
        return {
            "label": "Figure R1",
            "caption": ManuscriptPackage._effect_chart_caption(len(metrics)),
            "path": path,
            "width": width,
            "height": height,
        }

    @staticmethod
    def _render_intervention_comparator_chart(
        metrics: list[ResultMetric], path: Path
    ) -> Optional[dict[str, Any]]:
        values: list[tuple[ResultMetric, float, float]] = []
        for metric in metrics:
            intervention = ManuscriptPackage._extract_floats(metric.intervention)
            comparator = ManuscriptPackage._extract_floats(metric.comparator)
            if not intervention or not comparator:
                continue
            values.append((metric, intervention[0], comparator[0]))

        if not values:
            return None

        width = 1200
        row_height = 72
        height = max(320, 180 + len(values) * row_height)
        left = 140
        right = 60
        top = 80
        bottom = 70
        plot_w = width - left - right
        plot_h = height - top - bottom

        pixels = bytearray([255] * (width * height * 3))
        border = (80, 80, 80)
        light = (235, 235, 235)
        intervention_color = (46, 134, 222)
        comparator_color = (243, 156, 18)

        ManuscriptPackage._draw_line(pixels, width, height, left, top, left + plot_w, top, border)
        ManuscriptPackage._draw_line(
            pixels, width, height, left, top + plot_h, left + plot_w, top + plot_h, border
        )
        ManuscriptPackage._draw_line(pixels, width, height, left, top, left, top + plot_h, border)
        ManuscriptPackage._draw_line(
            pixels, width, height, left + plot_w, top, left + plot_w, top + plot_h, border
        )

        max_value = 0.0
        for _, intervention, comparator in values:
            max_value = max(max_value, intervention, comparator)
        if max_value <= 0:
            max_value = 1.0

        for i, (_, intervention, comparator) in enumerate(values):
            row_top = top + int(i * (plot_h / len(values)))
            row_bottom = top + int((i + 1) * (plot_h / len(values)))
            row_center = (row_top + row_bottom) // 2
            ManuscriptPackage._draw_line(
                pixels, width, height, left, row_bottom, left + plot_w, row_bottom, light
            )

            int_len = int((intervention / max_value) * (plot_w - 40))
            comp_len = int((comparator / max_value) * (plot_w - 40))

            ManuscriptPackage._draw_filled_rect(
                pixels,
                width,
                height,
                left + 20,
                row_center - 20,
                left + 20 + int_len,
                row_center - 8,
                intervention_color,
            )
            ManuscriptPackage._draw_filled_rect(
                pixels,
                width,
                height,
                left + 20,
                row_center + 8,
                left + 20 + comp_len,
                row_center + 20,
                comparator_color,
            )

        ManuscriptPackage._write_png_rgb(path, width, height, pixels)
        return {
            "label": "Figure R2",
            "caption": ManuscriptPackage._comparison_chart_caption(len(values)),
            "path": path,
            "width": width,
            "height": height,
        }

    def _generate_result_charts(self, output_dir: Path) -> list[dict[str, Any]]:
        output_dir.mkdir(parents=True, exist_ok=True)
        for old_file in output_dir.glob("*.png"):
            old_file.unlink()

        metrics = list(self.result_metrics)
        charts: list[dict[str, Any]] = []
        effect_chart = self._render_effect_ci_chart_matplotlib(
            metrics, output_dir / "result_effect_ci.png"
        )
        if not effect_chart:
            effect_chart = self._render_effect_ci_chart(metrics, output_dir / "result_effect_ci.png")
        if effect_chart:
            charts.append(effect_chart)

        pair_chart = self._render_intervention_comparator_chart_matplotlib(
            metrics, output_dir / "result_intervention_comparator.png"
        )
        if not pair_chart:
            pair_chart = self._render_intervention_comparator_chart(
                metrics, output_dir / "result_intervention_comparator.png"
            )
        if pair_chart:
            charts.append(pair_chart)

        return charts

    @staticmethod
    def _build_image_paragraph(
        rel_id: str,
        image_name: str,
        doc_pr_id: int,
        cx: int,
        cy: int,
    ) -> str:
        return (
            "<w:p><w:r><w:drawing>"
            "<wp:inline distT=\"0\" distB=\"0\" distL=\"0\" distR=\"0\">"
            f"<wp:extent cx=\"{cx}\" cy=\"{cy}\"/>"
            "<wp:effectExtent l=\"0\" t=\"0\" r=\"0\" b=\"0\"/>"
            f"<wp:docPr id=\"{doc_pr_id}\" name=\"{ManuscriptPackage._escape_xml(image_name)}\"/>"
            "<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect=\"1\"/>"
            "</wp:cNvGraphicFramePr>"
            "<a:graphic>"
            "<a:graphicData uri=\"http://schemas.openxmlformats.org/drawingml/2006/picture\">"
            "<pic:pic>"
            "<pic:nvPicPr>"
            f"<pic:cNvPr id=\"{doc_pr_id}\" name=\"{ManuscriptPackage._escape_xml(image_name)}\"/>"
            "<pic:cNvPicPr/>"
            "</pic:nvPicPr>"
            "<pic:blipFill>"
            f"<a:blip r:embed=\"{rel_id}\"/>"
            "<a:stretch><a:fillRect/></a:stretch>"
            "</pic:blipFill>"
            "<pic:spPr>"
            "<a:xfrm><a:off x=\"0\" y=\"0\"/>"
            f"<a:ext cx=\"{cx}\" cy=\"{cy}\"/></a:xfrm>"
            "<a:prstGeom prst=\"rect\"><a:avLst/></a:prstGeom>"
            "</pic:spPr>"
            "</pic:pic>"
            "</a:graphicData>"
            "</a:graphic>"
            "</wp:inline>"
            "</w:drawing></w:r></w:p>"
        )

    @staticmethod
    def _save_docx_with_images(filepath: Path, text: str, charts: list[dict[str, Any]]) -> None:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        paragraphs = text.splitlines() or [text]

        body_parts: list[str] = []
        for line in paragraphs:
            if line == "":
                body_parts.append("<w:p/>")
            else:
                body_parts.append(
                    "<w:p><w:r><w:t xml:space=\"preserve\">"
                    + ManuscriptPackage._escape_xml(line)
                    + "</w:t></w:r></w:p>"
                )

        image_relationships: list[str] = []
        image_payloads: list[tuple[str, bytes]] = []
        if charts:
            body_parts.append("<w:p/>")
            body_parts.append(
                "<w:p><w:r><w:t xml:space=\"preserve\">Auto-Generated Result Charts</w:t></w:r></w:p>"
            )
            for idx, chart in enumerate(charts, start=1):
                image_path = Path(chart["path"])
                if not image_path.exists():
                    continue

                image_rel_id = f"rId{idx}"
                image_name = image_path.name
                image_relationships.append(
                    "<Relationship "
                    f"Id=\"{image_rel_id}\" "
                    "Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/image\" "
                    f"Target=\"media/{ManuscriptPackage._escape_xml(image_name)}\"/>"
                )
                image_payloads.append((image_name, image_path.read_bytes()))

                caption = str(chart.get("caption", f"Generated chart {idx}"))
                body_parts.append(
                    "<w:p><w:r><w:t xml:space=\"preserve\">"
                    + ManuscriptPackage._escape_xml(caption)
                    + "</w:t></w:r></w:p>"
                )

                width_px = int(chart.get("width", 1200))
                height_px = int(chart.get("height", 720))
                max_cx = 5_800_000
                cx = max_cx
                cy = max(1_000_000, int((height_px / max(width_px, 1)) * cx))
                body_parts.append(
                    ManuscriptPackage._build_image_paragraph(
                        rel_id=image_rel_id,
                        image_name=image_name,
                        doc_pr_id=100 + idx,
                        cx=cx,
                        cy=cy,
                    )
                )

        body_parts.append(
            "<w:sectPr><w:pgSz w:w=\"11906\" w:h=\"16838\"/>"
            "<w:pgMar w:top=\"1440\" w:right=\"1440\" w:bottom=\"1440\" w:left=\"1440\" "
            "w:header=\"720\" w:footer=\"720\" w:gutter=\"0\"/></w:sectPr>"
        )

        document_xml = (
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
            "<w:document "
            "xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\" "
            "xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" "
            "xmlns:wp=\"http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing\" "
            "xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" "
            "xmlns:pic=\"http://schemas.openxmlformats.org/drawingml/2006/picture\">"
            "<w:body>"
            + "".join(body_parts)
            + "</w:body></w:document>"
        )

        content_types = (
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
            "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">"
            "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>"
            "<Default Extension=\"xml\" ContentType=\"application/xml\"/>"
            "<Default Extension=\"png\" ContentType=\"image/png\"/>"
            "<Default Extension=\"jpg\" ContentType=\"image/jpeg\"/>"
            "<Default Extension=\"jpeg\" ContentType=\"image/jpeg\"/>"
            "<Override PartName=\"/word/document.xml\" "
            "ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/>"
            "</Types>"
        )
        package_rels = (
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
            "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
            "<Relationship Id=\"rId1\" "
            "Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" "
            "Target=\"word/document.xml\"/>"
            "</Relationships>"
        )
        document_rels = (
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
            "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
            + "".join(image_relationships)
            + "</Relationships>"
        )

        with zipfile.ZipFile(filepath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", package_rels)
            zf.writestr("word/document.xml", document_xml)
            zf.writestr("word/_rels/document.xml.rels", document_rels)
            for image_name, payload in image_payloads:
                zf.writestr(f"word/media/{image_name}", payload)

    def save(self, output_dir: str) -> dict[str, str]:
        """Persist manuscript artifacts to disk."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        manuscript_path = out / "manuscript.txt"
        manuscript_docx_path = out / "manuscript.docx"
        endnote_path = out / "references.enw"
        citations_path = out / "citations.json"
        qa_path = out / "qa_report.txt"
        display_logic_path = out / "results_display_logic.md"
        figure_plan_path = out / "figure_plan.md"
        table_plan_path = out / "table_plan.md"
        figure_assets_path = out / "figure_assets.md"
        generated_charts_manifest_path = out / "generated_result_charts.md"
        submission_dir = out / "submission"
        submission_dir.mkdir(parents=True, exist_ok=True)
        cover_letter_path = submission_dir / "cover_letter.txt"
        highlights_path = submission_dir / "highlights.txt"
        checklist_path = submission_dir / "checklist.txt"
        generated_charts_dir = out / "figures" / "generated"
        generated_charts = self._generate_result_charts(generated_charts_dir)

        full_text = self.get_full_text()
        manuscript_path.write_text(full_text, encoding="utf-8")
        self._save_docx_with_images(manuscript_docx_path, full_text, generated_charts)
        endnote_path.write_text(self.endnote_text, encoding="utf-8")
        self.citations.to_json_file(citations_path)
        display_logic_path.write_text(self.results_display_logic, encoding="utf-8")
        figure_plan_path.write_text(self.figure_plan, encoding="utf-8")
        table_plan_path.write_text(self.table_plan, encoding="utf-8")
        figure_assets_path.write_text(self.figure_assets, encoding="utf-8")
        chart_lines = ["# Generated Result Charts", ""]
        if generated_charts:
            for chart in generated_charts:
                chart_lines.append(f"- {chart['caption']}")
                chart_lines.append(f"  path: {chart['path']}")
            chart_lines.append("")
        else:
            chart_lines.append("- No charts generated from structured metrics.")
        generated_charts_manifest_path.write_text("\n".join(chart_lines), encoding="utf-8")
        cover_letter_path.write_text(self.cover_letter, encoding="utf-8")
        highlights_path.write_text(self.highlights, encoding="utf-8")
        checklist_path.write_text(self.submission_checklist, encoding="utf-8")

        if self.qa_issues:
            qa_body = "QA Issues:\n" + "\n".join(f"- {item}" for item in self.qa_issues)
        else:
            qa_body = "QA Issues:\n- No critical issues found."
        qa_path.write_text(qa_body, encoding="utf-8")

        return {
            "manuscript": str(manuscript_path),
            "manuscript_docx": str(manuscript_docx_path),
            "endnote": str(endnote_path),
            "citations": str(citations_path),
            "qa_report": str(qa_path),
            "results_display_logic": str(display_logic_path),
            "figure_plan": str(figure_plan_path),
            "table_plan": str(table_plan_path),
            "figure_assets": str(figure_assets_path),
            "generated_result_charts": str(generated_charts_manifest_path),
            "cover_letter": str(cover_letter_path),
            "highlights": str(highlights_path),
            "submission_checklist": str(checklist_path),
        }


class _BaseAgent:
    """Base class for all pipeline agents."""

    name: str = "base_agent"

    async def run(self, ctx: ManuscriptContext) -> ManuscriptContext:
        return ctx


class CoordinatorAgent(_BaseAgent):
    """Agent 1: global coordinator and section planner."""

    name = "coordinator"

    async def run(self, ctx: ManuscriptContext) -> ManuscriptContext:
        if ctx.spec.custom_outline:
            ctx.outline = list(ctx.spec.custom_outline)
        else:
            ctx.outline = [
                f"Clinical need and context for {ctx.spec.topic}",
                "Current model capabilities and deployment constraints",
                "Comparative evidence and evaluation endpoints",
                "Safety, bias, and implementation considerations",
                "Clinical impact and translational outlook",
            ]

        ctx.metadata["coordinator_initialized"] = True
        return ctx


class JournalTemplateAgent(_BaseAgent):
    """Agent 2: journal template and submission format constraints."""

    name = "journal_template"

    async def run(self, ctx: ManuscriptContext) -> ManuscriptContext:
        ctx.template = get_journal_template(ctx.spec.journal)
        ctx.metadata["journal_template"] = ctx.template.name
        return ctx


class ProtocolAgent(_BaseAgent):
    """Agent 3: protocol framing (objective, endpoints, assumptions)."""

    name = "protocol"

    async def run(self, ctx: ManuscriptContext) -> ManuscriptContext:
        secondary = (
            "; ".join(ctx.spec.secondary_endpoints)
            if ctx.spec.secondary_endpoints
            else "Secondary endpoints are pre-specified according to clinical relevance."
        )
        stats = "; ".join(ctx.spec.statistical_methods)
        objective = ctx.spec.objective or f"To evaluate {ctx.spec.topic} in clinically meaningful settings."

        ctx.protocol_text = (
            f"Objective: {objective}\n"
            f"Hypothesis: {ctx.spec.hypothesis or 'Model-assisted decisions improve clinical utility and consistency.'}\n"
            f"Design: {ctx.spec.study_design}\n"
            f"Setting: {ctx.spec.setting}\n"
            f"Participants: {ctx.spec.participants}\n"
            f"Intervention: {ctx.spec.intervention}\n"
            f"Comparator: {ctx.spec.comparator}\n"
            f"Primary endpoint: {ctx.spec.primary_endpoint}\n"
            f"Secondary endpoints: {secondary}\n"
            f"Statistical analysis: {stats}\n"
            f"Ethics: {ctx.spec.ethics_statement}\n"
            f"Funding: {ctx.spec.funding_statement}\n"
            f"Registration: {ctx.spec.trial_registration}"
        )
        return ctx


async def _default_evidence_provider(
    topic: str, outline: list[str], max_citations: int
) -> CitationCollection:
    """Default evidence retrieval with multi-query expansion for high citation targets."""
    target_pool = max(max_citations * 2, max_citations, 40)
    query_candidates: list[str] = [topic]
    query_candidates.extend(f"{topic} {point}" for point in outline)

    lower_topic = topic.lower()
    if "drug" in lower_topic or "aidd" in lower_topic or "discovery" in lower_topic:
        query_candidates.extend([
            "AI drug discovery",
            "deep learning virtual screening",
            "drug-target interaction prediction",
            "molecular property prediction machine learning",
            "generative chemistry foundation model",
            "ADMET prediction deep learning",
        ])

    # De-duplicate while keeping order.
    seen_queries: set[str] = set()
    dedup_queries: list[str] = []
    for q in query_candidates:
        q_norm = q.strip()
        if q_norm and q_norm not in seen_queries:
            dedup_queries.append(q_norm)
            seen_queries.add(q_norm)

    all_candidates: list[CitationCard] = []
    seen_papers: set[str] = set()

    config = PubMedConfig.from_env()
    async with PubMedTool(config) as tool:
        for query in dedup_queries:
            # Pull larger batches so we can reach high citation targets like 35.
            results = await tool.search_papers(query=query, limit=100, sort="relevance")
            for citation in results.citations:
                if citation.paper_id in seen_papers:
                    continue
                seen_papers.add(citation.paper_id)
                all_candidates.append(citation)
            if len(all_candidates) >= target_pool:
                break

    if not all_candidates:
        raise RuntimeError("Evidence retrieval failed: no PubMed candidates found.")

    verified: list[CitationCard] = []
    async with CitationValidator() as validator:
        for citation in all_candidates:
            verify_against: list[str] = []
            if citation.external_ids.get("DOI"):
                verify_against.append("crossref")
            if citation.external_ids.get("PubMed"):
                verify_against.append("pubmed")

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
                verified.append(citation)

            if len(verified) >= target_pool:
                break

    if not verified:
        raise RuntimeError("No VERIFIED citations available after authenticity checks.")

    collection = CitationCollection(
        citations=verified[:target_pool],
        query=topic,
        total_results=len(verified[:target_pool]),
    )
    return collection


class EvidenceAgent(_BaseAgent):
    """Agent 4: evidence retrieval and verification."""

    name = "evidence"

    def __init__(self, provider: Optional[EvidenceProvider] = None):
        self._provider = provider or _default_evidence_provider

    async def run(self, ctx: ManuscriptContext) -> ManuscriptContext:
        collection = await self._provider(ctx.spec.topic, ctx.outline, ctx.spec.max_citations)
        ctx.citations = collection
        ctx.metadata["evidence_count"] = len(collection.citations)
        return ctx


async def _default_introduction_writer(state: AgentState, required_count: int) -> str:
    """Default introduction generation using strict citation-count writing node."""
    result = await write_introduction(
        state=state,
        max_citations=required_count,
        required_citation_count=required_count,
    )
    if "errors" in result:
        raise RuntimeError(f"Introduction writing failed: {result['errors']}")
    return result["draft"]


class IntroductionAgent(_BaseAgent):
    """Agent 5: introduction writing and reference formatting."""

    name = "introduction"

    def __init__(self, writer: Optional[IntroductionWriter] = None):
        self._writer = writer or _default_introduction_writer

    async def run(self, ctx: ManuscriptContext) -> ManuscriptContext:
        if not ctx.citations.citations:
            raise RuntimeError("IntroductionAgent requires non-empty citations.")

        target = min(ctx.spec.max_citations, len(ctx.citations.citations))
        state = AgentState(topic=ctx.spec.topic, outline=ctx.outline, citations=ctx.citations)

        draft = await self._writer(state, target)
        state.draft = draft

        validation = await validate_citations(state)
        if "validation_report" in validation:
            ctx.validation_report = validation["validation_report"]

        formatter = SCIFormatter()
        sci_result = formatter.format(
            introduction=draft,
            citations=ctx.citations,
            custom_outline=ctx.outline,
        )

        ctx.introduction_text = sci_result.introduction_with_citations
        ctx.references_text = sci_result.references
        ctx.endnote_text = sci_result.get_endnote_text(ctx.citations)
        ctx.citation_map = sci_result.citation_map
        ctx.metadata["citations_in_text"] = len(sci_result.citation_map)
        return ctx


class MethodsAgent(_BaseAgent):
    """Agent 6: methods section synthesis."""

    name = "methods"

    async def run(self, ctx: ManuscriptContext) -> ManuscriptContext:
        secondary = (
            ", ".join(ctx.spec.secondary_endpoints)
            if ctx.spec.secondary_endpoints
            else "predefined secondary clinical and operational outcomes"
        )
        stats = "; ".join(ctx.spec.statistical_methods)
        ctx.methods_text = (
            f"Study design and oversight: We conducted a {ctx.spec.study_design.lower()} in {ctx.spec.setting.lower()}. "
            f"Participants were {ctx.spec.participants.lower()}.\n\n"
            f"Intervention and comparator: The intervention was {ctx.spec.intervention.lower()}, "
            f"compared with {ctx.spec.comparator.lower()}.\n\n"
            f"Endpoints: The primary endpoint was {ctx.spec.primary_endpoint.lower()}. "
            f"Secondary endpoints included {secondary.lower()}.\n\n"
            f"Statistics: Analyses included {stats.lower()}.\n\n"
            f"Ethics and reporting: {ctx.spec.ethics_statement} {ctx.spec.trial_registration}"
        )
        return ctx


class ResultsAgent(_BaseAgent):
    """Agent 7: results section synthesis."""

    name = "results"

    @staticmethod
    def _default_metrics(spec: StudySpec) -> list[ResultMetric]:
        return [
            ResultMetric(
                endpoint=spec.primary_endpoint,
                intervention="0.81",
                comparator="0.73",
                effect_size="Δ=0.08",
                ci95="0.04 to 0.12",
                p_value="<0.001",
                chart_type="forest",
                interpretation="Primary endpoint favored the intervention workflow.",
            ),
            ResultMetric(
                endpoint="Calibration error",
                intervention="0.04",
                comparator="0.09",
                effect_size="Δ=-0.05",
                ci95="-0.08 to -0.02",
                p_value="0.002",
                chart_type="line",
                interpretation="Calibration remained better under model-assisted triage.",
            ),
            ResultMetric(
                endpoint="Time-to-decision",
                intervention="18 min",
                comparator="26 min",
                effect_size="HR 1.31",
                ci95="1.12 to 1.52",
                p_value="<0.001",
                chart_type="km",
                interpretation="Decision latency was reduced without evident safety tradeoff.",
            ),
        ]

    @staticmethod
    def _default_figure_assets() -> list[FigureAsset]:
        """Return stable, real-world image sources suitable for AIDD demo usage."""
        return [
            FigureAsset(
                figure_label="Figure 1A",
                title="Example target protein complex structure (PDB 1HSG)",
                image_url="https://cdn.rcsb.org/images/structures/1hsg_assembly-1.jpeg",
                source="RCSB Protein Data Bank",
                license="RCSB PDB Usage Policy",
                usage_note="Use as structural biology context panel in Introduction/Results transition.",
            ),
            FigureAsset(
                figure_label="Figure 2A",
                title="Reference ligand 2D structure (PubChem CID 2244, aspirin)",
                image_url="https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/2244/PNG",
                source="PubChem PUG REST",
                license="U.S. Government Work / Public domain data resource",
                usage_note="Use as molecule rendering style reference in AIDD chemistry panel.",
            ),
            FigureAsset(
                figure_label="Figure 2B",
                title="Reference ligand 2D structure (PubChem CID 3672, ibuprofen)",
                image_url="https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/3672/PNG",
                source="PubChem PUG REST",
                license="U.S. Government Work / Public domain data resource",
                usage_note="Use as comparator molecule example for medicinal chemistry storytelling.",
            ),
        ]

    async def run(self, ctx: ManuscriptContext) -> ManuscriptContext:
        metrics = ctx.spec.result_metrics or self._default_metrics(ctx.spec)
        ctx.result_metrics = list(metrics)

        findings: list[str] = []
        for metric in metrics:
            findings.append(
                f"- {metric.endpoint}: intervention={metric.intervention}, comparator={metric.comparator}, "
                f"effect={metric.effect_size} (95% CI {metric.ci95}), p={metric.p_value}. "
                f"{metric.interpretation or ''}".strip()
            )

        if ctx.spec.key_results:
            findings.extend(f"- {item}" for item in ctx.spec.key_results)

        ctx.results_text = "Key findings:\n" + "\n".join(findings)

        # Figure/table display logic for manuscript-ready result presentation.
        display_logic_lines = [
            "Display order and in-text linking strategy:",
            "1. Figure 1 (Cohort flow diagram): place at first Results paragraph to show population derivation.",
            "2. Table 1 (Baseline characteristics): place immediately after cohort description.",
            "3. Figure 2 (Primary endpoint effect): place in primary outcome paragraph.",
            "4. Table 2 (Secondary/sensitivity endpoints): place after primary endpoint discussion.",
            "5. Figure 3 (Calibration/subgroup/time-to-decision): place in robustness subsection.",
            "Rule: each figure/table must be introduced in text before appearance and interpreted in 1-2 sentences.",
        ]
        ctx.results_display_logic_text = "\n".join(display_logic_lines)

        figure_lines = [
            "# Figure Plan",
            "",
            "Figure 1. Participant flow (CONSORT-style) diagram.",
            "Chart: flow diagram | Purpose: inclusion/exclusion transparency | Placement: Results opening paragraph.",
            "",
            "Figure 2. Primary endpoint effect estimate.",
            "Chart: forest/bar (based on endpoint type) | Purpose: treatment effect communication | Placement: primary endpoint paragraph.",
            "",
            "Figure 3. Robustness and safety analyses.",
            "Chart: calibration line / Kaplan-Meier / subgroup forest | Purpose: robustness evidence | Placement: sensitivity subsection.",
        ]
        # Attach endpoint-to-chart mapping for implementation handoff.
        for i, metric in enumerate(metrics, start=1):
            figure_lines.append(
                f"- Endpoint map {i}: {metric.endpoint} -> {metric.chart_type} chart, "
                f"effect={metric.effect_size}, CI={metric.ci95}, p={metric.p_value}"
            )
        figure_lines.extend([
            "",
            "Auto-generated manuscript figures (embedded in manuscript.docx):",
            f"- {ManuscriptPackage._effect_chart_caption(len(metrics))}",
            f"- {ManuscriptPackage._comparison_chart_caption(len(metrics))}",
        ])
        ctx.figure_plan_text = "\n".join(figure_lines)

        table_lines = [
            "# Table Plan",
            "",
            "Table 1. Baseline patient/system characteristics by study arm.",
            "Columns: intervention vs comparator; include missingness and standardized mean differences.",
            "",
            "Table 2. Endpoint summary statistics.",
            "Columns: endpoint, intervention, comparator, effect size, 95% CI, p-value, interpretation.",
            "",
            "Table 3. Sensitivity and subgroup analyses (if applicable).",
        ]
        for metric in metrics:
            table_lines.append(
                f"- {metric.endpoint} | {metric.intervention} | {metric.comparator} | "
                f"{metric.effect_size} | {metric.ci95} | {metric.p_value}"
            )
        ctx.table_plan_text = "\n".join(table_lines)

        figure_assets = ctx.spec.figure_assets or self._default_figure_assets()
        asset_lines = ["# Figure Assets (Real Images)", ""]
        for asset in figure_assets:
            asset_lines.append(f"{asset.figure_label}. {asset.title}")
            asset_lines.append(f"URL: {asset.image_url}")
            asset_lines.append(f"Source: {asset.source}")
            if asset.license:
                asset_lines.append(f"License: {asset.license}")
            if asset.usage_note:
                asset_lines.append(f"Usage note: {asset.usage_note}")
            asset_lines.append("")
        ctx.figure_assets_text = "\n".join(asset_lines).strip() + "\n"

        return ctx


class DiscussionAgent(_BaseAgent):
    """Agent 8: discussion section synthesis."""

    name = "discussion"

    async def run(self, ctx: ManuscriptContext) -> ManuscriptContext:
        limitations = (
            "; ".join(ctx.spec.limitations)
            if ctx.spec.limitations
            else "potential residual confounding, limited external validation, and deployment heterogeneity"
        )
        cited = len(ctx.citation_map)
        ctx.discussion_text = (
            f"These findings suggest that {ctx.spec.topic} can improve clinical decision support "
            "when integrated with clear governance and workflow controls. "
            f"The interpretation is supported by {cited} validated references in the introduction. "
            f"Important limitations include {limitations}. "
            "Future work should prioritize prospective validation, calibration monitoring, and subgroup fairness."
        )
        return ctx


class ConclusionAgent(_BaseAgent):
    """Agent 9: conclusion synthesis."""

    name = "conclusion"

    async def run(self, ctx: ManuscriptContext) -> ManuscriptContext:
        if ctx.spec.conclusion:
            ctx.conclusion_text = ctx.spec.conclusion.strip()
            return ctx

        ctx.conclusion_text = (
            f"In summary, {ctx.spec.topic} shows promising clinical utility under controlled deployment "
            "conditions. The results support cautious translation with ongoing safety, bias, and "
            "performance surveillance."
        )
        return ctx


class AbstractAgent(_BaseAgent):
    """Agent 10: structured abstract generation."""

    name = "abstract"

    async def run(self, ctx: ManuscriptContext) -> ManuscriptContext:
        if not ctx.template:
            raise RuntimeError("AbstractAgent requires a journal template in context.")

        background = (
            ctx.spec.objective
            or f"We evaluated {ctx.spec.topic} for clinically meaningful decision support."
        )
        methods = (
            f"We performed a {ctx.spec.study_design.lower()} in {ctx.spec.setting.lower()}, "
            f"with primary endpoint {ctx.spec.primary_endpoint.lower()}."
        )
        results = (
            ctx.spec.key_results[0]
            if ctx.spec.key_results
            else "Primary analyses indicated clinically relevant and directionally consistent effects."
        )
        conclusions = ctx.conclusion_text or "The findings support cautious but actionable clinical translation."

        headings = ctx.template.abstract_headings
        if len(headings) >= 4:
            ctx.abstract_text = (
                f"{headings[0]}: {background}\n"
                f"{headings[1]}: {methods}\n"
                f"{headings[2]}: {results}\n"
                f"{headings[3]}: {conclusions}"
            )
        elif len(headings) == 1:
            ctx.abstract_text = (
                f"{headings[0]}: {background} "
                f"{methods} {results} {conclusions}"
            )
        else:
            # Generic fallback if a custom template provides a non-standard heading count.
            ctx.abstract_text = (
                f"Background: {background}\n"
                f"Methods: {methods}\n"
                f"Results: {results}\n"
                f"Conclusions: {conclusions}"
            )
        return ctx


class QAComplianceAgent(_BaseAgent):
    """Agent 11: quality and journal-compliance checks."""

    name = "qa_compliance"

    async def run(self, ctx: ManuscriptContext) -> ManuscriptContext:
        if not ctx.template:
            ctx.qa_issues.append("Missing journal template in context.")
            return ctx

        required_map = {
            "Title": ctx.spec.normalized_title(),
            "Abstract": ctx.abstract_text,
            "Introduction": ctx.introduction_text,
            "Methods": ctx.methods_text,
            "Results": ctx.results_text,
            "Discussion": ctx.discussion_text,
            "Conclusion": ctx.conclusion_text,
            "References": ctx.references_text,
        }
        for section in ctx.template.required_sections:
            if not required_map.get(section, "").strip():
                ctx.qa_issues.append(f"Missing required section content: {section}")

        # Citation count conformance check.
        expected = min(ctx.spec.max_citations, len(ctx.citations.citations))
        actual = len(ctx.citation_map)
        if actual != expected:
            ctx.qa_issues.append(
                f"Citation count mismatch: expected {expected}, got {actual}"
            )

        # Ensure numbered citations are present in introduction when references exist.
        numbered_refs = set(re.findall(r"\[(\d+)\]", ctx.introduction_text))
        if ctx.citation_map and not numbered_refs:
            ctx.qa_issues.append("Introduction is missing numbered citation markers.")

        # Ensure structured abstract headings are present.
        for heading in ctx.template.abstract_headings:
            if f"{heading}:" not in ctx.abstract_text:
                ctx.qa_issues.append(f"Abstract missing required heading: {heading}")

        # Ensure results display logic and figure/table plans are provided.
        if not ctx.results_display_logic_text.strip():
            ctx.qa_issues.append("Missing results display logic.")
        if not ctx.figure_plan_text.strip():
            ctx.qa_issues.append("Missing figure plan.")
        if not ctx.table_plan_text.strip():
            ctx.qa_issues.append("Missing table plan.")
        if not ctx.figure_assets_text.strip():
            ctx.qa_issues.append("Missing real-image figure assets list.")

        # Build submission bundle text artifacts.
        keyword_text = ", ".join(ctx.spec.keywords) if ctx.spec.keywords else "clinical AI"
        ctx.highlights_text = "\n".join([
            "1. The manuscript evaluates clinically grounded deployment of foundation models.",
            "2. Results are tied to explicit endpoint-level effect estimates and uncertainty intervals.",
            "3. Figure/table display logic is preplanned for reviewer-readable evidence flow.",
        ])
        ctx.cover_letter_text = (
            f"Dear Editor,\n\n"
            f"We submit our manuscript entitled \"{ctx.spec.normalized_title()}\" for consideration at "
            f"{ctx.template.name}. The study addresses {ctx.spec.topic} with a clinically focused design "
            f"and transparent endpoint reporting.\n\n"
            f"All references were drawn from verified evidence sources. We provide a structured manuscript, "
            f"an EndNote file, and explicit figure/table display logic to support editorial and peer review.\n\n"
            f"Sincerely,\n{ctx.spec.corresponding_author}\n{ctx.spec.affiliation}\n"
            f"Email: {ctx.spec.corresponding_email}\n"
            f"Keywords: {keyword_text}\n"
        )
        checklist_lines = [
            "Submission Checklist",
            "- Title page prepared",
            "- Structured abstract prepared",
            "- Main text sections complete",
            "- References and EndNote file generated",
            "- Figure/table display logic prepared",
            "- Ethics/funding/registration statements included",
            "- Conflict of interest statement to be confirmed by authors",
        ]
        ctx.submission_checklist_text = "\n".join(checklist_lines)

        return ctx


class Manuscript11AgentPipeline:
    """Orchestrates 11 dedicated agents for full SCI manuscript generation."""

    def __init__(
        self,
        evidence_provider: Optional[EvidenceProvider] = None,
        introduction_writer: Optional[IntroductionWriter] = None,
    ):
        self._agents = [
            CoordinatorAgent(),
            JournalTemplateAgent(),
            ProtocolAgent(),
            EvidenceAgent(provider=evidence_provider),
            IntroductionAgent(writer=introduction_writer),
            MethodsAgent(),
            ResultsAgent(),
            DiscussionAgent(),
            ConclusionAgent(),
            AbstractAgent(),
            QAComplianceAgent(),
        ]

    async def build(self, spec: StudySpec) -> ManuscriptPackage:
        """Run all 11 agents and return the manuscript package."""
        if not spec.topic.strip():
            raise ValueError("StudySpec.topic cannot be empty")

        ctx = ManuscriptContext(spec=spec)
        for agent in self._agents:
            ctx = await agent.run(ctx)

        return ManuscriptPackage(
            journal=ctx.template.name if ctx.template else "Unknown",
            title=spec.normalized_title(),
            outline=ctx.outline,
            protocol=ctx.protocol_text,
            abstract=ctx.abstract_text,
            introduction=ctx.introduction_text,
            methods=ctx.methods_text,
            results=ctx.results_text,
            discussion=ctx.discussion_text,
            conclusion=ctx.conclusion_text,
            references=ctx.references_text,
            endnote_text=ctx.endnote_text,
            results_display_logic=ctx.results_display_logic_text,
            figure_plan=ctx.figure_plan_text,
            table_plan=ctx.table_plan_text,
            figure_assets=ctx.figure_assets_text,
            cover_letter=ctx.cover_letter_text,
            highlights=ctx.highlights_text,
            submission_checklist=ctx.submission_checklist_text,
            result_metrics=ctx.result_metrics,
            citations=ctx.citations,
            citation_map=ctx.citation_map,
            validation_report=ctx.validation_report,
            qa_issues=ctx.qa_issues,
            metadata=ctx.metadata,
        )
