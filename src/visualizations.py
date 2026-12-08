"""
Programmatic vector diagrams and analytical charts for Case Study No. 27.

All figures use a unified academic editorial palette and export both vector SVG
and 300-DPI PNG assets for consistent inclusion across the report and slides.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier

from src.decision_tree import FEATURE_DISPLAY_NAMES, _format_inr, format_condition


# Cohesive Editorial Color System
PALETTE = {
    "navy": "#162B49",
    "charcoal": "#2B3440",
    "slate": "#5C6B7A",
    "border": "#CBD5E1",
    "bg_white": "#FFFFFF",
    "bg_soft": "#F8FAFC",
    "blue": "#2E6B9E",
    "blue_soft": "#EAF1F8",
    "teal": "#1F7A6B",
    "teal_soft": "#E6F4F1",
    "red": "#B5443E",
    "red_soft": "#F9EAE9",
    "amber": "#B87D1E",
    "amber_soft": "#FDF5E6",
    "grey_soft": "#F1F5F9",
}


def apply_editorial_style() -> None:
    """Configure consistent Matplotlib typography and clean axes defaults."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.edgecolor": PALETTE["border"],
            "axes.linewidth": 0.9,
            "axes.labelcolor": PALETTE["charcoal"],
            "axes.titlecolor": PALETTE["navy"],
            "xtick.color": PALETTE["slate"],
            "ytick.color": PALETTE["slate"],
            "text.color": PALETTE["charcoal"],
            "figure.facecolor": PALETTE["bg_white"],
            "axes.facecolor": PALETTE["bg_white"],
            "svg.fonttype": "path",
        }
    )


def _save_dual(fig: plt.Figure, out_stem: Path, dpi: int = 320) -> None:
    """Save figure as both vector SVG and high-resolution PNG."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out_stem}.svg", format="svg", bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(f"{out_stem}.png", format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def _draw_box(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = PALETTE["bg_soft"],
    edgecolor: str = PALETTE["blue"],
    title_color: str = PALETTE["navy"],
    subtitle_color: str = PALETTE["charcoal"],
    title_size: float = 9.0,
    subtitle_size: float = 7.8,
    lw: float = 1.4,
    radius: float = 0.14,
) -> FancyBboxPatch:
    """Draw a clean rounded rectangular box centered at (cx, cy)."""
    patch = FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(
            cx,
            cy + h * 0.17,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            cx,
            cy - h * 0.20,
            subtitle,
            ha="center",
            va="center",
            fontsize=subtitle_size,
            color=subtitle_color,
            zorder=4,
        )
    else:
        ax.text(
            cx,
            cy,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
    return patch


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    label: str = "",
    label_pos: tuple[float, float] | None = None,
    color: str = PALETTE["slate"],
    lw: float = 1.4,
    rad: float = 0.0,
    label_color: str | None = None,
    fontsize: float = 7.8,
) -> None:
    """Draw an annotated connector arrow between two coordinates."""
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(arrow)
    if label:
        lx, ly = label_pos if label_pos is not None else ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
        ax.text(
            lx,
            ly,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color=label_color or color,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=PALETTE["bg_white"], edgecolor="none", alpha=0.92),
            zorder=5,
        )


def draw_diagram_01_workflow(diagrams_dir: Path) -> None:
    """Diagram 1: Complete 10-step explainable loan approval ML workflow."""
    apply_editorial_style()
    fig, ax = plt.subplots(figsize=(13.2, 5.7))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.7)
    ax.axis("off")

    ax.text(
        0.35,
        5.35,
        "End-to-End Machine Learning Workflow for Explainable Cooperative Loan Approval",
        fontsize=11.5,
        fontweight="bold",
        color=PALETTE["navy"],
        ha="left",
        va="center",
    )
    ax.text(
        0.35,
        5.03,
        "Ten-stage pipeline emphasizing leakage-free preprocessing, depth control, rule extraction, and human branch review",
        fontsize=8.6,
        color=PALETTE["slate"],
        ha="left",
        va="center",
    )

    # Subtle stage bands
    bands = [
        (0.25, 2.78, 12.7, 1.92, PALETTE["blue_soft"], "PHASE I: DATA PREPARATION & LEAKAGE-FREE SPLITTING"),
        (0.25, 0.30, 12.7, 1.92, PALETTE["teal_soft"], "PHASE II: TREE TRAINING, EVALUATION & GOVERNANCE"),
    ]
    for bx, by, bw, bh, bcol, blabel in bands:
        rect = FancyBboxPatch(
            (bx, by), bw, bh,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=bcol, edgecolor=PALETTE["border"], linewidth=0.9, alpha=0.45, zorder=1
        )
        ax.add_patch(rect)
        ax.text(bx + (1.65 if "PHASE II" in blabel else 0.22), by + bh - 0.18, blabel, fontsize=7.6, fontweight="bold", color=PALETTE["slate"], ha="left", va="center")

    top_steps = [
        ("1. Raw Applicant Data", "5 non-sensitive features\n(n = 600 synthetic)"),
        ("2. Data Inspection", "Check ranges, class ratio\n& missing patterns"),
        ("3. Missing Values", "Median (numeric) &\nMode (Credit History)"),
        ("4. Feature Prep", "Ordinal Credit Map\n(Poor < Fair < Good)"),
        ("5. Train / Val / Test", "Stratified 60/20/20\nFit imputer on Train only"),
    ]
    bot_steps = [
        ("6. Tree Training", "Gini impurity splits &\npruning (leaf / alpha)"),
        ("7. Model Evaluation", "Depth sweep, CV, F1,\nPrecision & Conf. Matrix"),
        ("8. Rule Extraction", "Translate leaf paths into\nIF-THEN policy rules"),
        ("9. Human Review", "Compare vs. expert rules\n& flag borderline cases"),
        ("10. Clear Decision", "Explainable Approve /\nReject reason code"),
    ]

    xs = [1.5, 3.98, 6.46, 8.94, 11.42]
    bw, bh = 2.10, 1.05
    for idx, (title, sub) in enumerate(top_steps):
        _draw_box(
            ax, xs[idx], 3.58, bw, bh, title, sub,
            facecolor=PALETTE["bg_white"], edgecolor=PALETTE["blue"],
            title_size=8.3, subtitle_size=7.3,
        )
        if idx < 4:
            _draw_arrow(ax, (xs[idx] + bw / 2 + 0.03, 3.58), (xs[idx + 1] - bw / 2 - 0.03, 3.58), color=PALETTE["blue"])

    bot_xs = xs
    for idx, (title, sub) in enumerate(bot_steps):
        edge = PALETTE["teal"] if idx >= 2 else PALETTE["blue"]
        fill = PALETTE["bg_white"] if idx < 4 else PALETTE["teal_soft"]
        _draw_box(
            ax, bot_xs[idx], 1.10, bw, bh, title, sub,
            facecolor=fill, edgecolor=edge,
            title_size=8.3, subtitle_size=7.3,
        )
        if idx < 4:
            _draw_arrow(ax, (bot_xs[idx] + bw / 2 + 0.03, 1.10), (bot_xs[idx + 1] - bw / 2 - 0.03, 1.10), color=edge)

    # Clean channel between Phase I and Phase II
    ax.plot([11.42, 11.42, 1.5], [3.03, 2.50, 2.50], color=PALETTE["navy"], lw=1.4, zorder=2)
    _draw_arrow(ax, (1.5, 2.50), (1.5, 1.66), color=PALETTE["navy"], lw=1.4)
    ax.text(
        6.46, 2.50, "Leakage-free preprocessed matrices -> Model fitting",
        ha="center", va="center", fontsize=7.7, fontweight="bold", color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["bg_white"], edgecolor=PALETTE["border"], lw=0.8),
        zorder=5,
    )

    _save_dual(fig, diagrams_dir / "diagram_01_ml_workflow")


def draw_diagram_02_conceptual_tree(diagrams_dir: Path) -> None:
    """Diagram 2: Simplified 5-attribute conceptual Decision Tree architecture."""
    apply_editorial_style()
    fig, ax = plt.subplots(figsize=(13.6, 7.6))
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    ax.text(
        0.3, 7.25,
        "Conceptual Five-Attribute Decision Tree Architecture for Loan Underwriting",
        fontsize=11.8, fontweight="bold", color=PALETTE["navy"], ha="left", va="center",
    )
    ax.text(
        0.3, 6.93,
        "Illustrative educational hierarchy demonstrating Root Node, Decision Nodes, Branches, Thresholds, and Leaf Outcomes",
        fontsize=8.7, color=PALETTE["slate"], ha="left", va="center",
    )

    # Level 0 (Root): Credit History
    _draw_box(
        ax, 6.6, 6.12, 3.2, 0.78,
        "ROOT NODE: Credit History",
        "Primary repayment reliability check",
        facecolor=PALETTE["blue_soft"], edgecolor=PALETTE["navy"], lw=1.8,
        title_size=9.2, subtitle_size=7.6,
    )

    # Level 1
    _draw_box(
        ax, 1.55, 4.72, 2.3, 0.74,
        "LEAF: REJECTED",
        "High historical default risk",
        facecolor=PALETTE["red_soft"], edgecolor=PALETTE["red"], title_color=PALETTE["red"],
    )
    _draw_box(
        ax, 5.15, 4.72, 2.75, 0.74,
        "DECISION: Existing Savings",
        "Liquidity buffer check",
        facecolor=PALETTE["bg_soft"], edgecolor=PALETTE["blue"],
    )
    _draw_box(
        ax, 9.85, 4.72, 2.8, 0.74,
        "DECISION: Annual Income",
        "Baseline repayment capacity",
        facecolor=PALETTE["bg_soft"], edgecolor=PALETTE["blue"],
    )

    _draw_arrow(ax, (5.2, 5.75), (1.85, 5.12), label="Poor", label_pos=(3.3, 5.52), color=PALETTE["red"])
    _draw_arrow(ax, (6.2, 5.71), (5.35, 5.12), label="Fair", label_pos=(5.72, 5.42), color=PALETTE["amber"])
    _draw_arrow(ax, (7.9, 5.75), (9.65, 5.12), label="Good", label_pos=(8.95, 5.52), color=PALETTE["teal"])

    # Level 2 under Existing Savings (Fair)
    _draw_box(
        ax, 2.75, 3.25, 2.25, 0.72,
        "LEAF: REJECTED",
        "Insufficient safety cushion",
        facecolor=PALETTE["red_soft"], edgecolor=PALETTE["red"], title_color=PALETTE["red"],
    )
    _draw_box(
        ax, 5.70, 3.25, 2.65, 0.74,
        "DECISION: Debt-to-Income",
        "Existing EMI burden check",
        facecolor=PALETTE["bg_soft"], edgecolor=PALETTE["blue"],
    )
    _draw_arrow(ax, (4.35, 4.33), (2.95, 3.64), label="<= ₹1,00,000", label_pos=(3.55, 4.02), color=PALETTE["slate"])
    _draw_arrow(ax, (5.50, 4.33), (5.70, 3.65), label="> ₹1,00,000", label_pos=(5.70, 4.02), color=PALETTE["slate"])

    # Level 3 under Fair -> DTI
    _draw_box(
        ax, 4.45, 1.78, 2.15, 0.70,
        "LEAF: APPROVED",
        "Savings offset Fair credit",
        facecolor=PALETTE["teal_soft"], edgecolor=PALETTE["teal"], title_color=PALETTE["teal"],
    )
    _draw_box(
        ax, 6.95, 1.78, 2.15, 0.70,
        "LEAF: REJECTED",
        "Excessive EMI obligation",
        facecolor=PALETTE["red_soft"], edgecolor=PALETTE["red"], title_color=PALETTE["red"],
    )
    _draw_arrow(ax, (5.25, 2.86), (4.55, 2.16), label="<= 35%", label_pos=(4.80, 2.54), color=PALETTE["teal"])
    _draw_arrow(ax, (6.20, 2.86), (6.85, 2.16), label="> 35%", label_pos=(6.65, 2.54), color=PALETTE["red"])

    # Level 2 under Annual Income (Good)
    _draw_box(
        ax, 8.60, 3.25, 2.35, 0.72,
        "LEAF: REJECTED",
        "Income <= ₹4,00,000 floor",
        facecolor=PALETTE["red_soft"], edgecolor=PALETTE["red"], title_color=PALETTE["red"],
    )
    _draw_box(
        ax, 11.45, 3.25, 2.55, 0.74,
        "DECISION: DTI Ratio",
        "Debt burden threshold",
        facecolor=PALETTE["bg_soft"], edgecolor=PALETTE["blue"],
    )
    _draw_arrow(ax, (9.40, 4.33), (8.70, 3.64), label="<= ₹4,00,000", label_pos=(8.88, 4.02), color=PALETTE["slate"])
    _draw_arrow(ax, (10.45, 4.33), (11.35, 3.65), label="> ₹4,00,000", label_pos=(11.05, 4.02), color=PALETTE["slate"])

    # Level 3 under Good -> DTI
    _draw_box(
        ax, 10.05, 1.78, 2.60, 0.72,
        "DECISION: Emp. Stability",
        "Tenure consistency check",
        facecolor=PALETTE["bg_soft"], edgecolor=PALETTE["blue"],
    )
    _draw_box(
        ax, 12.50, 1.78, 1.85, 0.70,
        "LEAF: REJECTED",
        "DTI > 40% limit",
        facecolor=PALETTE["red_soft"], edgecolor=PALETTE["red"], title_color=PALETTE["red"],
        title_size=8.2, subtitle_size=7.1,
    )
    _draw_arrow(ax, (10.95, 2.86), (10.15, 2.16), label="<= 40%", label_pos=(10.45, 2.54), color=PALETTE["teal"])
    _draw_arrow(ax, (11.95, 2.86), (12.45, 2.16), label="> 40%", label_pos=(12.35, 2.54), color=PALETTE["red"])

    # Level 4 under Emp. Stability
    _draw_box(
        ax, 8.85, 0.48, 2.25, 0.68,
        "LEAF: APPROVED",
        "Stable income & low risk",
        facecolor=PALETTE["teal_soft"], edgecolor=PALETTE["teal"], title_color=PALETTE["teal"],
    )
    _draw_box(
        ax, 11.65, 0.48, 2.25, 0.68,
        "LEAF: REJECTED",
        "Insufficient job tenure",
        facecolor=PALETTE["red_soft"], edgecolor=PALETTE["red"], title_color=PALETTE["red"],
    )
    _draw_arrow(ax, (9.60, 1.40), (8.95, 0.85), label=">= 2.0 yrs", label_pos=(9.15, 1.15), color=PALETTE["teal"])
    _draw_arrow(ax, (10.65, 1.40), (11.50, 0.85), label="< 2.0 yrs", label_pos=(11.20, 1.15), color=PALETTE["red"])

    # Terminology Legend Box bottom-left
    leg = FancyBboxPatch(
        (0.25, 0.25), 3.65, 1.82,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor=PALETTE["bg_soft"], edgecolor=PALETTE["border"], lw=1.0, zorder=2
    )
    ax.add_patch(leg)
    ax.text(0.45, 1.84, "TREE ANATOMY LEGEND", fontsize=8.3, fontweight="bold", color=PALETTE["navy"])
    legend_items = [
        (PALETTE["blue_soft"], PALETTE["navy"], "Root Node: First split (highest gain)"),
        (PALETTE["bg_soft"], PALETTE["blue"], "Decision Node: Subsequent attribute test"),
        (PALETTE["teal_soft"], PALETTE["teal"], "Approved Leaf: Terminal positive rule"),
        (PALETTE["red_soft"], PALETTE["red"], "Rejected Leaf: Terminal decline rule"),
    ]
    for i, (fc, ec, desc) in enumerate(legend_items):
        yy = 1.50 - i * 0.32
        ax.add_patch(Rectangle((0.45, yy - 0.09), 0.26, 0.18, facecolor=fc, edgecolor=ec, lw=1.1, zorder=3))
        ax.text(0.82, yy, desc, fontsize=7.6, color=PALETTE["charcoal"], va="center")

    _save_dual(fig, diagrams_dir / "diagram_02_conceptual_tree_architecture")


def draw_diagram_03_entropy_ig(diagrams_dir: Path, worked_examples: list[dict[str, Any]]) -> None:
    """Diagram 3: Visual Entropy & Information Gain calculation for two candidate splits."""
    apply_editorial_style()
    s1, s2 = worked_examples[0], worked_examples[1]

    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    ax.text(
        0.3, 6.85,
        "Visual Calculation of Entropy and Information Gain (14-Applicant Manual Dataset)",
        fontsize=11.5, fontweight="bold", color=PALETTE["navy"], ha="left", va="center",
    )
    ax.text(
        0.3, 6.53,
        "Comparing two candidate root splits: Credit History = Good (IG = 0.2578 bits) vs. Annual Income <= ₹5,00,000 (IG = 0.1281 bits)",
        fontsize=8.6, color=PALETTE["slate"], ha="left", va="center",
    )

    def draw_node_with_bar(
        cx: float, cy: float, w: float, h: float, title: str,
        app: int, rej: int, entropy: float, gini: float,
        highlight_color: str = PALETTE["blue"], fill: str = PALETTE["bg_white"],
    ) -> None:
        patch = FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=fill, edgecolor=highlight_color, lw=1.5, zorder=3
        )
        ax.add_patch(patch)
        tot = app + rej
        ax.text(cx, cy + h * 0.31, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=PALETTE["navy"], zorder=4)
        ax.text(
            cx, cy + h * 0.08,
            f"n = {tot}  (App: {app}, Rej: {rej})",
            ha="center", va="center", fontsize=7.9, color=PALETTE["charcoal"], zorder=4
        )
        ax.text(
            cx, cy - h * 0.15,
            f"H = {entropy:.4f} bits   |   G = {gini:.4f}",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color=highlight_color, zorder=4
        )
        bar_w = w * 0.82
        bar_x = cx - bar_w / 2
        bar_y = cy - h * 0.39
        app_w = bar_w * (app / tot) if tot else 0
        ax.add_patch(Rectangle((bar_x, bar_y), app_w, 0.11, facecolor=PALETTE["teal"], edgecolor="none", zorder=4))
        ax.add_patch(Rectangle((bar_x + app_w, bar_y), bar_w - app_w, 0.11, facecolor=PALETTE["red"], edgecolor="none", zorder=4))

    # Shared Parent Node at top center
    draw_node_with_bar(
        6.4, 5.55, 4.9, 1.08,
        "PARENT DATASET S (Before Any Split)",
        s1["parent_approved"], s1["parent_rejected"],
        s1["parent_entropy"], s1["parent_gini"],
        highlight_color=PALETTE["navy"], fill=PALETTE["blue_soft"],
    )

    # Left Candidate Panel
    ax.add_patch(FancyBboxPatch(
        (0.3, 0.35), 5.9, 3.85,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=PALETTE["teal_soft"], edgecolor=PALETTE["teal"], lw=1.4, alpha=0.35, zorder=1
    ))
    ax.text(3.25, 3.96, "CANDIDATE SPLIT 1: Credit History = Good (PREFERRED)", ha="center", va="center", fontsize=9.2, fontweight="bold", color=PALETTE["teal"])
    draw_node_with_bar(
        1.78, 2.86, 2.65, 1.18,
        "Credit = Good",
        s1["left_approved"], s1["left_rejected"], s1["left_entropy"], s1["left_gini"],
        highlight_color=PALETTE["teal"],
    )
    draw_node_with_bar(
        4.72, 2.86, 2.65, 1.18,
        "Credit in {Fair, Poor}",
        s1["right_approved"], s1["right_rejected"], s1["right_entropy"], s1["right_gini"],
        highlight_color=PALETTE["red"],
    )
    _draw_arrow(ax, (4.85, 5.00), (2.05, 4.24), label="w = 7/14", label_pos=(3.35, 4.68), color=PALETTE["teal"])
    _draw_arrow(ax, (5.75, 5.00), (4.65, 4.24), label="w = 7/14", label_pos=(5.28, 4.68), color=PALETTE["teal"])

    _draw_box(
        ax, 3.25, 1.15, 5.45, 1.22,
        f"Information Gain = {s1['parent_entropy']:.4f} - {s1['weighted_entropy']:.4f} = {s1['information_gain']:.4f} bits",
        f"Weighted Entropy = (7/14)({s1['left_entropy']:.4f}) + (7/14)({s1['right_entropy']:.4f}) = {s1['weighted_entropy']:.4f}\n"
        f"Gini Reduction = {s1['parent_gini']:.4f} - {s1['weighted_gini']:.4f} = {s1['gini_gain']:.4f}  (Nearly 2x Split 2)",
        facecolor=PALETTE["bg_white"], edgecolor=PALETTE["teal"], title_color=PALETTE["teal"],
        title_size=8.8, subtitle_size=7.6, lw=1.6,
    )

    # Right Candidate Panel
    ax.add_patch(FancyBboxPatch(
        (6.6, 0.35), 5.9, 3.85,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=PALETTE["bg_soft"], edgecolor=PALETTE["border"], lw=1.2, alpha=0.85, zorder=1
    ))
    ax.text(9.55, 3.96, "CANDIDATE SPLIT 2: Annual Income <= ₹5,00,000", ha="center", va="center", fontsize=9.2, fontweight="bold", color=PALETTE["navy"])
    draw_node_with_bar(
        8.08, 2.86, 2.65, 1.18,
        "Income <= ₹5,00,000",
        s2["left_approved"], s2["left_rejected"], s2["left_entropy"], s2["left_gini"],
        highlight_color=PALETTE["amber"],
    )
    draw_node_with_bar(
        11.02, 2.86, 2.65, 1.18,
        "Income > ₹5,00,000",
        s2["right_approved"], s2["right_rejected"], s2["right_entropy"], s2["right_gini"],
        highlight_color=PALETTE["blue"],
    )
    _draw_arrow(ax, (7.05, 5.00), (8.15, 4.24), label="w = 6/14", label_pos=(7.52, 4.68), color=PALETTE["blue"])
    _draw_arrow(ax, (7.95, 5.00), (10.75, 4.24), label="w = 8/14", label_pos=(9.45, 4.68), color=PALETTE["blue"])

    _draw_box(
        ax, 9.55, 1.15, 5.45, 1.22,
        f"Information Gain = {s2['parent_entropy']:.4f} - {s2['weighted_entropy']:.4f} = {s2['information_gain']:.4f} bits",
        f"Weighted Entropy = (6/14)({s2['left_entropy']:.4f}) + (8/14)({s2['right_entropy']:.4f}) = {s2['weighted_entropy']:.4f}\n"
        f"Gini Reduction = {s2['parent_gini']:.4f} - {s2['weighted_gini']:.4f} = {s2['gini_gain']:.4f}  (Leaves children more mixed)",
        facecolor=PALETTE["bg_white"], edgecolor=PALETTE["slate"], title_color=PALETTE["navy"],
        title_size=8.8, subtitle_size=7.6, lw=1.2,
    )

    _save_dual(fig, diagrams_dir / "diagram_03_entropy_information_gain")


def draw_diagram_04_and_fig_03_overfitting(
    diagrams_dir: Path,
    figures_dir: Path,
    depth_df: pd.DataFrame,
    pruned_summary: dict[str, Any],
) -> None:
    """Diagram 4 & Figure 3: Overfitting across depths + CV & Leaf Growth."""
    apply_editorial_style()

    x = np.arange(len(depth_df))
    labels = [
        "1", "2", "3", "4", "5", "6", "8", "10",
        f"Unrestr.\n(d={depth_df.iloc[-1]['actual_depth']})"
    ]
    train_acc = depth_df["train_accuracy"].to_numpy() * 100.0
    val_acc = depth_df["val_accuracy"].to_numpy() * 100.0
    cv_mean = depth_df["cv_accuracy_mean"].to_numpy() * 100.0
    cv_std = depth_df["cv_accuracy_std"].to_numpy() * 100.0
    leaves = depth_df["n_leaves"].to_numpy()

    # Diagram 4: Focused Overfitting Diagram (Single high-clarity educational figure)
    fig, ax = plt.subplots(figsize=(9.6, 5.1))
    ax.axvspan(-0.4, 1.5, color=PALETTE["amber_soft"], alpha=0.65, label="Underfitting Zone (High Bias)")
    ax.axvspan(1.5, 5.4, color=PALETTE["teal_soft"], alpha=0.55, label="Balanced Generalization Zone")
    ax.axvspan(5.4, 8.4, color=PALETTE["red_soft"], alpha=0.55, label="Overfitting Zone (High Variance)")

    ax.plot(x, train_acc, marker="o", lw=2.3, color=PALETTE["navy"], label="Training Accuracy (n = 360)")
    ax.plot(x, val_acc, marker="s", lw=2.4, color=PALETTE["blue"], label="Validation Accuracy (n = 120)")
    ax.plot(x, cv_mean, marker="^", lw=1.8, linestyle="--", color=PALETTE["teal"], label="5-Fold Stratified CV Mean")

    # Mark selected pruned model reference
    ax.scatter(
        [pruned_summary["depth"] - 1 if pruned_summary["depth"] <= 6 else 5],
        [pruned_summary["val_accuracy"] * 100.0],
        s=110, color=PALETTE["teal"], edgecolor=PALETTE["bg_white"], linewidth=1.6, zorder=6,
    )

    # Direct annotations
    ax.annotate(
        f"Unrestricted tree memorizes\ntraining set (100.0%, {int(leaves[-1])} leaves)\nwhile validation falls to {val_acc[-1]:.1f}%",
        xy=(8, val_acc[-1]),
        xytext=(5.55, 67.5),
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["red"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["bg_white"], edgecolor=PALETTE["red"], lw=1.1),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["red"], lw=1.2),
    )
    ax.annotate(
        f"Shallow depth 1-2:\nboth train ({train_acc[0]:.1f}%) &\nval ({val_acc[0]:.1f}%) underfit",
        xy=(0.5, val_acc[0]),
        xytext=(0.1, 66.5),
        fontsize=8.0,
        color=PALETTE["amber"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=PALETTE["bg_white"], edgecolor=PALETTE["amber"], lw=1.0),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["amber"], lw=1.1),
    )
    ax.annotate(
        f"Peak Val: {val_acc[5]:.1f}% (d=6)\nPruned (12 leaves): {pruned_summary['val_accuracy']*100:.1f}%",
        xy=(5, val_acc[5]),
        xytext=(2.3, 93.0),
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["teal"],
        bbox=dict(boxstyle="round,pad=0.3", facecolor=PALETTE["bg_white"], edgecolor=PALETTE["teal"], lw=1.1),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["teal"], lw=1.2),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(63, 104)
    ax.set_xlabel("Maximum Allowed Tree Depth (max_depth)", fontweight="bold", labelpad=10)
    ax.set_ylabel("Classification Accuracy (%)", fontweight="bold", labelpad=8)
    ax.set_title(
        "Bias-Variance Trade-off: Training vs. Validation Accuracy Across Tree Depths",
        fontsize=11.0, fontweight="bold", pad=12, loc="left",
    )
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=8.1)

    _save_dual(fig, diagrams_dir / "diagram_04_overfitting_mechanism")

    # Figure 3 (outputs/figures): Two-panel Accuracy + Leaf Complexity Chart
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    ax1.fill_between(x, cv_mean - cv_std, cv_mean + cv_std, color=PALETTE["teal_soft"], alpha=0.6, label="CV ±1 Std. Dev.")
    ax1.plot(x, train_acc, marker="o", lw=2.2, color=PALETTE["navy"], label="Train Accuracy")
    ax1.plot(x, val_acc, marker="s", lw=2.2, color=PALETTE["blue"], label="Validation Accuracy")
    ax1.plot(x, cv_mean, marker="^", lw=1.8, linestyle="--", color=PALETTE["teal"], label="5-Fold CV Mean")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(68, 104)
    ax1.set_xlabel("max_depth Setting", fontweight="bold")
    ax1.set_ylabel("Accuracy (%)", fontweight="bold")
    ax1.set_title("(a) Generalization Gap Widens Beyond Depth 6", fontsize=10.0, fontweight="bold", loc="left")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor=PALETTE["bg_white"])

    bar_colors = [
        PALETTE["amber"] if i <= 1 else (PALETTE["teal"] if i <= 5 else PALETTE["red"])
        for i in range(len(leaves))
    ]
    bars = ax2.bar(x, leaves, color=bar_colors, edgecolor=PALETTE["navy"], linewidth=0.6, width=0.62)
    for bar, val in zip(bars, leaves):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{int(val)}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylim(0, max(leaves) + 8)
    ax2.set_xlabel("max_depth Setting", fontweight="bold")
    ax2.set_ylabel("Number of Terminal Leaves (Rules)", fontweight="bold")
    ax2.set_title("(b) Rule Count Explodes in Unrestricted Trees", fontsize=10.0, fontweight="bold", loc="left")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig2.suptitle(
        "Illustrative Synthetic-Data Experiment: Tree Depth vs. Accuracy & Rule Complexity",
        fontsize=11.0, fontweight="bold", color=PALETTE["navy"], y=1.02,
    )
    fig2.tight_layout()
    _save_dual(fig2, figures_dir / "fig_03_depth_overfitting_and_cv")


def draw_diagram_05_pruning_before_after(
    diagrams_dir: Path,
    unrestricted_clf: DecisionTreeClassifier,
    pruned_clf: DecisionTreeClassifier,
    feature_names: list[str],
    unrestricted_metrics: dict[str, Any],
    pruned_metrics: dict[str, Any],
) -> None:
    """
    Diagram 5: Before-and-After Pruning Structural Comparison rendered directly
    from the actual Unrestricted and Selected Pruned trees.
    """
    apply_editorial_style()
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.4, 5.8))

    def _layout_tree(clf: DecisionTreeClassifier) -> tuple[dict[int, tuple[float, float]], list[tuple[int, int]]]:
        tree = clf.tree_
        pos: dict[int, tuple[float, float]] = {}
        edges: list[tuple[int, int]] = []
        leaf_counter = [0]

        def dfs(node: int, depth: int) -> float:
            l = int(tree.children_left[node])
            r = int(tree.children_right[node])
            if l == r:
                x = float(leaf_counter[0])
                leaf_counter[0] += 1
                pos[node] = (x, float(-depth))
                return x
            edges.append((node, l))
            edges.append((node, r))
            xl = dfs(l, depth + 1)
            xr = dfs(r, depth + 1)
            x = (xl + xr) / 2.0
            pos[node] = (x, float(-depth))
            return x

        dfs(0, 0)
        return pos, edges

    # Left panel: Unrestricted Tree topology
    pos_u, edges_u = _layout_tree(unrestricted_clf)
    tree_u = unrestricted_clf.tree_
    for u, v in edges_u:
        ax_l.plot([pos_u[u][0], pos_u[v][0]], [pos_u[u][1], pos_u[v][1]], color=PALETTE["border"], lw=0.95, zorder=1)
    for node, (nx, ny) in pos_u.items():
        is_leaf = tree_u.children_left[node] == tree_u.children_right[node]
        if is_leaf:
            counts = tree_u.value[node][0]
            app = counts[1] >= counts[0]
            col = PALETTE["teal"] if app else PALETTE["red"]
            n_samp = int(tree_u.n_node_samples[node])
            size = 24 if n_samp <= 3 else 42
            ax_l.scatter([nx], [ny], s=size, color=col, edgecolor=PALETTE["bg_white"], lw=0.6, zorder=3)
        else:
            ax_l.scatter([nx], [ny], s=26, color=PALETTE["blue"], alpha=0.85, zorder=2)

    ax_l.set_title(
        f"BEFORE PRUNING: Unrestricted Tree\nDepth = {unrestricted_clf.get_depth()}  |  {unrestricted_clf.get_n_leaves()} Leaves  |  {tree_u.node_count} Nodes",
        fontsize=10.0, fontweight="bold", color=PALETTE["red"], pad=10,
    )
    ax_l.text(
        0.5, 0.03,
        f"Train Acc: {unrestricted_metrics['train_accuracy']*100:.1f}%   |   Val Acc: {unrestricted_metrics['val_accuracy']*100:.1f}%   |   Test Acc: {unrestricted_metrics['accuracy']*100:.1f}%\n"
        f"Many isolated 1-3 sample leaves memorize noise (FP = {unrestricted_metrics['fp']})",
        transform=ax_l.transAxes, ha="center", va="bottom", fontsize=8.0, color=PALETTE["charcoal"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["red_soft"], edgecolor=PALETTE["red"], lw=1.0),
    )
    ax_l.set_ylim(-unrestricted_clf.get_depth() - 1.9, 0.7)
    ax_l.axis("off")

    # Right panel: Pruned Tree topology with rule labels
    pos_p, edges_p = _layout_tree(pruned_clf)
    tree_p = pruned_clf.tree_
    for u, v in edges_p:
        ax_r.plot([pos_p[u][0], pos_p[v][0]], [pos_p[u][1], pos_p[v][1]], color=PALETTE["slate"], lw=1.5, zorder=1)
    leaf_idx = 0
    for node, (nx, ny) in sorted(pos_p.items(), key=lambda kv: (kv[1][0], -kv[1][1])):
        is_leaf = tree_p.children_left[node] == tree_p.children_right[node]
        if is_leaf:
            leaf_idx += 1
            counts = tree_p.value[node][0]
            app = counts[1] >= counts[0]
            col = PALETTE["teal"] if app else PALETTE["red"]
            fill = PALETTE["teal_soft"] if app else PALETTE["red_soft"]
            n_samp = int(tree_p.n_node_samples[node])
            ax_r.scatter([nx], [ny], s=210, color=fill, edgecolor=col, lw=1.7, zorder=3)
            ax_r.text(nx, ny, f"R{leaf_idx}", ha="center", va="center", fontsize=7.2, fontweight="bold", color=col, zorder=4)
            ax_r.text(nx, ny - 0.38, f"n={n_samp}", ha="center", va="center", fontsize=6.9, color=PALETTE["slate"], zorder=4)
        else:
            feat = feature_names[int(tree_p.feature[node])]
            short = {
                "annual_income": "Inc",
                "credit_history": "Cred",
                "debt_to_income_ratio": "DTI",
                "employment_stability": "Emp",
                "existing_savings": "Sav",
            }[feat]
            ax_r.scatter([nx], [ny], s=260, color=PALETTE["blue_soft"], edgecolor=PALETTE["blue"], lw=1.5, zorder=3)
            ax_r.text(nx, ny, short, ha="center", va="center", fontsize=7.0, fontweight="bold", color=PALETTE["navy"], zorder=4)

    ax_r.set_title(
        f"AFTER PRUNING: min_samples_leaf=8, ccp_alpha=0.005\nDepth = {pruned_clf.get_depth()}  |  {pruned_clf.get_n_leaves()} Leaves  |  {tree_p.node_count} Nodes (76% Smaller)",
        fontsize=10.0, fontweight="bold", color=PALETTE["teal"], pad=10,
    )
    ax_r.text(
        0.5, 0.03,
        f"Train Acc: {pruned_metrics['train_accuracy']*100:.1f}%   |   Val Acc: {pruned_metrics['val_accuracy']*100:.1f}%   |   Test Acc: {pruned_metrics['accuracy']*100:.1f}%\n"
        f"Every leaf has >= 8 applicants; false approvals drop to FP = {pruned_metrics['fp']}",
        transform=ax_r.transAxes, ha="center", va="bottom", fontsize=8.0, color=PALETTE["charcoal"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["teal_soft"], edgecolor=PALETTE["teal"], lw=1.0),
    )
    ax_r.set_ylim(-pruned_clf.get_depth() - 1.9, 0.7)
    ax_r.axis("off")

    fig.suptitle(
        "Structural Complexity Before and After Pruning (Actual Trained Trees on Synthetic Data)",
        fontsize=11.3, fontweight="bold", color=PALETTE["navy"], y=0.99,
    )
    fig.tight_layout()
    _save_dual(fig, diagrams_dir / "diagram_05_pruning_before_after")


def draw_diagram_06_applicant_trace(diagrams_dir: Path, trained_trace: dict[str, Any]) -> None:
    """
    Diagram 6: Step-by-step walkthrough of a single hypothetical applicant through
    the 5-attribute conceptual tree, paired with an explicit note on the trained model.
    """
    apply_editorial_style()
    fig, ax = plt.subplots(figsize=(12.2, 6.8))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    ax.text(
        0.3, 6.45,
        "Loan Applicant Walkthrough Through the Five-Attribute Conceptual Decision Tree",
        fontsize=11.5, fontweight="bold", color=PALETTE["navy"], ha="left", va="center",
    )
    ax.text(
        0.3, 6.13,
        "Highlighted path shows every attribute check for Applicant X (distinguished clearly from the separate trained tree check below)",
        fontsize=8.5, color=PALETTE["slate"], ha="left", va="center",
    )

    # Left Sidebar: Applicant Profile Card + Actual Model Side Note
    ax.add_patch(FancyBboxPatch(
        (0.25, 2.75), 3.25, 3.00,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor=PALETTE["blue_soft"], edgecolor=PALETTE["navy"], lw=1.5, zorder=2
    ))
    ax.text(1.87, 5.45, "HYPOTHETICAL APPLICANT X", ha="center", va="center", fontsize=9.2, fontweight="bold", color=PALETTE["navy"])
    attrs = [
        ("1. Annual Income:", "₹6,00,000 / yr"),
        ("2. Credit History:", "Good"),
        ("3. Debt-to-Income:", "35.0%"),
        ("4. Emp. Stability:", "4.0 years"),
        ("5. Existing Savings:", "₹1,50,000"),
    ]
    for i, (k, v) in enumerate(attrs):
        yy = 4.95 - i * 0.43
        ax.text(0.45, yy, k, fontsize=8.2, fontweight="bold", color=PALETTE["charcoal"], va="center")
        ax.text(3.32, yy, v, fontsize=8.2, fontweight="bold", color=PALETTE["navy"], va="center", ha="right")

    # Separate Trained Model Verification Note (no conflation!)
    ax.add_patch(FancyBboxPatch(
        (0.25, 0.35), 3.25, 2.15,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor=PALETTE["bg_soft"], edgecolor=PALETTE["blue"], lw=1.2, zorder=2
    ))
    ax.text(1.87, 2.22, "ACTUAL TRAINED TREE CHECK", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["blue"])
    steps_txt = "\n".join([f"{s['step']}. {s['condition_taken']}" for s in trained_trace["steps"]])
    ax.text(
        0.42, 1.32,
        f"Running Applicant X through the\npruned model independently gives:\n"
        f"{steps_txt}\n"
        f"-> Prediction: {trained_trace['prediction']} ({trained_trace['prob_approved']*100:.1f}%)",
        fontsize=7.3, color=PALETTE["charcoal"], va="center", ha="left",
    )

    # Conceptual 5-Attribute Tree on the Right (x = 4.0 to 12.0)
    # Active path nodes highlighted in bright teal/navy; inactive nodes dimmed slate
    def cnode(cx: float, cy: float, w: float, h: float, title: str, sub: str, active: bool, outcome: str = "") -> None:
        if outcome == "Approved":
            fc, ec, tc = PALETTE["teal_soft"], PALETTE["teal"], PALETTE["teal"]
        elif outcome == "Rejected":
            fc, ec, tc = PALETTE["red_soft"], PALETTE["red"], PALETTE["red"]
        elif active:
            fc, ec, tc = PALETTE["teal_soft"], PALETTE["teal"], PALETTE["navy"]
        else:
            fc, ec, tc = PALETTE["grey_soft"], PALETTE["border"], PALETTE["slate"]
        _draw_box(
            ax, cx, cy, w, h, title, sub,
            facecolor=fc, edgecolor=ec, title_color=tc,
            subtitle_color=PALETTE["charcoal"] if active or outcome else PALETTE["slate"],
            title_size=8.2, subtitle_size=7.2, lw=2.0 if active else 1.0,
        )

    # Node 1: Credit History
    cnode(7.35, 5.45, 2.9, 0.65, "1. Credit History?", "Applicant = Good (Check 1)", active=True)
    # Inactive Poor/Fair branch
    cnode(4.9, 4.30, 2.1, 0.60, "Rejected / Savings", "Not taken by Applicant X", active=False)
    # Node 2: Annual Income
    cnode(9.2, 4.30, 2.75, 0.65, "2. Annual Income > ₹5,00,000?", "₹6,00,000 > ₹5,00,000 (TRUE)", active=True)
    _draw_arrow(ax, (6.4, 5.10), (4.9, 4.63), label="Poor/Fair", label_pos=(5.5, 4.92), color=PALETTE["border"])
    _draw_arrow(ax, (8.2, 5.10), (9.2, 4.65), label="Good [TAKEN]", label_pos=(8.95, 4.95), color=PALETTE["teal"], lw=2.2)

    # Node 3: DTI Ratio
    cnode(6.6, 3.15, 2.0, 0.58, "Rejected", "Income <= ₹5,00,000", active=False, outcome="Rejected")
    cnode(10.1, 3.15, 2.85, 0.65, "3. Debt-to-Income <= 40%?", "35.0% <= 40.0% (TRUE)", active=True)
    _draw_arrow(ax, (8.3, 3.95), (6.6, 3.46), label="<= ₹5L", label_pos=(7.3, 3.74), color=PALETTE["border"])
    _draw_arrow(ax, (9.65, 3.95), (10.1, 3.50), label="> ₹5L [TAKEN]", label_pos=(10.25, 3.74), color=PALETTE["teal"], lw=2.2)

    # Node 4: Employment Stability
    cnode(6.6, 2.00, 2.0, 0.58, "Rejected", "DTI > 40% (Excessive)", active=False, outcome="Rejected")
    cnode(10.1, 2.00, 2.9, 0.65, "4. Emp. Stability >= 3.0 yrs?", "4.0 yrs >= 3.0 yrs (TRUE)", active=True)
    _draw_arrow(ax, (8.9, 2.80), (6.6, 2.31), label="> 40%", label_pos=(7.6, 2.60), color=PALETTE["border"])
    _draw_arrow(ax, (10.1, 2.80), (10.1, 2.35), label="<= 40% [TAKEN]", label_pos=(10.85, 2.58), color=PALETTE["teal"], lw=2.2)

    # Node 5: Existing Savings -> Final Approved Leaf
    cnode(6.6, 0.85, 2.0, 0.58, "Rejected", "Tenure < 3.0 years", active=False, outcome="Rejected")
    cnode(9.9, 0.85, 3.3, 0.65, "5. Existing Savings >= ₹1,00,000?", "₹1,50,000 >= ₹1,00,000 -> APPROVED", active=True, outcome="Approved")
    _draw_arrow(ax, (8.9, 1.65), (6.6, 1.16), label="< 3 yrs", label_pos=(7.6, 1.44), color=PALETTE["border"])
    _draw_arrow(ax, (10.0, 1.65), (9.9, 1.20), label=">= 3 yrs [TAKEN]", label_pos=(10.75, 1.44), color=PALETTE["teal"], lw=2.2)

    _save_dual(fig, diagrams_dir / "diagram_06_applicant_decision_trace")


def draw_diagram_07_human_vs_model(diagrams_dir: Path) -> None:
    """Diagram 7: Human-versus-Model rule comparison and oversight workflow."""
    apply_editorial_style()
    fig, ax = plt.subplots(figsize=(12.8, 5.6))
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    ax.text(
        0.3, 5.25,
        "Hybrid Cooperative-Bank Governance: Reconciling Machine-Learned Rules with Human Expertise",
        fontsize=11.3, fontweight="bold", color=PALETTE["navy"], ha="left", va="center",
    )
    ax.text(
        0.3, 4.93,
        "Both rule sources produce inspectable logic; branch officers adjudicate disagreements and deliver plain-language customer reasons",
        fontsize=8.5, color=PALETTE["slate"], ha="left", va="center",
    )

    # Input Application
    _draw_box(
        ax, 1.35, 2.65, 2.1, 1.25,
        "Loan Application\nSubmission",
        "5 verified applicant\nattributes + docs",
        facecolor=PALETTE["blue_soft"], edgecolor=PALETTE["navy"], lw=1.6,
    )

    # Two Parallel Decision Tracks
    _draw_box(
        ax, 4.50, 3.70, 3.05, 1.20,
        "Machine-Learned Decision Tree",
        "12 pruned IF-THEN rules (Gini)\nTest Acc: 85.8% | Precision: 96.7%\nCaptures interaction thresholds",
        facecolor=PALETTE["bg_white"], edgecolor=PALETTE["blue"], lw=1.5,
    )
    _draw_box(
        ax, 4.50, 1.60, 3.05, 1.20,
        "Illustrative Expert Rules",
        "4 domain-written policy thresholds\nTest Acc: 75.8% | Precision: 100.0%\nReflects risk appetite & policy floors",
        facecolor=PALETTE["bg_white"], edgecolor=PALETTE["amber"], lw=1.5,
    )

    _draw_arrow(ax, (2.43, 3.0), (2.95, 3.70), color=PALETTE["blue"])
    _draw_arrow(ax, (2.43, 2.3), (2.95, 1.60), color=PALETTE["amber"])

    # Reconciliation Node
    _draw_box(
        ax, 7.65, 2.65, 2.15, 1.45,
        "Rule Agreement &\nConfidence Check",
        "Compare outcomes\n& leaf confidence %\n(Flag borderline <70%)",
        facecolor=PALETTE["bg_soft"], edgecolor=PALETTE["navy"], lw=1.5,
    )
    _draw_arrow(ax, (6.05, 3.70), (6.55, 2.95), color=PALETTE["blue"])
    _draw_arrow(ax, (6.05, 1.60), (6.55, 2.35), color=PALETTE["amber"])

    # Outcomes on right
    _draw_box(
        ax, 11.20, 3.70, 2.45, 1.12,
        "Agreement / High Conf.",
        "Fast-track officer sign-off\n+ printed rule explanation",
        facecolor=PALETTE["teal_soft"], edgecolor=PALETTE["teal"], title_color=PALETTE["teal"], lw=1.5,
    )
    _draw_box(
        ax, 11.20, 1.60, 2.45, 1.15,
        "Discrepancy / Borderline",
        "Mandatory Human Review\n+ documented appeal path",
        facecolor=PALETTE["red_soft"], edgecolor=PALETTE["red"], title_color=PALETTE["red"], lw=1.5,
    )
    _draw_arrow(ax, (8.75, 3.05), (9.95, 3.70), label="Match", label_pos=(9.35, 3.55), color=PALETTE["teal"])
    _draw_arrow(ax, (8.75, 2.25), (9.95, 1.60), label="Conflict", label_pos=(9.35, 1.75), color=PALETTE["red"])

    # Accountability footer bar
    _draw_box(
        ax, 6.4, 0.42, 12.1, 0.48,
        "Accountability Principle: Branch Officer retains final lending authority; model serves strictly as transparent decision support.",
        facecolor=PALETTE["grey_soft"], edgecolor=PALETTE["border"], title_size=8.1, lw=0.9,
    )

    _save_dual(fig, diagrams_dir / "diagram_07_human_vs_model_governance")


def draw_fig_01_dataset_overview(
    figures_dir: Path,
    df: pd.DataFrame,
    missing_df: pd.DataFrame,
) -> None:
    """Figure 1 (outputs/figures): Class distribution, approval rate by credit/income, and missing values."""
    apply_editorial_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.1))

    # (a) Class balance
    counts = df["loan_decision"].value_counts().reindex(["Approved", "Rejected"])
    colors = [PALETTE["teal"], PALETTE["red"]]
    bars = axes[0].bar(counts.index, counts.values, color=colors, width=0.52, edgecolor=PALETTE["navy"], lw=0.8)
    for bar, v in zip(bars, counts.values):
        pct = (v / len(df)) * 100.0
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 8, f"{v}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, max(counts.values) + 65)
    axes[0].set_ylabel("Applicant Count", fontweight="bold")
    axes[0].set_title("(a) Synthetic Target Distribution (n=600)", fontsize=9.8, fontweight="bold", loc="left")
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # (b) Approval rate across Credit History categories
    order = ["Poor", "Fair", "Good"]
    sub = df.dropna(subset=["credit_history"]).copy()
    sub["app_flag"] = (sub["loan_decision"] == "Approved").astype(float) * 100.0
    rates = sub.groupby("credit_history")["app_flag"].mean().reindex(order)
    cnts = sub.groupby("credit_history")["app_flag"].count().reindex(order)
    c_cols = [PALETTE["red"], PALETTE["amber"], PALETTE["teal"]]
    bars2 = axes[1].bar(order, rates.values, color=c_cols, width=0.52, edgecolor=PALETTE["navy"], lw=0.8)
    for bar, r, n_c in zip(bars2, rates.values, cnts.values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, r + 2.5, f"{r:.1f}%\n(n={n_c})", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Approval Rate (%)", fontweight="bold")
    axes[1].set_title("(b) Approval Rate by Credit History", fontsize=9.8, fontweight="bold", loc="left")
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    # (c) Missing values summary
    m_sorted = missing_df.sort_values("missing_pct", ascending=True)
    y_pos = np.arange(len(m_sorted))
    pretty_names = [FEATURE_DISPLAY_NAMES[a] for a in m_sorted["attribute"]]
    bars3 = axes[2].barh(y_pos, m_sorted["missing_pct"], color=PALETTE["blue"], height=0.55, edgecolor=PALETTE["navy"], lw=0.7)
    for bar, cnt, pct in zip(bars3, m_sorted["missing_count"], m_sorted["missing_pct"]):
        axes[2].text(pct + 0.15, bar.get_y() + bar.get_height() / 2, f"{cnt} ({pct:.1f}%)", va="center", ha="left", fontsize=8.1, fontweight="bold")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(pretty_names, fontsize=8.3)
    axes[2].set_xlim(0, 6.8)
    axes[2].set_xlabel("Missing Rate (%)", fontweight="bold")
    axes[2].set_title("(c) Missing Values Prior to Imputation", fontsize=9.8, fontweight="bold", loc="left")
    axes[2].grid(axis="x", linestyle=":", alpha=0.6)
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    fig.suptitle(
        "Illustrative Synthetic Dataset Exploratory Overview (n = 600 Hypothetical Cooperative-Bank Records)",
        fontsize=11.0, fontweight="bold", color=PALETTE["navy"], y=1.02,
    )
    fig.tight_layout()
    _save_dual(fig, figures_dir / "fig_01_class_and_feature_overview")


def draw_fig_02_trained_pruned_tree(
    figures_dir: Path,
    pruned_clf: DecisionTreeClassifier,
    feature_names: list[str],
) -> None:
    """
    Figure 2 (outputs/figures): Clean vector diagram of the ACTUAL trained pruned
    Decision Tree (min_samples_leaf=8, ccp_alpha=0.005) with full thresholds,
    Gini impurity, sample counts, and Rule IDs R1-R12.
    """
    apply_editorial_style()
    tree = pruned_clf.tree_

    # Compute tidy horizontal leaf positions in order of traversal
    pos: dict[int, tuple[float, float]] = {}
    leaf_counter = [0]
    leaf_rule_map: dict[int, str] = {}

    def assign_pos(node: int, depth: int) -> float:
        l = int(tree.children_left[node])
        r = int(tree.children_right[node])
        if l == r:
            x = float(leaf_counter[0]) * 3.25
            leaf_counter[0] += 1
            leaf_rule_map[node] = f"R{leaf_counter[0]}"
            pos[node] = (x, float(-depth) * 1.85)
            return x
        xl = assign_pos(l, depth + 1)
        xr = assign_pos(r, depth + 1)
        x = (xl + xr) / 2.0
        pos[node] = (x, float(-depth) * 1.85)
        return x

    assign_pos(0, 0)
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]

    fig, ax = plt.subplots(figsize=(21.5, 10.6))
    ax.set_xlim(min(xs) - 2.2, max(xs) + 2.2)
    ax.set_ylim(min(ys) - 1.35, max(ys) + 1.55)
    ax.axis("off")

    ax.text(
        min(xs) - 1.95, max(ys) + 1.22,
        "Actual Trained Pruned Decision Tree (Gini Criterion, min_samples_leaf = 8, ccp_alpha = 0.005)",
        fontsize=14.2, fontweight="bold", color=PALETTE["navy"], ha="left", va="center",
    )
    ax.text(
        min(xs) - 1.95, max(ys) + 0.84,
        "Learned on Training Set (n = 360)  |  Depth = 6  |  12 Terminal Rule Leaves (R1-R12)  |  Validation Acc: 85.0%  |  Test Acc: 85.8%",
        fontsize=10.2, color=PALETTE["slate"], ha="left", va="center",
    )

    # Draw edges with clean condition labels
    def draw_edges(node: int) -> None:
        l = int(tree.children_left[node])
        r = int(tree.children_right[node])
        if l == r:
            return
        px, py = pos[node]
        feat = feature_names[int(tree.feature[node])]
        thresh = float(tree.threshold[node])

        for child, go_left in ((l, True), (r, False)):
            cx, cy = pos[child]
            ax.plot([px, cx], [py - 0.45, cy + 0.45], color=PALETTE["slate"], lw=1.45, zorder=1)
            mx = (px + cx) / 2.0
            my = (py + cy) / 2.0
            if feat == "credit_history":
                branch_txt = "Poor" if (thresh <= 0.5 and go_left) else (
                    "{Fair, Good}" if (thresh <= 0.5 and not go_left) else (
                        "{Poor, Fair}" if go_left else "Good"
                    )
                )
            else:
                branch_txt = "True (<=)" if go_left else "False (>)"
            ax.text(
                mx, my, branch_txt,
                ha="center", va="center", fontsize=7.6, fontweight="bold",
                color=PALETTE["teal"] if not go_left else PALETTE["navy"],
                bbox=dict(boxstyle="round,pad=0.16", facecolor=PALETTE["bg_white"], edgecolor=PALETTE["border"], lw=0.7),
                zorder=4,
            )
            draw_edges(child)

    draw_edges(0)

    # Draw nodes
    for node, (nx, ny) in pos.items():
        l = int(tree.children_left[node])
        r = int(tree.children_right[node])
        is_leaf = l == r
        n_samp = int(tree.n_node_samples[node])
        counts = tree.value[node][0]
        if np.isclose(counts.sum(), 1.0) and n_samp > 1:
            rej_c = int(round(counts[0] * n_samp))
            app_c = n_samp - rej_c
        else:
            rej_c = int(round(counts[0]))
            app_c = int(round(counts[1]))
        gini = float(tree.impurity[node])

        if is_leaf:
            pred = "Approved" if app_c >= rej_c else "Rejected"
            conf = max(app_c, rej_c) / max(n_samp, 1) * 100.0
            fc = PALETTE["teal_soft"] if pred == "Approved" else PALETTE["red_soft"]
            ec = PALETTE["teal"] if pred == "Approved" else PALETTE["red"]
            tc = PALETTE["teal"] if pred == "Approved" else PALETTE["red"]
            rid = leaf_rule_map[node]
            title = f"{rid}: {pred.upper()}"
            sub = f"n={n_samp} [{rej_c}R, {app_c}A]\nConf {conf:.0f}% | G={gini:.2f}"
            _draw_box(
                ax, nx, ny, 3.05, 0.96, title, sub,
                facecolor=fc, edgecolor=ec, title_color=tc,
                title_size=7.3, subtitle_size=6.5, lw=1.6, radius=0.10,
            )
        else:
            feat = feature_names[int(tree.feature[node])]
            thresh = float(tree.threshold[node])
            cond_line = format_condition(feat, thresh, go_left=True)
            short_cond = (
                cond_line.replace("Annual Income", "Income")
                .replace("Debt-to-Income Ratio", "DTI")
                .replace("Employment Stability", "Stability")
                .replace("Existing Savings", "Savings")
                .replace("Credit History", "Credit")
            )
            fc = PALETTE["blue_soft"] if node == 0 else PALETTE["bg_white"]
            ec = PALETTE["navy"] if node == 0 else PALETTE["blue"]
            sub = f"n={n_samp} [{rej_c}R, {app_c}A]\nGini = {gini:.2f}"
            _draw_box(
                ax, nx, ny, 3.55, 0.94, short_cond, sub,
                facecolor=fc, edgecolor=ec, title_color=PALETTE["navy"],
                title_size=7.0, subtitle_size=6.4, lw=1.8 if node == 0 else 1.3, radius=0.10,
            )

    _save_dual(fig, figures_dir / "fig_02_trained_pruned_tree")


def draw_fig_04_pruning_curves(
    figures_dir: Path,
    leaf_df: pd.DataFrame,
    ccp_df: pd.DataFrame,
) -> None:
    """Figure 4: Pre-pruning (min_samples_leaf) and Post-pruning (ccp_alpha) sensitivity."""
    apply_editorial_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))

    # Left: min_samples_leaf sweep
    msl = leaf_df["min_samples_leaf"].to_numpy()
    u_val = leaf_df["unbounded_val_acc"].to_numpy() * 100.0
    d4_val = leaf_df["depth4_val_acc"].to_numpy() * 100.0
    u_leaves = leaf_df["unbounded_leaves"].to_numpy()

    ax1.plot(msl, u_val, marker="o", lw=2.2, color=PALETTE["blue"], label="Val Acc (Unbounded Depth)")
    ax1.plot(msl, d4_val, marker="s", lw=2.0, linestyle="--", color=PALETTE["teal"], label="Val Acc (max_depth=4)")
    ax1.axvline(8, color=PALETTE["navy"], linestyle=":", lw=1.3, label="Selected floor (leaf >= 8)")
    ax1.set_xlabel("Minimum Samples per Leaf (min_samples_leaf)", fontweight="bold")
    ax1.set_ylabel("Validation Accuracy (%)", fontweight="bold")
    ax1.set_ylim(74, 90)
    ax1.set_title("(a) Pre-Pruning via min_samples_leaf", fontsize=10.0, fontweight="bold", loc="left")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.spines["top"].set_visible(False)

    ax1_r = ax1.twinx()
    ax1_r.plot(msl, u_leaves, marker="^", lw=1.5, color=PALETTE["red"], alpha=0.75, label="Leaves (Unbounded)")
    ax1_r.set_ylabel("Terminal Leaves", color=PALETTE["red"], fontweight="bold")
    ax1_r.tick_params(axis="y", colors=PALETTE["red"])
    ax1_r.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5, frameon=True, facecolor=PALETTE["bg_white"])

    # Right: ccp_alpha pruning path
    ccp_sorted = ccp_df.sort_values("ccp_alpha")
    alphas = ccp_sorted["ccp_alpha"].to_numpy()
    c_tr = ccp_sorted["train_accuracy"].to_numpy() * 100.0
    c_val = ccp_sorted["val_accuracy"].to_numpy() * 100.0
    ax2.plot(alphas, c_tr, marker="o", ms=4, lw=2.0, color=PALETTE["navy"], label="Train Accuracy")
    ax2.plot(alphas, c_val, marker="s", ms=4, lw=2.2, color=PALETTE["blue"], label="Validation Accuracy")
    ax2.axvline(0.005, color=PALETTE["teal"], linestyle="--", lw=1.5, label="Selected ccp_alpha = 0.005")
    ax2.set_xlabel("Cost-Complexity Parameter (ccp_alpha)", fontweight="bold")
    ax2.set_ylabel("Accuracy (%)", fontweight="bold")
    ax2.set_xlim(-0.001, min(0.055, float(alphas.max()) + 0.002))
    ax2.set_ylim(68, 103)
    ax2.set_title("(b) Post-Pruning via Cost-Complexity (ccp_alpha)", fontsize=10.0, fontweight="bold", loc="left")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor=PALETTE["bg_white"])

    fig.suptitle(
        "Pruning Analysis on Validation Data: Balancing Simplicity Against Predictive Accuracy",
        fontsize=11.0, fontweight="bold", color=PALETTE["navy"], y=1.02,
    )
    fig.tight_layout()
    _save_dual(fig, figures_dir / "fig_04_pruning_leaf_and_ccp")


def draw_fig_05_confusion_matrices(
    figures_dir: Path,
    y_test: np.ndarray,
    panels: list[tuple[str, np.ndarray]],
) -> None:
    """Figure 5: Side-by-side Confusion Matrices on held-out Test set (n=120)."""
    apply_editorial_style()
    fig, axes = plt.subplots(1, len(panels), figsize=(12.2, 4.1))
    class_labels = ["Rejected", "Approved"]

    for ax, (title, preds) in zip(axes, panels):
        cm = confusion_matrix(y_test, preds, labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(65, int(cm.max())))

        cell_roles = [["TN", "FP\n(False Approval)"], ["FN\n(False Rejection)", "TP"]]
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                txt_col = "white" if val > 38 else PALETTE["navy"]
                if (i == 0 and j == 1) and val > 0:
                    ax.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor=PALETTE["red"], lw=2.0))
                ax.text(
                    j, i, f"{val}\n{cell_roles[i][j]}",
                    ha="center", va="center", fontsize=8.8, fontweight="bold", color=txt_col,
                )

        ax.set_xticks([0, 1])
        ax.set_xticklabels(class_labels, fontsize=8.6, fontweight="bold")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(class_labels, fontsize=8.6, fontweight="bold")
        ax.set_xlabel("Predicted Decision", fontweight="bold", labelpad=6)
        ax.set_ylabel("Actual Historical Decision", fontweight="bold", labelpad=6)
        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=10)

    fig.suptitle(
        "Held-Out Synthetic Test Set Confusion Matrices (n = 120): False Approvals (FP) vs. False Rejections (FN)",
        fontsize=11.0, fontweight="bold", color=PALETTE["navy"], y=1.03,
    )
    fig.tight_layout()
    _save_dual(fig, figures_dir / "fig_05_confusion_matrices")


def draw_fig_06_model_comparison(figures_dir: Path, suite_df: pd.DataFrame) -> None:
    """Figure 6: Classification metric comparison across all evaluated models."""
    apply_editorial_style()
    fig, ax = plt.subplots(figsize=(11.6, 4.9))

    short_names = [
        m.replace(" (max_depth=2)", "\n(depth=2)")
        .replace(" (max_depth=4, min_leaf=5)", "\n(depth=4, leaf=5)")
        .replace(" (min_leaf=8, ccp=0.005)", "\n(leaf=8, ccp=0.005)")
        .replace(" (comparison)", "\n(Entropy)")
        .replace(" (Overfit)", "\n(Overfit)")
        .replace("Illustrative Expert Rules", "Illustrative\nExpert Rules")
        for m in suite_df["model"]
    ]
    x = np.arange(len(short_names))
    w = 0.20

    metrics = [
        ("accuracy", "Accuracy", PALETTE["navy"]),
        ("precision", "Precision (Approved)", PALETTE["blue"]),
        ("recall", "Recall (Approved)", PALETTE["teal"]),
        ("f1_score", "F1-Score", PALETTE["amber"]),
    ]

    for idx, (col, label, color) in enumerate(metrics):
        vals = suite_df[col].to_numpy() * 100.0
        offset = (idx - 1.5) * w
        bars = ax.bar(x + offset, vals, width=w, label=label, color=color, edgecolor=PALETTE["bg_white"], lw=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.3, fontweight="bold")
    ax.set_ylim(45, 110)
    ax.set_ylabel("Test Score (%)", fontweight="bold")
    ax.set_title(
        "Synthetic Held-Out Test Comparison Across Tree Configurations and Illustrative Expert Rules",
        fontsize=10.5, fontweight="bold", loc="left", pad=12,
    )
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=False, fontsize=8.5)

    fig.tight_layout()
    _save_dual(fig, figures_dir / "fig_06_model_comparison_metrics")
