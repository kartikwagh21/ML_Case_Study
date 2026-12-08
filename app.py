"""
Interactive Loan Approval Helper & Guided Walkthrough for Case Study No. 27:
Loan Approval Rules (Decision Tree for a Cooperative Bank).

Palette: Classic Streamlit Dark Charcoal & Coral-Red (#0E1117 / #262730 / #FF4B4B).
Structure: Guided 4-Step Story aligned with the report & viva presentation:
  1. Check a Loan
  2. How the Tree & Math Work
  3. Overfitting & Pruning
  4. Rules, Accuracy & Fairness

Run locally:
    MPLCONFIGDIR=/tmp/matplotlib uv run --offline streamlit run app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import joblib
import pandas as pd
import streamlit as st

from main import run_all
from src.data_generation import RANDOM_STATE
from src.decision_tree import (
    _format_inr,
    predict_expert_rules,
    trace_trained_applicant,
    train_decision_tree,
)
from src.evaluation import compute_classification_metrics
from src.preprocessing import split_and_preprocess

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "outputs/models/loan_decision_tree.joblib"
SUMMARY_PATH = BASE_DIR / "outputs/results/experiment_summary.json"


def asset_path(rel_path: str) -> str:
    """Resolve a project-relative asset path reliably."""
    return str(BASE_DIR / rel_path)


APPLICANT_PRESETS: dict[str, dict[str, Any]] = {
    "strong": {
        "button_label": "Strong Applicant",
        "caption": "₹6L income · Good credit · 35% debt",
        "display_name": "Strong Applicant (Sample)",
        "values": {
            "annual_income": 600000,
            "credit_history": "Good",
            "debt_to_income_ratio": 35.0,
            "employment_stability": 4.0,
            "existing_savings": 150000,
        },
    },
    "savings": {
        "button_label": "Saved Enough to Qualify",
        "caption": "₹4.4L income · Fair credit · ₹2.1L savings",
        "display_name": "Savings-Backed Applicant (Sample)",
        "values": {
            "annual_income": 440000,
            "credit_history": "Fair",
            "debt_to_income_ratio": 30.0,
            "employment_stability": 3.5,
            "existing_savings": 210000,
        },
    },
    "borderline": {
        "button_label": "Borderline Case",
        "caption": "₹4.3L income · Fair credit · Needs review",
        "display_name": "Borderline Case (Sample)",
        "values": {
            "annual_income": 430000,
            "credit_history": "Fair",
            "debt_to_income_ratio": 31.0,
            "employment_stability": 3.0,
            "existing_savings": 95000,
        },
    },
    "high_debt": {
        "button_label": "High Debt Risk",
        "caption": "₹3.9L income · Good credit · 52% debt",
        "display_name": "High Debt Risk (Sample)",
        "values": {
            "annual_income": 390000,
            "credit_history": "Good",
            "debt_to_income_ratio": 52.0,
            "employment_stability": 4.0,
            "existing_savings": 110000,
        },
    },
}

LAB_PRESETS: dict[str, dict[str, Any]] = {
    "simple": {
        "label": "Too Simple (Depth 2)",
        "depth": 2,
        "min_leaf": 1,
        "ccp": 0.0,
        "summary": (
            "Underfitting (High Bias): With only 2 levels of questions (4 rules), the tree misses "
            "important nuances—validation accuracy stalls at 74.2% and test accuracy drops to 73.3%."
        ),
    },
    "balanced": {
        "label": "Balanced — Recommended",
        "depth": 6,
        "min_leaf": 8,
        "ccp": 0.005,
        "summary": (
            "Best Generalization: Pruning keeps 12 clear rules (at least 8 past applicants per leaf), "
            "shrinking the tree by 76.8% and reaching 85.0% validation and 85.8% unseen test accuracy."
        ),
    },
    "overfit": {
        "label": "Too Complex / Memorized",
        "depth": 12,
        "min_leaf": 1,
        "ccp": 0.0,
        "summary": (
            "Overfitting (High Variance): Without pruning, the tree builds 50 hyper-specific rules and "
            "memorizes training noise (100.0% train), then drops to 75.8% on validation (+24.2 pp gap)."
        ),
    },
}

ATTRIBUTE_GUIDE_ROWS = [
    {
        "Attribute": "1. Annual Income (₹)",
        "Type": "Numerical (Continuous)",
        "Typical Range": "₹1,80,000 – ₹15,00,000",
        "Why It Matters": "Measures core earning capacity to pay monthly loan EMIs.",
    },
    {
        "Attribute": "2. Credit History",
        "Type": "Ordered Category (Poor < Fair < Good)",
        "Typical Range": "Poor, Fair, Good",
        "Why It Matters": "Shows past repayment discipline on earlier loans or credit lines.",
    },
    {
        "Attribute": "3. Debt-to-Income Ratio (%)",
        "Type": "Numerical (Continuous)",
        "Typical Range": "8.0% – 68.0%",
        "Why It Matters": "Shows how much of monthly income is already committed to existing EMIs.",
    },
    {
        "Attribute": "4. Employment Stability",
        "Type": "Numerical (Continuous)",
        "Typical Range": "0.5 – 18.0 years",
        "Why It Matters": "Reflects steady livelihood or job tenure to sustain repayments.",
    },
    {
        "Attribute": "5. Existing Savings (₹)",
        "Type": "Numerical (Continuous)",
        "Typical Range": "₹10,000 – ₹5,00,000",
        "Why It Matters": "Acts as a cash cushion during emergencies or temporary income dips.",
    },
]

st.set_page_config(
    page_title="Cooperative Bank Loan Approval Helper",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Classic Streamlit Dark Charcoal & Coral-Red CSS styling (matches reference screenshot)
st.markdown(
    """
    <style>
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            background-color: #0E1117;
            color: #FAFAFA;
        }
        [data-testid="stHeader"] {
            background-color: #0E1117;
        }
        .block-container, [data-testid="stMainBlockContainer"] {
            padding-top: 1.35rem;
            padding-bottom: 2.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 100%;
        }
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp li, .stApp label,
        .stApp [data-testid="stMarkdownContainer"] {
            color: #FAFAFA;
        }
        .stApp [data-testid="stCaptionContainer"] p {
            color: #A6ACB8;
        }
        .stApp [data-testid="stBaseButton-primary"] {
            background-color: #FF4B4B;
            border-color: #FF4B4B;
            color: #FFFFFF;
        }
        .stApp [data-testid="stBaseButton-primary"] p {
            color: #FFFFFF;
        }
        .stApp [data-testid="stBaseButton-primary"]:hover {
            background-color: #E03E3E;
            border-color: #E03E3E;
        }
        .stApp [data-testid="stBaseButton-secondary"] {
            background-color: #262730;
            border: 1px solid #3D404D;
            color: #FAFAFA;
        }
        .stApp [data-testid="stBaseButton-secondary"] p {
            color: #FAFAFA;
        }
        .stApp [data-testid="stBaseButton-secondary"]:hover {
            border-color: #FF4B4B;
            color: #FFFFFF;
        }
        .stApp [data-baseweb="tab"] p {
            color: #A6ACB8;
        }
        .stApp [data-baseweb="tab"][aria-selected="true"] p {
            color: #FF4B4B;
            font-weight: 700;
        }
        .stApp [data-baseweb="tab-highlight"] {
            background-color: #FF4B4B;
        }
        .stApp [data-testid="stSlider"] [role="slider"] {
            background-color: #FF4B4B;
        }
        .stApp [data-testid="stSliderThumbValue"] {
            color: #FF4B4B;
        }
        .stApp [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #161820;
            border-color: #333642;
        }
        .stApp [data-testid="stExpander"] {
            background-color: #161820;
            border: 1px solid #333642;
            border-radius: 8px;
        }
        .stApp [data-testid="stExpander"] summary,
        .stApp [data-testid="stExpander"] summary p {
            color: #FAFAFA;
        }
        .stApp [data-testid="stMetricLabel"] p {
            color: #A6ACB8;
        }
        .stApp [data-testid="stMetricValue"] {
            color: #FAFAFA;
        }
        .stApp [data-testid="stAlert"] {
            background-color: #1E2029;
            border: 1px solid #333642;
        }
        .stApp [data-testid="stAlert"] p {
            color: #FAFAFA;
        }
        .stApp [data-baseweb="input"], .stApp input {
            background-color: #262730;
            color: #FAFAFA;
        }
        .stApp .page-header {
            padding: 0.25rem 0 0.9rem 0;
            margin-bottom: 0.85rem;
            border-bottom: 1px solid #2B2E3B;
        }
        .stApp .page-eyebrow {
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #FF6B6B;
            margin-bottom: 0.25rem;
        }
        .stApp .page-header h1 {
            margin: 0;
            font-size: 2.25rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            line-height: 1.2;
            color: #FAFAFA;
        }
        .stApp .page-subtitle {
            margin: 0.4rem 0 0.35rem 0;
            font-size: 1.02rem;
            color: #C7CBD4;
        }
        .stApp .page-meta {
            font-size: 0.84rem;
            color: #8F96A3;
            margin: 0;
        }
        .stApp .story-strip {
            background: #1A1C24;
            border: 1px solid #333642;
            border-left: 4px solid #FF4B4B;
            border-radius: 8px;
            padding: 0.78rem 1rem;
            margin-bottom: 1rem;
            color: #E5E7EB;
            font-size: 0.93rem;
            line-height: 1.45;
        }
        .stApp .story-strip b {
            color: #FFFFFF;
        }
        .verdict-card {
            padding: 1.15rem 1.3rem;
            border-radius: 10px;
            border-left: 6px solid;
            margin-bottom: 1rem;
        }
        .stApp .verdict-approved { background: #13281E; border-color: #21C354; color: #E2F8E9; }
        .stApp .verdict-approved .verdict-title { color: #4ADE80; }
        .stApp .verdict-rejected { background: #2C1518; border-color: #FF4B4B; color: #FDE8E8; }
        .stApp .verdict-rejected .verdict-title { color: #FF7B7B; }
        .stApp .verdict-review   { background: #2B2111; border-color: #F59E0B; color: #FEF3C7; }
        .stApp .verdict-review .verdict-title { color: #FBBF24; }
        .verdict-title {
            font-size: 1.2rem;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }
        .verdict-sub {
            font-size: 0.94rem;
            line-height: 1.45;
        }
        .stApp .panel-box {
            background: #1A1C24;
            border: 1px solid #333642;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.95rem;
        }
        .stApp .panel-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #FAFAFA;
            margin-bottom: 0.5rem;
        }
        .stApp .rule-code {
            background: #161820;
            border: 1px solid #333642;
            border-radius: 6px;
            padding: 0.85rem 1rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.84rem;
            color: #E5E7EB;
        }
        .stApp .step-item {
            padding: 0.4rem 0;
            border-bottom: 1px solid #2B2E3B;
            font-size: 0.93rem;
            color: #E5E7EB;
        }
        .stApp .step-item code {
            background: #262730;
            color: #FF8A8A;
            padding: 0.12rem 0.38rem;
            border-radius: 4px;
            border: 1px solid #3D404D;
            font-size: 0.86rem;
        }
        .stApp .step-item:last-child {
            border-bottom: none;
        }
        [data-testid="stMainBlockContainer"] [data-testid="stImage"] {
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
        }
        [data-testid="stMainBlockContainer"] [data-testid="stImage"] img {
            border-radius: 10px;
            border: 1px solid #333642;
            background: #FFFFFF;
            padding: 6px;
            max-height: 420px;
            width: auto !important;
            max-width: 100%;
            object-fit: contain;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts() -> dict[str, Any]:
    """Load trained model, synthetic datasets, and experiment summaries."""
    if not MODEL_PATH.exists() or not SUMMARY_PATH.exists():
        run_all()

    pipeline = joblib.load(MODEL_PATH)
    with open(SUMMARY_PATH, encoding="utf-8") as f:
        summary = json.load(f)

    small_df = pd.read_csv(BASE_DIR / "data/small_manual_dataset.csv")
    large_df = pd.read_csv(BASE_DIR / "data/illustrative_data.csv")
    comp_df = pd.read_csv(BASE_DIR / "outputs/tables/model_comparison.csv")
    rules_df = pd.read_csv(BASE_DIR / "outputs/tables/extracted_rules.csv")
    missing_df = pd.read_csv(BASE_DIR / "outputs/tables/missing_values_summary.csv")
    worked_df = pd.read_csv(BASE_DIR / "outputs/tables/manual_worked_splits.csv")
    split_data = split_and_preprocess(large_df, seed=RANDOM_STATE)

    return {
        "pipeline": pipeline,
        "summary": summary,
        "small_df": small_df,
        "large_df": large_df,
        "comp_df": comp_df,
        "rules_df": rules_df,
        "missing_df": missing_df,
        "worked_df": worked_df,
        "split_data": split_data,
    }


def init_session_state() -> None:
    """Initialize widget defaults in session state once to avoid widget conflicts."""
    default_vals = APPLICANT_PRESETS["strong"]["values"]
    defaults: dict[str, Any] = {
        "active_preset_name": APPLICANT_PRESETS["strong"]["display_name"],
        "annual_income": int(default_vals["annual_income"]),
        "credit_history": str(default_vals["credit_history"]),
        "debt_to_income_ratio": float(default_vals["debt_to_income_ratio"]),
        "employment_stability": float(default_vals["employment_stability"]),
        "existing_savings": int(default_vals["existing_savings"]),
        "dti_monthly_income": 50000,
        "dti_monthly_emi": 17500,
        "lab_preset": "balanced",
        "live_depth": 6,
        "live_min_leaf": 8,
        "live_ccp": 0.005,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_applicant_preset(preset_key: str) -> None:
    """Load one of the 1-click sample customer profiles into the input fields."""
    preset = APPLICANT_PRESETS[preset_key]
    vals = preset["values"]
    st.session_state["annual_income"] = int(vals["annual_income"])
    st.session_state["credit_history"] = str(vals["credit_history"])
    st.session_state["debt_to_income_ratio"] = float(vals["debt_to_income_ratio"])
    st.session_state["employment_stability"] = float(vals["employment_stability"])
    st.session_state["existing_savings"] = int(vals["existing_savings"])
    st.session_state["active_preset_name"] = preset["display_name"]


def mark_custom_input() -> None:
    """Switch badge to Custom Applicant whenever the user adjusts an input directly."""
    st.session_state["active_preset_name"] = "Custom Applicant"


def apply_calculated_dti() -> None:
    """Compute Debt-to-Income % from monthly income and EMIs and apply to the slider."""
    monthly_inc = float(st.session_state["dti_monthly_income"])
    monthly_emi = float(st.session_state["dti_monthly_emi"])
    if monthly_inc <= 0:
        return
    raw_pct = (monthly_emi / monthly_inc) * 100.0
    rounded_half = round(raw_pct * 2.0) / 2.0
    clamped = min(68.0, max(8.0, rounded_half))
    st.session_state["debt_to_income_ratio"] = float(clamped)
    st.session_state["active_preset_name"] = "Custom Applicant"


def apply_lab_preset(preset_key: str) -> None:
    """Apply a complexity preset in Step 3 (Overfitting & Pruning)."""
    cfg = LAB_PRESETS[preset_key]
    st.session_state["lab_preset"] = preset_key
    st.session_state["live_depth"] = int(cfg["depth"])
    st.session_state["live_min_leaf"] = int(cfg["min_leaf"])
    st.session_state["live_ccp"] = float(cfg["ccp"])


def mark_custom_lab() -> None:
    """Switch lab preset indicator when manual sliders are adjusted."""
    st.session_state["lab_preset"] = "custom"


def format_applicant_value(feature: str, raw_val: Any) -> str:
    """Format an applicant's single attribute cleanly for display."""
    if feature in ("Annual Income", "Existing Savings"):
        return _format_inr(float(raw_val))
    if feature == "Debt-to-Income Ratio":
        return f"{float(raw_val):.1f}%"
    if feature == "Employment Stability":
        return f"{float(raw_val):.1f} yrs"
    return str(raw_val)


def explain_step_plain_english(step: dict[str, Any]) -> str:
    """Translate one decision-tree step into clear everyday English."""
    feature = str(step["feature"])
    val_str = format_applicant_value(feature, step["applicant_value"])
    cond = str(step["condition_taken"])

    if " <= " in cond:
        thresh = cond.split(" <= ", 1)[1]
        return f"**{feature}** is `{val_str}` — at or below `{thresh}`"
    if " > " in cond:
        thresh = cond.split(" > ", 1)[1]
        return f"**{feature}** is `{val_str}` — above `{thresh}`"
    if " in " in cond:
        group = cond.split(" in ", 1)[1].strip("{}").replace(", ", " or ")
        return f"**{feature}** is `{val_str}` — falls in **{group}**"
    if " = " in cond:
        target = cond.split(" = ", 1)[1]
        return f"**{feature}** is `{val_str}` — matches **{target}**"
    return f"**{feature}** is `{val_str}` ({cond})"


def build_plain_officer_guidance(rule_row: dict[str, Any], applicant: dict[str, Any]) -> str:
    """Build clear, rule-accurate plain-English advice for the applicant or officer."""
    pred = rule_row["prediction"]
    conf = float(rule_row["confidence"])
    n_samples = int(rule_row["n_samples"])
    app_c = int(rule_row["approved_count"])
    rej_c = int(rule_row["rejected_count"])
    rule_id = rule_row["rule_id"]
    conditions: list[str] = list(rule_row["conditions"])

    if conf < 0.65:
        extra_tip = ""
        if rule_id == "R3":
            extra_tip = (
                " Tip: Past applicants with the same profile who had **savings above ₹1,40,000** "
                "qualified cleanly under Rule R4."
            )
        elif rule_id == "R10":
            extra_tip = (
                " Tip: Reducing monthly debt payments to **32.6% or lower** moves this profile "
                "into an approved bracket (Rule R9)."
            )
        return (
            f"Historical cases here were closely split (**{app_c} approved vs. {rej_c} rejected** "
            f"out of {n_samples} similar applications). Because certainty is only **{conf * 100:.0f}%**, "
            "the branch officer should review salary slips, collateral, or guarantors before deciding."
            + extra_tip
        )

    if pred == "Approved":
        return (
            f"This applicant fits a clear approval pattern (**{app_c} out of {n_samples}** similar past "
            f"applications were approved). With **{applicant['credit_history']}** credit, "
            f"**{_format_inr(applicant['annual_income'])}** annual income, **{applicant['debt_to_income_ratio']:.1f}%** "
            f"debt load, and **{applicant['employment_stability']:.1f} years** of job stability, "
            "they meet cooperative lending guidelines."
        )

    reasons: list[str] = []

    dti_high = [c for c in conditions if c.startswith("Debt-to-Income Ratio >")]
    if dti_high:
        thresh = dti_high[-1].split(" > ", 1)[1]
        reasons.append(
            f"**Debt burden is high ({applicant['debt_to_income_ratio']:.1f}%)** — it exceeds the "
            f"`{thresh}` limit for this profile. Paying down existing EMIs below `{thresh}` would help."
        )

    emp_low = [c for c in conditions if c.startswith("Employment Stability <=")]
    if emp_low:
        thresh = emp_low[-1].split(" <= ", 1)[1]
        reasons.append(
            f"**Job/business tenure is short ({applicant['employment_stability']:.1f} yrs)** — "
            f"applications in this bracket need more than `{thresh}` of stability."
        )

    if applicant["credit_history"] in ("Poor", "Fair") and any("Credit History" in c for c in conditions):
        reasons.append(
            f"**Credit history is {applicant['credit_history']}** — strengthening on-time repayment "
            "or building a Good credit record unlocks higher approval rates."
        )

    inc_low = [c for c in conditions if c.startswith("Annual Income <=")]
    if inc_low:
        tightest_inc = inc_low[-1].split(" <= ", 1)[1]
        reasons.append(
            f"**Income ({_format_inr(applicant['annual_income'])}) is at or below {tightest_inc}** — "
            "applicants in this tier face stricter debt and credit requirements (adding an earning "
            "co-applicant can also raise household income)."
        )

    if not reasons:
        reasons.append(
            "The combined financial ratios place this profile in a higher-risk historical group."
        )

    return (
        f"In historical data, **{rej_c} out of {n_samples}** similar applications were declined "
        f"(**{conf * 100:.0f}%** rejection rate). Key factors to explain clearly to the customer:\n\n"
        + "\n".join(f"- {r}" for r in reasons)
    )


def format_rules_plain_table(rules_df: pd.DataFrame) -> pd.DataFrame:
    """Create a beginner-friendly version of the 12 extracted rules table."""
    rows = []
    for _, row in rules_df.iterrows():
        conf = float(row["confidence"])
        if conf < 0.65:
            status = "Needs Officer Review"
        elif row["prediction"] == "Approved":
            status = "Approved"
        else:
            status = "Rejected"

        clean_if = (
            str(row["if_clause"])
            .replace(" AND ", "  •  ")
            .replace("{", "")
            .replace("}", "")
        )
        rows.append(
            {
                "Rule": row["rule_id"],
                "Decision": status,
                "Applicant Requirements": clean_if,
                "Certainty": f"{conf * 100:.0f}%",
                "Past Cases": f"{int(row['n_samples'])} ({int(row['approved_count'])} approved, {int(row['rejected_count'])} rejected)",
            }
        )
    return pd.DataFrame(rows)


def render_step1_check_loan(artifacts: dict[str, Any]) -> None:
    """Tab 1: Live loan checker — the clearest starting point for demos & explanations."""
    pipeline = artifacts["pipeline"]
    clf = pipeline.named_steps["clf"]
    preprocessor = pipeline.named_steps["prep"]
    split_data = artifacts["split_data"]
    summary = artifacts["summary"]

    st.markdown(
        """
        <div class="story-strip">
            <b>Step 1 of 4 — Live Demo:</b> Start here when explaining the project. Pick a sample applicant below
            (or adjust the 5 financial inputs) to show how a cooperative bank officer receives a clear <b>Yes / No / Review</b>
            recommendation with exact reasons instead of a black-box score.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Quick Start — Try a Sample Customer")
    p_cols = st.columns(4)
    for idx, (pkey, pinfo) in enumerate(APPLICANT_PRESETS.items()):
        with p_cols[idx]:
            is_active = st.session_state["active_preset_name"] == pinfo["display_name"]
            st.button(
                pinfo["button_label"],
                key=f"btn_preset_{pkey}",
                type="primary" if is_active else "secondary",
                on_click=apply_applicant_preset,
                args=(pkey,),
                width="stretch",
            )
            st.caption(pinfo["caption"])

    st.divider()

    col_in, col_out = st.columns([1.0, 1.3], gap="large")

    with col_in:
        st.subheader("Applicant Financial Inputs")
        st.caption(f"Currently showing: **{st.session_state['active_preset_name']}**")

        st.slider(
            "1. Annual Income (₹)",
            min_value=180000,
            max_value=1500000,
            step=10000,
            format="₹%d",
            key="annual_income",
            on_change=mark_custom_input,
            help="Total yearly income before tax.",
        )
        inc_val = int(st.session_state["annual_income"])
        st.caption(f"Selected: **{_format_inr(inc_val)} / year** (~{_format_inr(inc_val / 12)} / month)")

        st.radio(
            "2. Credit History",
            options=["Poor", "Fair", "Good"],
            horizontal=True,
            key="credit_history",
            on_change=mark_custom_input,
            help="Past loan/credit repayment track record.",
        )
        st.caption("Poor = missed past payments · Fair = occasional delays · Good = clean record")

        st.slider(
            "3. Existing Debt Burden (% of Monthly Income)",
            min_value=8.0,
            max_value=68.0,
            step=0.5,
            format="%.1f%%",
            key="debt_to_income_ratio",
            on_change=mark_custom_input,
            help="Percentage of monthly income already going to loan EMIs.",
        )
        dti_val = float(st.session_state["debt_to_income_ratio"])
        st.caption(f"Selected: **{dti_val:.1f}%** (e.g., 35% = ₹17,500 EMI on ₹50,000 monthly income)")

        with st.expander("Not sure about Debt %? Calculate it here"):
            c_m1, c_m2 = st.columns(2)
            with c_m1:
                st.number_input(
                    "Monthly Income (₹)",
                    min_value=5000,
                    max_value=500000,
                    step=1000,
                    key="dti_monthly_income",
                )
            with c_m2:
                st.number_input(
                    "Monthly Loan EMIs (₹)",
                    min_value=0,
                    max_value=300000,
                    step=500,
                    key="dti_monthly_emi",
                )
            m_inc = float(st.session_state["dti_monthly_income"])
            m_emi = float(st.session_state["dti_monthly_emi"])
            calc_pct = (m_emi / m_inc) * 100.0 if m_inc > 0 else 0.0
            st.caption(f"Calculated Debt Burden: **{calc_pct:.1f}%**")
            if calc_pct < 8.0 or calc_pct > 68.0:
                st.caption("Note: Slider range is 8%–68%; applying will clamp to the nearest limit.")
            st.button(
                "Use this %",
                key="apply_dti_btn",
                on_click=apply_calculated_dti,
            )

        st.slider(
            "4. Years in Current Job / Business",
            min_value=0.5,
            max_value=18.0,
            step=0.5,
            format="%.1f yrs",
            key="employment_stability",
            on_change=mark_custom_input,
            help="How long the applicant has held steady work or run their business.",
        )

        st.slider(
            "5. Existing Savings (₹)",
            min_value=10000,
            max_value=500000,
            step=5000,
            format="₹%d",
            key="existing_savings",
            on_change=mark_custom_input,
            help="Bank balance or liquid savings available as a financial cushion.",
        )
        sav_val = int(st.session_state["existing_savings"])
        st.caption(f"Selected: **{_format_inr(sav_val)}**")

    applicant = {
        "annual_income": float(st.session_state["annual_income"]),
        "credit_history": str(st.session_state["credit_history"]),
        "debt_to_income_ratio": float(st.session_state["debt_to_income_ratio"]),
        "employment_stability": float(st.session_state["employment_stability"]),
        "existing_savings": float(st.session_state["existing_savings"]),
    }

    with col_out:
        st.subheader("Decision & Plain-English Reason")

        trace = trace_trained_applicant(
            clf,
            preprocessor,
            split_data["feature_names"],
            applicant,
        )
        step_conds = [s["condition_taken"] for s in trace["steps"]]
        matched_rule = next(
            (r for r in summary["extracted_rules"] if r["conditions"] == step_conds),
            None,
        )

        expert_pred_int = int(predict_expert_rules(pd.DataFrame([applicant]))[0])
        expert_pred_label = "Approved" if expert_pred_int == 1 else "Rejected"

        conf = (
            float(matched_rule["confidence"])
            if matched_rule
            else max(trace["prob_approved"], trace["prob_rejected"])
        )
        rule_id = matched_rule["rule_id"] if matched_rule else "Leaf"
        needs_review = conf < 0.65

        if needs_review:
            css_cls = "verdict-review"
            title = "Needs Senior Officer Review"
            sub = (
                f"Past cases in this group were closely split ({conf * 100:.0f}% certainty under Rule {rule_id}). "
                "Do not decide automatically—escalate to a credit officer."
            )
        elif trace["prediction"] == "Approved":
            css_cls = "verdict-approved"
            title = "Recommended: Approve Loan"
            sub = (
                f"Matches Rule {rule_id} with <b>{conf * 100:.0f}%</b> historical approval rate "
                f"({matched_rule['approved_count']} of {matched_rule['n_samples']} similar cases approved)."
                if matched_rule
                else f"Predicted Approved ({conf * 100:.0f}% certainty)."
            )
        else:
            css_cls = "verdict-rejected"
            title = "Recommended: Decline Loan"
            sub = (
                f"Matches Rule {rule_id} with <b>{conf * 100:.0f}%</b> historical rejection rate "
                f"({matched_rule['rejected_count']} of {matched_rule['n_samples']} similar cases declined)."
                if matched_rule
                else f"Predicted Rejected ({conf * 100:.0f}% certainty)."
            )

        is_tie = (
            matched_rule is not None
            and int(matched_rule["approved_count"]) == int(matched_rule["rejected_count"])
        )
        tree_label_display = "50/50 Tie (Manual Review)" if is_tie else trace["prediction"]

        st.markdown(
            f"""
            <div class="verdict-card {css_cls}">
                <div class="verdict-title">{title}</div>
                <div class="verdict-sub">
                    {sub}<br/>
                    <span style="opacity:0.9;">
                        Decision Tree: <b>{tree_label_display}</b>  •  
                        Traditional Bank Rules: <b>{expert_pred_label}</b>
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not is_tie and trace["prediction"] != expert_pred_label:
            st.warning(
                f"Notice: The Decision Tree suggests **{trace['prediction']}**, while strict traditional "
                f"bank rules suggest **{expert_pred_label}**. When they disagree, a human officer should review the file."
            )

        steps_html_clean = ""
        for s in trace["steps"]:
            txt = explain_step_plain_english(s)
            parts = txt.split("**")
            rebuilt = [f"<b>{p}</b>" if i % 2 == 1 else p for i, p in enumerate(parts)]
            txt = "".join(rebuilt)
            code_parts = txt.split("`")
            rebuilt_code = [f"<code>{p}</code>" if i % 2 == 1 else p for i, p in enumerate(code_parts)]
            txt = "".join(rebuilt_code)
            steps_html_clean += f"<div class='step-item'><b>Check {s['step']}:</b> {txt}</div>"

        st.markdown(
            f"""
            <div class="panel-box">
                <div class="panel-title">Why did the model reach this decision?</div>
                {steps_html_clean}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if matched_rule:
            with st.container(border=True):
                st.markdown("**What the Branch Officer Can Tell the Customer**")
                st.markdown(build_plain_officer_guidance(matched_rule, applicant))

            with st.expander("View exact IF-THEN rule & technical details"):
                st.markdown(
                    f"<div class='rule-code'><b>Rule {matched_rule['rule_id']}</b><br/>"
                    f"<b>IF</b> {matched_rule['if_clause']}<br/>"
                    f"<b>THEN</b> Loan Decision = <b>{matched_rule['prediction']}</b> "
                    f"({matched_rule['n_samples']} training cases: "
                    f"{matched_rule['approved_count']} Approved, {matched_rule['rejected_count']} Rejected)</div>",
                    unsafe_allow_html=True,
                )
                st.write("")
                raw_steps = pd.DataFrame(trace["steps"])[
                    ["step", "feature", "applicant_value", "condition_taken"]
                ]
                raw_steps.columns = ["Step", "Attribute", "Entered Value", "Tree Condition Followed"]
                raw_steps["Entered Value"] = [
                    format_applicant_value(r["Attribute"], r["Entered Value"])
                    for _, r in raw_steps.iterrows()
                ]
                st.dataframe(raw_steps, width="stretch", hide_index=True)


def render_step2_tree_and_math(artifacts: dict[str, Any]) -> None:
    """Tab 2: Data design, manual Entropy/Information Gain calculation, and tree diagrams."""
    summary = artifacts["summary"]
    worked_df = artifacts["worked_df"]

    st.markdown(
        """
        <div class="story-strip">
            <b>Step 2 of 4 — How the Tree &amp; Math Work:</b> Explain what inputs go into the model, how missing data is
            safely handled, how <b>Entropy &amp; Information Gain</b> pick the best first question on the 14-row example, and
            how to read the tree diagram.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("2A. Data & Preprocessing (5 Non-Discriminatory Features)")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Synthetic Dataset", f"{summary['large_dataset']['n_rows']} rows")
    d2.metric("Approved Share", f"{summary['large_dataset']['approved']} (61.7%)")
    d3.metric("Train / Val / Test Split", "360 / 120 / 120")
    d4.metric("Manual Worked Set", f"{summary['small_dataset']['n_rows']} rows")

    st.dataframe(pd.DataFrame(ATTRIBUTE_GUIDE_ROWS), width="stretch", hide_index=True)
    st.caption(
        "Key points: (1) Protected traits (gender, caste, religion, age) are excluded. "
        "(2) CART finds numerical thresholds (like ₹4,97,500) automatically without manual bucketing. "
        "(3) Missing values (~2.7%–4.7%) are imputed using medians/mode calculated strictly on the 360 training rows."
    )

    with st.expander("Inspect dataset overview chart, imputation values & workflow diagram"):
        ov1, ov2 = st.columns(2)
        with ov1:
            st.image(
                asset_path("outputs/figures/fig_01_class_and_feature_overview.png"),
                caption="Target balance, Credit History approval gradient, and pre-imputation missingness.",
                width="stretch",
            )
        with ov2:
            st.image(
                asset_path("docs/diagrams/diagram_01_ml_workflow.png"),
                caption="End-to-end pipeline from raw records to explainable loan recommendation.",
                width="stretch",
            )
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown("**Train-Only Imputation Values (No Leakage)**")
            imp = summary["large_dataset"]["imputation_summary"]
            imp_rows = [
                {"Attribute": "Annual Income (Median)", "Fill Value": _format_inr(imp["annual_income"])},
                {"Attribute": "Debt-to-Income Ratio (Median)", "Fill Value": f"{imp['debt_to_income_ratio']:.2f}%"},
                {"Attribute": "Employment Stability (Median)", "Fill Value": f"{imp['employment_stability']:.1f} yrs"},
                {"Attribute": "Existing Savings (Median)", "Fill Value": _format_inr(imp["existing_savings"])},
                {"Attribute": "Credit History (Mode)", "Fill Value": str(imp["credit_history"])},
            ]
            st.dataframe(pd.DataFrame(imp_rows), width="stretch", hide_index=True)
        with col_m2:
            ds_choice = st.radio(
                "Preview raw data rows:",
                ["600-Row Synthetic Dataset", "14-Row Manual Dataset"],
                horizontal=True,
            )
            df_show = artifacts["large_df"] if "600" in ds_choice else artifacts["small_df"]
            st.dataframe(df_show.head(30), width="stretch", hide_index=True, height=220)

    st.divider()

    st.subheader("2B. Manual Split Math (Entropy & Information Gain on 14 Rows)")
    st.write(
        "A Decision Tree measures how mixed (**impure**) a group is using **Entropy** (`0` = pure, `1` = 50/50 split) "
        "or **Gini Impurity** (`0` = pure, `0.5` = 50/50 split), and picks whichever split reduces mixing the most."
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        with st.container(border=True):
            st.markdown("**Starting Group (N = 14)**")
            st.metric("Parent Entropy", "0.9852 bits", "8 Approved · 6 Rejected")
            st.caption("Parent Gini Impurity = **0.4898**")
    with m2:
        with st.container(border=True):
            st.markdown("**Split 1: Credit History = Good**")
            st.metric("Information Gain", "0.2578 bits", "Winner (2.01× better)")
            st.caption("Weighted Entropy = **0.7274** · Gini Gain = **0.1633**")
    with m3:
        with st.container(border=True):
            st.markdown("**Split 2: Income <= ₹5,00,000**")
            st.metric("Information Gain", "0.1281 bits", "Runner-up")
            st.caption("Weighted Entropy = **0.8571** · Gini Gain = **0.0850**")

    st.image(
        asset_path("docs/diagrams/diagram_03_entropy_information_gain.png"),
        caption="Worked example on the 14-row manual dataset: Credit History beats Annual Income by 2.01× Information Gain.",
        width="stretch",
    )

    with st.expander("View worked calculation table from manual_worked_splits.csv"):
        worked_clean = pd.DataFrame(
            {
                "Candidate Split": worked_df["split_name"],
                "Parent Entropy": worked_df["parent_entropy"],
                "Weighted Child Entropy": worked_df["weighted_entropy"],
                "Information Gain": worked_df["information_gain"],
                "Parent Gini": worked_df["parent_gini"],
                "Gini Gain": worked_df["gini_gain"],
            }
        )
        st.dataframe(worked_clean, width="stretch", hide_index=True)

    st.divider()

    st.subheader("2C. Reading the Decision Tree Diagrams")
    tree_view = st.radio(
        "Choose tree diagram to inspect:",
        [
            "Easy 5-Attribute Overview (Conceptual Tree)",
            "Actual Trained Pruned Tree (12 Rules)",
            "Sample Applicant Walkthrough Trace (₹6L, Good Credit)",
        ],
        horizontal=True,
    )
    if "Conceptual" in tree_view:
        st.image(
            asset_path("docs/diagrams/diagram_02_conceptual_tree_architecture.png"),
            caption="Conceptual 5-attribute tree showing Root Node, Decision Nodes, Branches, and Leaf Outcomes.",
            width="stretch",
        )
    elif "Trained Pruned" in tree_view:
        st.image(
            asset_path("outputs/figures/fig_02_trained_pruned_tree.png"),
            caption="Actual pruned CART model trained on 360 records (Depth = 6, 12 leaves R1–R12).",
            width="stretch",
        )
    else:
        st.image(
            asset_path("docs/diagrams/diagram_06_applicant_decision_trace.png"),
            caption="Applicant walkthrough: ₹6,00,000 income, Good credit, 35% DTI, 4 yrs stability, ₹1.5L savings → Rule R11 (Approved, 100%).",
            width="stretch",
        )


def render_step3_overfitting_pruning(artifacts: dict[str, Any]) -> None:
    """Tab 3: Underfitting, overfitting, and pruning demonstrated visually & interactively."""
    split_data = artifacts["split_data"]

    st.markdown(
        """
        <div class="story-strip">
            <b>Step 3 of 4 — Overfitting &amp; Pruning:</b> Show why an unrestricted tree gets <b>100%</b> on training
            examples by memorizing noise yet drops on unseen applicants—and how pruning fixes this.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("3A. Interactive Complexity Comparison (Click Any Mode)")
    l_cols = st.columns(3)
    for idx, (lkey, lcfg) in enumerate(LAB_PRESETS.items()):
        with l_cols[idx]:
            is_active_lab = (
                st.session_state["lab_preset"] == lkey
                and st.session_state["live_depth"] == lcfg["depth"]
                and st.session_state["live_min_leaf"] == lcfg["min_leaf"]
                and st.session_state["live_ccp"] == lcfg["ccp"]
            )
            st.button(
                lcfg["label"],
                key=f"btn_lab_{lkey}",
                type="primary" if is_active_lab else "secondary",
                on_click=apply_lab_preset,
                args=(lkey,),
                width="stretch",
            )

    live_clf = train_decision_tree(
        split_data["X_train"],
        split_data["y_train"],
        max_depth=int(st.session_state["live_depth"]),
        min_samples_leaf=int(st.session_state["live_min_leaf"]),
        ccp_alpha=float(st.session_state["live_ccp"]),
        seed=RANDOM_STATE,
    )
    m_tr = compute_classification_metrics(split_data["y_train"], live_clf.predict(split_data["X_train"]), "Live", "Train")
    m_va = compute_classification_metrics(split_data["y_val"], live_clf.predict(split_data["X_val"]), "Live", "Val")
    m_te = compute_classification_metrics(split_data["y_test"], live_clf.predict(split_data["X_test"]), "Live", "Test")

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Studied Data (Train)", f"{m_tr['accuracy'] * 100:.1f}%")
    mc2.metric("Validation Check", f"{m_va['accuracy'] * 100:.1f}%", f"{(m_va['accuracy'] - m_tr['accuracy']) * 100:+.1f}% gap")
    mc3.metric("Unseen Customers (Test)", f"{m_te['accuracy'] * 100:.1f}%")
    mc4.metric("Tree Size", f"{live_clf.get_n_leaves()} rules", f"Depth {live_clf.get_depth()} · {live_clf.tree_.node_count} nodes")

    active_lab = LAB_PRESETS.get(st.session_state["lab_preset"])
    if active_lab and (
        st.session_state["live_depth"] == active_lab["depth"]
        and st.session_state["live_min_leaf"] == active_lab["min_leaf"]
        and st.session_state["live_ccp"] == active_lab["ccp"]
    ):
        st.info(active_lab["summary"])
    else:
        gap_pp = (m_tr["accuracy"] - m_va["accuracy"]) * 100.0
        if gap_pp > 12.0:
            st.warning(
                f"Overfitting warning: Train accuracy is {gap_pp:.1f} percentage points higher than Validation. "
                "Try lowering Max Depth or raising Minimum Applicants per Leaf."
            )
        elif live_clf.get_depth() <= 2:
            st.info(
                "Simple tree (low depth): Easy to read, though it may miss useful nuances (underfitting)."
            )
        else:
            st.info(
                f"Custom tree with {live_clf.get_n_leaves()} rules and {m_te['accuracy'] * 100:.1f}% unseen test accuracy."
            )

    with st.expander("Adjust pruning controls manually (Advanced)"):
        s1, s2, s3 = st.columns(3)
        with s1:
            st.slider("Max Tree Depth", min_value=1, max_value=12, key="live_depth", on_change=mark_custom_lab)
        with s2:
            st.slider("Min Applicants per Leaf", min_value=1, max_value=30, key="live_min_leaf", on_change=mark_custom_lab)
        with s3:
            st.select_slider(
                "Cost-Complexity Pruning (ccp_alpha)",
                options=[0.0, 0.002, 0.005, 0.008, 0.015, 0.03],
                key="live_ccp",
                on_change=mark_custom_lab,
            )

    st.divider()
    st.subheader("3B. Visual Proof: Depth vs. Accuracy & Before/After Pruning")
    ch1, ch2 = st.columns(2)
    with ch1:
        st.image(
            asset_path("outputs/figures/fig_03_depth_overfitting_and_cv.png"),
            caption="Training keeps rising to 100% at Depth 10, while Validation peaks near Depth 6 and drops afterward.",
            width="stretch",
        )
    with ch2:
        st.image(
            asset_path("docs/diagrams/diagram_05_pruning_before_after.png"),
            caption="Pruning compresses 99 nodes (50 leaves) down to 23 nodes (12 clear rules) — 76.8% smaller.",
            width="stretch",
        )

    with st.expander("How to explain Pre-Pruning vs. Post-Pruning in simple words"):
        st.markdown(
            "- **Pre-Pruning (`max_depth`, `min_samples_leaf=8`):** Stops the tree early before creating tiny, unreliable rules built on just 1–3 applicants.\n"
            "- **Post-Pruning (`ccp_alpha=0.005`):** Grows the tree and then trims away weak extra branches that do not meaningfully improve accuracy.\n"
            "- **Combined Effect:** Pairing `min_samples_leaf=8` and `ccp_alpha=0.005` lifted validation accuracy from **75.8% to 85.0%** and test accuracy from **80.0% to 85.8%**."
        )


def render_step4_rules_eval_fairness(artifacts: dict[str, Any]) -> None:
    """Tab 4: Model evaluation, all 12 rules vs expert rules, and ethical governance."""
    comp_df = artifacts["comp_df"]
    rules_df = artifacts["rules_df"]

    st.markdown(
        """
        <div class="story-strip">
            <b>Step 4 of 4 — Rules, Accuracy &amp; Fairness:</b> Present the final test results on 120 unseen applicants,
            compare the 12 tree rules against traditional bank rules, and explain human oversight &amp; fairness safeguards.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("4A. Unseen Test Performance (n = 120 Synthetic Applicants)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Test Accuracy", "85.8%", "103 of 120 right")
    k2.metric("Approval Precision", "96.7%", "59 of 61 approvals valid")
    k3.metric("False Approvals (FP)", "2 cases", "Down from 9 in overfit tree")
    k4.metric("False Rejections (FN)", "15 cases", "Down from 29 in expert rules")

    st.caption(
        "Why accuracy alone isn't enough: 61.7% of applicants in the dataset are Approved, so guessing 'Approve Everyone' "
        "gets 61.7% accuracy while approving risky defaults. Banks inspect False Approvals (default risk) alongside False Rejections (missed good members)."
    )

    friendly_comp = pd.DataFrame(
        {
            "Model Configuration": comp_df["model"],
            "Test Accuracy": (comp_df["accuracy"] * 100).round(1).astype(str) + "%",
            "Precision": (comp_df["precision"] * 100).round(1).astype(str) + "%",
            "Recall (Approved Found)": (comp_df["recall"] * 100).round(1).astype(str) + "%",
            "False Approvals (FP)": comp_df["fp"],
            "False Rejections (FN)": comp_df["fn"],
            "Rules": comp_df["n_leaves"],
        }
    )
    st.dataframe(friendly_comp, width="stretch", hide_index=True)

    with st.expander("See Confusion Matrices & Model Comparison Charts"):
        ev1, ev2 = st.columns(2)
        with ev1:
            st.image(
                asset_path("outputs/figures/fig_05_confusion_matrices.png"),
                caption="Confusion matrices on the 120 held-out test applicants.",
                width="stretch",
            )
        with ev2:
            st.image(
                asset_path("outputs/figures/fig_06_model_comparison_metrics.png"),
                caption="Accuracy, Precision, Recall & F1 across all configurations.",
                width="stretch",
            )

    st.divider()

    st.subheader("4B. All 12 Extracted Rules vs. Traditional Expert Rules")
    rule_filter = st.radio(
        "Filter rules by outcome:",
        ["All Rules (12)", "Approved (5 clear)", "Rejected (5 clear)", "Needs Officer Review (2 borderline)"],
        horizontal=True,
    )
    plain_rules_df = format_rules_plain_table(rules_df)
    if "Approved" in rule_filter:
        shown_rules = plain_rules_df[plain_rules_df["Decision"] == "Approved"]
    elif "Rejected" in rule_filter:
        shown_rules = plain_rules_df[plain_rules_df["Decision"] == "Rejected"]
    elif "Needs Officer" in rule_filter:
        shown_rules = plain_rules_df[plain_rules_df["Decision"] == "Needs Officer Review"]
    else:
        shown_rules = plain_rules_df

    st.dataframe(shown_rules, width="stretch", hide_index=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("**Decision Tree (12 Rules)**")
            st.markdown(
                "- **85.8%** accuracy (**79.7%** recall)\n"
                "- Discovers multi-factor exceptions (e.g., Rule R4: high savings rescuing Fair credit)\n"
                "- Only **2** false approvals"
            )
    with c2:
        with st.container(border=True):
            st.markdown("**Traditional Expert Rules (4 Rules)**")
            st.markdown(
                "- **75.8%** accuracy (**100%** precision, **0** FP)\n"
                "- Rigid thresholds turn away **29** creditworthy applicants (**60.8%** recall)\n"
                "- Very easy to update policy limits manually"
            )
    with c3:
        with st.container(border=True):
            st.markdown("**Recommended Hybrid Workflow**")
            st.markdown(
                "- Use tree rules for fast, explainable screening\n"
                "- Enforce hard bank policy guardrails\n"
                "- Escalate borderline leaves (**R3, R10**) to a human officer"
            )

    st.divider()

    st.subheader("4C. Fairness, Risks & Human Governance")
    f1, f2 = st.columns([1.05, 1.25], gap="large")
    with f1:
        with st.container(border=True):
            st.markdown("**4 Key Safeguards to Mention in Your Viva**")
            st.markdown(
                "1. **Proxy Bias Risk:** Even without gender or caste columns, income or job tenure can reflect historical inequality—requiring regular fairness audits.\n"
                "2. **Model Drift:** Static rupee cutoffs (like `₹4,97,500`) go stale with wage inflation and need periodic retraining.\n"
                "3. **Synthetic-Data Scope:** Results come from 600 hypothetical rows (`seed = 42`), not real cooperative bank records.\n"
                "4. **Human Accountability:** The tree is a decision-support aid only—borderline or disputed cases always get senior officer review and appeal rights."
            )
    with f2:
        st.image(
            asset_path("docs/diagrams/diagram_07_human_vs_model_governance.png"),
            caption="Hybrid governance combining machine-generated rules, expert floors, and human officer sign-off.",
            width="stretch",
        )


def main() -> None:
    init_session_state()
    artifacts = load_artifacts()

    st.markdown(
        """
        <div class="page-header">
            <div class="page-eyebrow">Case Study No. 27 · Machine Learning Fundamentals · ITM Skills University</div>
            <h1>🏦 Cooperative Bank Loan Approval Rules</h1>
            <p class="page-subtitle">Explainable Decision Tree system — transparent IF-THEN loan decisions for branch officers and customers.</p>
            <p class="page-meta">Turns past loan examples into 12 simple rules using income, credit history, debt, job years, and savings (practice study data, not real bank records).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Check a Loan",
            "2. How the Tree & Math Work",
            "3. Overfitting & Pruning",
            "4. Rules, Accuracy & Fairness",
        ]
    )

    with tab1:
        render_step1_check_loan(artifacts)

    with tab2:
        render_step2_tree_and_math(artifacts)

    with tab3:
        render_step3_overfitting_pruning(artifacts)

    with tab4:
        render_step4_rules_eval_fairness(artifacts)


if __name__ == "__main__":
    main()
