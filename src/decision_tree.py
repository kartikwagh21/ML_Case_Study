"""
Decision Tree impurity math, training, depth/pruning sweeps, and IF-THEN rule extraction.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data_generation import RANDOM_STATE
from src.preprocessing import build_preprocessor


FEATURE_DISPLAY_NAMES = {
    "annual_income": "Annual Income",
    "credit_history": "Credit History",
    "debt_to_income_ratio": "Debt-to-Income Ratio",
    "employment_stability": "Employment Stability",
    "existing_savings": "Existing Savings",
}


def compute_entropy(approved_count: int, rejected_count: int) -> float:
    """Compute binary Shannon entropy H(S) = -sum(p_i * log2(p_i))."""
    total = approved_count + rejected_count
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in (approved_count, rejected_count):
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)
    return entropy


def compute_gini(approved_count: int, rejected_count: int) -> float:
    """Compute Gini impurity G(S) = 1 - sum(p_i^2)."""
    total = approved_count + rejected_count
    if total == 0:
        return 0.0
    p_app = approved_count / total
    p_rej = rejected_count / total
    return 1.0 - (p_app ** 2 + p_rej ** 2)


def evaluate_candidate_split(
    df: pd.DataFrame,
    left_mask: pd.Series,
    split_name: str,
    left_label: str,
    right_label: str,
) -> dict[str, Any]:
    """
    Calculate parent impurity, child impurities, weighted child impurity,
    Information Gain (Entropy), and Gini Gain for a binary split on small_manual_dataset.
    """
    total = len(df)
    parent_app = int((df["loan_decision"] == "Approved").sum())
    parent_rej = total - parent_app
    parent_entropy = compute_entropy(parent_app, parent_rej)
    parent_gini = compute_gini(parent_app, parent_rej)

    left_df = df[left_mask]
    right_df = df[~left_mask]

    left_n = len(left_df)
    left_app = int((left_df["loan_decision"] == "Approved").sum())
    left_rej = left_n - left_app
    left_entropy = compute_entropy(left_app, left_rej)
    left_gini = compute_gini(left_app, left_rej)

    right_n = len(right_df)
    right_app = int((right_df["loan_decision"] == "Approved").sum())
    right_rej = right_n - right_app
    right_entropy = compute_entropy(right_app, right_rej)
    right_gini = compute_gini(right_app, right_rej)

    weighted_entropy = (left_n / total) * left_entropy + (right_n / total) * right_entropy
    weighted_gini = (left_n / total) * left_gini + (right_n / total) * right_gini

    info_gain = parent_entropy - weighted_entropy
    gini_gain = parent_gini - weighted_gini

    return {
        "split_name": split_name,
        "total": total,
        "parent_approved": parent_app,
        "parent_rejected": parent_rej,
        "parent_entropy": round(parent_entropy, 4),
        "parent_gini": round(parent_gini, 4),
        "left_label": left_label,
        "left_n": left_n,
        "left_approved": left_app,
        "left_rejected": left_rej,
        "left_entropy": round(left_entropy, 4),
        "left_gini": round(left_gini, 4),
        "right_label": right_label,
        "right_n": right_n,
        "right_approved": right_app,
        "right_rejected": right_rej,
        "right_entropy": round(right_entropy, 4),
        "right_gini": round(right_gini, 4),
        "weighted_entropy": round(weighted_entropy, 4),
        "weighted_gini": round(weighted_gini, 4),
        "information_gain": round(info_gain, 4),
        "gini_gain": round(gini_gain, 4),
    }


def compute_manual_worked_examples(small_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Evaluate the two candidate splits on the 14-record manual dataset."""
    split_1 = evaluate_candidate_split(
        small_df,
        small_df["credit_history"] == "Good",
        split_name="Candidate Split 1: Credit History = Good vs. {Fair, Poor}",
        left_label="Credit History = Good",
        right_label="Credit History in {Fair, Poor}",
    )
    split_2 = evaluate_candidate_split(
        small_df,
        small_df["annual_income"] <= 500000,
        split_name="Candidate Split 2: Annual Income <= ₹5,00,000 vs. > ₹5,00,000",
        left_label="Annual Income <= ₹5,00,000",
        right_label="Annual Income > ₹5,00,000",
    )
    return [split_1, split_2]


def train_decision_tree(
    X_train: np.ndarray,
    y_train: np.ndarray,
    criterion: str = "gini",
    max_depth: int | None = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    ccp_alpha: float = 0.0,
    seed: int = RANDOM_STATE,
) -> DecisionTreeClassifier:
    """Train a scikit-learn DecisionTreeClassifier with explicit hyperparameters."""
    clf = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        ccp_alpha=ccp_alpha,
        random_state=seed,
    )
    clf.fit(X_train, y_train)
    return clf


def run_depth_experiment(
    split_data: dict[str, Any],
    depths: list[int | None] | None = None,
    seed: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, DecisionTreeClassifier]]:
    """
    Train trees across increasing max_depth values and measure training accuracy,
    validation accuracy, 5-fold CV accuracy (leakage-free pipeline), and tree size.
    """
    if depths is None:
        depths = [1, 2, 3, 4, 5, 6, 8, 10, None]

    X_train = split_data["X_train"]
    y_train = split_data["y_train"]
    X_val = split_data["X_val"]
    y_val = split_data["y_val"]
    X_tv_raw = split_data["X_train_val_raw"]
    y_tv = split_data["y_train_val"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    records = []
    models: dict[str, DecisionTreeClassifier] = {}

    for d in depths:
        label = "Unrestricted" if d is None else str(d)
        clf = train_decision_tree(X_train, y_train, max_depth=d, seed=seed)
        models[label] = clf

        train_acc = float(clf.score(X_train, y_train))
        val_acc = float(clf.score(X_val, y_val))

        pipe = Pipeline(
            steps=[
                ("prep", build_preprocessor()),
                ("clf", DecisionTreeClassifier(criterion="gini", max_depth=d, random_state=seed)),
            ]
        )
        cv_res = cross_validate(pipe, X_tv_raw, y_tv, cv=cv, scoring="accuracy")
        cv_mean = float(np.mean(cv_res["test_score"]))
        cv_std = float(np.std(cv_res["test_score"]))

        records.append(
            {
                "max_depth_setting": label,
                "max_depth_numeric": int(clf.get_depth()) if d is None else int(d),
                "actual_depth": int(clf.get_depth()),
                "n_leaves": int(clf.get_n_leaves()),
                "n_nodes": int(clf.tree_.node_count),
                "train_accuracy": round(train_acc, 4),
                "val_accuracy": round(val_acc, 4),
                "train_val_gap": round(train_acc - val_acc, 4),
                "cv_accuracy_mean": round(cv_mean, 4),
                "cv_accuracy_std": round(cv_std, 4),
            }
        )

    return pd.DataFrame(records), models


def run_pruning_experiments(
    split_data: dict[str, Any],
    seed: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate:
    1. Pre-pruning via min_samples_leaf (both unrestricted depth and max_depth=4)
    2. Post-pruning via cost-complexity pruning (ccp_alpha path)
    """
    X_train = split_data["X_train"]
    y_train = split_data["y_train"]
    X_val = split_data["X_val"]
    y_val = split_data["y_val"]

    # 1. min_samples_leaf sweep
    leaf_rows = []
    for min_leaf in [1, 3, 5, 8, 10, 15, 20, 30]:
        clf_unbounded = train_decision_tree(
            X_train, y_train, max_depth=None, min_samples_leaf=min_leaf, seed=seed
        )
        clf_depth4 = train_decision_tree(
            X_train, y_train, max_depth=4, min_samples_leaf=min_leaf, seed=seed
        )
        leaf_rows.append(
            {
                "min_samples_leaf": min_leaf,
                "unbounded_depth": int(clf_unbounded.get_depth()),
                "unbounded_leaves": int(clf_unbounded.get_n_leaves()),
                "unbounded_train_acc": round(float(clf_unbounded.score(X_train, y_train)), 4),
                "unbounded_val_acc": round(float(clf_unbounded.score(X_val, y_val)), 4),
                "depth4_leaves": int(clf_depth4.get_n_leaves()),
                "depth4_train_acc": round(float(clf_depth4.score(X_train, y_train)), 4),
                "depth4_val_acc": round(float(clf_depth4.score(X_val, y_val)), 4),
            }
        )
    leaf_df = pd.DataFrame(leaf_rows)

    # 2. Cost-complexity post-pruning path
    base_tree = train_decision_tree(X_train, y_train, max_depth=None, seed=seed)
    path = base_tree.cost_complexity_pruning_path(X_train, y_train)
    unique_alphas = np.unique(np.round(path.ccp_alphas, 6))
    # Subsample if many unique alphas so table remains legible while preserving peak
    ccp_rows = []
    for alpha in unique_alphas:
        if alpha < 0:
            continue
        clf_ccp = train_decision_tree(X_train, y_train, ccp_alpha=float(alpha), seed=seed)
        ccp_rows.append(
            {
                "ccp_alpha": round(float(alpha), 6),
                "actual_depth": int(clf_ccp.get_depth()),
                "n_leaves": int(clf_ccp.get_n_leaves()),
                "train_accuracy": round(float(clf_ccp.score(X_train, y_train)), 4),
                "val_accuracy": round(float(clf_ccp.score(X_val, y_val)), 4),
            }
        )
    ccp_df = pd.DataFrame(ccp_rows)
    return leaf_df, ccp_df


def format_condition(feature_name: str, threshold: float, go_left: bool) -> str:
    """Format a scikit-learn binary threshold into readable cooperative-bank text."""
    display = FEATURE_DISPLAY_NAMES.get(feature_name, feature_name)
    if feature_name in ("annual_income", "existing_savings"):
        val_str = _format_inr(round(threshold))
        op = "<=" if go_left else ">"
        return f"{display} {op} {val_str}"
    if feature_name == "debt_to_income_ratio":
        op = "<=" if go_left else ">"
        return f"{display} {op} {threshold:.1f}%"
    if feature_name == "employment_stability":
        op = "<=" if go_left else ">"
        return f"{display} {op} {threshold:.1f} yrs"
    if feature_name == "credit_history":
        # Ordinal mapping: Poor=0, Fair=1, Good=2
        if threshold <= 0.5:
            return (
                "Credit History = Poor" if go_left else "Credit History in {Fair, Good}"
            )
        return (
            "Credit History in {Poor, Fair}" if go_left else "Credit History = Good"
        )
    op = "<=" if go_left else ">"
    return f"{display} {op} {threshold:.2f}"


def _format_inr(amount: float) -> str:
    """Format an integer amount in Indian Rupee grouping (e.g. ₹5,00,000)."""
    n = int(round(amount))
    s = str(abs(n))
    if len(s) <= 3:
        formatted = s
    else:
        last3 = s[-3:]
        rest = s[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        formatted = ",".join(groups) + "," + last3
    return f"-₹{formatted}" if n < 0 else f"₹{formatted}"


def extract_if_then_rules(
    clf: DecisionTreeClassifier,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    """
    Traverse a trained DecisionTreeClassifier and extract every root-to-leaf
    decision path as a structured IF-THEN rule.
    """
    tree = clf.tree_
    rules: list[dict[str, Any]] = []

    def recurse(node_id: int, conditions: list[str]) -> None:
        if tree.children_left[node_id] == tree.children_right[node_id]:
            counts = tree.value[node_id][0]
            # scikit-learn stores fractions or counts depending on version; n_node_samples is exact
            n_samples = int(tree.n_node_samples[node_id])
            if np.isclose(counts.sum(), 1.0) and n_samples > 1:
                rej_count = int(round(counts[0] * n_samples))
                app_count = n_samples - rej_count
            else:
                rej_count = int(round(counts[0]))
                app_count = int(round(counts[1]))
            pred_idx = 1 if app_count >= rej_count else 0
            pred_label = "Approved" if pred_idx == 1 else "Rejected"
            confidence = max(app_count, rej_count) / max(n_samples, 1)
            rules.append(
                {
                    "rule_id": f"R{len(rules) + 1}",
                    "conditions": list(conditions),
                    "if_clause": " AND ".join(conditions) if conditions else "ALL APPLICANTS",
                    "prediction": pred_label,
                    "n_samples": n_samples,
                    "approved_count": app_count,
                    "rejected_count": rej_count,
                    "confidence": round(confidence, 4),
                    "gini": round(float(tree.impurity[node_id]), 4),
                }
            )
            return

        feat = feature_names[int(tree.feature[node_id])]
        thresh = float(tree.threshold[node_id])

        left_cond = format_condition(feat, thresh, go_left=True)
        right_cond = format_condition(feat, thresh, go_left=False)

        recurse(int(tree.children_left[node_id]), [*conditions, left_cond])
        recurse(int(tree.children_right[node_id]), [*conditions, right_cond])

    recurse(0, [])
    return rules


def predict_expert_rules(df_raw: pd.DataFrame) -> np.ndarray:
    """
    Apply an illustrative set of hypothetical expert-written cooperative-bank
    underwriting rules (for comparison against machine-learned tree rules).
    Missing values are conservatively filled via simple median/mode defaults
    equivalent to a basic branch officer intake rule.
    """
    preds = []
    for _, row in df_raw.iterrows():
        income = float(row["annual_income"]) if pd.notna(row["annual_income"]) else 500000.0
        credit = str(row["credit_history"]) if pd.notna(row["credit_history"]) else "Fair"
        dti = float(row["debt_to_income_ratio"]) if pd.notna(row["debt_to_income_ratio"]) else 36.0
        emp = float(row["employment_stability"]) if pd.notna(row["employment_stability"]) else 4.0
        savings = float(row["existing_savings"]) if pd.notna(row["existing_savings"]) else 130000.0

        # Illustrative Expert Rule E1: Hard rejection on Poor credit or excessive debt burden
        if credit == "Poor" or dti > 48.0:
            preds.append(0)
        # Illustrative Expert Rule E2: Standard Good-credit cooperative approval
        elif credit == "Good" and income >= 380000 and dti <= 42.0 and emp >= 2.0:
            preds.append(1)
        # Illustrative Expert Rule E3: Compensating buffer for Fair credit
        elif credit == "Fair" and income >= 450000 and dti <= 38.0 and savings >= 120000:
            preds.append(1)
        # Illustrative Expert Rule E4: Savings-backed Good-credit approval
        elif credit == "Good" and savings >= 175000 and dti <= 45.0:
            preds.append(1)
        else:
            preds.append(0)
    return np.array(preds, dtype=int)


def trace_trained_applicant(
    clf: DecisionTreeClassifier,
    preprocessor: Any,
    feature_names: list[str],
    applicant_dict: dict[str, Any],
) -> dict[str, Any]:
    """Trace one applicant through a trained scikit-learn DecisionTreeClassifier."""
    app_df = pd.DataFrame([applicant_dict])
    X_proc = preprocessor.transform(app_df)
    tree = clf.tree_
    node_indicator = clf.decision_path(X_proc)
    node_ids = node_indicator.indices

    steps = []
    for idx, node_id in enumerate(node_ids):
        is_leaf = tree.children_left[node_id] == tree.children_right[node_id]
        if is_leaf:
            break
        feat = feature_names[int(tree.feature[node_id])]
        thresh = float(tree.threshold[node_id])
        val = float(X_proc[0, int(tree.feature[node_id])])
        go_left = val <= thresh
        cond = format_condition(feat, thresh, go_left=go_left)
        steps.append(
            {
                "step": idx + 1,
                "node_id": int(node_id),
                "feature": FEATURE_DISPLAY_NAMES.get(feat, feat),
                "applicant_value": applicant_dict[feat],
                "condition_taken": cond,
                "branch": "Left (True)" if go_left else "Right (False)",
            }
        )

    pred = int(clf.predict(X_proc)[0])
    probs = clf.predict_proba(X_proc)[0]
    return {
        "applicant": applicant_dict,
        "steps": steps,
        "leaf_id": int(clf.apply(X_proc)[0]),
        "prediction": "Approved" if pred == 1 else "Rejected",
        "prob_rejected": round(float(probs[0]), 4),
        "prob_approved": round(float(probs[1]), 4),
    }
