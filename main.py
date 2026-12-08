"""
Master pipeline for Case Study No. 27:
Loan Approval Rules (Decision Tree for a Cooperative Bank).

Runs dataset creation, missing-value inspection, leakage-free preprocessing,
manual impurity worked examples, depth/pruning experiments, model evaluation,
rule extraction, and diagram/chart generation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import pandas as pd

from src.data_generation import RANDOM_STATE, save_datasets
from src.decision_tree import (
    compute_manual_worked_examples,
    extract_if_then_rules,
    predict_expert_rules,
    run_depth_experiment,
    run_pruning_experiments,
    trace_trained_applicant,
    train_decision_tree,
)
from src.evaluation import compute_classification_metrics, evaluate_model_suite
from src.preprocessing import inspect_missing_values, split_and_preprocess
from src.visualizations import (
    draw_diagram_01_workflow,
    draw_diagram_02_conceptual_tree,
    draw_diagram_03_entropy_ig,
    draw_diagram_04_and_fig_03_overfitting,
    draw_diagram_05_pruning_before_after,
    draw_diagram_06_applicant_trace,
    draw_diagram_07_human_vs_model,
    draw_fig_01_dataset_overview,
    draw_fig_02_trained_pruned_tree,
    draw_fig_04_pruning_curves,
    draw_fig_05_confusion_matrices,
    draw_fig_06_model_comparison,
)


WALKTHROUGH_APPLICANT = {
    "annual_income": 600000.0,
    "credit_history": "Good",
    "debt_to_income_ratio": 35.0,
    "employment_stability": 4.0,
    "existing_savings": 150000.0,
}


def run_all() -> dict:
    """Execute the full experimental and visual asset generation pipeline."""
    data_dir = Path("data")
    tables_dir = Path("outputs/tables")
    results_dir = Path("outputs/results")
    figures_dir = Path("outputs/figures")
    diagrams_dir = Path("docs/diagrams")
    models_dir = Path("outputs/models")

    for d in (tables_dir, results_dir, figures_dir, diagrams_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Generate datasets
    small_df, large_df = save_datasets(data_dir)
    missing_df = inspect_missing_values(large_df)
    missing_df.to_csv(tables_dir / "missing_values_summary.csv", index=False)

    # 2. Manual worked calculations
    worked_examples = compute_manual_worked_examples(small_df)
    pd.DataFrame(worked_examples).to_csv(tables_dir / "manual_worked_splits.csv", index=False)

    # 3. Leakage-free train / validation / test preprocessing
    split_data = split_and_preprocess(large_df, seed=RANDOM_STATE)

    # 4. Depth sweep and pruning sweeps
    depth_df, depth_models = run_depth_experiment(split_data, seed=RANDOM_STATE)
    depth_df.to_csv(tables_dir / "depth_experiment.csv", index=False)

    leaf_df, ccp_df = run_pruning_experiments(split_data, seed=RANDOM_STATE)
    leaf_df.to_csv(tables_dir / "min_samples_leaf_sweep.csv", index=False)
    ccp_df.to_csv(tables_dir / "ccp_alpha_sweep.csv", index=False)

    # 5. Train comparative suite (hyperparameters justified on validation set)
    shallow_tree = depth_models["2"]
    pre_pruned_tree = train_decision_tree(
        split_data["X_train"], split_data["y_train"], max_depth=4, min_samples_leaf=5, seed=RANDOM_STATE
    )
    selected_pruned_tree = train_decision_tree(
        split_data["X_train"], split_data["y_train"], min_samples_leaf=8, ccp_alpha=0.005, seed=RANDOM_STATE
    )
    entropy_pruned_tree = train_decision_tree(
        split_data["X_train"],
        split_data["y_train"],
        criterion="entropy",
        min_samples_leaf=8,
        ccp_alpha=0.005,
        seed=RANDOM_STATE,
    )
    unrestricted_tree = depth_models["Unrestricted"]

    expert_test_preds = predict_expert_rules(split_data["X_test_raw"])
    models_map = {
        "Shallow Tree (max_depth=2)": shallow_tree,
        "Pre-Pruned Tree (max_depth=4, min_leaf=5)": pre_pruned_tree,
        "Selected Pruned Tree (min_leaf=8, ccp=0.005)": selected_pruned_tree,
        "Pruned Entropy Tree (comparison)": entropy_pruned_tree,
        "Unrestricted Tree (Overfit)": unrestricted_tree,
    }
    suite_df = evaluate_model_suite(
        models_map,
        split_data["X_train"],
        split_data["y_train"],
        split_data["X_val"],
        split_data["y_val"],
        split_data["X_test"],
        split_data["y_test"],
        expert_test_preds,
    )
    suite_df.to_csv(tables_dir / "model_comparison.csv", index=False)

    # 6. Persist trained pipeline and extract rules
    from sklearn.pipeline import Pipeline

    deployment_pipeline = Pipeline(
        steps=[
            ("prep", split_data["preprocessor"]),
            ("clf", selected_pruned_tree),
        ]
    )
    joblib.dump(deployment_pipeline, models_dir / "loan_decision_tree.joblib")

    extracted_rules = extract_if_then_rules(selected_pruned_tree, split_data["feature_names"])
    pd.DataFrame(extracted_rules).to_csv(tables_dir / "extracted_rules.csv", index=False)

    trained_trace = trace_trained_applicant(
        selected_pruned_tree,
        split_data["preprocessor"],
        split_data["feature_names"],
        WALKTHROUGH_APPLICANT,
    )

    pruned_row = suite_df[suite_df["model"] == "Selected Pruned Tree (min_leaf=8, ccp=0.005)"].iloc[0].to_dict()
    unrestricted_row = suite_df[suite_df["model"] == "Unrestricted Tree (Overfit)"].iloc[0].to_dict()

    # 7. Generate all 7 diagrams and all analytical charts
    draw_diagram_01_workflow(diagrams_dir)
    draw_diagram_02_conceptual_tree(diagrams_dir)
    draw_diagram_03_entropy_ig(diagrams_dir, worked_examples)
    draw_diagram_04_and_fig_03_overfitting(diagrams_dir, figures_dir, depth_df, pruned_row)
    draw_diagram_05_pruning_before_after(
        diagrams_dir,
        unrestricted_tree,
        selected_pruned_tree,
        split_data["feature_names"],
        unrestricted_row,
        pruned_row,
    )
    draw_diagram_06_applicant_trace(diagrams_dir, trained_trace)
    draw_diagram_07_human_vs_model(diagrams_dir)

    draw_fig_01_dataset_overview(figures_dir, large_df, missing_df)
    draw_fig_02_trained_pruned_tree(figures_dir, selected_pruned_tree, split_data["feature_names"])
    draw_fig_04_pruning_curves(figures_dir, leaf_df, ccp_df)
    draw_fig_05_confusion_matrices(
        figures_dir,
        split_data["y_test"],
        [
            ("Selected Pruned Tree\n(Acc 85.8% | FP=2, FN=15)", selected_pruned_tree.predict(split_data["X_test"])),
            ("Unrestricted Overfit Tree\n(Acc 80.0% | FP=9, FN=15)", unrestricted_tree.predict(split_data["X_test"])),
            ("Illustrative Expert Rules\n(Acc 75.8% | FP=0, FN=29)", expert_test_preds),
        ],
    )
    draw_fig_06_model_comparison(figures_dir, suite_df)

    # 8. Save machine-readable experiment summary for 100% consistency across docs
    val_selected = compute_classification_metrics(
        split_data["y_val"],
        selected_pruned_tree.predict(split_data["X_val"]),
        "Selected Pruned Tree",
        "Validation",
    )
    summary = {
        "random_state": RANDOM_STATE,
        "small_dataset": {
            "n_rows": int(len(small_df)),
            "approved": int((small_df["loan_decision"] == "Approved").sum()),
            "rejected": int((small_df["loan_decision"] == "Rejected").sum()),
            "worked_examples": worked_examples,
        },
        "large_dataset": {
            "n_rows": int(len(large_df)),
            "approved": int((large_df["loan_decision"] == "Approved").sum()),
            "rejected": int((large_df["loan_decision"] == "Rejected").sum()),
            "train_size": int(len(split_data["X_train"])),
            "val_size": int(len(split_data["X_val"])),
            "test_size": int(len(split_data["X_test"])),
            "imputation_summary": split_data["imputation_summary"],
            "missing_values": missing_df.to_dict(orient="records"),
        },
        "selected_pruned_validation": val_selected,
        "selected_pruned_feature_importances": {
            col: round(float(imp), 4)
            for col, imp in zip(split_data["feature_names"], selected_pruned_tree.feature_importances_)
        },
        "model_comparison": json.loads(suite_df.to_json(orient="records")),
        "extracted_rules": extracted_rules,
        "walkthrough_applicant_trained_trace": trained_trace,
    }
    with open(results_dir / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


if __name__ == "__main__":
    result = run_all()
    print("Pipeline complete. Generated datasets, tables, diagrams, figures, and JSON summary.")
    print("Small dataset:", result["small_dataset"]["n_rows"], "rows")
    print("Large dataset:", result["large_dataset"]["n_rows"], "rows")
    print("Selected pruned rules:", len(result["extracted_rules"]))
