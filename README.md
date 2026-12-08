# Case Study No. 27 — Loan Approval Rules (Decision Tree for a Cooperative Bank)

> **Machine Learning Fundamentals | B.Tech CSE (Batch 2025–29), Semester III**  
> **ITM Skills University — School of Future Tech**

---

## Academic & Synthetic-Data Notice

No proprietary cooperative-bank dataset was supplied with Case Study No. 27. Both datasets in `data/` (`small_manual_dataset.csv` with `14` rows and `illustrative_data.csv` with `600` rows, `seed = 42`) are **transparent hypothetical datasets** constructed strictly to demonstrate Decision Tree methodology (impurity selection, memorization vs. pruning, leakage-free evaluation, rule extraction, and ethical governance). Reported accuracies and confusion counts validate analytical behavior and must not be interpreted as real-world cooperative bank underwriting performance.

---

## Key Verified Findings (`seed = 42`)

- **Manual Candidate Split Math (`N = 14`: 8 Approved, 6 Rejected):**  
  - Parent Entropy `0.9852 bits` (`Gini = 0.4898`).  
  - `Credit History = Good` achieves **Information Gain = `0.2578 bits`** (`Gini Gain = 0.1633`), beating `Annual Income <= ₹5,00,000` (`IG = 0.1281 bits`, `Gini Gain = 0.0850`) by **2.01×**.
- **Overfitting vs. Pruning (`n = 360` Train / `120` Val / `120` Test):**  
  - **Shallow Tree (`max_depth=2`):** `4` leaves — `78.9%` train, `74.2%` val, `73.3%` test (high bias / underfitting).  
  - **Unrestricted Tree (`depth=10`):** `50` leaves (`99` nodes) — **`100.0%` train** vs. **`75.8%` val** (`80.0%` test, `9 FP`) — severe memorization.  
  - **Selected Pruned Tree (`min_samples_leaf=8, ccp_alpha=0.005`):** **`12` rules** (`23` nodes, **76.8% smaller**), `85.0%` val, **`85.8%` held-out test accuracy**, **`96.7%` precision** (`2 FP, 15 FN`).  
  - **Illustrative Expert Rules (`4` rules):** `75.8%` test accuracy, `100.0%` precision (`0 FP`), yet **`29` False Rejections** (`60.8%` recall).

---

## Deliverables & Repository Structure

| File | Description |
| :--- | :--- |
| [LOAN_APPROVAL_CASE_STUDY.pdf](docs/report/LOAN_APPROVAL_CASE_STUDY.pdf) | **Main 10-page Academic Report** (Georgia + DejaVu typography, complete math, notebook figures & diagrams) |
| [LOAN_APPROVAL_PRESENTATION.pptx](docs/presentation/LOAN_APPROVAL_PRESENTATION.pptx) | **12-slide Editable 16:9 Presentation** for non-technical stakeholders (native diagrams, tables & charts) |
| [LOAN_APPROVAL_PRESENTATION.pdf](docs/presentation/LOAN_APPROVAL_PRESENTATION.pdf) | **12-page PDF Export** of the presentation deck for portable viewing |
| [Loan_Approval_Decision_Tree_Case_Study_27.ipynb](Loan_Approval_Decision_Tree_Case_Study_27.ipynb) | **Self-contained 12-Step Jupyter Notebook** running all data generation, manual split math, depth/pruning sweeps, rules, and plots |
| [app.py](app.py) | **Interactive Streamlit Web Application** deploying the trained Decision Tree Pipeline (`outputs/models/loan_decision_tree.joblib`) with live rule tracing, EDA, interactive pruning lab, and governance review |
| [main.py](main.py) & `src/` | Runtime helper modules (`data_generation.py`, `preprocessing.py`, `decision_tree.py`, `evaluation.py`, `visualizations.py`) required by `app.py` |
| `data/` | `small_manual_dataset.csv` (`14` rows) & `illustrative_data.csv` (`600` rows) |
| `outputs/` | `tables/*.csv` (`4` runtime tables), `figures/*.png` (`5` UI charts), `models/loan_decision_tree.joblib`, `results/experiment_summary.json` |
| `docs/diagrams/` | `diagram_01`, `diagram_02`, `diagram_03`, `diagram_05`, `diagram_06`, `diagram_07` (`.png` used by `app.py`) |

---

## Running Locally with `uv`

Ensure the `.venv` environment is synced (`uv sync` when online, or `uv sync --offline` once cached) and set `MPLCONFIGDIR=/tmp/matplotlib` on sandboxed macOS setups:

```bash
# 1. Open and run the self-contained case study notebook in JupyterLab
MPLCONFIGDIR=/tmp/matplotlib uv run --offline jupyter-lab Loan_Approval_Decision_Tree_Case_Study_27.ipynb

# 2. Launch the interactive Streamlit web application
MPLCONFIGDIR=/tmp/matplotlib uv run --offline streamlit run app.py
```

### Streamlit Community Cloud Deployment
Push this repository to GitHub and deploy directly on [share.streamlit.io](https://share.streamlit.io) with Main file path `app.py` (dependencies are listed in `requirements.txt` and theme styling in `.streamlit/config.toml`).
