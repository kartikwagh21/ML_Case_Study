# MASTER PROJECT INSTRUCTION
# MACHINE LEARNING FUNDAMENTALS — CASE STUDY NO. 27
## Loan Approval Rules: Decision Tree for a Cooperative Bank

You are working as a senior Machine Learning researcher, Python developer, academic technical writer, data visualization specialist and professional presentation designer.

Your task is to complete my university Machine Learning Fundamentals case study.

I have already:
- Created the project directory.
- Configured the Python environment using uv.
- Created an AGENTS.md file containing project instructions.
- Added the official university problem statement.

Read AGENTS.md and the complete problem statement before starting.

The project must strictly follow the university's requirements.

Your responsibility is not merely to produce an answer. You must create a complete, academically rigorous, visually exceptional and educationally comprehensive case study.

The final deliverables must look like they were carefully prepared by a serious university student who understands Machine Learning, data analysis, decision trees and technical communication.

---

# PART 1 — UNDERSTANDING THE ASSIGNMENT

## 1.1 Official problem statement

Case Study No. 27:

**Loan Approval Rules (Decision Tree for a Cooperative Bank)**

A cooperative bank wants a loan approval process that branch officers can understand and explain to customers.

The bank has historical decisions and wants to extract clear if-then rules from the data instead of using a black-box model.

The project focuses on understanding how a Decision Tree classifier can be used to produce understandable loan approval rules.

## 1.2 Official objectives

The project must address four major areas.

### A. Data

- Select appropriate attributes.
- Explain why each attribute is relevant.
- Explain how numerical values, such as income, are converted into splits.
- Explain how missing values are handled.

### B. Model

- Explain how a Decision Tree chooses splits.
- Explain impurity using Entropy or Gini.
- Include a small, manually worked example.

### C. Evaluation

- Discuss tree depth.
- Explain overfitting.
- Explain pruning.
- Explain minimum samples per leaf.
- Explain how model performance is validated.

### D. Decision

- Convert the trained decision tree into understandable IF-THEN rules.
- Explain how branch officers can communicate these rules to customers.

## 1.3 Required learning outcomes

The final work MUST demonstrate:

1. Manual calculation of information gain for two candidate splits.
2. Explanation of how a very deep decision tree memorizes training data.
3. Explanation of pruning and minimum samples per leaf.
4. Comparison between machine-generated decision tree rules and expert-written rules.

## 1.4 Required visual component

Include a small Decision Tree diagram using five attributes.

Trace one hypothetical loan applicant through the tree, showing:
- Their input values.
- The decisions made at each node.
- The branches they follow.
- The final outcome.
- The reasoning behind the outcome.

---

# PART 2 — MOST IMPORTANT DEVELOPMENT PHILOSOPHY

This is an academic Machine Learning case study, not a commercial banking application.

I want an intellectually strong, visually polished academic submission.

Follow these principles:

1. Accuracy before aesthetics.
2. Understanding before complexity.
3. Clear mathematical explanations.
4. Realistic and transparent assumptions.
5. Meaningful diagrams instead of decorative illustrations.
6. Properly explained results instead of unexplained numbers.
7. Excellent document design.
8. Excellent presentation design.

Do not overengineer the project.

Do not build:
- A web application.
- A banking dashboard.
- A customer portal.
- A database-backed application.
- An API.
- An authentication system.
- An unnecessary frontend.
- An unnecessarily complicated software architecture.

The objective is to investigate and explain a Machine Learning model.

Python should support our analysis and reproducibility, not turn this assignment into a software engineering project.

Use simple, understandable Python code.

Prefer functions over unnecessarily complicated classes.

Avoid advanced programming techniques that provide no educational benefit.

---

# PART 3 — DATASET AND ASSUMPTIONS

The university has NOT provided a dataset.

This is important.

Never pretend that we have access to the bank's real historical loan records.

Instead, create a clearly documented illustrative dataset suitable for demonstrating the concepts in the assignment.

Use realistic but hypothetical loan applicant information.

## 3.1 Suggested attributes

Use five primary input attributes:

1. Annual Income
2. Credit History
3. Debt-to-Income Ratio
4. Employment Stability
5. Existing Savings

Target variable:

Loan Decision:
- Approved
- Rejected

You may adjust the attributes if you have a strong justification, but explain every decision.

Do not use protected or sensitive characteristics such as religion, caste, gender or ethnicity as predictive features.

Do not casually introduce age or other potentially discriminatory proxy variables.

## 3.2 Data dictionary

Create a proper data dictionary.

For every attribute, explain:

- Attribute name.
- Data type.
- Meaning.
- Example values.
- Why the attribute matters.
- Whether it is numerical or categorical.
- How it is handled by the Decision Tree.
- Any limitations or fairness concerns.

## 3.3 Numerical discretization

Explain how numerical attributes are handled.

For example:

Annual income = ₹6,00,000

A Decision Tree may consider a split such as:

Annual Income ≤ ₹5,00,000

Explain that the model evaluates possible numerical thresholds rather than requiring us to manually convert every numerical variable into categories.

Also explain the difference between:
- Numerical features.
- Categorical features.
- Continuous variables.
- Threshold-based splitting.

Do not introduce unnecessary discretization if the selected implementation can handle numerical values directly.

## 3.4 Missing values

Explain:
- Why missing values occur.
- How they are detected.
- What happens if values are missing.
- When median imputation is appropriate.
- When mode imputation is appropriate.
- Potential limitations of imputation.

If using scikit-learn, implement a simple, reproducible preprocessing pipeline.

Fit preprocessing steps only on training data to avoid data leakage.

## 3.5 Dataset creation

Create two clearly distinguished datasets or dataset subsets:

A. A small, manually understandable dataset for demonstrating Entropy/Gini and Information Gain calculations.

B. A larger synthetic dataset for illustrating training, validation, depth, pruning and evaluation.

Use a fixed random seed.

Document how the synthetic data was generated.

The larger dataset should contain realistic variation, imperfect relationships and enough complexity to demonstrate overfitting.

Do not make the dataset so artificially perfect that every model obtains excellent results.

IMPORTANT:

Every generated dataset is hypothetical.

Every model score, confusion matrix, accuracy figure and benchmark obtained from it must be explicitly labelled as an illustrative synthetic-data experiment.

Never present synthetic model performance as real-world bank performance.

Explain that actual historical bank data would be necessary to establish real predictive performance.

---

# PART 4 — MACHINE LEARNING MODEL

Use a Decision Tree classifier.

Prefer Python and scikit-learn.

Use the simplest implementation that properly demonstrates the assignment.

## 4.1 Model construction

Explain:

- What supervised learning means.
- What classification means.
- What a Decision Tree is.
- What a root node is.
- What a decision node is.
- What a leaf node is.
- What a branch represents.
- How a tree learns from examples.
- How the model makes predictions.

Use simple language and actual examples from the loan approval scenario.

## 4.2 Impurity measures

Explain both:

1. Gini Impurity
2. Entropy

Use one as the primary splitting criterion in the model and explain why it was selected.

Introduce the other as a comparison.

Include the formulas.

For Gini:

Gini = 1 - Σ(pᵢ²)

For Entropy:

Entropy = -Σ(pᵢ log₂(pᵢ))

Explain every symbol.

Explain what happens when:
- All samples belong to one class.
- Both classes are equally represented.
- The node becomes more or less pure.

Include small numerical examples.

## 4.3 Manual information gain calculation

This is a mandatory part of the assignment.

Manually calculate information gain for TWO candidate splits.

Use a small, clearly presented dataset.

Show:

1. Parent dataset.
2. Number of approved applications.
3. Number of rejected applications.
4. Parent impurity.
5. How the candidate split divides the dataset.
6. Impurity of each child.
7. Weighted child impurity.
8. Information gain.
9. Comparison between the two candidate splits.
10. Explanation of why one split is preferred.

Show every intermediate calculation.

Do not simply provide the final numerical answer.

The numbers must be internally consistent and independently verifiable.

Include a clearly designed worked-example layout in the report.

Explain the mathematical calculations in beginner-friendly language.

---

# PART 5 — TREE DEPTH, OVERFITTING AND PRUNING

This is another critical part of the assignment.

Explain what happens when a decision tree grows deeper.

Include:

### 5.1 Shallow Decision Tree

Explain:
- Limited number of splits.
- Simpler rules.
- Potential underfitting.
- Bias.

### 5.2 Deep Decision Tree

Explain:
- More splits.
- More specific rules.
- Potential memorization of training examples.
- Overfitting.
- Variance.

### 5.3 Overfitting experiment

Train multiple decision trees with different maximum depths.

For example:
- Depth 1.
- Depth 2.
- Depth 3.
- Depth 5.
- An unrestricted tree.

Use the synthetic dataset.

Plot:
- Training accuracy against tree depth.
- Validation accuracy against tree depth.

Explain what the graph demonstrates.

Do not assume the unrestricted tree must perform best.

Interpret the actual results.

### 5.4 Pruning

Explain:
- Why pruning is necessary.
- Pre-pruning.
- Post-pruning.
- Maximum depth.
- Minimum samples per split.
- Minimum samples per leaf.
- Cost-complexity pruning.

Use understandable examples.

Where practical, demonstrate how changing minimum samples per leaf affects the tree.

Include a before-and-after comparison.

The visual comparison should clearly show how pruning reduces complexity.

---

# PART 6 — EVALUATION

Develop a sensible evaluation plan.

Discuss:

- Training data.
- Validation data.
- Test data.
- Train-validation-test separation.
- Cross-validation where appropriate.
- Data leakage.
- Class imbalance.

Include relevant classification metrics:

1. Accuracy.
2. Precision.
3. Recall.
4. F1-score.
5. Confusion matrix.

Explain every metric in the context of loan approvals.

For example:

Why might false approval be costly?

Why might false rejection also be harmful?

Do not assume accuracy alone is sufficient.

Create:
- A confusion matrix visualization.
- A classification metrics table.
- A comparison between different tree configurations.

Clearly explain the results and their limitations.

Because the dataset is synthetic, explicitly state that these metrics demonstrate the evaluation methodology rather than real banking effectiveness.

---

# PART 7 — DECISION TREE VISUALIZATION AND RULE EXTRACTION

This is one of the most important visual deliverables.

Generate an actual, properly designed Decision Tree diagram.

Do not substitute a screenshot of code or a generic illustration.

The diagram must have:

- Clearly identifiable root node.
- Decision nodes.
- Branch labels.
- Thresholds.
- Leaf nodes.
- Class predictions.
- Relevant sample information.
- A readable hierarchy.

Use the actual trained tree.

Also create a simplified five-attribute conceptual tree for the case study.

If the trained tree uses fewer than five attributes, explain that this is a property of the learned model, not an implementation error. The five-attribute requirement must still be satisfied by the conceptual tree.

## 7.1 Applicant walkthrough

Create one hypothetical loan applicant.

Example:

Annual Income: ₹6,00,000

Credit History: Good

Debt-to-Income Ratio: 35%

Employment Stability: 4 years

Existing Savings: ₹1,50,000

Trace the applicant through the five-attribute conceptual decision tree.

Show:
- Starting point.
- First condition.
- Selected branch.
- Next condition.
- Selected branch.
- Final leaf.
- Final recommendation.

Use values and thresholds consistent with the conceptual tree.

Do not invent a prediction from the trained model and then present it as an actual prediction without running the model.

Keep conceptual examples and actual model predictions clearly distinguished.

## 7.2 Rule extraction

Convert the trained Decision Tree into IF-THEN rules.

Example:

IF Annual Income > threshold
AND Credit History = Good
AND Debt-to-Income Ratio ≤ threshold

THEN Loan Decision = Approved.

Use actual thresholds and conditions extracted from the trained tree.

Do not write arbitrary rules and claim that they were extracted from the model.

Explain how a bank officer could communicate these rules.

---

# PART 8 — COMPARISON WITH EXPERT-WRITTEN RULES

The assignment explicitly requires a comparison between machine-generated decision tree rules and expert-written rules.

Create a small hypothetical set of expert-written rules.

Clearly label them as illustrative expert-style rules, not actual rules obtained from the cooperative bank.

Compare the two approaches using a structured table.

Suggested comparison dimensions:

- Interpretability.
- Consistency.
- Flexibility.
- Ability to capture interactions.
- Ease of modification.
- Explainability.
- Risk of oversimplification.
- Potential biases.
- Maintenance.

Explain that a decision tree can reveal patterns in historical data, while expert rules represent predefined human knowledge.

Neither should automatically be assumed superior.

Discuss situations where combining human expertise and machine-generated rules might be useful.

---

# PART 9 — FAIRNESS AND RISK ANALYSIS

Loan approval is a high-impact decision.

Treat this seriously.

Include a dedicated section covering:

1. Bias in historical training data.
2. Proxy discrimination.
3. Missing or inaccurate information.
4. Unfair rejection.
5. False approval.
6. Lack of transparency.
7. Model drift.
8. Human review.
9. Customer explanations.
10. Accountability.

Explain why simply removing protected attributes does not guarantee fairness.

Discuss how a model might indirectly use proxy variables.

Explain what fairness checks could be performed if ethically and legally collected demographic audit data were available.

Do not fabricate demographic information or fairness metrics.

Discuss the need for human review and an appeal process.

The model is a decision-support and educational example, not a system to automatically approve or reject real customers.

---

# PART 10 — PYTHON PROJECT STRUCTURE

Keep the project simple.

Suggested structure:

project/
│
├── data/
│   ├── illustrative_data.csv
│   └── small_manual_dataset.csv
│
├── src/
│   ├── __init__.py
│   ├── data_generation.py
│   ├── preprocessing.py
│   ├── decision_tree.py
│   ├── evaluation.py
│   └── visualizations.py
│
├── outputs/
│   ├── figures/
│   ├── tables/
│   └── results/
│
├── docs/
│   ├── report/
│   ├── diagrams/
│   └── presentation/
│
├── main.py
├── pyproject.toml
├── README.md
└── AGENTS.md

Adjust this structure if necessary, but avoid unnecessary files.

Use simple, meaningful functions.

Do not create an excessive number of modules.

## Libraries

Prefer:

- Python.
- pandas.
- NumPy.
- scikit-learn.
- matplotlib.
- seaborn, only if it materially improves a visualization.
- python-docx if needed.
- python-pptx for presentation generation.
- reportlab if needed for PDF generation.

Install dependencies through uv.

Before installing anything, inspect the existing environment.

Do not introduce unnecessary libraries.

---

# PART 11 — VISUAL DESIGN AND GRAPHICAL QUALITY

THIS SECTION IS EXTREMELY IMPORTANT.

The report, diagrams, flowcharts and PowerPoint must have excellent visual quality.

I do not want generic AI-looking graphics or poorly formatted Markdown.

I want a consistent visual identity across all deliverables.

## 11.1 Overall design direction

Use a sophisticated academic editorial aesthetic.

Think:

- High-quality university research report.
- Professional consulting presentation.
- Well-designed scientific publication.
- Modern data science textbook.

The design should be restrained, intelligent and intentional.

Suggested visual direction:

- Warm off-white or white backgrounds.
- Deep navy or dark charcoal for primary text.
- Muted blue for model-related elements.
- Teal or restrained green for approved outcomes.
- Muted red for rejected outcomes and risk.
- Light grey for secondary information.
- Consistent typography.
- Generous whitespace.
- Strong alignment and visual hierarchy.

Avoid:
- Excessive gradients.
- Neon colours.
- Random decorative shapes.
- Cartoon-like illustrations.
- Unnecessary icons.
- Excessive rounded cards.
- Generic AI-generated stock imagery.
- Overcrowded layouts.

Do not make every section look like a collection of dashboard cards.

Use typography, grids, spacing, colour and composition to create a professional result.

## 11.2 Typography

Establish a consistent typography system.

Use a suitable combination of available fonts.

For example:
- A strong editorial heading font.
- A highly readable body font.
- A monospace font for formulas, thresholds and technical details.

Use consistent:
- Heading sizes.
- Body text sizes.
- Line spacing.
- Margins.
- Figure captions.
- Table typography.
- Page numbers.

Do not use tiny text to squeeze excessive information onto pages.

## 11.3 Actual diagrams, not text pretending to be diagrams

Create proper diagrams using programmatic vector graphics.

Suitable approaches include:

- Matplotlib patches and annotations.
- SVG generation.
- PowerPoint native shapes and connectors.
- Carefully constructed vector diagrams.

Use high-resolution raster exports only where vector formats are unsuitable.

Every diagram must be readable, aligned, logically connected and labelled.

Avoid:
- ASCII diagrams.
- Markdown diagrams.
- Screenshots of terminal output.
- Low-resolution images.
- Randomly positioned shapes.
- Overlapping text.
- Unlabelled arrows.

Create at least the following diagrams:

### Diagram 1: Complete Machine Learning Workflow

Raw applicant data
→ Data inspection
→ Missing-value handling
→ Feature preparation
→ Train/validation/test split
→ Decision Tree training
→ Evaluation
→ Rule extraction
→ Human review
→ Explainable loan recommendation

Make this a properly designed flowchart.

### Diagram 2: Decision Tree Architecture

Show:
- Root node.
- Decision nodes.
- Branches.
- Leaf nodes.
- Conditions.
- Predictions.

### Diagram 3: Entropy and Information Gain

Visually explain:
- Parent node.
- Candidate split.
- Child nodes.
- Impurity before splitting.
- Weighted impurity after splitting.
- Information gain.

### Diagram 4: Overfitting

Show the relationship between:
- Tree depth.
- Training performance.
- Validation performance.

Use the actual experimental results.

### Diagram 5: Pruning

Show a complex tree before pruning and a simplified tree after pruning.

### Diagram 6: Loan Applicant Decision Trace

Show the complete journey of one applicant through the conceptual decision tree.

### Diagram 7: Human-versus-Model Decision Process

Show how expert-written rules and machine-generated rules can be compared and reviewed by a human decision-maker.

Each diagram must communicate something educational.

Do not add diagrams merely to fill space.

## 11.4 Charts and graphs

Generate meaningful, labelled visualizations.

At minimum:

1. Class distribution.
2. Training versus validation performance across tree depths.
3. Confusion matrix.
4. Model configuration comparison.
5. Tree complexity comparison.
6. Any other visualization that materially supports the analysis.

Use actual experimental data.

Include:
- Descriptive titles.
- Axis labels.
- Legends where necessary.
- Readable fonts.
- Appropriate colour usage.
- Figure numbers and captions in the report.

Every chart must be accompanied by an interpretation.

---

# PART 12 — THE MAIN SOLUTION REPORT

Filename:

LOAN_APPROVAL_CASE_STUDY.pdf

The university requires an 8–10 page structured report.

Target approximately 9–10 pages of meaningful academic content, excluding any necessary cover or supplementary pages if the formatting naturally requires them.

This must be the highest-quality document in the project.

Do not simply generate a long Markdown file and convert it to PDF.

Create a properly typeset, professionally designed report.

Use python-docx and a reliable PDF export method, or ReportLab with a carefully designed page layout.

Choose the approach that produces the best result in the existing environment.

The report should include:

1. Cover page.
2. Executive summary.
3. Problem understanding.
4. Objectives.
5. Assumptions and scope.
6. Data selection and data dictionary.
7. Data preparation and missing values.
8. Decision Tree fundamentals.
9. Entropy/Gini explanation.
10. Manual information gain calculations.
11. Model development.
12. Decision Tree visualization.
13. Applicant walkthrough.
14. Overfitting and pruning.
15. Evaluation methodology.
16. Experimental results.
17. Rule extraction.
18. Expert-rule comparison.
19. Fairness and risk analysis.
20. Recommendations.
21. Limitations.
22. Conclusion.
23. References, where applicable.

Organize sections intelligently to fit the required length.

Do not force every topic into an isolated page.

Use:
- Well-designed section headings.
- Proper tables.
- Actual vector diagrams.
- Mathematical equations.
- Highlighted worked examples.
- Figure captions.
- Consistent page headers and footers.
- Page numbers.
- A clean cover page.
- A restrained academic colour system.

The report must feel like a coherent publication.

Do not use excessive bullet points.

Write natural, precise academic prose.

Avoid repetitive AI-style phrases such as:
"In today's rapidly evolving technological landscape."

Avoid exaggerated claims.

Use meaningful transitions between sections.

The report should sound like a thoughtful student explaining a genuine technical investigation.

---

# PART 13 — POWERPOINT PRESENTATION

Filename:

LOAN_APPROVAL_PRESENTATION.pptx

The university requires 10–12 slides.

Create a 12-slide presentation.

This presentation is intended for a non-technical audience.

It must be visually exceptional and easy to present verbally.

IMPORTANT:

Do not create 12 slides that are simply headings and bullet points.

Treat each slide as an individual piece of visual communication.

Use python-pptx.

Prefer native PowerPoint shapes, connectors, text boxes, tables and editable charts wherever practical.

Do not use a complete slide screenshot as the slide background.

The presentation should remain editable.

Use the same visual identity as the report.

## Slide structure

### Slide 1 — Title

Loan Approval Rules

Decision Trees for an Explainable Cooperative Banking Process.

Create a sophisticated title slide.

### Slide 2 — The Problem

Explain the banking problem.

Why do banks need understandable decisions?

What is wrong with an unexplained black-box decision?

### Slide 3 — Understanding the Data

Introduce the five selected attributes.

Use a clean visual data dictionary.

Explain numerical and categorical features.

### Slide 4 — From Data to a Model

Show the complete Machine Learning workflow.

Use the actual workflow diagram.

### Slide 5 — How a Decision Tree Thinks

Explain nodes, branches, thresholds and leaves.

Use a visually attractive tree diagram.

### Slide 6 — How the Model Chooses a Split

Explain Gini or Entropy.

Show the manual information gain example.

Include the two candidate splits and their calculations.

### Slide 7 — Following One Applicant

Trace one hypothetical applicant through the conceptual tree.

Make this slide particularly visual and easy to understand.

### Slide 8 — The Overfitting Problem

Show shallow versus deep trees.

Include the actual training-versus-validation graph.

Explain the trade-off.

### Slide 9 — Pruning and Model Evaluation

Explain pruning and minimum samples per leaf.

Include relevant experimental results and evaluation metrics.

### Slide 10 — Turning Predictions into Rules

Show actual extracted IF-THEN rules.

Compare them with illustrative expert-written rules.

### Slide 11 — Fairness, Risks and Human Oversight

Discuss bias, false approvals, false rejections and human review.

### Slide 12 — Conclusion and Recommendations

Summarize:
- What we learned.
- Why explainability matters.
- Which model configuration is preferable in the illustrative experiment.
- What additional evidence is required before real deployment.

End with a strong, concise conclusion.

## Presentation design requirements

- Use 16:9 widescreen.
- Keep text readable.
- Maintain consistent alignment.
- Use meaningful whitespace.
- Use proper visual hierarchy.
- Use charts and diagrams instead of paragraphs wherever possible.
- Keep slide titles informative.
- Use concise language.
- Use consistent typography.
- Add subtle slide numbers.
- Use meaningful visual emphasis.

Do not make every slide identical.

Vary the composition intelligently.

Some slides may be diagram-focused, some chart-focused, some table-focused and some narrative-focused.

The presentation should look like a professional research presentation, not a generic AI-generated PowerPoint template.

---

# PART 14 — SUPPORTING DOCUMENTATION

In addition to the primary report and presentation, create the following supporting documents.

## 14.1 PROJECT_EXPLANATION.md

Explain the entire assignment from scratch.

Assume the reader has never studied Machine Learning.

Explain:

- What is Machine Learning?
- What is supervised learning?
- What is classification?
- What is a dataset?
- What is a feature?
- What is a target variable?
- What is a Decision Tree?
- What are nodes and branches?
- What is impurity?
- What is Entropy?
- What is Gini?
- What is Information Gain?
- What is overfitting?
- What is pruning?
- What is model evaluation?
- What are classification metrics?
- What are decision rules?
- What is explainability?
- What is fairness?

Use loan approval examples throughout.

## 14.2 CODE_AND_ANALYSIS_EXPLANATION.md

Explain every Python file.

Explain every function.

Explain every important line of code.

For every function, explain:
- Its purpose.
- Its inputs.
- Its outputs.
- Its logic.
- Why it exists.
- How it connects to other functions.

Explain imports, variables, loops, conditions, functions, dataframes, model parameters, preprocessing, training, prediction, metrics and plotting.

Explain the scikit-learn functions used.

Explain the actual calculations.

Do not skip important code.

Use simple English.

The explanations must correspond exactly to the final implementation.

## 14.3 VIVA_PREPARATION.md

Create at least 45 meaningful viva questions and detailed answers.

Organize them from beginner to advanced.

Include:

- Basic ML concepts.
- Supervised learning.
- Classification.
- Decision Trees.
- Gini and Entropy.
- Information Gain.
- Manual calculations.
- Data preparation.
- Numerical thresholds.
- Missing values.
- Training and testing.
- Overfitting.
- Pruning.
- Hyperparameters.
- Confusion matrix.
- Precision and recall.
- Explainability.
- Fairness.
- Rule extraction.
- Limitations.

Include practical questions where an examiner asks:

"What happens if we change this threshold?"

"What happens if we increase max_depth?"

"Why did we select Gini instead of Entropy?"

"Why is accuracy insufficient?"

"How does the model handle a missing income value?"

"How would you explain a rejection to a customer?"

"Can a Decision Tree be biased?"

Provide understandable but technically correct answers.

## 14.4 ASSUMPTIONS_AND_DECISIONS.md

Document every important decision.

Include:
- Why the attributes were selected.
- Why the dataset is synthetic.
- Why the splitting criterion was chosen.
- Why the train/test strategy was selected.
- Why specific hyperparameters were used.
- Why specific metrics were selected.
- Why certain limitations exist.

For every major decision, answer:

1. Why did we choose this?
2. What alternatives were available?
3. Why did we not choose those alternatives?

---

# PART 15 — README

Create a clean README.md.

Include:
- Project overview.
- Official problem summary.
- Project structure.
- Requirements.
- uv installation instructions.
- How to run the analysis.
- How to regenerate the results.
- Where the PDF report is located.
- Where the PowerPoint is located.
- Where the diagrams and charts are located.
- Where the supporting documentation is located.

Use correct commands for the existing uv environment.

---

# PART 16 — QUALITY ASSURANCE

This is not optional.

Before finishing, perform a complete quality review.

## 16.1 Technical verification

- Run the entire Python workflow.
- Verify dataset generation.
- Verify preprocessing.
- Verify model training.
- Verify evaluation.
- Verify information gain calculations.
- Verify extracted rules.
- Verify all generated figures.
- Verify output files.
- Ensure all random experiments use reproducible seeds.

## 16.2 Mathematical verification

Manually verify:
- Entropy calculations.
- Gini calculations.
- Weighted impurity.
- Information gain.
- Split selection.
- Classification metrics.

Ensure the report and presentation use exactly the same verified numbers.

## 16.3 Visual verification

Open and inspect the generated PDF and PowerPoint.

Do not assume they look good just because the files were generated successfully.

Check:

- Text clipping.
- Overlapping elements.
- Broken page layouts.
- Incorrect font sizes.
- Blurry diagrams.
- Misaligned tables.
- Unreadable charts.
- Incorrect slide proportions.
- Excessive whitespace.
- Inconsistent colours.
- Incorrect figure references.
- Missing captions.

Render every PDF page and every PowerPoint slide to images if necessary and visually inspect them.

Fix problems before declaring completion.

## 16.4 Consistency verification

The following must agree:

- Dataset.
- Mathematical calculations.
- Model results.
- Decision Tree.
- Extracted rules.
- Report.
- Presentation.
- Supporting documentation.

Never allow the report to show different metrics from the presentation.

Never describe a conceptual example as a trained-model result.

Never present synthetic data as real historical bank data.

---

# PART 17 — EXECUTION WORKFLOW

Work in the following order.

### PHASE 1: UNDERSTANDING

- Read AGENTS.md.
- Read the entire official case study.
- Examine the existing project directory.
- Understand every university requirement.
- Identify ambiguities.
- Develop a clear project plan.

Present the plan before implementing.

### PHASE 2: DATA AND MODEL

- Select and justify attributes.
- Generate the illustrative datasets.
- Implement preprocessing.
- Implement the Decision Tree.
- Perform manual impurity calculations.
- Extract actual model rules.

### PHASE 3: EXPERIMENTATION

- Test different tree depths.
- Demonstrate overfitting.
- Demonstrate pruning.
- Evaluate the model.
- Generate charts.
- Record actual results.

### PHASE 4: VISUAL ASSETS

Create all diagrams, charts, flowcharts and tables.

Use high-quality vector graphics wherever possible.

Ensure the diagrams communicate actual concepts and model behaviour.

### PHASE 5: REPORT AND PRESENTATION

Create the complete PDF report.

Create the complete 12-slide PowerPoint.

Use a consistent design language.

### PHASE 6: SUPPORTING DOCUMENTATION

Create the educational explanations, code explanations, viva questions and assumptions document.

### PHASE 7: FINAL INSPECTION

Inspect all deliverables visually and technically.

Correct every identifiable problem.

Present a final list of files and a summary of what has been completed.

---

# FINAL INSTRUCTIONS — READ CAREFULLY

I care about the quality of this work.

Do not optimize for producing the maximum number of files as quickly as possible.

Optimize for producing a genuinely excellent academic submission.

I want the following characteristics:

**Technical quality:** The Machine Learning concepts, mathematics, data handling and model reasoning must be correct.

**Educational quality:** Someone with very little prior Machine Learning knowledge should be able to understand the project.

**Visual quality:** The report, diagrams, charts and PowerPoint must look professionally designed.

**Academic quality:** Every assumption, result, recommendation and limitation must be justified.

**Authenticity:** The writing must feel natural, thoughtful and human. Avoid repetitive AI phrasing, generic introductions, unnecessary adjectives and fabricated claims.

**Consistency:** All deliverables must tell the same story using the same data, calculations and results.

One final instruction:

Do not confuse visual complexity with quality.

A simple, beautifully designed, technically accurate diagram is better than a complicated, cluttered one.

A clear explanation is better than unnecessary jargon.

A justified conclusion is better than an impressive-sounding unsupported claim.

The final submission should demonstrate that I understand how Decision Trees work, how they learn from data, how they generate rules, how they can overfit, how they should be evaluated and why their decisions require fairness and human oversight.

Build something that I can confidently submit, present and defend in front of an external examiner.