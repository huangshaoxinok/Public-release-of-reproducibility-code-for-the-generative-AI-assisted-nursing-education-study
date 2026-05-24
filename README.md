# Faculty-audited GenAI checklist simulation: reproducible analysis package

This repository contains the analysis code structure for the manuscript:

**Faculty-audited generative AI-assisted checklist simulation for oxygen therapy competence among undergraduate nursing students: a quasi-experimental study with model-audited learning analytics**

The public package is intentionally data-protective. The observed student-level dataset is not included unless institutional approval for educational data sharing has been obtained. To reproduce all analyses, place the approved de-identified file at:

```text
data/observed_deidentified.csv
```

Then run:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_all.py --input data/observed_deidentified.csv --out outputs
```

## Required data columns

The input CSV must use the column names listed in `data/data_dictionary.csv`. The minimum required columns are:

- `student_id`: de-identified student code
- `group`: `Experimental` or `Control`
- `completion_time_s`
- `pre_theory`
- `post_theory`
- `theory_gain`
- `osce_total`
- `clinical_reasoning`
- `oxygen_safety_humanistic`
- `practice_composite`
- `self_directed_learning`
- `learning_experience`
- `satisfaction`

The pipeline recomputes `theory_gain` from `post_theory - pre_theory` and flags any mismatch greater than the configured tolerance.

## Analysis modules

1. `01_primary_statistics.py` computes descriptive statistics, Welch tests, paired tests, Hedges g, false-discovery-rate adjustment and adjusted linear models.
2. `02_model_audit.py` runs leakage-controlled OSCE learning analytics using pre-specified feature tiers and repeated cross-validation.
3. `03_synthetic_robustness.py` creates labelled group-stratified rank-based Gaussian copula pseudo-cohorts for robustness checks only.
4. `04_make_figures.py` generates publication-ready figures from the analysis outputs.
5. `run_all.py` executes the complete pipeline.

## Data integrity rule

The observed dataset is the only source for primary efficacy analyses. Synthetic pseudo-records are never pooled as additional observed participants, never used to enlarge the primary sample size and never interpreted as external validation.

## AI tool reporting

Before public deposition, complete `metadata/ai_tool_reporting_template.yaml`. The current manuscript source did not provide the exact AI platform/model/version; this field must be completed by the teaching team using the true teaching record rather than inferred retrospectively.
