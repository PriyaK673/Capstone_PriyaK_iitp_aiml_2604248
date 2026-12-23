# Swiggy Care Copilot

## Overview
Synthetic food delivery care ML, ticket classification, RAG, agent, and local API. **This is a development starter, not a complete graded submission.** It has not been trained or tested on the provided generator output.

## Setup
Use Python 3.11 and VS Code. From the VS Code terminal in this folder:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## How to reproduce
**Paste the assignment's exact generator, unchanged, into `src/generate_data.py` first.**

```bash
python src/generate_data.py
python -m scripts.run_pipeline
uvicorn app:app --reload
```

Use `http://127.0.0.1:8000/docs` for API testing. The first sentence-transformer run downloads a free model. Expect CPU training to take time.

## Repository layout
`src/` reusable modules; `scripts/` pipeline; `data/raw/` generated source data; `data/processed/` derivatives; `models/` serialized artifacts; `docs/` reports; `app.py` API.

## Versions used
See pinned `requirements.txt`. Record actual Python and installed package versions locally.

## Results summary
Not measured. Complete all required tests and tables before submission.

## Model card
Educational, synthetic data only. Not approved for real-world refund decisions. High-risk decisions require human oversight.

## Monitoring and retraining
Example triggers to calibrate: refund rate shift of 2 percentage points; mean delay shift of 10 minutes; ticket mix shift of 10 percentage points.

## Versioning
Git tracks code and lightweight reports; DVC is appropriate for large data/model artifacts. Reproducibility requires both data and code versions.

## Responsible AI checklist
Data representativeness: not met (synthetic). Missing data/outliers: implemented, needs audit. Group fairness: not yet evaluated. Cross-validation: implemented, needs verification. Explainability: not yet evaluated. Privacy: synthetic data only. Human oversight: policy proposed. Continuous monitoring: proposed, not implemented.

## Connect GitHub
Create an empty **public** repository called `swiggy-care-copilot` on GitHub. Then in VS Code Terminal:

```bash
git init -b main
git add .
git commit -m "Part A: Initialize project foundation"
git remote add origin https://github.com/YOUR_USERNAME/swiggy-care-copilot.git
git push -u origin main
```

Continue making genuine commits after each task; the rubric requires at least 15 across Parts A-F.
