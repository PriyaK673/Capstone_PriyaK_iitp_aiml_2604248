# Swiggy Care Copilot evaluation supplement

Copy `scripts/evaluate_remaining.py` into the `scripts/` directory of the starter project, preserving the folder layout.

After saving the **unchanged** assignment generator to `src/generate_data.py`, installing requirements, and successfully running the core pipeline:

```bash
python -m scripts.evaluate_remaining
```

This generates numerical drafts for `docs/eda_findings.md`, `docs/rag_report.md` and `docs/agent_report.md` from real runs. It does **not** automatically satisfy the whole rubric. Review every table, add interpretations, fix failing agent cases, calibrate `MIN_SCORE`, complete model fairness/importance/regularization analysis, API request logs, and model registry. The generator, datasets, trained artifacts and GitHub history are not included here.

Run commands from the project root. The optional `to_markdown()` calls require `tabulate`; install it with `python -m pip install tabulate==0.9.0` and add that pinned package to `requirements.txt`.
