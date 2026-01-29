# Automated Feature Synthesis for Relational Databases and Evaluation with TabPFN

This repository contains the code and experiments for my bachelor thesis **"Automated Feature Synthesis for Relational Databases and Evaluation with TabPFN"**.

## Project structure

```
.
├── README.md
├── requirements.txt           # Python dependencies
├── bachlorThesis/             # Core package
└── docs/                      # Notes and references
```

## Prerequisites

- Python 3.9+ (Featuretools supports Python 3.9–3.12)
- A virtual environment tool such as `venv`

## Setup

Dependencies are tracked in `requirements.txt` (conda environment files are intentionally omitted).

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows use `.venv\Scripts\activate`

pip install --upgrade pip
pip install -r requirements.txt
```

## Running the pipelines

```bash
python -m bachlorThesis.examples.relbench_small_pipeline  # downloads ~100MB on first run
python -m bachlorThesis.examples.featuretools_model_relbench_pipeline \
  --dataset rel-event \
  --preset small \
  --task user-attendance \
  --model xgboost \
  --max-base-rows 2000 \
  --max-observations 200 \
  --n-estimators 2 \
  --max-depth 1
```

## Troubleshooting

If installation fails, confirm your Python version and try installing Featuretools directly:

```bash
pip install featuretools
```
