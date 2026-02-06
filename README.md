# Aegis - Calibrated Hypothesis Landscape

A system for running thousands of LLM agents against scientific questions, measuring calibration against known facts, and generating calibrated hypotheses for open research questions.

## Overview

Aegis addresses a key challenge in using LLMs for scientific hypothesis generation: **how do you know when to trust model agreement?**

Instead of assuming that "many models agreeing = correct," Aegis:

1. **Validates the methodology first** — runs models against questions with known answers to measure how well agreement predicts correctness
2. **Computes calibration curves** — maps agreement levels to empirically measured accuracy
3. **Applies calibrated confidence** — reports hypotheses for open questions with validated confidence intervals
4. **Analyzes scale effects** — measures whether adding more models actually improves signal

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    CALIBRATED HYPOTHESIS LANDSCAPE              │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Redis Service Registry          Aegis Orchestration            │
│  (vLLM endpoints register)  ───► (discovers healthy endpoints)  │
│                                           │                     │
│                                           ▼                     │
│                                  Job Queue (Redis)              │
│                                           │                     │
│  vLLM Endpoints                           ▼                     │
│  (24+ nodes)  ◄──────────────── Async Workers                   │
│                                           │                     │
│                                           ▼                     │
│                                  SQLite Database                │
│                                           │                     │
│                                           ▼                     │
│                            Analysis Pipeline                    │
│                            (Embed → Cluster → Calibrate)        │
│                                           │                     │
│                                           ▼                     │
│                            Streamlit Dashboard                  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.9+
- Redis server (for service registry and job queue)
- vLLM servers registered in Redis (see [Aurora-Inferencing](https://github.com/brettin/Aurora-Inferencing))

### Installation

```bash
cd Aegis
pip install -r requirements.txt
```

### Configuration

Edit `config.yaml` to set your Redis connection:

```yaml
redis:
  host: "your-redis-host"
  port: 6379
```

### Running an Experiment

1. **Start your vLLM servers** — they will self-register in Redis

2. **Run the experiment**:
```bash
python scripts/run_experiment.py \
    --name "my_first_run" \
    --min-endpoints 5 \
    --max-calibration 100
```

3. **View results**:
```bash
streamlit run dashboard/app.py
```

## Command Line Options

```
python scripts/run_experiment.py --help

Options:
  --name, -n            Name for this experiment run
  --description, -d     Description of the run
  --mcq-path            Path to MCQ JSON file or directory
  --open-questions      Path to open questions JSON file
  --config, -c          Path to config.yaml
  --redis-host          Redis host
  --redis-port          Redis port
  --min-endpoints       Minimum endpoints required (default: 1)
  --endpoint-timeout    Timeout waiting for endpoints (default: 300s)
  --max-calibration     Limit calibration questions
  --max-jobs            Limit total jobs
  --calibration-only    Only run calibration questions
  --open-only           Only run open questions
  --num-workers         Concurrent workers (default: 4)
  --reset-db            Reset database before running
  --skip-analysis       Skip post-processing analysis
```

## Data Format

### Calibration Questions (MCQ)

Expected format in `LD_MCQ/*.json`:

```json
[
  {
    "question": "Question stem...\n\n1) Option A\n2) Option B\n...",
    "answer": "The correct answer is 1) Option A.",
    "text": "Source scientific text...",
    "type": "multiple-choice"
  }
]
```

### Open Questions

Expected format in `data/open_questions.json`:

```json
[
  {
    "question": "What mechanisms explain...",
    "category": "adaptive_response",
    "keywords": ["keyword1", "keyword2"]
  }
]
```

## Reasoning Personas

Each agent is assigned a reasoning persona that shapes its approach:

- **mechanistic** — Focuses on molecular pathways and biochemical mechanisms
- **skeptical** — Demands strong evidence, questions assumptions
- **evolutionary** — Frames responses in terms of adaptation and selection
- **clinical** — Focuses on clinical applications and patient outcomes
- **systems** — Considers network effects and emergent properties
- **conservative** — Prioritizes safety, applies precautionary principle

## Analysis Pipeline

### 1. Embedding
Uses `sentence-transformers/all-MiniLM-L6-v2` to embed hypotheses into dense vectors.

### 2. Clustering
HDBSCAN groups similar hypotheses, identifying consensus zones and minority views.

### 3. Calibration
Computes calibration curves mapping agreement → accuracy using Wilson score intervals.

### 4. Scale Analysis
Measures how calibration quality (R²) changes with sample size.

## Dashboard Pages

### Overview
- Endpoint status
- Job progress
- Response statistics

### Calibration
- Aggregate calibration curve
- Per-model-family calibration curves
- R² metrics

### Hypotheses
- Browse questions
- View hypothesis clusters
- Calibrated confidence intervals
- Model family breakdown per cluster

### Model Analysis
- Accuracy by model family
- Calibration comparison (confidence vs accuracy)
- Overconfidence metrics

### Scale Analysis
- R² vs sample size curves
- Diminishing returns analysis

## Key Metrics

| Metric | Description |
|--------|-------------|
| **Calibration R²** | How well agreement predicts correctness (higher = better) |
| **Agreement %** | Fraction of responses in a hypothesis cluster |
| **Calibrated Confidence** | Confidence adjusted by calibration curve |
| **Overconfidence** | Difference between self-reported confidence and actual accuracy |

## Project Structure

```
aegis/
├── config.yaml              # Configuration
├── requirements.txt         # Dependencies
├── data/
│   └── open_questions.json  # Open research questions
├── db/
│   └── aegis.db            # SQLite database (created at runtime)
├── src/
│   ├── config.py           # Configuration management
│   ├── discovery.py        # Endpoint discovery
│   ├── queue.py            # Redis job queue
│   ├── models.py           # SQLite models
│   ├── mcq_loader.py       # MCQ parsing
│   ├── prompts.py          # Reasoning personas
│   ├── worker.py           # Async vLLM workers
│   └── analysis/
│       ├── embed.py        # Hypothesis embedding
│       ├── cluster.py      # HDBSCAN clustering
│       └── calibrate.py    # Calibration analysis
├── dashboard/
│   └── app.py              # Streamlit dashboard
├── scripts/
│   └── run_experiment.py   # Main orchestration
└── LD_MCQ/                  # Calibration questions (your data)
```

## Example Workflow

```bash
# 1. Start Redis (if not already running)
redis-server

# 2. Start vLLM servers (they register automatically)
# See Aurora-Inferencing for details

# 3. Run a small test experiment
python scripts/run_experiment.py \
    --name "test_run" \
    --max-calibration 50 \
    --max-jobs 200 \
    --min-endpoints 1

# 4. View results
streamlit run dashboard/app.py

# 5. Run a full experiment with all calibration data
python scripts/run_experiment.py \
    --name "full_calibration" \
    --calibration-only \
    --min-endpoints 10

# 6. Run open questions with calibration applied
python scripts/run_experiment.py \
    --name "open_questions" \
    --open-only \
    --min-endpoints 10
```

## Interpreting Results

### Good Calibration (R² > 0.6)
- Agreement is a meaningful signal
- Calibrated confidence intervals are trustworthy
- High-agreement hypotheses likely correct

### Poor Calibration (R² < 0.3)
- Agreement doesn't predict correctness well
- May indicate:
  - Models have similar training data biases
  - Question set is too hard/ambiguous
  - Need more diverse models

### Model Family Biases
- Watch for families that are systematically overconfident
- Diversity across families reduces correlated errors

## Citation

If you use Aegis in your research, please cite:

```bibtex
@software{aegis2024,
  title = {Aegis: Calibrated Hypothesis Landscape},
  author = {Argonne National Laboratory},
  year = {2024},
  url = {https://github.com/brettin/Aegis}
}
```

## License

See LICENSE file for details.
