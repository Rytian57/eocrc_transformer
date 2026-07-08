# EOCRC Pre-Diagnostic Trajectory Transformer

**Washington University in St. Louis | All of Us Research Program**

> Temporal Evolution of Early Signs and Symptoms of Early-Onset Colorectal Cancer:
> Integrating Epidemiologic and Transformer-Based Analyses

---

## Overview

This repository contains the full analysis pipeline for characterizing
pre-diagnostic symptom trajectories in early-onset colorectal cancer (EOCRC,
diagnosis before age 50) using the NIH All of Us Research Program EHR.

The pipeline consists of two integrated components:

```
┌─────────────────────────────────────────────────────────────────┐
│                 All of Us EHR (condition_occurrence)            │
└───────────────────────────┬─────────────────────────────────────┘
                            │
          ┌─────────────────┴──────────────────┐
          │                                    │
┌─────────▼──────────┐             ┌───────────▼────────────┐
│  EPIDEMIOLOGICAL   │             │  TRANSFORMER           │
│  PIPELINE (R)      │             │  PIPELINE (Python)     │
│                    │             │                        │
│  Matching A        │──log_OR──▶  │  EOCRCTrajTransformer  │
│  Person-level 1:4  │  priors     │  V4 (LLM-integrated)   │
│  Fisher exact OR   │             │                        │
│  6 time bins       │             │  EpiPriorGateV2        │
└────────────────────┘             │  MixedRadixTemporalEnc │
                                   │  SymptomInteraction    │
                                   │  ReverseResidualAttn   │
                                   └────────────────────────┘
```

## Key Architectural Contributions

1. **Hierarchical reverse-attention transformer** — two-level attention
   pooling (token-within-visit → visit-across-time) with reverse residual
   attention to recover subtle prodromal signals

2. **EpiPriorGateV2** — injects both scalar log-OR and LLM-encoded
   clinical evidence vectors from the matched epidemiological analysis
   into the token embedding space via a learnable gate

3. **MixedRadixTemporalEncoding** — encodes days-to-index at four
   simultaneous temporal granularities (log-distance, annual, monthly,
   weekly) calibrated to the multi-scale pre-diagnostic trajectory

4. **SymptomInteractionLayer** — within-visit symptom co-attention
   treating each symptom as an agent that interacts with co-occurring
   symptoms before visit-level pooling

---

## Repository Structure

```
eocrc_transformer/
│
├── README.md
├── requirements.txt
├── setup.py
├── .gitignore
│
├── configs/                    # Experiment configuration files
│   ├── base_config.yaml        # Default hyperparameters
│   ├── informed_config.yaml    # Clinically-informed model config
│   └── baseline_config.yaml    # Baseline (no epi prior) config
│
├── epi/                        # Epidemiological pipeline (R)
│   ├── 01_data_extraction.Rmd  # BigQuery data pull
│   ├── 02_matching_A.Rmd       # Person-level 1:4 matching
│   ├── 03_matching_B.Rmd       # Measurement-level 1:5 matching
│   ├── 04_analysis_AB.Rmd      # Fisher exact test, ORs, trajectories
│   └── utils/
│       └── phecode_helpers.R   # PheWAS mapping utilities
│
├── models/                     # Python model components
│   ├── __init__.py
│   ├── encodings.py            # MixedRadixTemporalEncoding
│   ├── gates.py                # EpiPriorGate, EpiPriorGateV2
│   ├── attention.py            # VisitAttnPool, TemporalAttnPool,
│   │                           # ReverseResidualAttnPool,
│   │                           # SymptomInteractionLayer
│   └── transformer.py          # EOCRCTrajTransformerV4
│
├── data/                       # Data pipeline
│   ├── __init__.py
│   ├── dataset.py              # Sample building, time buckets
│   ├── collate.py              # collate_fn_v3, evidence tensor builder
│   ├── vocab.py                # Vocabulary construction
│   └── epi_priors.py           # Load and align Matching A results
│
├── training/                   # Training and evaluation
│   ├── __init__.py
│   ├── trainer.py              # train_one_model_v4
│   ├── metrics.py              # AUC, PR-AUC, bootstrap CI, DeLong
│   └── comparison.py           # Baseline vs informed comparison
│
├── extraction/                 # Attention extraction and analysis
│   ├── __init__.py
│   ├── stratified.py           # collect_stratified_attention (Q1, Q2)
│   ├── coattention.py          # collect_symptom_coattention (Q3)
│   └── continuous.py           # Continuous temporal curves
│
├── llm/                        # LLM integration
│   ├── __init__.py
│   ├── evidence_encoder.py     # SapBERT clinical evidence embeddings
│   └── annotation.py           # LLM-based result annotation (offline)
│
├── figures/                    # Figure generation
│   ├── __init__.py
│   ├── fig2_discrete.py        # Figure 2A-D (discrete windows)
│   └── fig3_continuous.py      # Figure 3A-D (continuous temporal)
│
├── notebooks/                  # Jupyter notebooks for All of Us
│   ├── 00_session_restore.ipynb
│   ├── 01_data_pipeline.ipynb
│   ├── 02_epi_priors.ipynb
│   ├── 03_train.ipynb
│   ├── 04_extract_attention.ipynb
│   └── 05_figures.ipynb
│
├── results/                    # Output tables (gitignored if patient data)
│   └── .gitkeep
│
├── scripts/                    # Standalone run scripts
│   ├── run_training.py         # python scripts/run_training.py --config
│   └── run_extraction.py       # python scripts/run_extraction.py
│
└── tests/                      # Unit tests
    ├── test_encodings.py
    ├── test_gates.py
    ├── test_attention.py
    └── test_collate.py
```

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/eocrc_transformer.git
cd eocrc_transformer
pip install -e .
```

### 2. Configure

```bash
cp configs/base_config.yaml configs/my_run.yaml
# Edit GCS_BUCKET, dataset, hyperparameters
```

### 3. Run epidemiological pipeline (All of Us R environment)

```r
# In All of Us RStudio
rmarkdown::render("epi/02_matching_A.Rmd")
rmarkdown::render("epi/04_analysis_AB.Rmd")
```

### 4. Train transformer (All of Us Jupyter environment)

```bash
python scripts/run_training.py --config configs/informed_config.yaml
```

### 5. Extract attention outputs

```bash
python scripts/run_extraction.py --model_type informed
```

---

## Model Comparison

The pipeline trains and compares four models:

| Model | Description |
|---|---|
| Baseline | Transformer only, no clinical prior |
| V3 Informed | Transformer + scalar log-OR EpiPriorGate |
| V4 Informed | Transformer + scalar log-OR + LLM evidence EpiPriorGateV2 |
| GPT-4 Zero-shot | Clinical vignette classification (comparison baseline) |

---

## Data Availability

All analyses were conducted within the NIH All of Us Researcher Workbench.
Patient-level data cannot be shared per the All of Us Data Use Agreement.
Aggregated results (Q1/Q2 attention tables, OR estimates) are available
in `results/` subject to All of Us publication review requirements.

---

## Citation

```bibtex
@article{zhang2025eocrc,
  title   = {Temporal Evolution of Early Signs and Symptoms of
             Early-Onset Colorectal Cancer: Integrating Epidemiologic
             and Transformer-Based Analyses},
  author  = {Zhang, Ruiyi and Luo, Chongliang and Nathaniel, Diane and
             Zong, Xiaoyu and Azadnajafabad, Sina and Zhang, Linying and
             Li, Fuhai and Xiong, Chengjie and Fritz, Cassandra D.L. and
             Payne, Philip R.O. and Cao, Yin},
  journal = {TBD},
  year    = {2025}
}
```

---

## Authors

Ruiyi Zhang — Washington University in St. Louis, Division of Public Health Sciences
Yin Cao (PI) — Washington University in St. Louis

---

## License

MIT License — see LICENSE file.
Code is freely available for academic use.
No patient data is included in this repository.
