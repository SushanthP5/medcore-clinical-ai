# MedCore AI — Large-Scale Explainable Clinical Differential Diagnosis Engine

An end-to-end **Clinical Decision Support System (CDSS)** combining **regularized multiclass gradient boosting (LightGBM)**, **real-time TreeSHAP explainability**, **deterministic red-flag safety triage**, and a **normalized relational SQLite clinical knowledge base**.

Trained on **209,115 clinical records** spanning **634 medical & physical conditions** and **377 anatomical symptoms**, MedCore AI maps patient symptoms by anatomical region to deliver calibrated Top-5 differential diagnoses with transparent feature attribution.

---

## Key Performance Benchmarks

Evaluated on a stratified 15% hold-out test set across **634 distinct classes** (random baseline: `0.15%`):

| Metric | Score | Engineering Notes |
| :--- | :--- | :--- |
| **Test Top-1 Accuracy** | **85.26%** | Exact primary condition match across 634 classes |
| **Test Top-3 Accuracy** | **95.21%** | Differential shortlist accuracy for clinical triage |
| **Test Top-5 Accuracy** | **97.48%** | Broad differential coverage |
| **Test Macro F1-Score** | **0.7989** | Balanced performance across common & rare conditions |

### Engineering Highlights
* **Numerical Stability at Scale:** Mitigated multiclass softmax gradient explosion across 634 classes using L1/L2 leaf regularization (`reg_alpha=1.0`, `reg_lambda=5.0`) and binary histogram binning (`max_bin=15`).
* **Hybrid Relational + ML Architecture:** Preserves an anatomical `Body Part -> Symptom -> Cause` relational schema (`medical_db.sqlite`) alongside empirical symptom-prevalence weights \(P(\text{Symptom} \mid \text{Condition})\).
* **Explainable AI (XAI) & Safety Triage:** Integrates real-time **TreeSHAP** log-odds attribution charts and rule-based red-flag emergency alerts (e.g., acute cardiopulmonary and stroke symptom combinations).

---

## System Architecture

```text
[Clinical Corpus: 209,115 Records | 634 Conditions | 377 Symptoms]
                                 │
                                 ▼
                      etl_massive_scale.py
         ┌───────────────────────┴───────────────────────┐
         ▼                                               ▼
[SQLite: medical_db.sqlite]                 [Binary Feature Matrix]
• 20 Anatomical Body Regions                • uint8 Memory-Optimized
• 377 Mapped Clinical Symptoms                      │
• 634 Disease & Physical Profiles                   ▼
• Empirical Prevalence Graph                train_massive_ai.py
                                            • Regularized LightGBM (634-Class)
                                            • Stratified Validation & Metrics
                                                    │
                                                    ▼
                                            app_production.py
                                            • Streamlit + Plotly Clinical UI
                                            • Top-5 Differential Ranking
                                            • Live TreeSHAP Attribution
                                            • Downloadable Triage Report
```

---

## Quickstart & Local Setup

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com<your-username>/medcore-clinical-ai.git
cd medcore-clinical-ai
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Prepare Data & Build SQLite Knowledge Base
Place the clinical symptom-disease CSV as `massive_clinical_data.csv` in the root directory, then run:
```bash
python etl_massive_scale.py
```

### 3. Train the Regularized LightGBM Engine
```bash
python train_massive_ai.py
```

### 4. Launch the Interactive Web Application
```bash
streamlit run app_production.py
```

---

## Clinical Disclaimer
*MedCore AI is an academic research and clinical decision-support prototype developed for educational and computational modeling purposes only. It is not a certified medical device and must not be used as a substitute for professional medical diagnosis or emergency care.*
# MedCore AI — Large-Scale Explainable Clinical Differential Diagnosis Engine

[![Live App](https://shields.io)](https://medcore-clinical-ai-jzkxmtjtwtqpnvmfu7yttv.streamlit.app/)

**Live Interactive Web App:** [medcore-clinical-ai.streamlit.app](https://medcore-clinical-ai-jzkxmtjtwtqpnvmfu7yttv.streamlit.app/)
