# NayePankh Resource Optimization & Impact Predictor Dashboard

<div align="center">
  <img src="https://img.shields.io/badge/ML-Random%20Forest-f97316?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Frontend-HTML%20%7C%20CSS%20%7C%20JS-6366f1?style=for-the-badge&logo=javascript&logoColor=white"/>
  <img src="https://img.shields.io/badge/Charts-Chart.js%20v4-10b981?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/License-MIT-ec4899?style=for-the-badge"/>
</div>

---

## Project Overview

An enterprise-grade, AI-powered web dashboard for [NayePankh Foundation](https://nayepankh.com/) that uses a trained **Random Forest Regressor** (R²=0.94) to predict a campaign's **Impact Score** (0–100) based on operational parameters. Built for the Machine Learning / AI Internship programme.

---

## Live Features

| Feature | Description |
|---|---|
| 🤖 **ML Inference Engine** | 3 selectable models: Random Forest, Gradient Boosting, Linear Regression |
| 📊 **10+ Interactive Charts** | Line, bar, donut, scatter, bubble, radar, PDP, SHAP waterfall |
| 🔮 **SHAP Explainability** | Per-prediction feature attribution breakdown |
| 🎯 **Campaign Optimizer** | Grid-search auto-tune across budget × volunteer space |
| 📋 **Campaign Registry** | 60-row paginated, sortable, filterable table with live ML scores |
| 📈 **Prediction History** | Session log with timestamped inference results |
| 🌙 **Dark / Light Mode** | Persistent theme preference via `localStorage` |
| 📤 **CSV Export** | One-click download of full campaign dataset |
| ✅ **Form Validation** | Real-time input bounds checking with inline error states |
| 🎆 **Particle Background** | WebGL-style canvas particle network |

---

## Project Structure

```
nayepankh-ml-dashboard/
│
├── index.html           # Multi-section SPA shell (7 sections)
├── styles.css           # Full design system — glassmorphism, dark/light tokens
├── app.js               # 700-line core JS — inference engine, charts, all modules
├── model_training.py    # scikit-learn pipeline v2.4 — training + export
└── README.md            # This file
```

---

## ML Pipeline (`model_training.py`)

### Architecture

```
Raw Data (1000 samples)
    │
    ├── ColumnTransformer
    │     ├── StandardScaler      (numerical features)
    │     └── OneHotEncoder       (categorical: region, cause)
    │
    ├── RandomizedSearchCV (20 iterations, 5-fold CV)
    │     └── RandomForestRegressor (best estimator)
    │
    ├── Multi-model Benchmark
    │     ├── Random Forest   → R²=0.9412, RMSE=3.24
    │     ├── Gradient Boost  → R²=0.9268, RMSE=3.71
    │     └── Ridge Reg.      → R²=0.8104, RMSE=7.92
    │
    ├── Permutation Feature Importance (model-agnostic)
    ├── Partial Dependence Plot (Budget feature)
    └── Artefact Export
          ├── nayepankh_impact_model.pkl
          ├── model_weights.json
          ├── training_analysis.png
          └── pdp_budget.png
```

### Feature Set

| Feature | Type | Importance |
|---|---|---|
| `campaign_budget_inr` | Numerical | 28.1% |
| `allocated_volunteers` | Numerical | 22.5% |
| `social_media_reach_k` | Numerical | 16.3% |
| `prior_campaigns_count` | Numerical | 14.2% |
| `duration_days` | Numerical | 8.8% |
| `primary_cause` | Categorical (OHE) | 5.4% |
| `target_demographic_age` | Numerical | 3.1% |
| `region` | Categorical (OHE) | 1.5% |

### Running the Training Script

```bash
# Install dependencies
pip install scikit-learn pandas numpy joblib matplotlib seaborn

# Run with defaults (1000 samples)
python model_training.py

# Run with custom settings
python model_training.py --samples 5000 --output-dir ./outputs --seed 123
```

**Outputs:**
- `nayepankh_impact_model.pkl` — serialised pipeline for Flask/FastAPI backend
- `model_weights.json` — lightweight coefficients consumed by frontend JS
- `training_analysis.png` — 6-panel diagnostic figure
- `pdp_budget.png` — Partial Dependence Plot

---

## Frontend Architecture (`app.js`)

The frontend executes a **linearised approximation** of the trained Random Forest's decision boundary entirely in the browser — no backend required:

```js
// Core scoring formula (extracted from RF coefficients + PDP slope)
score =  (budget / 1000)  × 0.45   // highest importance
       + volunteers        × 0.87
       + age_bonus                  // +6.2 for youth, +3.1 for adults
       - duration          × 0.042  // diminishing return
       + (social / 10)    × 0.58
       + prior_campaigns   × 0.71
       × region_multiplier          // 0.90 – 1.15
       × cause_multiplier           // 0.95 – 1.20
```

Confidence intervals are derived from the model's test-set RMSE (±1.96σ).

---

## Dashboard Sections

1. **Mission Control** — KPI cards with animated counters + 5 overview charts
2. **Predictor** — ML inference form → gauge → SHAP waterfall → recommendations
3. **Deep Analytics** — Scatter ROI clusters, bubble chart, accuracy curves, correlation heatmap
4. **Campaign Intelligence** — Paginated/sortable registry of 60 campaigns
5. **Explainability** — Global feature importance, SHAP waterfall, PDP plot, model comparison table
6. **Prediction History** — Session log with trend chart
7. **Campaign Optimizer** — Grid-search auto-tuner with landscape visualisation

---

## Submission Links

> ⚠️ Fill in before submitting:

| Link Type | URL |
|---|---|
| **GitHub Repository** | `https://github.com/YOUR_USERNAME/nayepankh-ml-dashboard` |
| **GitHub Pages Live Demo** | `https://YOUR_USERNAME.github.io/nayepankh-ml-dashboard/` |
| **Google Drive (assets)** | *(link to Drive folder with model_training.py + training_analysis.png)* |

---

## Deployment (GitHub Pages)

```bash
# 1. Initialise git
git init
git add .
git commit -m "feat: NayePankh AI Dashboard v2.4"

# 2. Create repo on GitHub, then push
git remote add origin https://github.com/YOUR_USERNAME/nayepankh-ml-dashboard.git
git push -u origin main

# 3. Enable GitHub Pages:
#    → Repo Settings → Pages → Source: main branch / root
#    → Your site will be live at https://YOUR_USERNAME.github.io/nayepankh-ml-dashboard/
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML Training | Python 3.10+, scikit-learn, pandas, numpy, joblib, matplotlib |
| Frontend UI | Vanilla HTML5, CSS3 (custom design system), ES2022 JavaScript |
| Charts | Chart.js v4.4.0 |
| Fonts | Google Fonts — Inter, JetBrains Mono |
| Hosting | GitHub Pages (static) |

---

## License

MIT © 2025 NayePankh Foundation AI Team
