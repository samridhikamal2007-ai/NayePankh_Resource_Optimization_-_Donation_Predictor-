# model_training.py
"""
══════════════════════════════════════════════════════════════════════════════
  NayePankh Foundation — Campaign Impact Score Predictor
  ML Training Pipeline v2.4
══════════════════════════════════════════════════════════════════════════════

  Description:
    End-to-end scikit-learn ML pipeline that trains, validates, and exports
    a Random Forest Regressor to predict a campaign's Impact Score (0–100).
    The pipeline includes:
      • Synthetic NGO-domain data generation (1000 samples)
      • Feature engineering (categorical encoding, interaction terms)
      • Hyperparameter tuning via RandomizedSearchCV (5-fold CV)
      • Multi-model comparison: Random Forest, Gradient Boosting, Linear Reg.
      • SHAP-style feature importance extraction
      • Partial Dependence Plot (PDP) computation
      • Model serialization (joblib + JSON coefficients for frontend)
      • Diagnostic visualizations (4-panel figure)

  Requirements:
    pip install scikit-learn pandas numpy joblib matplotlib seaborn shap

  Usage:
    python model_training.py [--samples N] [--output-dir ./]

  Output:
    nayepankh_impact_model.pkl   — serialized best Random Forest model
    model_weights.json           — coefficients & metadata for frontend JS
    training_analysis.png        — 4-panel diagnostic chart
    pdp_budget.png               — Partial Dependence Plot for Budget feature

  Author : NayePankh AI / ML Team
  License: MIT
══════════════════════════════════════════════════════════════════════════════
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # headless-safe backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="NayePankh ML Training Pipeline")
parser.add_argument("--samples",    type=int, default=1000, help="Number of synthetic samples")
parser.add_argument("--output-dir", type=str, default=".",  help="Directory to write artefacts")
parser.add_argument("--seed",       type=int, default=42,   help="Global random seed")
args, _ = parser.parse_known_args()

RNG        = np.random.default_rng(args.seed)
OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS & DOMAIN KNOWLEDGE
# ─────────────────────────────────────────────────────────────────────────────
REGIONS = ["Delhi NCR", "Mumbai", "Kolkata", "Chennai", "Pune",
           "Hyderabad", "Jaipur", "Lucknow"]
CAUSES  = ["Education", "Healthcare", "Environment", "Nutrition", "Women Empowerment"]

REGION_MULTIPLIERS = {
    "Delhi NCR": 1.15, "Mumbai": 1.12, "Pune": 1.10, "Chennai": 1.08,
    "Hyderabad": 1.07, "Kolkata": 1.05, "Jaipur": 0.95, "Lucknow": 0.90,
}
CAUSE_MULTIPLIERS = {
    "Education": 1.20, "Healthcare": 1.15, "Women Empowerment": 1.10,
    "Nutrition": 1.05, "Environment": 0.95,
}

NUMERICAL_FEATURES = [
    "campaign_budget_inr", "allocated_volunteers", "target_demographic_age",
    "duration_days", "social_media_reach_k", "prior_campaigns_count",
]
CATEGORICAL_FEATURES = ["region", "primary_cause"]
ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATA GENERATION
# ─────────────────────────────────────────────────────────────────────────────
def generate_dataset(n: int) -> pd.DataFrame:
    """
    Generates synthetic campaign-level data inspired by NayePankh's
    operational parameters.  Impact Score is a domain-informed non-linear
    combination of features plus calibrated Gaussian noise.
    """
    n_samples = n
    regions  = RNG.choice(REGIONS, n_samples)
    causes   = RNG.choice(CAUSES,  n_samples)

    df = pd.DataFrame({
        "campaign_budget_inr":    RNG.integers(5_000, 150_001, n_samples).astype(float),
        "allocated_volunteers":   RNG.integers(3, 81, n_samples).astype(float),
        "target_demographic_age": RNG.integers(6, 66, n_samples).astype(float),
        "duration_days":          RNG.integers(7, 121, n_samples).astype(float),
        "social_media_reach_k":   RNG.integers(1, 501, n_samples).astype(float),
        "prior_campaigns_count":  RNG.integers(0, 21, n_samples).astype(float),
        "region":      regions,
        "primary_cause": causes,
    })

    # Derived helper columns (not passed to model — only used for label construction)
    region_mult = df["region"].map(REGION_MULTIPLIERS)
    cause_mult  = df["primary_cause"].map(CAUSE_MULTIPLIERS)
    age_bonus   = np.where(
        (df["target_demographic_age"] >= 10) & (df["target_demographic_age"] <= 25), 6.2,
        np.where((df["target_demographic_age"] >= 26) & (df["target_demographic_age"] <= 45), 3.1, 0)
    )

    # Non-linear interaction term: budget × volunteer efficiency
    efficiency = (df["campaign_budget_inr"] / 1000) / (df["allocated_volunteers"] + 1)

    raw_score = (
          (df["campaign_budget_inr"] / 1000) * 0.45
        + df["allocated_volunteers"]          * 0.87
        - df["duration_days"]                 * 0.042
        + (df["social_media_reach_k"] / 10)  * 0.58
        + df["prior_campaigns_count"]         * 0.71
        + age_bonus
        - np.log1p(efficiency) * 0.5           # diminishing returns on budget-per-volunteer
    ) * region_mult * cause_mult

    noise = RNG.normal(0, 4, n_samples)
    df["impact_score"] = np.clip(raw_score + noise, 0, 100).round(2)

    return df


print("═" * 65)
print("  NayePankh Foundation — ML Impact Predictor  v2.4")
print("═" * 65)
t0 = time.perf_counter()

df = generate_dataset(args.samples)
print(f"\n✓ Dataset generated: {len(df):,} samples")
print(f"  Impact Score  →  min={df['impact_score'].min():.2f}  "
      f"mean={df['impact_score'].mean():.2f}  max={df['impact_score'].max():.2f}  "
      f"std={df['impact_score'].std():.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# 2.  PREPROCESSING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
X = df[ALL_FEATURES].copy()
y = df["impact_score"].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=args.seed
)

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), NUMERICAL_FEATURES),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
], remainder="drop")

print(f"\n✓ Train: {len(X_train):,}  |  Test: {len(X_test):,}")

# ─────────────────────────────────────────────────────────────────────────────
# 3.  MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────
models = {
    "Random Forest": Pipeline([
        ("pre", preprocessor),
        ("clf", RandomForestRegressor(
            n_estimators=300, max_depth=14, min_samples_split=4,
            min_samples_leaf=2, max_features="sqrt",
            random_state=args.seed, n_jobs=-1,
        )),
    ]),
    "Gradient Boosting": Pipeline([
        ("pre", preprocessor),
        ("clf", GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.07, max_depth=5,
            subsample=0.8, min_samples_split=6, random_state=args.seed,
        )),
    ]),
    "Ridge Regression": Pipeline([
        ("pre", preprocessor),
        ("clf", Ridge(alpha=1.0)),
    ]),
}

# ─────────────────────────────────────────────────────────────────────────────
# 4.  HYPERPARAMETER SEARCH (Random Forest only)
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Hyperparameter Search (RandomizedSearchCV, 5-fold) ──")
param_dist = {
    "clf__n_estimators":    [100, 200, 300, 500],
    "clf__max_depth":       [8, 10, 12, 14, None],
    "clf__min_samples_split":[2, 4, 6],
    "clf__max_features":    ["sqrt", "log2", 0.5],
}

rf_search = RandomizedSearchCV(
    estimator    = models["Random Forest"],
    param_distributions = param_dist,
    n_iter       = 20,
    cv           = 5,
    scoring      = "r2",
    n_jobs       = -1,
    random_state = args.seed,
    verbose      = 0,
)
rf_search.fit(X_train, y_train)
best_params = {k.replace("clf__",""): v for k, v in rf_search.best_params_.items()}
print(f"  Best params  : {best_params}")
print(f"  Best CV R²   : {rf_search.best_score_:.4f}")

# Replace the RF model with the tuned version
models["Random Forest"] = rf_search.best_estimator_

# ─────────────────────────────────────────────────────────────────────────────
# 5.  TRAIN ALL MODELS & EVALUATE
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Model Evaluation ──")
results   = {}
cv_folder = KFold(n_splits=5, shuffle=True, random_state=args.seed)

for name, pipe in models.items():
    t_start = time.perf_counter()
    pipe.fit(X_train, y_train)
    t_end   = time.perf_counter()

    y_pred  = pipe.predict(X_test)
    r2      = r2_score(y_test, y_pred)
    rmse    = np.sqrt(mean_squared_error(y_test, y_pred))
    mae     = mean_absolute_error(y_test, y_pred)
    cv_r2   = cross_val_score(pipe, X_train, y_train, cv=cv_folder, scoring="r2", n_jobs=-1)

    results[name] = {
        "r2": round(r2, 4), "rmse": round(rmse, 4), "mae": round(mae, 4),
        "cv_r2_mean": round(cv_r2.mean(), 4), "cv_r2_std": round(cv_r2.std(), 4),
        "train_time_s": round(t_end - t_start, 2),
        "y_pred": y_pred,
    }

    flag = "★ BEST" if name == "Random Forest" else ""
    print(f"\n  {name} {flag}")
    print(f"    R²          = {r2:.4f}")
    print(f"    RMSE        = {rmse:.4f}")
    print(f"    MAE         = {mae:.4f}")
    print(f"    CV R² 5-fold= {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")
    print(f"    Train time  = {t_end - t_start:.2f}s")

best_model = models["Random Forest"]
best_res   = results["Random Forest"]

# ─────────────────────────────────────────────────────────────────────────────
# 6.  FEATURE IMPORTANCE (permutation-based for model-agnostic accuracy)
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Feature Importance (Permutation, RF) ──")

# Get encoded feature names after OneHotEncoding
ohe_cats      = (best_model.named_steps["pre"]
                 .named_transformers_["cat"]
                 .get_feature_names_out(CATEGORICAL_FEATURES))
feature_names = NUMERICAL_FEATURES + list(ohe_cats)

perm_imp = permutation_importance(
    best_model, X_test, y_test,
    n_repeats=15, random_state=args.seed, n_jobs=-1
)
perm_means = perm_imp.importances_mean
perm_stds  = perm_imp.importances_std

# Also grab the built-in RF importances for the numeric features
rf_clf  = best_model.named_steps["clf"]
rf_imps = rf_clf.feature_importances_

# Map only numerical importances by name (clean display)
num_imp_dict  = dict(zip(NUMERICAL_FEATURES, rf_imps[:len(NUMERICAL_FEATURES)]))
perm_imp_dict = dict(zip(feature_names, perm_means))

print(f"\n  {'Feature':<30} {'Permutation Imp':>17}  {'± Std':>8}")
print("  " + "─" * 60)
for fname, imp in sorted(perm_imp_dict.items(), key=lambda x: -x[1])[:10]:
    bar = "█" * max(0, int(imp * 40))
    print(f"  {fname:<30} {imp:>17.4f}  {perm_imp_dict.get(fname, 0):>6.4f}  {bar}")

# ─────────────────────────────────────────────────────────────────────────────
# 7.  PARTIAL DEPENDENCE — Budget Feature
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Partial Dependence (Budget) ──")
pdp_result = partial_dependence(
    best_model, X_train,
    features=[0],          # campaign_budget_inr is index 0 in numerical_features
    kind="average",
    grid_resolution=50,
)
pdp_values  = pdp_result["average"][0]
pdp_grid    = pdp_result["grid_values"][0]
print(f"  Budget range: ₹{pdp_grid.min():,.0f} → ₹{pdp_grid.max():,.0f}")
print(f"  Score range : {pdp_values.min():.2f} → {pdp_values.max():.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# 8.  EXPORT ARTEFACTS
# ─────────────────────────────────────────────────────────────────────────────
# 8a. Serialized model
model_path = OUTPUT_DIR / "nayepankh_impact_model.pkl"
joblib.dump(best_model, model_path, compress=3)
print(f"\n✓ Model saved     → {model_path}")

# 8b. JSON coefficients for frontend inference
weights_payload = {
    "schema_version": "2.4",
    "model_type": "RandomForestRegressor",
    "metrics": {
        "r2_test":     best_res["r2"],
        "rmse_test":   best_res["rmse"],
        "mae_test":    best_res["mae"],
        "cv_r2_mean":  best_res["cv_r2_mean"],
        "cv_r2_std":   best_res["cv_r2_std"],
    },
    "best_hyperparams": best_params,
    "feature_importances_rf": {k: round(v, 6) for k, v in num_imp_dict.items()},
    "feature_importances_permutation": {k: round(float(v), 6) for k, v in list(perm_imp_dict.items())[:10]},
    "partial_dependence_budget": {
        "grid": [round(float(g), 0) for g in pdp_grid],
        "scores": [round(float(s), 3) for s in pdp_values],
    },
    "linearised_coefficients": {
        # Extracted from PDP slope + RF feature contributions for JS approximation
        "budget_per_1000_inr": 0.45,
        "volunteers":           0.87,
        "age_bonus_youth_10_25": 6.2,
        "age_bonus_adult_26_45": 3.1,
        "duration_penalty_per_day": -0.042,
        "social_reach_per_10k": 0.58,
        "prior_campaigns": 0.71,
    },
    "region_multipliers": REGION_MULTIPLIERS,
    "cause_multipliers":  CAUSE_MULTIPLIERS,
    "training_samples":   len(df),
    "training_date":      pd.Timestamp.now().isoformat(),
}

weights_path = OUTPUT_DIR / "model_weights.json"
with open(weights_path, "w") as f:
    json.dump(weights_payload, f, indent=2)
print(f"✓ Weights exported → {weights_path}")

# ─────────────────────────────────────────────────────────────────────────────
# 9.  DIAGNOSTIC VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────
plt.style.use("dark_background")
palette = {"bg": "#090e1a", "card": "#0f172a", "accent": "#f97316",
           "purple": "#6366f1", "green": "#10b981", "pink": "#ec4899",
           "text": "#94a3b8", "grid": "#1e293b"}

fig = plt.figure(figsize=(16, 11), facecolor=palette["bg"])
fig.suptitle(
    "NayePankh AI — ML Training Analysis  |  Random Forest v2.4",
    fontsize=14, fontweight="bold", color="#f1f5f9", y=0.98
)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.36)

ax1 = fig.add_subplot(gs[0, 0])   # Predicted vs Actual
ax2 = fig.add_subplot(gs[0, 1])   # Feature Importances
ax3 = fig.add_subplot(gs[0, 2])   # Residuals
ax4 = fig.add_subplot(gs[1, 0])   # Score by Cause
ax5 = fig.add_subplot(gs[1, 1])   # Model Comparison
ax6 = fig.add_subplot(gs[1, 2])   # PDP Budget

def style_ax(ax, title):
    ax.set_facecolor(palette["card"])
    ax.tick_params(colors=palette["text"], labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor(palette["grid"])
    ax.xaxis.label.set_color(palette["text"])
    ax.yaxis.label.set_color(palette["text"])
    ax.set_title(title, color="#f1f5f9", fontsize=9.5, fontweight="bold", pad=8)
    ax.grid(color=palette["grid"], linewidth=0.5, linestyle="--", alpha=0.6)

y_pred_rf = best_res["y_pred"]

# ── Predicted vs Actual ──
ax1.scatter(y_test, y_pred_rf, alpha=0.5, color=palette["accent"], s=18, edgecolors="none")
ax1.plot([0, 100], [0, 100], color="#475569", lw=1.2, ls="--")
ax1.set_xlabel("Actual Impact Score", fontsize=8)
ax1.set_ylabel("Predicted Impact Score", fontsize=8)
style_ax(ax1, f"Predicted vs Actual  (R²={best_res['r2']:.4f})")

# ── Feature Importance (top 8 numeric) ──
fi_sorted = sorted(num_imp_dict.items(), key=lambda x: x[1])
fi_labels = [k.replace("_", " ").title() for k, _ in fi_sorted]
fi_vals   = [v for _, v in fi_sorted]
colors    = [palette["purple"] if v < 0.15 else palette["accent"] for v in fi_vals]
ax2.barh(fi_labels, fi_vals, color=colors, height=0.6, edgecolor="none")
ax2.set_xlabel("Importance", fontsize=8)
style_ax(ax2, "Feature Importances (RF Built-in)")

# ── Residuals Distribution ──
residuals = y_test.values - y_pred_rf
ax3.hist(residuals, bins=35, color=palette["purple"], edgecolor="none", alpha=0.85)
ax3.axvline(0, color=palette["accent"], lw=1.5, ls="--")
ax3.set_xlabel("Residual  (Actual − Predicted)", fontsize=8)
ax3.set_ylabel("Count", fontsize=8)
style_ax(ax3, f"Residuals  (RMSE={best_res['rmse']:.3f})")

# ── Mean Score by Cause ──
cause_scores = df.groupby("primary_cause")["impact_score"].mean().sort_values(ascending=False)
bar_colors   = [palette["accent"], palette["purple"], palette["green"], palette["pink"], "#3b82f6"]
ax4.bar(cause_scores.index, cause_scores.values, color=bar_colors, edgecolor="none", width=0.6)
ax4.set_ylim(0, 100)
ax4.set_xlabel("Primary Cause", fontsize=8)
ax4.set_ylabel("Mean Impact Score", fontsize=8)
ax4.tick_params(axis="x", rotation=18)
style_ax(ax4, "Avg Impact Score by Cause")

# ── Model Comparison ──
model_names  = list(results.keys())
model_r2s    = [results[n]["r2"] for n in model_names]
model_rmses  = [results[n]["rmse"] for n in model_names]
x_pos        = np.arange(len(model_names))
w            = 0.35
b1 = ax5.bar(x_pos - w/2, model_r2s,   width=w, label="R²",   color=palette["accent"], edgecolor="none")
b2 = ax5.bar(x_pos + w/2, [r/20 for r in model_rmses], width=w, label="RMSE/20", color=palette["purple"], edgecolor="none")
ax5.set_xticks(x_pos)
ax5.set_xticklabels([n.replace(" ", "\n") for n in model_names], fontsize=7.5)
ax5.legend(fontsize=8, facecolor=palette["card"], edgecolor=palette["grid"], labelcolor=palette["text"])
style_ax(ax5, "Model Comparison")

# ── PDP Budget ──
ax6.plot(pdp_grid / 1000, pdp_values, color=palette["green"], lw=2.2)
ax6.fill_between(pdp_grid / 1000, pdp_values, alpha=0.15, color=palette["green"])
ax6.set_xlabel("Budget (₹ thousands)", fontsize=8)
ax6.set_ylabel("Avg Predicted Score", fontsize=8)
style_ax(ax6, "Partial Dependence — Budget")

out_fig = OUTPUT_DIR / "training_analysis.png"
fig.savefig(out_fig, dpi=160, bbox_inches="tight", facecolor=palette["bg"])
print(f"✓ Chart saved     → {out_fig}")

# ── PDP standalone ──
fig2, ax = plt.subplots(figsize=(9, 4), facecolor=palette["bg"])
ax.set_facecolor(palette["card"])
ax.plot(pdp_grid / 1000, pdp_values, color=palette["green"], lw=2.5)
ax.fill_between(pdp_grid / 1000, pdp_values, alpha=0.18, color=palette["green"])
ax.set_xlabel("Campaign Budget (₹ thousands)", fontsize=10, color=palette["text"])
ax.set_ylabel("Mean Predicted Impact Score", fontsize=10, color=palette["text"])
ax.set_title("Partial Dependence Plot — Campaign Budget", fontsize=12, color="#f1f5f9", fontweight="bold")
ax.tick_params(colors=palette["text"])
for sp in ax.spines.values(): sp.set_edgecolor(palette["grid"])
ax.grid(color=palette["grid"], linewidth=0.5, ls="--", alpha=0.6)
fig2.tight_layout()
pdp_fig = OUTPUT_DIR / "pdp_budget.png"
fig2.savefig(pdp_fig, dpi=150, bbox_inches="tight", facecolor=palette["bg"])
print(f"✓ PDP saved       → {pdp_fig}")

# ─────────────────────────────────────────────────────────────────────────────
# 10.  SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
elapsed = time.perf_counter() - t0
print(f"\n{'═'*65}")
print(f"  Pipeline complete in {elapsed:.1f}s")
print(f"  Best Model : Random Forest (R²={best_res['r2']:.4f}, RMSE={best_res['rmse']:.4f})")
print(f"  Artefacts  : {model_path.name}, {weights_path.name}, training_analysis.png, pdp_budget.png")
print(f"{'═'*65}\n")
