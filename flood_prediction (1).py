# ============================================================
#   FLOOD PREDICTION — AIML PROJECT
#   Dataset : flood.csv  (50,000 rows, 20 features)
#   Target  : FloodProbability (continuous 0.0 – 1.0)
#   Task    : Regression
#   AutoML  : LazyPredict (replaces PyCaret)
# ============================================================

# ── STEP 1: Import Libraries ──────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
import warnings
warnings.filterwarnings("ignore")

print("=" * 65)
print("       FLOOD PREDICTION — AIML PROJECT")
print("       Dataset: flood.csv | AutoML: LazyPredict")
print("=" * 65)


# ── STEP 2: Load Dataset ──────────────────────────────────────
df = pd.read_csv("flood.csv")
print(f"\n[1] Dataset loaded!")
print(f"    Rows    : {df.shape[0]}")
print(f"    Columns : {df.shape[1]}")
print(f"    Nulls   : {df.isnull().sum().sum()}")

FEATURES = [col for col in df.columns if col != "FloodProbability"]
TARGET   = "FloodProbability"
X = df[FEATURES]
y = df[TARGET]


# ── STEP 3: Train / Test Split & Scaling ─────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\n[2] Train: {len(X_train)} | Test: {len(X_test)}")


# ╔══════════════════════════════════════════════════════════╗
# ║            LAZYPREDICT AUTOML SECTION                   ║
# ╚══════════════════════════════════════════════════════════╝

print("\n" + "=" * 65)
print("[3] Running LazyPredict AutoML...")
print("    (Trains 40+ models automatically — takes 1-3 mins)")
print("=" * 65)

try:
    from lazypredict.Supervised import LazyRegressor

    # ── LazyPredict: auto-train all regression models ─────────
    lazy = LazyRegressor(
        verbose        = 0,      # suppress per-model logs
        ignore_warnings= True,   # hide sklearn warnings
        custom_metric  = None,   # use default metrics
    )

    # LazyPredict fits ALL sklearn regressors automatically
    lazy_models, lazy_predictions = lazy.fit(
        X_train_sc, X_test_sc, y_train, y_test
    )

    print("\n    LazyPredict Results (Top 10 Models by R² Score):")
    print("-" * 65)
    top10 = lazy_models.sort_values("R-Squared", ascending=False).head(10)
    print(top10[["R-Squared", "RMSE", "Time Taken"]].round(4).to_string())
    print("-" * 65)

    # ── Save LazyPredict comparison chart ────────────────────
    plt.figure(figsize=(10, 6))
    top10_plot = top10.head(10)
    colors = plt.cm.Blues_r(np.linspace(0.3, 0.85, len(top10_plot)))
    bars = plt.barh(
        top10_plot.index[::-1],
        top10_plot["R-Squared"][::-1],
        color=colors, edgecolor="white"
    )
    for bar, val in zip(bars, top10_plot["R-Squared"][::-1]):
        plt.text(
            val - 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", ha="right",
            color="white", fontsize=8, fontweight="bold"
        )
    plt.xlabel("R² Score")
    plt.title("LazyPredict: Top 10 Regression Models by R²", fontsize=13)
    plt.xlim(0, 1.05)
    plt.grid(axis="x", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig("lazypredict_comparison.png", dpi=120)
    plt.close()
    print("\n    Chart saved → 'lazypredict_comparison.png'")

    # ── RMSE comparison chart ─────────────────────────────────
    plt.figure(figsize=(10, 6))
    colors2 = plt.cm.Oranges(np.linspace(0.4, 0.85, len(top10_plot)))
    bars2 = plt.barh(
        top10_plot.index[::-1],
        top10_plot["RMSE"][::-1],
        color=colors2, edgecolor="white"
    )
    for bar, val in zip(bars2, top10_plot["RMSE"][::-1]):
        plt.text(
            val + 0.0002,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", fontsize=8
        )
    plt.xlabel("RMSE (lower is better)")
    plt.title("LazyPredict: Top 10 Models by RMSE", fontsize=13)
    plt.grid(axis="x", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig("lazypredict_rmse.png", dpi=120)
    plt.close()
    print("    RMSE chart saved → 'lazypredict_rmse.png'")

    # ── Best model name from LazyPredict ─────────────────────
    best_lazy_name = lazy_models["R-Squared"].idxmax()
    best_lazy_r2   = lazy_models["R-Squared"].max()
    print(f"\n    Best LazyPredict Model : {best_lazy_name}")
    print(f"    Best R² Score          : {best_lazy_r2:.4f}")

    LAZY_OK = True

except ImportError:
    print("""
    LazyPredict is NOT installed yet!

    Install it by running this command in your terminal:

        pip install lazypredict

    Then run this script again.
    """)
    LAZY_OK = False


# ── STEP 4: Traditional ML Models ────────────────────────────
print("\n" + "=" * 65)
print("[4] Training traditional ML models...")
print("=" * 65)

models = {
    "Linear Regression" : LinearRegression(),
    "Ridge Regression"  : Ridge(alpha=1.0),
    "Random Forest"     : RandomForestRegressor(
                              n_estimators=100, max_depth=10,
                              random_state=42, n_jobs=-1),
    "Gradient Boosting" : GradientBoostingRegressor(
                              n_estimators=100, max_depth=5,
                              learning_rate=0.1, random_state=42),
}

results = {}
for name, model in models.items():
    if "Regression" in name:
        model.fit(X_train_sc, y_train)
        preds = model.predict(X_test_sc)
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

    mae  = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    r2   = r2_score(y_test, preds)
    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2, "preds": preds}
    print(f"    {name:<25} MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")

best_name  = max(results, key=lambda k: results[k]["R2"])
best_model = models[best_name]
print(f"\n    Best traditional model: {best_name} (R²={results[best_name]['R2']:.4f})")


# ── STEP 5: Model Comparison Chart (Traditional) ─────────────
metric_df = pd.DataFrame({
    name: {"R2": v["R2"], "RMSE": v["RMSE"], "MAE": v["MAE"]}
    for name, v in results.items()
}).T

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
bar_colors = ["#2E5FA3", "#27A060", "#E07B2A", "#C0392B"]

for ax, metric in zip(axes, ["R2", "RMSE", "MAE"]):
    bars = ax.bar(metric_df.index, metric_df[metric],
                  color=bar_colors, edgecolor="white", width=0.5)
    ax.set_title(metric, fontsize=12)
    ax.set_xticklabels(metric_df.index, rotation=18, ha="right", fontsize=9)
    for bar, val in zip(bars, metric_df[metric]):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.001,
                f"{val:.4f}", ha="center", fontsize=8)

plt.suptitle("Traditional Model Comparison", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=120)
plt.close()
print("\n[4] Traditional model comparison chart saved → 'model_comparison.png'")


# ── STEP 6: Feature Importance ───────────────────────────────
rf_model    = models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_,
                        index=FEATURES).sort_values(ascending=True)

plt.figure(figsize=(9, 7))
importances.plot(kind="barh", color="steelblue", edgecolor="white")
plt.title("Feature Importance — Random Forest", fontsize=13)
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120)
plt.close()
print("[5] Feature importance chart saved → 'feature_importance.png'")
print("\n    Top 5 features:")
print(importances[::-1].head(5).round(4).to_string())


# ── STEP 7: Save Best Traditional Model ──────────────────────
with open("model.pkl", "wb") as f:
    pickle.dump({
        "model"     : best_model,
        "scaler"    : scaler,
        "model_name": best_name,
        "features"  : FEATURES,
        "col_means" : df[FEATURES].mean().to_dict(),
    }, f)
print(f"\n[6] Model saved → 'model.pkl'  ({best_name})")


# ── STEP 8: User Input Prediction ────────────────────────────
def get_user_input():
    """Take all 20 feature values from the user via keyboard."""
    print("\n" + "=" * 65)
    print("          FLOOD PROBABILITY PREDICTOR")
    print("   Enter values from 1 to 10 for each factor.")
    print("   (1 = Very Low / Good,   10 = Very High / Bad)")
    print("=" * 65)

    feature_info = {
        "MonsoonIntensity"               : "Monsoon Intensity (heavy rainfall)",
        "TopographyDrainage"             : "Topography / Drainage (low land = high risk)",
        "RiverManagement"                : "River Management (poor = high risk)",
        "Deforestation"                  : "Deforestation level",
        "Urbanization"                   : "Urbanization level",
        "ClimateChange"                  : "Climate Change impact",
        "DamsQuality"                    : "Dams Quality (poor = high risk)",
        "Siltation"                      : "Siltation (river blockage)",
        "AgriculturalPractices"          : "Agricultural Practices (poor = high risk)",
        "Encroachments"                  : "Encroachments on flood plains",
        "IneffectiveDisasterPreparedness": "Ineffective Disaster Preparedness",
        "DrainageSystems"                : "Drainage Systems (poor = high risk)",
        "CoastalVulnerability"           : "Coastal Vulnerability",
        "Landslides"                     : "Landslide risk",
        "Watersheds"                     : "Watershed degradation",
        "DeterioratingInfrastructure"    : "Deteriorating Infrastructure",
        "PopulationScore"                : "Population density score",
        "WetlandLoss"                    : "Wetland Loss",
        "InadequatePlanning"             : "Inadequate Urban Planning",
        "PoliticalFactors"               : "Political / Policy Factors",
    }

    user_values = {}
    print()
    for i, (feature, description) in enumerate(feature_info.items(), 1):
        while True:
            try:
                val = float(input(f"  [{i:02d}/20] {description}: "))
                if 1 <= val <= 10:
                    user_values[feature] = val
                    break
                else:
                    print("         ⚠ Please enter a value between 1 and 10.")
            except ValueError:
                print("         ⚠ Invalid input. Please enter a number.")
    return user_values


def predict_from_input(user_values):
    """Predict flood probability from user input."""
    with open("model.pkl", "rb") as f:
        saved = pickle.load(f)

    model      = saved["model"]
    scaler_obj = saved["scaler"]
    features   = saved["features"]
    model_name = saved["model_name"]

    inp = pd.DataFrame([user_values])[features]
    if "Regression" in model_name:
        prob = model.predict(scaler_obj.transform(inp))[0]
    else:
        prob = model.predict(inp)[0]
    prob = float(np.clip(prob, 0, 1))

    if prob >= 0.60:
        risk, color = "HIGH RISK",   "\033[91m"
    elif prob >= 0.45:
        risk, color = "MEDIUM RISK", "\033[93m"
    else:
        risk, color = "LOW RISK",    "\033[92m"
    reset = "\033[0m"

    print("\n" + "=" * 65)
    print("                 PREDICTION RESULT")
    print("=" * 65)
    print(f"  Model             : {model_name}")
    print(f"  Flood Probability : {prob:.4f}  ({prob*100:.1f}%)")
    print(f"  Risk Level        : {color}{risk}{reset}")
    print("=" * 65)

    # Bar chart of inputs
    plt.figure(figsize=(10, 6))
    vals = [user_values[f] for f in features]
    bar_colors = ["tomato" if v >= 7 else "orange" if v >= 4 else "steelblue"
                  for v in vals]
    plt.barh(features, vals, color=bar_colors, edgecolor="white")
    plt.xlabel("Score (1–10)")
    plt.title(f"Your Input Factors\nFlood Probability: {prob*100:.1f}% — {risk}",
              fontsize=11)
    plt.xlim(0, 10)
    for i, v in enumerate(vals):
        plt.text(v + 0.1, i, str(int(v)), va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig("user_prediction_chart.png", dpi=120)
    plt.show()
    print("  Chart saved → 'user_prediction_chart.png'")
    return prob


# ── STEP 9: Main Loop ─────────────────────────────────────────
while True:
    user_values = get_user_input()
    predict_from_input(user_values)
    print("\n  Do you want to predict again?")
    again = input("  Enter 'yes' to continue or 'no' to exit: ").strip().lower()
    if again != "yes":
        print("\n  Thank you! Goodbye.")
        break