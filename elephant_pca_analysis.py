import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold
from sklearn.decomposition import PCA
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
import shap
from lime.lime_tabular import LimeTabularExplainer
import warnings, argparse

warnings.filterwarnings("ignore")

# STEP 1: LOAD DATASET
def load_dataset(path, target=None):
    df = pd.read_csv(path)
    print(f"\n✅ Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")

    # Drop all-null columns
    df = df.dropna(axis=1, how="all")

    # Identify non-numeric columns
    non_numeric = df.select_dtypes(include=["object"]).columns.tolist()
    print(f"Non-numeric columns: {non_numeric[:10]} ...")

    # Handle missing values
    df = df.fillna(method="ffill").fillna(method="bfill")

    # AUTO-DETECT TARGET if not specified or invalid
    if target not in df.columns or df[target].nunique() <= 1:
        print(f"\n⚠️ Target '{target}' invalid. Auto-detecting a suitable target...")
        candidates = [c for c in df.columns if df[c].nunique() > 1 and df[c].nunique() < 20]
        if candidates:
            target = candidates[-1]
        else:
            raise ValueError("No valid categorical/regression target found.")
    print(f"🎯 Using target column: {target}")

    # Encode categorical target if needed
    y = df[target]
    if y.dtype == "object":
        y = LabelEncoder().fit_transform(y)

    # Prepare features
    X = df.drop(columns=[target])
    X = pd.get_dummies(X, drop_first=True)

    print(f"✅ Features shape: {X.shape}, Target unique values: {np.unique(y)}")
    return X, y, target


# STEP 2: CORRELATION HEATMAP (A1)
def plot_correlation_heatmap(X):
    corr = X.corr()
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap (A1)")
    plt.tight_layout()
    plt.savefig("A1_correlation_heatmap.png")
    plt.close()
    print("📊 Saved correlation heatmap → A1_correlation_heatmap.png")


# STEP 3: MODEL EVALUATION (FIXED)
def evaluate_models(X_train, y_train, task_type="classification"):
    if task_type == "classification":
        models = {
            "LogReg": LogisticRegression(max_iter=1000),
            "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        }
    else:
        models = {
            "LinearReg": LinearRegression(),
            "RandomForestReg": RandomForestRegressor(n_estimators=100, random_state=42),
        }

    results = {}

    # Handle small class sizes safely
    if task_type == "classification":
        unique, counts = np.unique(y_train, return_counts=True)
        if np.min(counts) < 5:
            print("⚠️ Some classes have <5 samples. Using KFold(cv=3) instead of StratifiedKFold.")
            cv_idx = KFold(n_splits=3, shuffle=True, random_state=42)
        else:
            cv_idx = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    else:
        cv_idx = KFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        try:
            score = np.mean(cross_val_score(model, X_train, y_train, cv=cv_idx))
            results[name] = score
            print(f"   ✅ {name}: {score:.4f}")
        except Exception as e:
            print(f"   ❌ {name} failed: {e}")
    return results


# STEP 4: PCA EXPERIMENTS (A2 & A3)
def run_pca_experiments(X_train_scaled, y_train, task_type):
    for var in [0.99, 0.95]:
        pca = PCA(var)
        X_pca = pca.fit_transform(X_train_scaled)
        print(f"\n🧮 PCA ({int(var*100)}% variance): {X_pca.shape[1]} components retained")
        evaluate_models(X_pca, y_train, task_type=task_type)


# STEP 5: Sequential Feature Selection (A4)
def sequential_selection(X_train_scaled, y_train, task_type):
    print("\n🔍 Performing Sequential Feature Selection (A4)...")
    base_model = (
        LogisticRegression(max_iter=1000)
        if task_type == "classification"
        else LinearRegression()
    )
    sfs = SequentialFeatureSelector(base_model, n_features_to_select=10, direction="forward")
    sfs.fit(X_train_scaled, y_train)
    X_selected = X_train_scaled[:, sfs.get_support()]
    print(f"✅ Selected {X_selected.shape[1]} best features using SFS.")
    evaluate_models(X_selected, y_train, task_type=task_type)


# STEP 6: Explainability with LIME and SHAP (A5)
def explain_model(X_train_scaled, y_train, feature_names):
    print("\n🤖 Running LIME and SHAP explainability (A5)...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    # SHAP
    explainer = shap.Explainer(model, X_train_scaled)
    shap_values = explainer(X_train_scaled[:100])
    shap.summary_plot(shap_values, features=X_train_scaled[:100], feature_names=feature_names, show=False)
    plt.savefig("A5_shap_summary.png")
    plt.close()

    # LIME
    explainer = LimeTabularExplainer(
        X_train_scaled,
        feature_names=feature_names,
        class_names=["Class 0", "Class 1"],
        verbose=True,
        mode="classification",
    )
    exp = explainer.explain_instance(X_train_scaled[0], model.predict_proba)
    exp.save_to_file("A5_lime_example.html")
    print("✅ Saved SHAP plot (A5_shap_summary.png) and LIME example (A5_lime_example.html).")


# MAIN
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datafile", required=True, help="Path to dataset CSV")
    parser.add_argument("--target", required=False, help="Target column name")
    args = parser.parse_args()

    X, y, target = load_dataset(args.datafile, args.target)
    task_type = "classification" if len(np.unique(y)) <= 20 else "regression"

    plot_correlation_heatmap(X)

    # Split + scale
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    print("\n[A2 & A3] PCA Experiments:")
    run_pca_experiments(X_train_scaled, y_train, task_type)

    sequential_selection(X_train_scaled, y_train, task_type)
    explain_model(X_train_scaled, y_train, X.columns.tolist())

    print("\n🎯 Completed A1–A5 successfully.")
