import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, balanced_accuracy_score, roc_auc_score,
    classification_report, ConfusionMatrixDisplay
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
import os
import pandas as pd

# Base data folder
data_path = r"C:\VsCodes\main_project\data"

# Load datasets
original_df = pd.read_csv(os.path.join(data_path, "modified_census_data.csv"))
smote_df = pd.read_csv(os.path.join(data_path, "smote.csv"))
adasyn_df = pd.read_csv(os.path.join(data_path, "adult_census_income_adasyn.csv"))

# Store in dictionary for easier iteration later
datasets = {
    "Original": original_df,
    "SMOTE": smote_df,
    "ADASYN": adasyn_df
}

# Target column (update if different)
target_col = "LABEL"

# -------------------------------------------------
# 2. Function: Train & Evaluate
# -------------------------------------------------
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

def evaluate_dataset(df, method_name):
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Identify categorical and numeric columns
    categorical_cols = X_train.select_dtypes(include=["object"]).columns
    numeric_cols = X_train.select_dtypes(exclude=["object"]).columns

    # Preprocess: One-Hot Encode categoricals, pass through numerics
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numeric_cols)
        ]
    )

    # Build pipeline: preprocessing + model
    from sklearn.pipeline import Pipeline
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(random_state=42))
    ])

    # Fit model
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if len(model.classes_) == 2 else None

    # Metrics
    results = {
        "Method": method_name,
        "F1": f1_score(y_test, y_pred, average="binary"),
        "Balanced Accuracy": balanced_accuracy_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob) if y_prob is not None else None
    }

    # Print report
    print(f"\n🔹 {method_name} Results")
    print(classification_report(y_test, y_pred))

    # Confusion matrix
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, cmap="Blues")
    plt.title(f"Confusion Matrix - {method_name}")
    plt.show()

    return results


# -------------------------------------------------
# 3. Run Evaluation on All Datasets
# -------------------------------------------------
results = []
for method, df in datasets.items():
    results.append(evaluate_dataset(df, method))

results_df = pd.DataFrame(results)
print("\n=== Summary Table ===")
print(results_df)

# -------------------------------------------------
# 4. Identify Best Performer per Metric
# -------------------------------------------------
best_performers = results_df.set_index("Method").idxmax()
print("\n=== Best Method per Metric ===")
print(best_performers)

# -------------------------------------------------
# 5. Plot Comparison
# -------------------------------------------------
plt.figure(figsize=(10, 6))
results_melted = results_df.melt(id_vars="Method", var_name="Metric", value_name="Score")
sns.barplot(x="Method", y="Score", hue="Metric", data=results_melted, palette="Set2")
plt.title("Comparison: Original vs SMOTE vs ADASYN")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.show()
