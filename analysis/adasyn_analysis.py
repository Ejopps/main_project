import os
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, balanced_accuracy_score, roc_auc_score, confusion_matrix

# -----------------------------
# Step 1: Compare Class Distributions
# -----------------------------
data_path = r"C:\VsCodes\main_project\data"
original_df = pd.read_csv(os.path.join(data_path, "modified_census_data.csv"))
adasyn_df = pd.read_csv(os.path.join(data_path, "adult_census_income_adasyn.csv"))

# Count class distributions
original_counts = Counter(original_df['LABEL'])
adasyn_counts = Counter(adasyn_df['LABEL'])

# Map 0/1 to readable labels
label_map = {0: "<=50K", 1: ">50K"}
original_counts = {label_map[k]: v for k, v in original_counts.items()}
adasyn_counts = {label_map[k]: v for k, v in adasyn_counts.items()}

# Create a DataFrame for plotting
plot_df = pd.DataFrame({
    'Original': original_counts,
    'ADASYN': adasyn_counts
})

# Plot comparison
plot_df.plot(kind='bar', figsize=(8,6))
plt.title("Class Distribution: Original vs ADASYN-Augmented Dataset")
plt.ylabel("Number of Samples")
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# -----------------------------
# Functions for Step 2–6
# -----------------------------
def load_and_preprocess(csv_path):
    df = pd.read_csv(csv_path)
    df = df.drop(columns=['Unnamed: 0','KEY'], errors='ignore')  # drop if exists
    X = pd.get_dummies(df.drop('LABEL', axis=1))
    y = df['LABEL']
    le = LabelEncoder()
    y = le.fit_transform(y)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y, le

def train_and_evaluate(X_train, y_train, X_test, y_test, dataset_name):
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:,1]
    
    # Metrics
    f1 = classification_report(y_test, y_pred, target_names=["<=50K", ">50K"], output_dict=True)['>50K']['f1-score']
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    
    print(f"\n=== {dataset_name} ===")
    print(f"F1 (minority): {f1:.4f}")
    print(f"Balanced Accuracy: {bal_acc:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=["<=50K", ">50K"], yticklabels=["<=50K", ">50K"])
    plt.title(f"Confusion Matrix ({dataset_name})")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.show()
    
    return f1, bal_acc, roc_auc

# -----------------------------
# Main
# -----------------------------
def main():
    # Original dataset
    X_orig, y_orig, le = load_and_preprocess(os.path.join(data_path, "modified_census_data.csv"))
    
    # Split original dataset (70-30)
    X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(
        X_orig, y_orig, test_size=0.3, stratify=y_orig, random_state=42
    )
    
    # Train & evaluate on original
    f1_orig, bal_orig, roc_orig = train_and_evaluate(
        X_train_orig, y_train_orig, X_test_orig, y_test_orig, "Original (Imbalanced)"
    )
    
    # ADASYN dataset
    X_adasyn, y_adasyn, _ = load_and_preprocess(os.path.join(data_path, "adult_census_income_adasyn.csv"))
    
    # Split ADASYN dataset (70-30)
    X_train_ad, X_test_ad, y_train_ad, y_test_ad = train_test_split(
        X_adasyn, y_adasyn, test_size=0.3, stratify=y_adasyn, random_state=42
    )
    
    # Train & evaluate on ADASYN
    f1_ad, bal_ad, roc_ad = train_and_evaluate(
        X_train_ad, y_train_ad, X_test_ad, y_test_ad, "ADASYN (Augmented)"
    )
    
    # Comparison bar charts
    methods = ["Original", "ADASYN"]
    f1_scores = [f1_orig, f1_ad]
    bal_scores = [bal_orig, bal_ad]
    roc_scores = [roc_orig, roc_ad]
    
    plt.figure(figsize=(12,4))
    
    plt.subplot(1,3,1)
    plt.bar(methods, f1_scores, color='skyblue')
    plt.title("F1 Score (Minority)")
    plt.ylim(0,1)
    
    plt.subplot(1,3,2)
    plt.bar(methods, bal_scores, color='lightgreen')
    plt.title("Balanced Accuracy")
    plt.ylim(0,1)
    
    plt.subplot(1,3,3)
    plt.bar(methods, roc_scores, color='salmon')
    plt.title("ROC-AUC")
    plt.ylim(0,1)
    
    plt.tight_layout()
    plt.show()
    
    # Summary table
    summary_df = pd.DataFrame({
        "Method": methods,
        "F1 (Minority)": f1_scores,
        "Balanced Accuracy": bal_scores,
        "ROC-AUC": roc_scores
    })
    print("\n=== Summary Table ===")
    print(summary_df)

if __name__ == "__main__":
    main()
