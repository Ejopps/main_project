import pandas as pd

# Load both datasets
df_original = pd.read_csv("modified_census_data.csv")
#df_augmented = pd.read_csv("adult_census_income_adasyn.csv")
df_augmented = pd.read_csv("smote.csv")

# Compare rows and columns
print("Original Dataset Shape:", df_original.shape)   # (rows, columns)
print("Augmented Dataset Shape:", df_augmented.shape)

print("\n--- Detailed Comparison ---")
print("Rows - Original:", len(df_original))
print("Rows - Augmented:", len(df_augmented))
print("Columns - Original:", len(df_original.columns))
print("Columns - Augmented:", len(df_augmented.columns))

# Optional: check if columns match
print("\nColumns match?", list(df_original.columns) == list(df_augmented.columns))
