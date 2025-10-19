from sklearn.model_selection import train_test_split
from src.data_preprocessing import load_and_preprocess
from src.augmentation import apply_adasyn
from src.model import train_model
from src.evaluate import evaluate_model
import pandas as pd

def main():

    df = pd.read_csv("data/modified_census_data.csv")
    print(df.columns)
    print(df.head())

    # Load & preprocess
    X, y, le = load_and_preprocess("data/modified_census_data.csv")

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Apply ADASYN
    X_res, y_res = apply_adasyn(X_train, y_train)

    X_res_df = pd.DataFrame(X_res, columns=pd.get_dummies(df.drop(['LABEL','Unnamed: 0','KEY'], axis=1)).columns)
    y_res_df = pd.DataFrame(y_res, columns=['LABEL'])

    # Train model
    model = train_model(X_res, y_res)

    # Combine features and target
    balanced_df = pd.concat([X_res_df, y_res_df], axis=1)

    # Save to CSV
    balanced_df.to_csv("data/adult_census_income_adasyn.csv", index=False)

    print("Balanced dataset saved as 'adult_census_income_adasyn.csv'")
    print("Number of samples after ADASYN:", len(balanced_df))

    # Evaluate
    evaluate_model(model, X_test, y_test, target_names=["<=50K", ">50K"])

if __name__ == "__main__":
    main()
