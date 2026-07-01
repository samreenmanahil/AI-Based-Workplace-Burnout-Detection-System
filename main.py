from src.preprocess import load_dataset, clean_data
from src.balance_data import resize_dataset_to_50k
from src.feature_engineering import add_engineered_features
from src.split_data import split_dataset
from src.encoding import encode_data
from src.smote_balance import apply_smote
from src.random_forest import train_random_forest
from src.xgboost_model import train_xgboost
from src.compare_models import compare_models
from src.shap_analysis import run_shap_analysis


def run_baseline_pipeline():
    print("\n" + "=" * 80)
    print("RUNNING BASELINE MACHINE LEARNING PIPELINE")
    print("=" * 80)

    df = load_dataset()
    df_cleaned = clean_data(df)
    df_50k = resize_dataset_to_50k(df_cleaned)

    split_dataset(df_50k)
    encode_data()
    apply_smote()

    train_random_forest()
    train_xgboost()

    compare_models()
    run_shap_analysis()

    print("\nBASELINE PIPELINE COMPLETED SUCCESSFULLY")


def run_feature_engineering_pipeline():
    print("\n" + "=" * 80)
    print("RUNNING FEATURE ENGINEERING PIPELINE")
    print("=" * 80)

    df = load_dataset()
    df_cleaned = clean_data(df)
    df_50k = resize_dataset_to_50k(df_cleaned)
    df_fe = add_engineered_features(df_50k)

    split_dataset(df_fe)
    encode_data()
    apply_smote()

    train_random_forest()
    train_xgboost()

    compare_models()
    run_shap_analysis()

    print("\nFEATURE ENGINEERING PIPELINE COMPLETED SUCCESSFULLY")


if __name__ == "__main__":

    print("\nChoose which pipeline to run:")
    print("1. Baseline Pipeline")
    print("2. Feature Engineering Pipeline")

    choice = input("\nEnter 1 or 2: ")

    if choice == "1":
        run_baseline_pipeline()

    elif choice == "2":
        run_feature_engineering_pipeline()

    else:
        print("Invalid choice. Please run again and enter 1 or 2.")