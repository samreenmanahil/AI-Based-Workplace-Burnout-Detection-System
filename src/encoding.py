import os
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from joblib import dump


# ===========================
# File Paths
# ===========================

X_TRAIN_PATH = os.path.join("outputs", "X_train.csv")
X_TEST_PATH = os.path.join("outputs", "X_test.csv")

ENCODED_TRAIN_PATH = os.path.join("outputs", "X_train_encoded.csv")
ENCODED_TEST_PATH = os.path.join("outputs", "X_test_encoded.csv")

ENCODER_PATH = os.path.join("models", "onehot_encoder.joblib")


def encode_data():

    print("=" * 70)
    print("STARTING ONE-HOT ENCODING")
    print("=" * 70)

    # -----------------------
    # Load datasets
    # -----------------------

    X_train = pd.read_csv(X_TRAIN_PATH)
    X_test = pd.read_csv(X_TEST_PATH)

    print("\nTraining Shape:", X_train.shape)
    print("Testing Shape :", X_test.shape)

    # -----------------------
    # Detect categorical columns
    # -----------------------

    categorical_columns = X_train.select_dtypes(
        include=["object", "string"]
    ).columns.tolist()

    print("\nCategorical Columns:")
    print(categorical_columns)

    # -----------------------
    # Create Encoder
    # -----------------------

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    # -----------------------
    # Fit ONLY on training data
    # -----------------------

    train_encoded = encoder.fit_transform(
        X_train[categorical_columns]
    )

    test_encoded = encoder.transform(
        X_test[categorical_columns]
    )

    # -----------------------
    # Create DataFrames
    # -----------------------

    encoded_column_names = encoder.get_feature_names_out(
        categorical_columns
    )

    train_encoded_df = pd.DataFrame(
        train_encoded,
        columns=encoded_column_names,
        index=X_train.index
    )

    test_encoded_df = pd.DataFrame(
        test_encoded,
        columns=encoded_column_names,
        index=X_test.index
    )

    # -----------------------
    # Drop original categorical columns
    # -----------------------

    X_train = X_train.drop(columns=categorical_columns)

    X_test = X_test.drop(columns=categorical_columns)

    # -----------------------
    # Combine
    # -----------------------

    X_train_final = pd.concat(
        [X_train, train_encoded_df],
        axis=1
    )

    X_test_final = pd.concat(
        [X_test, test_encoded_df],
        axis=1
    )

    print("\nEncoded Training Shape :", X_train_final.shape)
    print("Encoded Testing Shape  :", X_test_final.shape)

    # -----------------------
    # Save outputs
    # -----------------------

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    X_train_final.to_csv(
        ENCODED_TRAIN_PATH,
        index=False
    )

    X_test_final.to_csv(
        ENCODED_TEST_PATH,
        index=False
    )

    dump(
        encoder,
        ENCODER_PATH
    )

    print("\nFiles Saved Successfully")

    print(ENCODED_TRAIN_PATH)
    print(ENCODED_TEST_PATH)
    print(ENCODER_PATH)

    print("=" * 70)

    return X_train_final, X_test_final


if __name__ == "__main__":

    encode_data()