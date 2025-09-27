"""
Credit Score Dataset Loader

This module handles downloading and loading the credit score classification dataset
from Kaggle using kagglehub.
"""

import kagglehub
import pandas as pd
import numpy as np
import os


def download_dataset():
    """
    Download the credit score classification dataset from Kaggle.

    Returns:
        str: Path to the downloaded dataset directory
    """
    print("=" * 60)
    print("DOWNLOADING CREDIT SCORE DATASET")
    print("=" * 60)

    try:
        path = kagglehub.dataset_download("parisrohan/credit-score-classification")
        print(f"✓ Dataset downloaded successfully!")
        print(f"✓ Location: {path}")
        print(f"✓ Available files: {os.listdir(path)}")
        return path
    except Exception as e:
        print(f"✗ Error downloading dataset: {e}")
        return None


def load_datasets(dataset_path):
    """
    Load training and test datasets from the downloaded path.

    Args:
        dataset_path (str): Path to the dataset directory

    Returns:
        tuple: (train_df, test_df) - Training and test DataFrames
    """
    print("\n" + "=" * 60)
    print("LOADING DATASETS")
    print("=" * 60)

    train_df = None
    test_df = None

    # Load training dataset
    if "train.csv" in os.listdir(dataset_path):
        try:
            train_df = pd.read_csv(
                os.path.join(dataset_path, "train.csv"), low_memory=False
            )
            print(f"✓ Training dataset loaded successfully!")
            print(f"  - Shape: {train_df.shape}")
            print(f"  - Features: {train_df.shape[1]} columns")
            print(f"  - Records: {train_df.shape[0]:,} rows")
        except Exception as e:
            print(f"✗ Error loading training dataset: {e}")

    # Load test dataset
    if "test.csv" in os.listdir(dataset_path):
        try:
            test_df = pd.read_csv(
                os.path.join(dataset_path, "test.csv"), low_memory=False
            )
            print(f"✓ Test dataset loaded successfully!")
            print(f"  - Shape: {test_df.shape}")
            print(f"  - Features: {test_df.shape[1]} columns")
            print(f"  - Records: {test_df.shape[0]:,} rows")
        except Exception as e:
            print(f"✗ Error loading test dataset: {e}")

    return train_df, test_df


def explore_dataset(df, dataset_name="Dataset"):
    """
    Perform basic exploration of the dataset.

    Args:
        df (pd.DataFrame): Dataset to explore
        dataset_name (str): Name of the dataset for display
    """
    print(f"\n" + "=" * 60)
    print(f"{dataset_name.upper()} EXPLORATION")
    print("=" * 60)

    print(f"\n📊 BASIC INFORMATION")
    print(f"   Shape: {df.shape}")
    print(f"   Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

    print(f"\n📋 COLUMN OVERVIEW")
    print(f"   Total columns: {len(df.columns)}")
    print(f"   Numeric columns: {len(df.select_dtypes(include=[np.number]).columns)}")
    print(f"   Text columns: {len(df.select_dtypes(include=['object']).columns)}")

    print(f"\n🔍 FIRST 5 RECORDS")
    print(df.head().to_string(max_cols=5))

    print(f"\n📈 DATA TYPES")
    dtype_counts = df.dtypes.value_counts()
    for dtype, count in dtype_counts.items():
        print(f"   {dtype}: {count} columns")

    print(f"\n❌ MISSING VALUES")
    missing_data = df.isnull().sum()
    missing_data = missing_data[missing_data > 0].sort_values(ascending=False)

    if len(missing_data) > 0:
        print(f"   Columns with missing values: {len(missing_data)}")
        for col, missing_count in missing_data.head(10).items():
            missing_pct = (missing_count / len(df)) * 100
            print(f"   {col}: {missing_count:,} ({missing_pct:.1f}%)")
        if len(missing_data) > 10:
            print(f"   ... and {len(missing_data) - 10} more columns")
    else:
        print("   ✓ No missing values found!")

    # Check for target variable
    if "Credit_Score" in df.columns:
        print(f"\n🎯 TARGET VARIABLE (Credit_Score)")
        target_dist = df["Credit_Score"].value_counts()
        total = len(df)
        for category, count in target_dist.items():
            percentage = (count / total) * 100
            print(f"   {category}: {count:,} ({percentage:.1f}%)")

    print("\n" + "=" * 60)


def load_credit_score_data():
    """
    Main function to download and load the credit score dataset.

    Returns:
        tuple: (train_df, test_df) - Training and test DataFrames
    """
    # Download dataset
    dataset_path = download_dataset()
    if dataset_path is None:
        return None, None

    # Load datasets
    train_df, test_df = load_datasets(dataset_path)

    # Explore training dataset (primary dataset with target variable)
    if train_df is not None:
        explore_dataset(train_df, "Training Dataset")
    elif test_df is not None:
        explore_dataset(test_df, "Test Dataset")
        print("\n⚠️  Note: Using test dataset as no training dataset was found.")
    else:
        print("\n✗ No datasets could be loaded!")
        return None, None

    return train_df, test_df


if __name__ == "__main__":
    # If run directly, load and explore the dataset
    train_df, test_df = load_credit_score_data()
