"""
Credit Score Model - Main Entry Point

This is the main script for the Credit Score Classification project.
It orchestrates the data loading, preprocessing, model training, and evaluation.
"""

from dataset_loader import load_credit_score_data
from data_preprocessing import preprocess_credit_data
from model_training import train_credit_score_models
import pandas as pd
import numpy as np


def main():
    """
    Main function to execute the credit score classification pipeline.
    """
    print("🚀 CREDIT SCORE CLASSIFICATION MODEL")
    print("=" * 60)
    print("CodeAlpha Internship Project")
    print("=" * 60)

    # Step 1: Load the dataset
    print("\n📥 STEP 1: DATA LOADING")
    train_df, test_df = load_credit_score_data()

    if train_df is None and test_df is None:
        print("❌ Failed to load datasets. Exiting...")
        return

    # Step 2: Data preprocessing
    print("\n🔧 STEP 2: DATA PREPROCESSING")
    print("   🚀 Starting comprehensive data preprocessing...")

    try:
        X_train, X_val, y_train, y_val, X_test, preprocessor = preprocess_credit_data(
            train_df, test_df
        )

        if (
            X_train is not None
            and X_val is not None
            and y_train is not None
            and y_val is not None
        ):
            print("\n✅ DATA PREPROCESSING COMPLETED SUCCESSFULLY!")
            print(
                f"   • Training set: {X_train.shape[0]:,} samples, {X_train.shape[1]} features"
            )
            print(
                f"   • Validation set: {X_val.shape[0]:,} samples, {X_val.shape[1]} features"
            )
            if X_test is not None:
                print(
                    f"   • Test set: {X_test.shape[0]:,} samples, {X_test.shape[1]} features"
                )
        else:
            print("❌ Preprocessing failed to return valid data")
            return

    except Exception as e:
        print(f"❌ Error during preprocessing: {str(e)}")
        return

    # Step 3: Model training and evaluation
    print("\n🤖 STEP 3: MODEL TRAINING & EVALUATION")
    print("   🚀 Training multiple classification algorithms...")

    try:
        # Get feature names for analysis
        feature_names = X_train.columns.tolist()

        # Train and evaluate models
        trainer = train_credit_score_models(
            X_train, X_val, y_train, y_val, feature_names
        )

        print("\n✅ MODEL TRAINING & EVALUATION COMPLETED!")
        print(
            f"   • Models trained: Logistic Regression, Decision Tree, Random Forest, XGBoost"
        )
        print(f"   • Best model identified and evaluated")
        print(f"   • Feature importance analysis completed")

    except Exception as e:
        print(f"❌ Error during model training: {str(e)}")
        trainer = None

    print("\n" + "=" * 60)
    if trainer is not None:
        print("✅ COMPLETE CREDIT SCORING PIPELINE EXECUTED SUCCESSFULLY!")
        print("📋 Pipeline Status:")
        print("   1. ✅ Data loading - COMPLETED")
        print("   2. ✅ Data preprocessing - COMPLETED")
        print("   3. ✅ Model training & evaluation - COMPLETED")
        print("   4. ⏳ Model deployment - READY FOR IMPLEMENTATION")
        print("   5. ⏳ Production monitoring - READY FOR IMPLEMENTATION")
    else:
        print("⚠️  PIPELINE PARTIALLY COMPLETED")
        print("📋 Pipeline Status:")
        print("   1. ✅ Data loading - COMPLETED")
        print("   2. ✅ Data preprocessing - COMPLETED")
        print("   3. ❌ Model training & evaluation - FAILED")
        print("   4. ⏳ Model deployment - PENDING")
        print("   5. ⏳ Production monitoring - PENDING")
    print("=" * 60)


if __name__ == "__main__":
    main()
