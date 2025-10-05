"""
Minimal Optimization Test with Real Data
"""

import pandas as pd
import numpy as np
from dataset_loader import load_credit_score_data
from data_preprocessing import preprocess_credit_data
from model_optimization import CreditScoreOptimizer
from sklearn.model_selection import train_test_split
import time


def run_minimal_optimization():
    """Run minimal optimization with real data"""

    print("🚀 Minimal Optimization Test with Real Data")
    print("=" * 50)

    # 1. Load and preprocess data
    print("\n1. Loading data...")
    start_time = time.time()
    train_data, test_data = load_credit_score_data()
    load_time = time.time() - start_time
    print(f"   Data loading completed in {load_time:.2f} seconds")

    if train_data is None:
        print("❌ No data loaded")
        return

    print("\n2. Preprocessing data...")
    start_time = time.time()
    X_train, X_val, y_train, y_val, X_test, preprocessor = preprocess_credit_data(
        train_data, test_data
    )
    preprocess_time = time.time() - start_time
    print(f"   Preprocessing completed in {preprocess_time:.2f} seconds")

    # Combine train and validation
    X_full = pd.concat([X_train, X_val], axis=0)
    y_full = pd.concat([y_train, y_val], axis=0)

    # 3. Create small sample for testing
    print("\n3. Creating test sample...")
    sample_size = 5000  # Very small sample for testing
    X_sample, _, y_sample, _ = train_test_split(
        X_full, y_full, train_size=sample_size, random_state=42, stratify=y_full
    )
    print(f"   Sample size: {X_sample.shape}")

    # 4. Test SMOTE
    print("\n4. Testing SMOTE...")
    start_time = time.time()
    optimizer = CreditScoreOptimizer(random_state=42)
    X_balanced, y_balanced = optimizer.balance_dataset(
        X_sample, y_sample, method="smote"
    )
    smote_time = time.time() - start_time
    print(f"   SMOTE completed in {smote_time:.2f} seconds")

    # 5. Test feature selection (simple only)
    print("\n5. Testing simple feature selection...")
    start_time = time.time()
    feature_results = optimizer.advanced_feature_selection(
        X_balanced, y_balanced, methods=["univariate"]  # Only univariate for speed
    )
    fs_time = time.time() - start_time
    print(f"   Feature selection completed in {fs_time:.2f} seconds")

    # 6. Test hyperparameter optimization (minimal)
    print("\n6. Testing hyperparameter optimization...")
    selected_features = feature_results["univariate"][:10]  # Top 10 features only
    X_selected = X_balanced[selected_features]

    start_time = time.time()
    opt_result = optimizer.optimize_hyperparameters(
        X_selected,
        y_balanced,
        model_name="xgboost",
        search_type="randomized",
        n_iter=3,  # Very few iterations
    )
    opt_time = time.time() - start_time
    print(f"   Hyperparameter optimization completed in {opt_time:.2f} seconds")
    print(f"   Best score: {opt_result['best_score']:.4f}")

    # 7. Test evaluation
    print("\n7. Testing model evaluation...")
    X_train_final, X_test_final, y_train_final, y_test_final = train_test_split(
        X_selected, y_balanced, test_size=0.2, random_state=42, stratify=y_balanced
    )

    start_time = time.time()
    eval_results = optimizer.evaluate_optimized_models(
        X_train_final, y_train_final, X_test_final, y_test_final
    )
    eval_time = time.time() - start_time
    print(f"   Evaluation completed in {eval_time:.2f} seconds")

    total_time = (
        load_time + preprocess_time + smote_time + fs_time + opt_time + eval_time
    )
    print(f"\n⏱️ Total time: {total_time:.2f} seconds")

    print("\n📊 Final Results:")
    print(eval_results.to_string(index=False))

    print("\n✅ Minimal optimization completed successfully!")


if __name__ == "__main__":
    run_minimal_optimization()
