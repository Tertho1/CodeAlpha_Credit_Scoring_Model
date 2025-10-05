"""
Simple test to isolate optimization bottlenecks
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import time


def test_optimization_steps():
    """Test each optimization step individually"""

    print("🧪 Testing Optimization Steps...")

    # Create synthetic data similar to our credit scoring problem
    print("\n1. Creating synthetic data...")
    n_samples = 10000
    n_features = 50
    n_classes = 3

    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, n_classes, n_samples)

    print(f"   Synthetic data shape: {X.shape}")
    print(f"   Target distribution: {np.bincount(y)}")

    # Test SMOTE
    print("\n2. Testing SMOTE...")
    start_time = time.time()
    smote = SMOTE(random_state=42)
    X_balanced, y_balanced = smote.fit_resample(X, y)
    smote_time = time.time() - start_time
    print(f"   SMOTE completed in {smote_time:.2f} seconds")
    print(f"   Balanced data shape: {X_balanced.shape}")

    # Test feature selection
    print("\n3. Testing feature selection...")
    start_time = time.time()
    selector = SelectKBest(score_func=f_classif, k=20)
    X_selected = selector.fit_transform(X_balanced, y_balanced)
    fs_time = time.time() - start_time
    print(f"   Feature selection completed in {fs_time:.2f} seconds")
    print(f"   Selected features shape: {X_selected.shape}")

    # Test model training
    print("\n4. Testing model training...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y_balanced, test_size=0.2, random_state=42
    )

    start_time = time.time()
    rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    train_time = time.time() - start_time
    print(f"   Model training completed in {train_time:.2f} seconds")

    # Test prediction
    print("\n5. Testing prediction...")
    start_time = time.time()
    y_pred = rf.predict(X_test)
    pred_time = time.time() - start_time
    print(f"   Prediction completed in {pred_time:.2f} seconds")

    from sklearn.metrics import accuracy_score, f1_score

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"\n📊 Results:")
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   F1-Score: {f1:.4f}")

    total_time = smote_time + fs_time + train_time + pred_time
    print(f"\n⏱️ Total processing time: {total_time:.2f} seconds")

    print("\n✅ All optimization steps completed successfully!")


if __name__ == "__main__":
    test_optimization_steps()
