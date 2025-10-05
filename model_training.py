"""
Credit Score Model Training & Evaluation Module

This module implements multiple classification algorithms for credit scoring,
including model training, evaluation, and comparison using various metrics.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import List, Optional, Tuple, Any

# Scikit-learn imports
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    auc,
)
from sklearn.model_selection import cross_val_score, GridSearchCV
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

import warnings

warnings.filterwarnings("ignore")


class CreditScoreModelTrainer:
    """
    Comprehensive model training and evaluation system for credit scoring.
    """

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.trained_models = {}
        self.evaluation_results = {}
        self.feature_importance = {}

        # Initialize models with default parameters
        self._initialize_models()

    def print_section_header(self, title):
        """Print a formatted section header"""
        print("\n" + "=" * 60)
        print(f" {title}")
        print("=" * 60)

    def print_subsection_header(self, title):
        """Print a formatted subsection header"""
        print(f"\n{'-'*40}")
        print(f" {title}")
        print(f"{'-'*40}")

    def _initialize_models(self):
        """Initialize all models with default parameters"""
        self.models = {
            "Logistic_Regression": LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,
                class_weight="balanced",  # Handle class imbalance
            ),
            "Decision_Tree": DecisionTreeClassifier(
                random_state=self.random_state,
                class_weight="balanced",
                max_depth=10,  # Prevent overfitting
                min_samples_split=100,
                min_samples_leaf=50,
            ),
            "Random_Forest": RandomForestClassifier(
                random_state=self.random_state,
                class_weight="balanced",
                n_estimators=100,
                max_depth=10,
                min_samples_split=100,
                min_samples_leaf=50,
                n_jobs=-1,
            ),
            "XGBoost": xgb.XGBClassifier(
                random_state=self.random_state,
                objective="multi:softprob",  # Multi-class classification
                eval_metric="mlogloss",
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
            ),
        }

    def analyze_class_distribution(self, y_train, y_val):
        """
        Analyze and visualize class distribution in training and validation sets.

        Args:
            y_train: Training target variable
            y_val: Validation target variable
        """
        self.print_section_header("CLASS DISTRIBUTION ANALYSIS")

        # Create class mapping for interpretation
        class_names = {0: "Good", 1: "Poor", 2: "Standard"}

        # Training set distribution
        train_dist = pd.Series(y_train).value_counts().sort_index()
        train_pct = (train_dist / len(y_train) * 100).round(1)

        # Validation set distribution
        val_dist = pd.Series(y_val).value_counts().sort_index()
        val_pct = (val_dist / len(y_val) * 100).round(1)

        print("📊 Class Distribution Analysis:")
        print(f"   Training Set ({len(y_train):,} samples):")
        for class_val, count in train_dist.items():
            if isinstance(class_val, (int, float)):
                idx = int(class_val)
                class_name = class_names[idx]
                percentage = float(train_pct.iloc[idx])
                print(
                    f"     • {class_name}: {int(count):,} samples ({percentage:.1f}%)"
                )

        print(f"\n   Validation Set ({len(y_val):,} samples):")
        for class_val, count in val_dist.items():
            if isinstance(class_val, (int, float)):
                idx = int(class_val)
                class_name = class_names[idx]
                percentage = float(val_pct.iloc[idx])
                print(
                    f"     • {class_name}: {int(count):,} samples ({percentage:.1f}%)"
                )

        # Class imbalance analysis
        imbalance_ratio = train_dist.max() / train_dist.min()
        print(f"\n📈 Class Imbalance Analysis:")
        print(f"   • Imbalance Ratio: {imbalance_ratio:.1f}:1")
        if imbalance_ratio > 3:
            print("   ⚠️  Significant class imbalance detected!")
            print("   • Strategy: Using class_weight='balanced' in models")
            print("   • Alternative: SMOTE oversampling available")
        else:
            print("   ✅ Class distribution is reasonably balanced")

        return train_dist, val_dist

    def train_baseline_models(self, X_train, X_val, y_train, y_val):
        """
        Train all baseline models and evaluate their performance.

        Args:
            X_train: Training features
            X_val: Validation features
            y_train: Training target
            y_val: Validation target
        """
        self.print_section_header("BASELINE MODEL TRAINING")

        for model_name, model in self.models.items():
            self.print_subsection_header(f"Training {model_name}")

            try:
                # Train the model
                print(f"🔄 Training {model_name}...")
                model.fit(X_train, y_train)

                # Make predictions
                y_pred = model.predict(X_val)
                y_pred_proba = model.predict_proba(X_val)

                # Store trained model
                self.trained_models[model_name] = model

                # Evaluate model
                self._evaluate_model(model_name, y_val, y_pred, y_pred_proba)

                # Store feature importance if available
                if hasattr(model, "feature_importances_"):
                    self.feature_importance[model_name] = model.feature_importances_
                elif hasattr(model, "coef_"):
                    # For logistic regression, use absolute coefficient values
                    self.feature_importance[model_name] = np.abs(model.coef_).mean(
                        axis=0
                    )

                print(f"✅ {model_name} training completed successfully!")

            except Exception as e:
                print(f"❌ Error training {model_name}: {str(e)}")
                continue

    def _evaluate_model(self, model_name, y_true, y_pred, y_pred_proba):
        """
        Comprehensive model evaluation with multiple metrics.

        Args:
            model_name: Name of the model
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
        """
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision_macro = precision_score(y_true, y_pred, average="macro")
        recall_macro = recall_score(y_true, y_pred, average="macro")
        f1_macro = f1_score(y_true, y_pred, average="macro")

        # ROC-AUC for multi-class (one-vs-rest)
        try:
            roc_auc = roc_auc_score(
                y_true, y_pred_proba, multi_class="ovr", average="macro"
            )
        except Exception:
            roc_auc = None

        # Store results
        self.evaluation_results[model_name] = {
            "accuracy": accuracy,
            "precision_macro": precision_macro,
            "recall_macro": recall_macro,
            "f1_macro": f1_macro,
            "roc_auc": roc_auc,
            "y_true": y_true,
            "y_pred": y_pred,
            "y_pred_proba": y_pred_proba,
        }

        # Print evaluation results
        print(f"📊 {model_name} Performance Metrics:")
        print(f"   • Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"   • Precision: {precision_macro:.4f}")
        print(f"   • Recall:    {recall_macro:.4f}")
        print(f"   • F1-Score:  {f1_macro:.4f}")
        if roc_auc:
            print(f"   • ROC-AUC:   {roc_auc:.4f}")

    def compare_models(self) -> Optional[Tuple[pd.DataFrame, str]]:
        """
        Compare all trained models and identify the best performer.
        """
        self.print_section_header("MODEL COMPARISON")

        if not self.evaluation_results:
            print("❌ No models have been trained yet!")
            return None

        # Create comparison DataFrame
        comparison_data = []
        for model_name, results in self.evaluation_results.items():
            comparison_data.append(
                {
                    "Model": model_name,
                    "Accuracy": results["accuracy"],
                    "Precision": results["precision_macro"],
                    "Recall": results["recall_macro"],
                    "F1-Score": results["f1_macro"],
                    "ROC-AUC": results["roc_auc"] if results["roc_auc"] else 0,
                }
            )

        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values("F1-Score", ascending=False)

        print("📊 Model Performance Comparison:")
        print("   (Sorted by F1-Score)")
        print("-" * 80)

        for i, (idx, row) in enumerate(comparison_df.iterrows()):
            print(f"   {i+1}. {row['Model']:<20}")
            print(f"      • Accuracy:  {row['Accuracy']:.4f}")
            print(f"      • Precision: {row['Precision']:.4f}")
            print(f"      • Recall:    {row['Recall']:.4f}")
            print(f"      • F1-Score:  {row['F1-Score']:.4f}")
            print(f"      • ROC-AUC:   {row['ROC-AUC']:.4f}")
            print()

        # Identify best model
        best_model = comparison_df.iloc[0]["Model"]
        best_f1 = comparison_df.iloc[0]["F1-Score"]

        print(f"🏆 BEST MODEL: {best_model}")
        print(f"   • Best F1-Score: {best_f1:.4f}")

        return comparison_df, best_model

    def generate_detailed_classification_report(self, model_name):
        """
        Generate detailed classification report for a specific model.

        Args:
            model_name: Name of the model to analyze
        """
        if model_name not in self.evaluation_results:
            print(f"❌ Model {model_name} not found in evaluation results!")
            return

        self.print_section_header(f"DETAILED ANALYSIS: {model_name}")

        results = self.evaluation_results[model_name]
        y_true = results["y_true"]
        y_pred = results["y_pred"]

        # Class names for interpretation
        class_names = ["Good", "Poor", "Standard"]

        # Classification report
        print("📊 Detailed Classification Report:")
        report = classification_report(
            y_true, y_pred, target_names=class_names, digits=4
        )
        print(report)

        # Confusion Matrix
        print("\n📈 Confusion Matrix:")
        cm = confusion_matrix(y_true, y_pred)
        print("     Predicted")
        print("      Good  Poor  Standard")
        for i, actual_class in enumerate(class_names):
            print(f"{actual_class:>8}  {cm[i][0]:4d}  {cm[i][1]:4d}  {cm[i][2]:6d}")

        # Per-class analysis
        print("\n🔍 Per-Class Analysis:")
        report_dict = classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True
        )

        if isinstance(report_dict, dict):
            for class_name in class_names:
                if class_name in report_dict:
                    class_metrics = report_dict[class_name]
                    if isinstance(class_metrics, dict):
                        precision = float(class_metrics.get("precision", 0))
                        recall = float(class_metrics.get("recall", 0))
                        f1_score = float(class_metrics.get("f1-score", 0))
                        support = int(class_metrics.get("support", 0))
                        print(f"   {class_name} Credit Customers:")
                        print(
                            f"     • Precision: {precision:.4f} (Of predicted {class_name}, {precision*100:.1f}% were correct)"
                        )
                        print(
                            f"     • Recall:    {recall:.4f} (Of actual {class_name}, {recall*100:.1f}% were identified)"
                        )
                        print(f"     • F1-Score:  {f1_score:.4f}")
                        print(f"     • Support:   {support} samples")
            print()

    def analyze_feature_importance(self, feature_names, top_n=20):
        """
        Analyze and display feature importance across all models.

        Args:
            feature_names: List of feature names
            top_n: Number of top features to display
        """
        self.print_section_header("FEATURE IMPORTANCE ANALYSIS")

        if not self.feature_importance:
            print("❌ No feature importance data available!")
            return

        for model_name, importance in self.feature_importance.items():
            if importance is not None:
                self.print_subsection_header(f"{model_name} - Top {top_n} Features")

                # Create feature importance DataFrame
                feature_df = pd.DataFrame(
                    {"Feature": feature_names, "Importance": importance}
                ).sort_values("Importance", ascending=False)

                # Display top features
                top_features = feature_df.head(top_n)

                for i, (idx, row) in enumerate(top_features.iterrows()):
                    print(f"   {i+1:2d}. {row['Feature']:<30} {row['Importance']:.6f}")

                print()

    def perform_cross_validation(self, X_train, y_train, cv_folds=5):
        """
        Perform cross-validation for all models to get robust performance estimates.

        Args:
            X_train: Training features
            y_train: Training target
            cv_folds: Number of cross-validation folds
        """
        self.print_section_header(f"{cv_folds}-FOLD CROSS-VALIDATION")

        cv_results = {}

        for model_name, model in self.models.items():
            print(f"🔄 Cross-validating {model_name}...")

            try:
                # Perform cross-validation
                cv_scores = cross_val_score(
                    model, X_train, y_train, cv=cv_folds, scoring="f1_macro", n_jobs=-1
                )

                cv_results[model_name] = {
                    "scores": cv_scores,
                    "mean": cv_scores.mean(),
                    "std": cv_scores.std(),
                }

                print(
                    f"   • Mean F1-Score: {cv_scores.mean():.4f} (±{cv_scores.std()*2:.4f})"
                )
                print(
                    f"   • Individual Folds: {[f'{score:.4f}' for score in cv_scores]}"
                )

            except Exception as e:
                print(f"❌ Error in cross-validation for {model_name}: {str(e)}")
                continue

        # Summary
        print(f"\n📊 Cross-Validation Summary:")
        sorted_results = sorted(
            cv_results.items(), key=lambda x: x[1]["mean"], reverse=True
        )

        for i, (model_name, results) in enumerate(sorted_results, 1):
            print(
                f"   {i}. {model_name:<20} F1: {results['mean']:.4f} (±{results['std']*2:.4f})"
            )

        return cv_results

    def hyperparameter_tuning(self, model_name, X_train, y_train, cv_folds=3):
        """
        Perform hyperparameter tuning for a specific model.

        Args:
            model_name: Name of the model to tune
            X_train: Training features
            y_train: Training target
            cv_folds: Number of cross-validation folds for tuning
        """
        self.print_section_header(f"HYPERPARAMETER TUNING: {model_name}")

        if model_name not in self.models:
            print(f"❌ Model {model_name} not found!")
            return None

        # Define parameter grids for each model
        param_grids = {
            "Random_Forest": {
                "n_estimators": [50, 100, 200],
                "max_depth": [5, 10, 15, None],
                "min_samples_split": [50, 100, 200],
                "min_samples_leaf": [25, 50, 100],
            },
            "XGBoost": {
                "n_estimators": [50, 100, 200],
                "max_depth": [3, 6, 9],
                "learning_rate": [0.01, 0.1, 0.2],
                "subsample": [0.8, 0.9, 1.0],
            },
            "Logistic_Regression": {
                "C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "penalty": ["l1", "l2"],
                "solver": ["liblinear", "saga"],
            },
            "Decision_Tree": {
                "max_depth": [5, 10, 15, 20, None],
                "min_samples_split": [50, 100, 200],
                "min_samples_leaf": [25, 50, 100],
                "criterion": ["gini", "entropy"],
            },
        }

        if model_name not in param_grids:
            print(f"❌ No parameter grid defined for {model_name}")
            return None

        print(f"🔍 Searching optimal parameters for {model_name}...")
        print(f"   • Parameter combinations to test: {len(param_grids[model_name])}")
        print(f"   • Cross-validation folds: {cv_folds}")

        try:
            # Perform grid search
            grid_search = GridSearchCV(
                estimator=self.models[model_name],
                param_grid=param_grids[model_name],
                cv=cv_folds,
                scoring="f1_macro",
                n_jobs=-1,
                verbose=0,
            )

            grid_search.fit(X_train, y_train)

            # Store the best model
            self.trained_models[f"{model_name}_Tuned"] = grid_search.best_estimator_

            print(f"✅ Hyperparameter tuning completed!")
            print(f"   • Best F1-Score: {grid_search.best_score_:.4f}")
            print(f"   • Best Parameters:")
            for param, value in grid_search.best_params_.items():
                print(f"     - {param}: {value}")

            return grid_search.best_estimator_

        except Exception as e:
            print(f"❌ Error during hyperparameter tuning: {str(e)}")
            return None

    def train_with_smote(self, X_train, y_train, model_name="Random_Forest"):
        """
        Train a model using SMOTE for handling class imbalance.

        Args:
            X_train: Training features
            y_train: Training target
            model_name: Name of the model to train with SMOTE
        """
        self.print_section_header(f"TRAINING WITH SMOTE: {model_name}")

        if model_name not in self.models:
            print(f"❌ Model {model_name} not found!")
            return None

        try:
            # Create SMOTE pipeline
            print("🔄 Applying SMOTE oversampling...")

            # Create a copy of the model without class_weight (SMOTE handles balance)
            model = self.models[model_name]
            if hasattr(model, "class_weight"):
                model.set_params(class_weight=None)

            # Create SMOTE pipeline
            smote_pipeline = ImbPipeline(
                [
                    ("smote", SMOTE(random_state=self.random_state)),
                    ("classifier", model),
                ]
            )

            # Fit the pipeline
            print(f"🔄 Training {model_name} with SMOTE...")
            smote_pipeline.fit(X_train, y_train)

            # Store the model
            self.trained_models[f"{model_name}_SMOTE"] = smote_pipeline

            print(f"✅ {model_name} with SMOTE training completed!")

            return smote_pipeline

        except Exception as e:
            print(f"❌ Error training with SMOTE: {str(e)}")
            return None


def train_credit_score_models(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    feature_names: List[str],
) -> Optional[CreditScoreModelTrainer]:
    """
    Main function to train and evaluate all credit scoring models.

    Args:
        X_train: Training features
        X_val: Validation features
        y_train: Training target
        y_val: Validation target
        feature_names: List of feature names

    Returns:
        Trained model trainer instance
    """
    # Initialize model trainer
    trainer = CreditScoreModelTrainer(random_state=42)

    # Analyze class distribution
    trainer.analyze_class_distribution(y_train, y_val)

    # Train baseline models
    trainer.train_baseline_models(X_train, X_val, y_train, y_val)

    # Compare models
    comparison_result = trainer.compare_models()

    # Generate detailed report for best model
    if comparison_result:
        comparison_df, best_model = comparison_result
        trainer.generate_detailed_classification_report(best_model)

    # Analyze feature importance
    trainer.analyze_feature_importance(feature_names)

    # Perform cross-validation
    cv_results = trainer.perform_cross_validation(X_train, y_train)

    print("\n" + "=" * 60)
    print("✅ MODEL TRAINING & EVALUATION COMPLETED!")
    print("=" * 60)

    return trainer


if __name__ == "__main__":
    # Example usage with preprocessed data
    from dataset_loader import load_credit_score_data
    from data_preprocessing import preprocess_credit_data

    print("🚀 CREDIT SCORE MODEL TRAINING")
    print("=" * 60)

    # Load and preprocess data
    train_df, test_df = load_credit_score_data()
    if train_df is not None:
        X_train, X_val, y_train, y_val, X_test, preprocessor = preprocess_credit_data(
            train_df, test_df
        )

        # Get feature names and check all data is available
        if (
            X_train is not None
            and X_val is not None
            and y_train is not None
            and y_val is not None
        ):
            feature_names = X_train.columns.tolist()

            # Train models
            trainer = train_credit_score_models(
                X_train, X_val, y_train, y_val, feature_names
            )
            print(f"\n🎯 Training completed! Best models ready for deployment.")
        else:
            print("❌ Error: No training data available or preprocessing failed")
    else:
        print("❌ No data available for training!")
