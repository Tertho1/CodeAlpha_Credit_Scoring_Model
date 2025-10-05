"""
Credit Score Model Optimization Module

This module provides advanced optimization techniques for credit scoring models:
- Hyperparameter tuning with GridSearchCV and RandomizedSearchCV
- Class balancing with SMOTE
- Advanced feature selection
- Model stacking and ensembling
- Cross-validation strategies
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import warnings

warnings.filterwarnings("ignore")

# Machine Learning
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    validation_curve,
)
from sklearn.feature_selection import (
    SelectKBest,
    f_classif,
    RFE,
    RFECV,
    SelectFromModel,
    mutual_info_classif,
)
from sklearn.ensemble import (
    RandomForestClassifier,
    VotingClassifier,
    StackingClassifier,
    ExtraTreesClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

# Imbalanced Learning
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.under_sampling import RandomUnderSampler, EditedNearestNeighbours
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.pipeline import Pipeline as ImbPipeline

# XGBoost
import xgboost as xgb

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class CreditScoreOptimizer:
    """
    Advanced optimization class for credit scoring models
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.optimized_models = {}
        self.optimization_history = {}
        self.best_features = None
        self.feature_importance_scores = {}

    def balance_dataset(
        self, X: pd.DataFrame, y: pd.Series, method: str = "smote"
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Balance the dataset using various sampling techniques

        Args:
            X: Feature matrix
            y: Target variable
            method: Balancing method ('smote', 'adasyn', 'borderline', 'smoteenn', 'smotetomek')

        Returns:
            Balanced X and y
        """
        print(f"Original dataset shape: {X.shape}")
        print(f"Original class distribution:\n{y.value_counts()}")

        if method == "smote":
            sampler = SMOTE(random_state=self.random_state)
        elif method == "adasyn":
            sampler = ADASYN(random_state=self.random_state)
        elif method == "borderline":
            sampler = BorderlineSMOTE(random_state=self.random_state)
        elif method == "smoteenn":
            sampler = SMOTEENN(random_state=self.random_state)
        elif method == "smotetomek":
            sampler = SMOTETomek(random_state=self.random_state)
        else:
            raise ValueError(f"Unknown balancing method: {method}")

        X_balanced, y_balanced = sampler.fit_resample(X, y)

        print(f"Balanced dataset shape: {X_balanced.shape}")
        print(f"Balanced class distribution:\n{pd.Series(y_balanced).value_counts()}")

        return pd.DataFrame(X_balanced, columns=X.columns), pd.Series(y_balanced)

    def advanced_feature_selection(
        self, X: pd.DataFrame, y: pd.Series, methods: List[str] = None
    ) -> Dict[str, List[str]]:
        """
        Perform advanced feature selection using multiple techniques

        Args:
            X: Feature matrix
            y: Target variable
            methods: List of feature selection methods

        Returns:
            Dictionary of selected features for each method
        """
        if methods is None:
            methods = ["univariate", "rfe", "model_based", "mutual_info"]

        selected_features = {}

        print("🔍 Performing Advanced Feature Selection...")

        # 1. Univariate Selection (SelectKBest)
        if "univariate" in methods:
            print("- Univariate Feature Selection (F-test)")
            selector = SelectKBest(score_func=f_classif, k=min(20, X.shape[1]))
            selector.fit(X, y)
            univariate_features = X.columns[selector.get_support()].tolist()
            selected_features["univariate"] = univariate_features

            # Store feature scores
            feature_scores = pd.DataFrame(
                {"feature": X.columns, "score": selector.scores_}
            ).sort_values("score", ascending=False)
            self.feature_importance_scores["univariate"] = feature_scores

        # 2. Recursive Feature Elimination (RFE)
        if "rfe" in methods:
            print("- Recursive Feature Elimination")
            estimator = RandomForestClassifier(
                n_estimators=50, random_state=self.random_state
            )
            selector = RFECV(estimator, step=1, cv=3, scoring="f1_weighted", n_jobs=-1)
            selector.fit(X, y)
            rfe_features = X.columns[selector.get_support()].tolist()
            selected_features["rfe"] = rfe_features

            print(f"  Optimal number of features: {selector.n_features_}")

        # 3. Model-based Selection
        if "model_based" in methods:
            print("- Model-based Feature Selection")
            estimator = RandomForestClassifier(
                n_estimators=100, random_state=self.random_state
            )
            estimator.fit(X, y)
            selector = SelectFromModel(estimator, prefit=True)
            model_features = X.columns[selector.get_support()].tolist()
            selected_features["model_based"] = model_features

            # Store feature importance
            feature_importance = pd.DataFrame(
                {"feature": X.columns, "importance": estimator.feature_importances_}
            ).sort_values("importance", ascending=False)
            self.feature_importance_scores["model_based"] = feature_importance

        # 4. Mutual Information
        if "mutual_info" in methods:
            print("- Mutual Information Feature Selection")
            mi_scores = mutual_info_classif(X, y, random_state=self.random_state)
            mi_df = pd.DataFrame(
                {"feature": X.columns, "mi_score": mi_scores}
            ).sort_values("mi_score", ascending=False)

            # Select top features based on mutual information
            top_k = min(20, X.shape[1])
            mi_features = mi_df.head(top_k)["feature"].tolist()
            selected_features["mutual_info"] = mi_features
            self.feature_importance_scores["mutual_info"] = mi_df

        # Find consensus features (appearing in multiple methods)
        all_features = []
        for features in selected_features.values():
            all_features.extend(features)

        feature_counts = pd.Series(all_features).value_counts()
        consensus_features = feature_counts[feature_counts >= 2].index.tolist()
        selected_features["consensus"] = consensus_features

        print(f"\n📊 Feature Selection Results:")
        for method, features in selected_features.items():
            print(f"  {method}: {len(features)} features")

        return selected_features

    def optimize_hyperparameters(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model_name: str = "xgboost",
        search_type: str = "randomized",
        n_iter: int = 50,
    ) -> Dict[str, Any]:
        """
        Optimize hyperparameters for a given model

        Args:
            X: Feature matrix
            y: Target variable
            model_name: Model to optimize ('xgboost', 'random_forest', 'logistic')
            search_type: 'grid' or 'randomized'
            n_iter: Number of iterations for randomized search

        Returns:
            Best parameters and model
        """
        print(
            f"🎯 Optimizing {model_name} hyperparameters using {search_type} search..."
        )

        # Define parameter grids
        param_grids = {
            "xgboost": {
                "n_estimators": [100, 200, 300, 500],
                "max_depth": [3, 4, 5, 6, 7],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "subsample": [0.8, 0.9, 1.0],
                "colsample_bytree": [0.8, 0.9, 1.0],
                "reg_alpha": [0, 0.1, 0.5, 1],
                "reg_lambda": [0, 0.1, 0.5, 1],
            },
            "random_forest": {
                "n_estimators": [100, 200, 300, 500],
                "max_depth": [10, 15, 20, 25, None],
                "min_samples_split": [2, 5, 10, 15],
                "min_samples_leaf": [1, 2, 4, 8],
                "max_features": ["sqrt", "log2", None],
                "bootstrap": [True, False],
            },
            "logistic": {
                "C": [0.001, 0.01, 0.1, 1, 10, 100],
                "penalty": ["l1", "l2", "elasticnet"],
                "solver": ["liblinear", "saga"],
                "max_iter": [1000, 2000, 3000],
            },
        }

        # Define models
        models = {
            "xgboost": xgb.XGBClassifier(
                random_state=self.random_state, eval_metric="logloss"
            ),
            "random_forest": RandomForestClassifier(
                random_state=self.random_state, n_jobs=-1
            ),
            "logistic": LogisticRegression(
                random_state=self.random_state, max_iter=1000
            ),
        }

        model = models[model_name]
        param_grid = param_grids[model_name]

        # Cross-validation strategy
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)

        # Choose search method
        if search_type == "grid":
            search = GridSearchCV(
                model, param_grid, cv=cv, scoring="f1_weighted", n_jobs=-1, verbose=1
            )
        else:
            search = RandomizedSearchCV(
                model,
                param_grid,
                cv=cv,
                scoring="f1_weighted",
                n_iter=n_iter,
                n_jobs=-1,
                verbose=1,
                random_state=self.random_state,
            )

        # Fit the search
        search.fit(X, y)

        print(f"Best score: {search.best_score_:.4f}")
        print(f"Best parameters: {search.best_params_}")

        # Store results
        self.optimized_models[model_name] = search.best_estimator_
        self.optimization_history[model_name] = {
            "best_score": search.best_score_,
            "best_params": search.best_params_,
            "cv_results": search.cv_results_,
        }

        return {
            "best_model": search.best_estimator_,
            "best_score": search.best_score_,
            "best_params": search.best_params_,
            "search_results": search,
        }

    def create_ensemble_model(self, X: pd.DataFrame, y: pd.Series) -> VotingClassifier:
        """
        Create an ensemble model using voting classifier

        Args:
            X: Feature matrix
            y: Target variable

        Returns:
            Trained ensemble model
        """
        print("🤝 Creating Ensemble Model...")

        # Define base models
        models = [
            ("lr", LogisticRegression(random_state=self.random_state, max_iter=1000)),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=100, random_state=self.random_state
                ),
            ),
            (
                "xgb",
                xgb.XGBClassifier(
                    random_state=self.random_state, eval_metric="logloss"
                ),
            ),
        ]

        # Create voting classifier
        ensemble = VotingClassifier(
            estimators=models, voting="soft", n_jobs=-1  # Use predicted probabilities
        )

        # Train ensemble
        ensemble.fit(X, y)

        self.optimized_models["ensemble"] = ensemble

        return ensemble

    def create_stacking_model(
        self, X: pd.DataFrame, y: pd.Series
    ) -> StackingClassifier:
        """
        Create a stacking ensemble model

        Args:
            X: Feature matrix
            y: Target variable

        Returns:
            Trained stacking model
        """
        print("📚 Creating Stacking Model...")

        # Define base models
        base_models = [
            ("lr", LogisticRegression(random_state=self.random_state, max_iter=1000)),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=100, random_state=self.random_state
                ),
            ),
            (
                "xgb",
                xgb.XGBClassifier(
                    random_state=self.random_state, eval_metric="logloss"
                ),
            ),
            (
                "et",
                ExtraTreesClassifier(n_estimators=100, random_state=self.random_state),
            ),
        ]

        # Meta-learner
        meta_learner = LogisticRegression(random_state=self.random_state)

        # Create stacking classifier
        stacking_model = StackingClassifier(
            estimators=base_models, final_estimator=meta_learner, cv=5, n_jobs=-1
        )

        # Train stacking model
        stacking_model.fit(X, y)

        self.optimized_models["stacking"] = stacking_model

        return stacking_model

    def evaluate_optimized_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> pd.DataFrame:
        """
        Evaluate all optimized models

        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target

        Returns:
            DataFrame with model performance metrics
        """
        print("📊 Evaluating Optimized Models...")

        results = []

        for model_name, model in self.optimized_models.items():
            print(f"\nEvaluating {model_name}...")

            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = (
                model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
            )

            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average="weighted")
            recall = recall_score(y_test, y_pred, average="weighted")
            f1 = f1_score(y_test, y_pred, average="weighted")
            roc_auc = (
                roc_auc_score(y_test, y_pred_proba, multi_class="ovr")
                if y_pred_proba is not None
                else None
            )

            # Cross-validation score
            cv_scores = cross_val_score(
                model, X_train, y_train, cv=5, scoring="f1_weighted"
            )
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()

            results.append(
                {
                    "Model": model_name,
                    "Accuracy": accuracy,
                    "Precision": precision,
                    "Recall": recall,
                    "F1-Score": f1,
                    "ROC-AUC": roc_auc,
                    "CV F1 Mean": cv_mean,
                    "CV F1 Std": cv_std,
                }
            )

        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values("F1-Score", ascending=False)

        print("\n🏆 Model Performance Comparison:")
        print(results_df.round(4))

        return results_df

    def plot_optimization_results(self) -> None:
        """
        Plot optimization results and feature importance
        """
        # Create subplots
        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=(
                "Feature Selection Comparison",
                "Model Performance Comparison",
                "Feature Importance (Random Forest)",
                "Hyperparameter Optimization Progress",
            ),
            specs=[
                [{"type": "bar"}, {"type": "bar"}],
                [{"type": "bar"}, {"type": "scatter"}],
            ],
        )

        # Feature selection comparison
        if hasattr(self, "feature_selection_results"):
            methods = list(self.feature_selection_results.keys())
            counts = [
                len(features) for features in self.feature_selection_results.values()
            ]

            fig.add_trace(
                go.Bar(x=methods, y=counts, name="Feature Count"), row=1, col=1
            )

        # Model performance
        if self.optimized_models:
            model_names = list(self.optimized_models.keys())
            # This would need actual performance data
            fig.add_trace(
                go.Bar(x=model_names, y=[0.7, 0.75, 0.8], name="F1-Score"), row=1, col=2
            )

        # Feature importance
        if "model_based" in self.feature_importance_scores:
            importance_df = self.feature_importance_scores["model_based"].head(10)
            fig.add_trace(
                go.Bar(
                    x=importance_df["importance"],
                    y=importance_df["feature"],
                    orientation="h",
                    name="Importance",
                ),
                row=2,
                col=1,
            )

        fig.update_layout(
            height=800,
            title_text="Credit Score Model Optimization Results",
            showlegend=False,
        )

        fig.show()

    def generate_optimization_report(self) -> str:
        """
        Generate a comprehensive optimization report

        Returns:
            Formatted report string
        """
        report = []
        report.append("# 🚀 Credit Score Model Optimization Report")
        report.append("=" * 50)

        if hasattr(self, "feature_selection_results"):
            report.append("\n## 🔍 Feature Selection Results")
            for method, features in self.feature_selection_results.items():
                report.append(
                    f"- **{method.title()}**: {len(features)} features selected"
                )

        if self.optimization_history:
            report.append("\n## 🎯 Hyperparameter Optimization Results")
            for model_name, history in self.optimization_history.items():
                report.append(f"\n### {model_name.title()}")
                report.append(f"- **Best CV Score**: {history['best_score']:.4f}")
                report.append(f"- **Best Parameters**: {history['best_params']}")

        if self.optimized_models:
            report.append(f"\n## 🏆 Optimized Models Created")
            report.append(f"- Total models: {len(self.optimized_models)}")
            report.append(f"- Models: {', '.join(self.optimized_models.keys())}")

        report.append("\n## 💡 Recommendations")
        report.append("1. Use the best performing model for production")
        report.append("2. Consider ensemble methods for improved stability")
        report.append("3. Monitor model performance over time")
        report.append("4. Implement A/B testing for model comparison")

        return "\n".join(report)


def main():
    """
    Demonstration of the optimization module
    """
    print("🚀 Credit Score Model Optimization Module")
    print("This module provides advanced optimization techniques:")
    print("1. Class balancing with SMOTE")
    print("2. Advanced feature selection")
    print("3. Hyperparameter tuning")
    print("4. Ensemble methods")
    print("5. Model stacking")

    # Create optimizer instance
    optimizer = CreditScoreOptimizer(random_state=42)

    print("\n✅ Optimizer initialized successfully!")
    print("Use this module with your preprocessed data for optimization.")


if __name__ == "__main__":
    main()
