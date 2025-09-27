"""
Credit Score Data Preprocessing Module

This module handles all data preprocessing steps for the credit score classification model,
including data cleaning, feature engineering, encoding, and scaling.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings("ignore")


class CreditScorePreprocessor:
    """
    A comprehensive preprocessor for credit score classification data.
    """

    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.imputers = {}
        self.feature_columns = []
        self.target_column = "Credit_Score"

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

    def analyze_data_quality(self, df):
        """
        Analyze data quality issues in the dataset.

        Args:
            df (pd.DataFrame): Input dataframe

        Returns:
            dict: Dictionary containing data quality metrics
        """
        self.print_section_header("DATA QUALITY ANALYSIS")

        quality_report = {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "missing_values": {},
            "data_types": {},
            "duplicates": 0,
            "unique_values": {},
        }

        # Missing values analysis
        self.print_subsection_header("Missing Values Analysis")
        missing_data = df.isnull().sum()
        missing_data = missing_data[missing_data > 0].sort_values(ascending=False)

        if len(missing_data) > 0:
            print(f"📊 Columns with missing values: {len(missing_data)}")
            for col, missing_count in missing_data.items():
                missing_pct = (missing_count / len(df)) * 100
                quality_report["missing_values"][col] = {
                    "count": missing_count,
                    "percentage": missing_pct,
                }
                print(f"   • {col}: {missing_count:,} ({missing_pct:.1f}%)")
        else:
            print("✅ No missing values found!")

        # Data types analysis
        self.print_subsection_header("Data Types Analysis")
        dtype_counts = df.dtypes.value_counts()
        for dtype, count in dtype_counts.items():
            quality_report["data_types"][str(dtype)] = count
            print(f"   • {dtype}: {count} columns")

        # Duplicates analysis
        duplicates = df.duplicated().sum()
        quality_report["duplicates"] = duplicates
        print(f"\n🔄 Duplicate rows: {duplicates}")

        # Unique values analysis for categorical columns
        self.print_subsection_header("Categorical Columns Analysis")
        categorical_cols = df.select_dtypes(include=["object"]).columns
        for col in categorical_cols:
            unique_count = df[col].nunique()
            quality_report["unique_values"][col] = unique_count
            if (
                unique_count <= 20
            ):  # Show unique values for columns with <= 20 unique values
                print(f"   • {col}: {unique_count} unique values")
                if unique_count <= 10:
                    print(f"     Values: {list(df[col].unique())}")
            else:
                print(f"   • {col}: {unique_count} unique values (high cardinality)")

        return quality_report

    def clean_data(self, df):
        """
        Clean the dataset by handling missing values, duplicates, and data type issues.

        Args:
            df (pd.DataFrame): Input dataframe

        Returns:
            pd.DataFrame: Cleaned dataframe
        """
        self.print_section_header("DATA CLEANING")

        df_clean = df.copy()
        initial_shape = df_clean.shape

        # Remove duplicate rows
        duplicates_before = df_clean.duplicated().sum()
        df_clean = df_clean.drop_duplicates()
        duplicates_removed = duplicates_before - df_clean.duplicated().sum()
        print(f"🔄 Removed {duplicates_removed} duplicate rows")

        # Clean specific columns based on domain knowledge

        # 1. Clean Age column (remove non-numeric values)
        if "Age" in df_clean.columns:
            # Convert Age to numeric, handling strings like '_'
            df_clean["Age"] = pd.to_numeric(df_clean["Age"], errors="coerce")
            # Remove unrealistic ages
            df_clean = df_clean[(df_clean["Age"] >= 18) & (df_clean["Age"] <= 100)]
            print(
                "✅ Cleaned Age column (converted to numeric, removed unrealistic values)"
            )

        # 2. Clean Annual_Income column
        if "Annual_Income" in df_clean.columns:
            # Remove '_' and convert to numeric
            df_clean["Annual_Income"] = (
                df_clean["Annual_Income"].astype(str).str.replace("_", "")
            )
            df_clean["Annual_Income"] = pd.to_numeric(
                df_clean["Annual_Income"], errors="coerce"
            )
            print("✅ Cleaned Annual_Income column")

        # 3. Clean Monthly_Balance column
        if "Monthly_Balance" in df_clean.columns:
            df_clean["Monthly_Balance"] = (
                df_clean["Monthly_Balance"].astype(str).str.replace("_", "")
            )
            df_clean["Monthly_Balance"] = pd.to_numeric(
                df_clean["Monthly_Balance"], errors="coerce"
            )
            print("✅ Cleaned Monthly_Balance column")

        # 4. Clean Outstanding_Debt column
        if "Outstanding_Debt" in df_clean.columns:
            df_clean["Outstanding_Debt"] = (
                df_clean["Outstanding_Debt"].astype(str).str.replace("_", "")
            )
            df_clean["Outstanding_Debt"] = pd.to_numeric(
                df_clean["Outstanding_Debt"], errors="coerce"
            )
            print("✅ Cleaned Outstanding_Debt column")

        # 5. Clean Credit_History_Age (extract numeric years)
        if "Credit_History_Age" in df_clean.columns:
            # Extract years from strings like "22 Years and 1 Months"
            df_clean["Credit_History_Age_Years"] = (
                df_clean["Credit_History_Age"]
                .astype(str)
                .str.extract(r"(\d+)")
                .astype(float)
            )
            print("✅ Extracted Credit_History_Age in years")

        # 6. Clean Amount_invested_monthly
        if "Amount_invested_monthly" in df_clean.columns:
            df_clean["Amount_invested_monthly"] = (
                df_clean["Amount_invested_monthly"].astype(str).str.replace("_", "")
            )
            df_clean["Amount_invested_monthly"] = pd.to_numeric(
                df_clean["Amount_invested_monthly"], errors="coerce"
            )
            print("✅ Cleaned Amount_invested_monthly column")

        # 7. Clean Num_of_Delayed_Payment
        if "Num_of_Delayed_Payment" in df_clean.columns:
            df_clean["Num_of_Delayed_Payment"] = (
                df_clean["Num_of_Delayed_Payment"].astype(str).str.replace("_", "")
            )
            df_clean["Num_of_Delayed_Payment"] = pd.to_numeric(
                df_clean["Num_of_Delayed_Payment"], errors="coerce"
            )
            print("✅ Cleaned Num_of_Delayed_Payment column")

        # 8. Clean Changed_Credit_Limit
        if "Changed_Credit_Limit" in df_clean.columns:
            df_clean["Changed_Credit_Limit"] = (
                df_clean["Changed_Credit_Limit"].astype(str).str.replace("_", "")
            )
            df_clean["Changed_Credit_Limit"] = pd.to_numeric(
                df_clean["Changed_Credit_Limit"], errors="coerce"
            )
            print("✅ Cleaned Changed_Credit_Limit column")

        # 9. Clean Num_of_Loan
        if "Num_of_Loan" in df_clean.columns:
            df_clean["Num_of_Loan"] = (
                df_clean["Num_of_Loan"].astype(str).str.replace("_", "")
            )
            df_clean["Num_of_Loan"] = pd.to_numeric(
                df_clean["Num_of_Loan"], errors="coerce"
            )
            print("✅ Cleaned Num_of_Loan column")

        final_shape = df_clean.shape
        print(f"\n📊 Data cleaning summary:")
        print(f"   • Initial shape: {initial_shape}")
        print(f"   • Final shape: {final_shape}")
        print(f"   • Rows removed: {initial_shape[0] - final_shape[0]}")

        return df_clean

    def engineer_features(self, df):
        """
        Create new features from existing ones.

        Args:
            df (pd.DataFrame): Input dataframe

        Returns:
            pd.DataFrame: Dataframe with engineered features
        """
        self.print_section_header("FEATURE ENGINEERING")

        df_features = df.copy()

        # 1. Debt-to-Income Ratio
        if (
            "Outstanding_Debt" in df_features.columns
            and "Annual_Income" in df_features.columns
        ):
            df_features["Debt_to_Income_Ratio"] = (
                df_features["Outstanding_Debt"] / df_features["Annual_Income"]
            )
            df_features["Debt_to_Income_Ratio"] = df_features[
                "Debt_to_Income_Ratio"
            ].fillna(0)
            print("✅ Created Debt_to_Income_Ratio feature")

        # 2. Monthly Income vs EMI Ratio
        if (
            "Monthly_Inhand_Salary" in df_features.columns
            and "Total_EMI_per_month" in df_features.columns
        ):
            df_features["Income_EMI_Ratio"] = (
                df_features["Monthly_Inhand_Salary"]
                / df_features["Total_EMI_per_month"]
            )
            df_features["Income_EMI_Ratio"] = (
                df_features["Income_EMI_Ratio"].replace([np.inf, -np.inf], 0).fillna(0)
            )
            print("✅ Created Income_EMI_Ratio feature")

        # 3. Investment to Income Ratio
        if (
            "Amount_invested_monthly" in df_features.columns
            and "Monthly_Inhand_Salary" in df_features.columns
        ):
            df_features["Investment_Income_Ratio"] = (
                df_features["Amount_invested_monthly"]
                / df_features["Monthly_Inhand_Salary"]
            )
            df_features["Investment_Income_Ratio"] = df_features[
                "Investment_Income_Ratio"
            ].fillna(0)
            print("✅ Created Investment_Income_Ratio feature")

        # 4. Credit Cards per Bank Account
        if (
            "Num_Credit_Card" in df_features.columns
            and "Num_Bank_Accounts" in df_features.columns
        ):
            df_features["Credit_Cards_per_Account"] = (
                df_features["Num_Credit_Card"] / df_features["Num_Bank_Accounts"]
            )
            df_features["Credit_Cards_per_Account"] = (
                df_features["Credit_Cards_per_Account"]
                .replace([np.inf, -np.inf], 0)
                .fillna(0)
            )
            print("✅ Created Credit_Cards_per_Account feature")

        # 5. Age groups
        if "Age" in df_features.columns:
            df_features["Age_Group"] = pd.cut(
                df_features["Age"],
                bins=[0, 25, 35, 45, 55, 100],
                labels=["Young", "Adult", "Middle_Age", "Senior", "Elder"],
            )
            print("✅ Created Age_Group feature")

        # 6. Income categories
        if "Annual_Income" in df_features.columns:
            income_quartiles = df_features["Annual_Income"].quantile([0.25, 0.5, 0.75])
            df_features["Income_Category"] = pd.cut(
                df_features["Annual_Income"],
                bins=[
                    -np.inf,
                    income_quartiles[0.25],
                    income_quartiles[0.5],
                    income_quartiles[0.75],
                    np.inf,
                ],
                labels=["Low", "Medium", "High", "Very_High"],
            )
            print("✅ Created Income_Category feature")

        # 7. Credit Utilization Categories
        if "Credit_Utilization_Ratio" in df_features.columns:
            df_features["Credit_Util_Category"] = pd.cut(
                df_features["Credit_Utilization_Ratio"],
                bins=[-np.inf, 0.3, 0.6, 0.9, np.inf],
                labels=["Low", "Medium", "High", "Very_High"],
            )
            print("✅ Created Credit_Util_Category feature")

        # 8. Payment Behavior Encoding
        if "Payment_Behaviour" in df_features.columns:
            # Create binary features for payment behavior patterns
            payment_patterns = df_features["Payment_Behaviour"].str.split(
                "_", expand=True
            )
            if payment_patterns.shape[1] >= 2:
                df_features["Payment_Spending_Level"] = payment_patterns[
                    0
                ]  # High_spent, Low_spent
                df_features["Payment_Value_Level"] = payment_patterns[
                    2
                ]  # Small_value, Medium_value, Large_value
                print(
                    "✅ Extracted Payment_Spending_Level and Payment_Value_Level features"
                )

        print(f"\n📊 Feature engineering summary:")
        print(f"   • Original features: {len(df.columns)}")
        print(f"   • Total features after engineering: {len(df_features.columns)}")
        print(
            f"   • New features created: {len(df_features.columns) - len(df.columns)}"
        )

        return df_features

    def handle_missing_values(self, df):
        """
        Handle missing values using appropriate imputation strategies.

        Args:
            df (pd.DataFrame): Input dataframe

        Returns:
            pd.DataFrame: Dataframe with missing values handled
        """
        self.print_section_header("MISSING VALUES IMPUTATION")

        df_imputed = df.copy()

        # Separate numeric and categorical columns
        numeric_cols = df_imputed.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df_imputed.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        # Remove target column from imputation if present
        if self.target_column in numeric_cols:
            numeric_cols.remove(self.target_column)
        if self.target_column in categorical_cols:
            categorical_cols.remove(self.target_column)

        # Remove ID columns from imputation
        id_cols = ["ID", "Customer_ID", "SSN", "Name"]
        for col in id_cols:
            if col in numeric_cols:
                numeric_cols.remove(col)
            if col in categorical_cols:
                categorical_cols.remove(col)

        # Impute numeric columns with median
        if numeric_cols:
            numeric_imputer = SimpleImputer(strategy="median")
            df_imputed[numeric_cols] = numeric_imputer.fit_transform(
                df_imputed[numeric_cols]
            )
            self.imputers["numeric"] = numeric_imputer
            print(f"✅ Imputed {len(numeric_cols)} numeric columns with median")

        # Impute categorical columns with mode
        if categorical_cols:
            categorical_imputer = SimpleImputer(strategy="most_frequent")
            df_imputed[categorical_cols] = categorical_imputer.fit_transform(
                df_imputed[categorical_cols]
            )
            self.imputers["categorical"] = categorical_imputer
            print(f"✅ Imputed {len(categorical_cols)} categorical columns with mode")

        # Verify no missing values remain
        remaining_missing = df_imputed.isnull().sum().sum()
        print(f"\n📊 Missing values after imputation: {remaining_missing}")

        return df_imputed

    def encode_categorical_features(self, df):
        """
        Encode categorical features using appropriate encoding techniques.

        Args:
            df (pd.DataFrame): Input dataframe

        Returns:
            pd.DataFrame: Dataframe with encoded categorical features
        """
        self.print_section_header("CATEGORICAL ENCODING")

        df_encoded = df.copy()

        # Get categorical columns (excluding target and ID columns)
        categorical_cols = df_encoded.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        # Remove columns that shouldn't be encoded
        exclude_cols = ["ID", "Customer_ID", "SSN", "Name", self.target_column]
        categorical_cols = [col for col in categorical_cols if col not in exclude_cols]

        # Encode target variable separately if present
        if self.target_column in df_encoded.columns:
            target_encoder = LabelEncoder()
            df_encoded[f"{self.target_column}_encoded"] = target_encoder.fit_transform(
                df_encoded[self.target_column]
            )
            self.label_encoders[self.target_column] = target_encoder
            print(f"✅ Encoded target variable: {self.target_column}")
            # Create mapping manually for display
            unique_classes = target_encoder.classes_
            print(f"   Classes found: {unique_classes}")

        # Encode categorical features
        for col in categorical_cols:
            unique_vals = df_encoded[col].nunique()

            if unique_vals <= 10:  # Use one-hot encoding for low cardinality
                # One-hot encode
                encoded_cols = pd.get_dummies(
                    df_encoded[col], prefix=col, drop_first=True
                )
                df_encoded = pd.concat([df_encoded, encoded_cols], axis=1)
                df_encoded = df_encoded.drop(col, axis=1)
                print(f"✅ One-hot encoded: {col} ({unique_vals} categories)")

            else:  # Use label encoding for high cardinality
                le = LabelEncoder()
                df_encoded[f"{col}_encoded"] = le.fit_transform(
                    df_encoded[col].astype(str)
                )
                self.label_encoders[col] = le
                df_encoded = df_encoded.drop(col, axis=1)
                print(f"✅ Label encoded: {col} ({unique_vals} categories)")

        print(f"\n📊 Encoding summary:")
        print(f"   • Categorical columns processed: {len(categorical_cols)}")
        print(f"   • Final dataset shape: {df_encoded.shape}")

        return df_encoded

    def scale_features(self, df, fit=True):
        """
        Scale numerical features using StandardScaler.

        Args:
            df (pd.DataFrame): Input dataframe
            fit (bool): Whether to fit the scaler or use existing one

        Returns:
            pd.DataFrame: Dataframe with scaled features
        """
        self.print_section_header("FEATURE SCALING")

        df_scaled = df.copy()

        # Get numeric columns (excluding target and ID columns)
        numeric_cols = df_scaled.select_dtypes(include=[np.number]).columns.tolist()

        # Remove columns that shouldn't be scaled
        exclude_cols = ["ID", "Customer_ID", f"{self.target_column}_encoded"]
        numeric_cols = [col for col in numeric_cols if col not in exclude_cols]

        if numeric_cols:
            if fit:
                df_scaled[numeric_cols] = self.scaler.fit_transform(
                    df_scaled[numeric_cols]
                )
                print(f"✅ Fitted and transformed {len(numeric_cols)} numeric features")
            else:
                df_scaled[numeric_cols] = self.scaler.transform(df_scaled[numeric_cols])
                print(
                    f"✅ Transformed {len(numeric_cols)} numeric features using existing scaler"
                )

            # Store feature columns for later use
            self.feature_columns = numeric_cols

        return df_scaled

    def prepare_for_modeling(self, df, test_size=0.2, random_state=42):
        """
        Prepare data for machine learning modeling.

        Args:
            df (pd.DataFrame): Preprocessed dataframe
            test_size (float): Proportion of data for testing
            random_state (int): Random state for reproducibility

        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        self.print_section_header("PREPARING DATA FOR MODELING")

        # Separate features and target
        if f"{self.target_column}_encoded" in df.columns:
            target_col = f"{self.target_column}_encoded"
        else:
            print(
                f"❌ Error: Target column '{self.target_column}' not found in processed data"
            )
            return None, None, None, None

        # Remove non-feature columns
        feature_df = df.copy()
        non_feature_cols = [
            "ID",
            "Customer_ID",
            "SSN",
            "Name",
            self.target_column,
            target_col,
        ]

        # Keep only relevant columns
        X = feature_df.drop(
            [col for col in non_feature_cols if col in feature_df.columns], axis=1
        )
        y = feature_df[target_col]

        print(f"📊 Feature matrix shape: {X.shape}")
        print(f"🎯 Target vector shape: {y.shape}")
        print(f"📝 Number of features: {X.shape[1]}")

        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"\n📊 Data split summary:")
        print(f"   • Training set: {X_train.shape[0]} samples")
        print(f"   • Test set: {X_test.shape[0]} samples")
        print(f"   • Test size: {test_size*100:.1f}%")

        # Print class distribution
        print(f"\n🎯 Target distribution in training set:")
        train_dist = pd.Series(y_train).value_counts().sort_index()
        for class_val, count in train_dist.items():
            percentage = (count / len(y_train)) * 100
            print(f"   • Class {class_val}: {count} ({percentage:.1f}%)")

        return X_train, X_test, y_train, y_test

    def fit_transform(self, df):
        """
        Apply all preprocessing steps to the training data.

        Args:
            df (pd.DataFrame): Raw training dataframe

        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        print("🚀 STARTING COMPREHENSIVE DATA PREPROCESSING")
        print("=" * 60)

        # Step 1: Analyze data quality
        quality_report = self.analyze_data_quality(df)

        # Step 2: Clean data
        df_clean = self.clean_data(df)

        # Step 3: Engineer features
        df_features = self.engineer_features(df_clean)

        # Step 4: Handle missing values
        df_imputed = self.handle_missing_values(df_features)

        # Step 5: Encode categorical features
        df_encoded = self.encode_categorical_features(df_imputed)

        # Step 6: Scale features
        df_scaled = self.scale_features(df_encoded, fit=True)

        # Step 7: Prepare for modeling
        X_train, X_test, y_train, y_test = self.prepare_for_modeling(df_scaled)

        print("\n" + "=" * 60)
        print("✅ PREPROCESSING COMPLETED SUCCESSFULLY!")
        print("=" * 60)

        return X_train, X_test, y_train, y_test

    def transform(self, df):
        """
        Apply preprocessing to new data using fitted transformers.

        Args:
            df (pd.DataFrame): New dataframe to transform

        Returns:
            pd.DataFrame: Transformed dataframe
        """
        print("🔄 APPLYING PREPROCESSING TO NEW DATA")
        print("=" * 60)

        # Apply same preprocessing steps as training
        df_clean = self.clean_data(df)
        df_features = self.engineer_features(df_clean)
        df_imputed = self.handle_missing_values(df_features)
        df_encoded = self.encode_categorical_features(df_imputed)
        df_scaled = self.scale_features(df_encoded, fit=False)

        # Remove non-feature columns
        non_feature_cols = ["ID", "Customer_ID", "SSN", "Name", self.target_column]
        X = df_scaled.drop(
            [col for col in non_feature_cols if col in df_scaled.columns], axis=1
        )

        print("✅ NEW DATA PREPROCESSING COMPLETED!")
        return X


def preprocess_credit_data(train_df, test_df=None):
    """
    Main function to preprocess credit scoring data.

    Args:
        train_df (pd.DataFrame): Training dataframe
        test_df (pd.DataFrame, optional): Test dataframe

    Returns:
        tuple: Preprocessed data ready for modeling
    """
    # Initialize preprocessor
    preprocessor = CreditScorePreprocessor()

    # Preprocess training data
    X_train, X_val, y_train, y_val = preprocessor.fit_transform(train_df)

    # Preprocess test data if provided
    X_test = None
    if test_df is not None:
        print(f"\n{'='*60}")
        print("PREPROCESSING TEST DATA")
        print("=" * 60)
        X_test = preprocessor.transform(test_df)

    return X_train, X_val, y_train, y_val, X_test, preprocessor


if __name__ == "__main__":
    # Example usage
    from dataset_loader import load_credit_score_data

    print("🚀 CREDIT SCORE DATA PREPROCESSING")
    print("=" * 60)

    # Load data
    train_df, test_df = load_credit_score_data()

    if train_df is not None:
        # Preprocess data
        X_train, X_val, y_train, y_val, X_test, preprocessor = preprocess_credit_data(
            train_df, test_df
        )

        print(f"\n📊 FINAL PREPROCESSING SUMMARY:")
        if (
            X_train is not None
            and X_val is not None
            and y_train is not None
            and y_val is not None
        ):
            print(f"   • Training features shape: {X_train.shape}")
            print(f"   • Validation features shape: {X_val.shape}")
            print(f"   • Training target shape: {y_train.shape}")
            print(f"   • Validation target shape: {y_val.shape}")
            if X_test is not None:
                print(f"   • Test features shape: {X_test.shape}")
        else:
            print("   ❌ Preprocessing failed - some outputs are None")

        print(f"\n✅ Data is ready for machine learning modeling!")
    else:
        print("❌ No data available for preprocessing!")
