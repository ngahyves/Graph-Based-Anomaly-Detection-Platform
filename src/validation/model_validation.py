"""
src/models/model_validation.py
Description: Configuration-driven Model Risk Validation Framework.
Features are explicitly loaded from the 'model_features' section of config.yaml.
"""

import os
import joblib
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.ensemble import IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.utils import resample
from scipy.stats import spearmanr
import mlflow

from config.logging import get_logger

logger = get_logger(__name__)


class ModelValidator:

    def __init__(self, config_path: str = "config/config.yaml", model_path: str = "src/models/isolation_forest_production.pkl"):
        # 1. Load YAML configuration file
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found at {self.config_path}")
        
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
            
        # 2. Assign parameters from configuration mapping
        self.output_dir = Path(self.config["paths"]["reports_dir"]) / "validation"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Extract Isolation Forest hyperparameters from configuration
        if_config = self.config["models"]["anomaly_detection"]["isolation_forest"]
        self.n_estimators = if_config["n_estimators"]
        self.contamination = if_config["contamination"]
        self.max_samples = if_config["max_samples"]
        self.seed = self.config["validation"]["reproducibility"]["seed"]
        
        # 3. Load explicit model features directly from the new YAML section
        self.business_features = self.config["model_features"]
        logger.info(f"Loaded {len(self.business_features)} features from config['model_features'].")
        
        # 4. Load the trained production model artifact
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Production model artifact not found at {self.model_path}.")
        self.model = joblib.load(self.model_path)
        
        # Initialize MLflow tracking experiment
        mlflow.set_experiment(f"{self.config['project']['name']}_Validation")

    def load_validation_data(self) -> pd.DataFrame:
        """Loads data dynamically based on configuration paths and fallbacks."""
        # Target actual training network features dataset
        train_filename = "X_train_network_features.parquet" 
        train_path = Path("data/processed") / train_filename
        
        if not train_path.exists():
            # Fallback to the generic YAML path if specific file is missing
            train_path = Path(self.config["paths"]["train_processed_data"])
            if not train_path.exists():
                raise FileNotFoundError(f"Validation aborted: Training features not found at {train_path}")
            
        logger.info(f"Loading data from {train_path} for config-driven validation...")
        return pd.read_parquet(train_path)

    def validate_conceptual_soundness(self, df: pd.DataFrame):
        """Part I: Conceptual Soundness & Data Consistency Controls using YAML logic."""
        logger.info("--- Part I: Validating Conceptual Soundness (Config Driven) ---")
        
        with mlflow.start_run(run_name="Conceptual_Soundness"):
            # Strict boundary integrity controls derived from cyclic/ratio transformation logic
            bounds_check = {
                "balance_ratio_out_of_bounds": int(((df["balance_ratio"] < 0) | (df["balance_ratio"] > 1)).sum()),
                "hour_sin_out_of_bounds": int(((df["hour_sin"] < -1) | (df["hour_sin"] > 1)).sum()),
                "hour_cos_out_of_bounds": int(((df["hour_cos"] < -1) | (df["hour_cos"] > 1)).sum()),
                "day_of_week_sin_out_of_bounds": int(((df["day_of_week_sin"] < -1) | (df["day_of_week_sin"] > 1)).sum()),
                "day_of_week_cos_out_of_bounds": int(((df["day_of_week_cos"] < -1) | (df["day_of_week_cos"] > 1)).sum())
            }
            
            for key, val in bounds_check.items():
                mlflow.log_metric(key, val)
                logger.info(f"Config Control - {key}: {val}")

            X_val = df[self.business_features].astype('float32')
            scores = self.model.decision_function(X_val)
            
            # Generate anomaly score distribution plot
            plt.figure(figsize=(10, 5))
            sns.histplot(scores, bins=50, kde=True, color="darkblue")
            plt.axvline(x=0, color="red", linestyle="--", label=f"Threshold (Contamination: {self.contamination})")
            plt.title("Distribution of Anomaly Scores")
            plt.xlabel("Decision Function Score")
            plt.legend()
            
            hist_path = self.output_dir / "anomaly_scores_distribution.png"
            plt.savefig(hist_path)
            plt.close()
            mlflow.log_artifact(str(hist_path))

    def validate_robustness(self, df: pd.DataFrame):
        """Part II: Robustness Testing (Stressed with YAML parameters)."""
        logger.info("--- Part II: Validating Model Robustness & Stability ---")
        
        X_val = df[self.business_features].astype('float32')
        base_scores = self.model.decision_function(X_val)

        with mlflow.start_run(run_name="Robustness_Stressing"):
            # 1. Alternative Seed Sensitivity Test
            alt_seed = self.seed + 955
            alt_model = IsolationForest(
                n_estimators=self.n_estimators, 
                contamination=self.contamination, 
                max_samples=self.max_samples, 
                random_state=alt_seed, 
                n_jobs=-1
            )
            alt_model.fit(X_val)
            alt_scores = alt_model.decision_function(X_val)
            
            # Calculate Spearman Rank Correlation to evaluate stability of priorities
            seed_corr, _ = spearmanr(base_scores, alt_scores)
            mlflow.log_metric("seed_stability_spearman_corr", seed_corr)
            logger.info(f"Seed Stability (Spearman Corr with Alt Seed {alt_seed}): {seed_corr:.4f}")

            # 2. Stability on Subsamples via Bootstrap
            bootstrap_corrs = []
            boot_iterations = self.config["validation"]["uncertainty"]["bootstrap_iterations"]
            runs = min(boot_iterations, 5) 
            
            logger.info(f"Running {runs} sub-sampling bootstrap runs...")
            for b_seed in range(1, runs + 1):
                df_sub = resample(df, replace=False, n_samples=int(0.8 * len(df)), random_state=b_seed)
                X_sub = df_sub[self.business_features].astype('float32')
                
                model_sub = IsolationForest(
                    n_estimators=self.n_estimators, 
                    contamination=self.contamination, 
                    max_samples=self.max_samples, 
                    random_state=self.seed, 
                    n_jobs=-1
                )
                model_sub.fit(X_sub)
                
                # Predict on fixed full verification set to align vectors properly
                sub_scores = model_sub.decision_function(X_val)
                corr, _ = spearmanr(base_scores, sub_scores)
                bootstrap_corrs.append(corr)
                
            mean_bootstrap_corr = np.mean(bootstrap_corrs)
            mlflow.log_metric("mean_subsample_spearman_corr", mean_bootstrap_corr)
            logger.info(f"Mean Stability Score across sub-samples: {mean_bootstrap_corr:.4f}")

    def validate_explainability(self, df: pd.DataFrame):
        """Part III: Model Explainability using Custom Unsupervised Scorer."""
        logger.info("--- Part III: Validating Explainability (Custom Scorer) ---")
        
        X_val = df[self.business_features].astype('float32')
        
        with mlflow.start_run(run_name="Explainability_Analysis"):
            # Extract sample target slice size from configuration settings
            sample_size = self.config["validation"]["explainability"]["shap"]["sample_size"]
            X_sample = X_val[:sample_size]
            
            # Custom unsupervised scorer using the mean expectation of score_samples
            def isolation_forest_scorer(estimator, X, y=None):
                return estimator.score_samples(X).mean()
            
            # Compute Permutation Feature Importance
            result = permutation_importance(
                self.model, 
                X_sample, 
                y=None, 
                scoring=isolation_forest_scorer, 
                n_repeats=5, 
                random_state=self.seed, 
                n_jobs=-1
            )
            
            # Format results into a sorted DataFrame
            importance_df = pd.DataFrame({
                "Feature": self.business_features, 
                "Importance": result.importances_mean
            }).sort_values(by="Importance", ascending=False)
            
            # Generate explainability visualization plot
            plt.figure(figsize=(10, 6))
            sns.barplot(x=importance_df['Importance'], y=importance_df['Feature'], palette="viridis")
            plt.title("Feature Importance via Custom Permutation (Isolation Forest)")
            plt.xlabel("Drop in Mean score_samples")
            
            perm_path = self.output_dir / "permutation_importance.png"
            plt.savefig(perm_path)
            plt.close()
            
            # Log all structural artifacts into MLflow tracking server
            mlflow.log_artifact(str(perm_path))
            importance_df.to_csv(self.output_dir / "permutation_importance.csv", index=False)
            mlflow.log_artifact(str(self.output_dir / "permutation_importance.csv"))
            logger.info("Explainability workflow based on custom scoring logged successfully.")

    def run_full_validation(self):
        """Executes the end-to-end model risk validation workflow."""
        df = self.load_validation_data()
        self.validate_conceptual_soundness(df)
        self.validate_robustness(df)
        self.validate_explainability(df)
        logger.info(f"=== MRM VALIDATION COMPLETE FOR PROJECT: {self.config['project']['name'].upper()} ===")


if __name__ == "__main__":
    validator = ModelValidator()
    validator.run_full_validation()