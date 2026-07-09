from pathlib import Path
import pandas as pd

# 1. Définit le chemin racine (aml_network)
# En partant de src/monitoring/fraud_rate_check.py, on remonte deux fois
root = Path(__file__).resolve().parent.parent.parent

# 2. Définit les chemins vers tes fichiers
train_path = root / "data" / "processed" / "X_train_preprocessed.parquet"
test_path = root / "data" / "processed" / "X_test_preprocessed.parquet"

# 3. Chargement
print("Chargement des données...")
train = pd.read_parquet(train_path)
test = pd.read_parquet(test_path)

# 4. Calcul simple
train_fraud_rate = train['isFraud'].mean()
test_fraud_rate = test['isFraud'].mean()

print(f"--- Résultat ---")
print(f"Taux de fraude (Train 1-25): {train_fraud_rate:.4%}")
print(f"Taux de fraude (Test 26-30): {test_fraud_rate:.4%}")