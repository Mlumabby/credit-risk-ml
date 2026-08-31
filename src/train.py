"""
Entrena el modelo de riesgo de default de tarjeta de credito
(Default of Credit Card Clients, UCI id=350) y guarda los artefactos
que el dashboard de Streamlit necesita.

Correr una sola vez:
    python src/train.py
"""

import os
import joblib
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

COLUMN_NAMES = {
    'X1': 'LIMIT_BAL', 'X2': 'SEX', 'X3': 'EDUCATION', 'X4': 'MARRIAGE', 'X5': 'AGE',
    'X6': 'PAY_0', 'X7': 'PAY_2', 'X8': 'PAY_3', 'X9': 'PAY_4', 'X10': 'PAY_5', 'X11': 'PAY_6',
    'X12': 'BILL_AMT1', 'X13': 'BILL_AMT2', 'X14': 'BILL_AMT3',
    'X15': 'BILL_AMT4', 'X16': 'BILL_AMT5', 'X17': 'BILL_AMT6',
    'X18': 'PAY_AMT1', 'X19': 'PAY_AMT2', 'X20': 'PAY_AMT3',
    'X21': 'PAY_AMT4', 'X22': 'PAY_AMT5', 'X23': 'PAY_AMT6',
    'Y': 'default',
}

BILL_COLS = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']
PAYAMT_COLS = ['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']

# Features de negocio: PAY_0 crudo (señal de recencia) + el resto agrupado
# en indicadores interpretables (evita diluir importancia entre columnas
# altamente correlacionadas como BILL_AMT1..6).
FEATURES = ['LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE', 'PAY_0',
            'AVG_BILL', 'AVG_PAY_AMT', 'PAYMENT_RATIO', 'UTILIZATION']

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def engineer_features(df):
    df = df.copy()
    df['AVG_BILL'] = df[BILL_COLS].mean(axis=1)
    df['AVG_PAY_AMT'] = df[PAYAMT_COLS].mean(axis=1)
    df['PAYMENT_RATIO'] = df[PAYAMT_COLS].sum(axis=1) / df[BILL_COLS].sum(axis=1).clip(lower=1)
    df['UTILIZATION'] = df['AVG_BILL'] / df['LIMIT_BAL'].clip(lower=1)
    return df


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    dataset = fetch_ucirepo(id=350)
    df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    df = df.rename(columns=COLUMN_NAMES)
    df = engineer_features(df)

    X = df[FEATURES].copy()
    y = df['default']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    )
    model.fit(X_train_scaled, y_train)

    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    print(f"AUC en test: {auc:.4f}")

    joblib.dump(model, os.path.join(MODELS_DIR, "rf_model.joblib"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))

    test_export = X_test.copy()
    test_export['default'] = y_test.values
    test_export['prob_default'] = y_proba
    test_export.to_csv(os.path.join(DATA_DIR, "test_predictions.csv"), index=False)

    importances = pd.Series(model.feature_importances_, index=FEATURES)
    importances.sort_values(ascending=False).to_csv(
        os.path.join(DATA_DIR, "feature_importance.csv")
    )

    print("Artefactos guardados en models/ y data/")


if __name__ == "__main__":
    main()
