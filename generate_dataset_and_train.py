"""
Heart Failure Risk Prediction - Dataset Generation & Model Training
Generates synthetic ICU patient data and trains ML models
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
N = 2000


def generate_dataset(n=N):
    age = np.random.normal(65, 15, n).clip(18, 95).astype(int)
    sex = np.random.choice([0, 1], n, p=[0.4, 0.6])  # 0=Female, 1=Male

    # Clinical features
    ejection_fraction = np.random.normal(38, 15, n).clip(10, 80).astype(int)
    serum_creatinine = np.random.exponential(1.2, n).clip(0.5, 9.0).round(1)
    serum_sodium = np.random.normal(136, 5, n).clip(113, 148).astype(int)
    platelets = np.random.normal(262000, 97000, n).clip(25000, 850000).astype(int)
    creatinine_phosphokinase = np.random.exponential(580, n).clip(23, 7861).astype(int)

    # Comorbidities
    anaemia = np.random.choice([0, 1], n, p=[0.57, 0.43])
    diabetes = np.random.choice([0, 1], n, p=[0.58, 0.42])
    high_blood_pressure = np.random.choice([0, 1], n, p=[0.65, 0.35])
    smoking = np.random.choice([0, 1], n, p=[0.68, 0.32])

    # Follow-up time
    time = np.random.randint(4, 285, n)

    # ── Mortality risk model (logistic) ──────────────────────────────
    # BUGFIX: the previous version used raw (uncentered) clinical values
    # (e.g. "-0.04 * serum_sodium" where sodium is ~113-148). Multiplying
    # a large raw value by even a small coefficient produces a huge,
    # constant negative contribution to log-odds for EVERY patient
    # (about -5, on top of a -5.5 intercept), so predicted death
    # probability was ~0% across almost the entire dataset regardless of
    # risk factors. The model then learned to always predict "low risk."
    #
    # Fix: center each clinical variable around its normal/typical value
    # so that its contribution reflects DEVIATION from normal (which is
    # what actually drives risk), and recalibrate the intercept so the
    # dataset has a realistic ~30% overall mortality rate (in line with
    # published heart-failure clinical outcome data) with meaningful
    # spread from near-0% to near-100%.
    log_odds = (
        -1.1
        + 0.045 * (age - 60)
        + 0.30 * sex
        - 0.07 * (ejection_fraction - 38)
        + 0.50 * (serum_creatinine - 1.0)
        - 0.09 * (serum_sodium - 137)
        + 0.40 * anaemia
        + 0.30 * diabetes
        + 0.35 * high_blood_pressure
        + 0.35 * smoking
        - 0.006 * time
    )
    prob_death = 1 / (1 + np.exp(-log_odds))
    death_event = (np.random.rand(n) < prob_death).astype(int)

    df = pd.DataFrame({
        'age': age,
        'sex': sex,
        'ejection_fraction': ejection_fraction,
        'serum_creatinine': serum_creatinine,
        'serum_sodium': serum_sodium,
        'platelets': platelets,
        'creatinine_phosphokinase': creatinine_phosphokinase,
        'anaemia': anaemia,
        'diabetes': diabetes,
        'high_blood_pressure': high_blood_pressure,
        'smoking': smoking,
        'time': time,
        'DEATH_EVENT': death_event
    })
    return df


def train_models(df):
    features = ['age', 'sex', 'ejection_fraction', 'serum_creatinine',
                'serum_sodium', 'platelets', 'creatinine_phosphokinase',
                'anaemia', 'diabetes', 'high_blood_pressure', 'smoking', 'time']

    X = df[features]
    y = df['DEATH_EVENT']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    lr.fit(X_train_scaled, y_train)
    lr_pred = lr.predict(X_test_scaled)
    lr_proba = lr.predict_proba(X_test_scaled)[:, 1]

    print("=== Logistic Regression ===")
    print(f"Accuracy: {accuracy_score(y_test, lr_pred):.4f}")
    print(f"ROC-AUC:  {roc_auc_score(y_test, lr_proba):.4f}")
    print(classification_report(y_test, lr_pred))

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=42, class_weight='balanced'
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)[:, 1]

    print("=== Random Forest ===")
    print(f"Accuracy: {accuracy_score(y_test, rf_pred):.4f}")
    print(f"ROC-AUC:  {roc_auc_score(y_test, rf_proba):.4f}")
    print(classification_report(y_test, rf_pred))

    # Feature importance
    fi = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
    print("\n=== Feature Importance (Random Forest) ===")
    print(fi.round(4))

    return lr, rf, scaler, features


def save_artifacts(lr, rf, scaler, features, df):
    # NOTE: this creates "models/" relative to the current working
    # directory. Run this script from the same folder as app.py (the
    # repo root) so app.py's MODEL_DIR (resolved relative to app.py)
    # finds it correctly.
    os.makedirs("models", exist_ok=True)

    with open("models/logistic_regression.pkl", "wb") as f:
        pickle.dump(lr, f)
    with open("models/random_forest.pkl", "wb") as f:
        pickle.dump(rf, f)
    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open("models/features.pkl", "wb") as f:
        pickle.dump(features, f)

    df.to_csv("heart_failure_dataset.csv", index=False)
    print("\n✅ Dataset saved: heart_failure_dataset.csv")
    print("✅ Models saved in: models/")


if __name__ == "__main__":
    print("Generating synthetic ICU Heart Failure dataset...")
    df = generate_dataset()
    print(f"Dataset shape: {df.shape}")
    print(f"Mortality rate: {df['DEATH_EVENT'].mean():.2%}\n")

    print("Training ML models...")
    lr, rf, scaler, features = train_models(df)

    save_artifacts(lr, rf, scaler, features, df)
    print("\n🎉 All done! Run: streamlit run app.py")