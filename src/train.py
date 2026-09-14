"""
Script d'entraînement, de benchmark et de sélection des modèles de scoring de crédit.
Évalue LogisticRegression, RandomForest, GradientBoosting, LightGBM et CatBoost.
Intègre le rebalancement des classes et la recherche du seuil optimal pour maximiser le F1-Score.
Exporte le meilleur modèle sous format .joblib dans saved_models/.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

from src.feature_engineering import build_preprocessor, clean_missing_values

DATASETS = {
    "PME_PMI": "data/donnees_pme_pmi_microfinance_3000.xlsx",
    "VIREMENT_SALAIRE_PENSION": "data/donnees_salaries_microfinance_3000.xlsx",
    "SYSCOFOP": "data/donnees_syscofop_tontine_3000.xlsx"
}

TARGET_COL = "En_defaut (0/1)"
MODELS_DIR = "saved_models"
os.makedirs(MODELS_DIR, exist_ok=True)


def find_best_threshold(y_true: np.ndarray, y_probs: np.ndarray):
    """
    Parcourt des seuils de 0.05 à 0.50 pour trouver celui qui maximise le F1-Score.
    """
    best_f1 = 0.0
    best_thresh = 0.50
    
    for thresh in np.arange(0.05, 0.55, 0.05):
        preds = (y_probs >= thresh).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = thresh
            
    return best_thresh, best_f1


def train_and_export_all():
    for credit_type, filepath in DATASETS.items():
        print(f"\n==================================================")
        print(f" Lancement du benchmark optimisé pour : {credit_type}")
        print(f"==================================================")
        
        if not os.path.exists(filepath):
            print(f"Fichier introuvable : {filepath}. Traitement ignoré.")
            continue
            
        df = pd.read_excel(filepath)
        df = df.dropna(subset=[TARGET_COL])
        df[TARGET_COL] = df[TARGET_COL].astype(int)

        X = df.drop(columns=[TARGET_COL, "Numero de compte"], errors="ignore")
        y = df[TARGET_COL]

        X = clean_missing_values(X)
        preprocessor, num_cols, cat_cols = build_preprocessor(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Calcul du ratio de déséquilibre pour LightGBM
        neg_count = (y_train == 0).sum()
        pos_count = (y_train == 1).sum()
        scale_pos = neg_count / pos_count if pos_count > 0 else 1.0

        # Modèles paramétrés pour gérer le déséquilibre de classes
        candidate_models = {
            "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            "RandomForest": RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42),
            "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
            "LightGBM": LGBMClassifier(scale_pos_weight=scale_pos, random_state=42, verbose=-1),
            "CatBoost": CatBoostClassifier(auto_class_weights="Balanced", random_state=42, verbose=0)
        }

        best_score = -1.0
        best_pipeline = None
        best_model_name = ""
        best_opt_thresh = 0.50

        for name, clf in candidate_models.items():
            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", clf)
            ])
            
            pipeline.fit(X_train, y_train)
            y_probs = pipeline.predict_proba(X_test)[:, 1]
            
            # Recherche du seuil optimal pour débloquer le F1-Score
            opt_thresh, opt_f1 = find_best_threshold(y_test, y_probs)
            y_preds_opt = (y_probs >= opt_thresh).astype(int)
            
            auc = roc_auc_score(y_test, y_probs)
            acc = accuracy_score(y_test, y_preds_opt)
            
            print(f" -> [{name:18s}] ROC-AUC : {auc:.4f} | Acc : {acc:.4f} | F1 : {opt_f1:.4f} (Seuil: {opt_thresh:.2f})")

            if auc > best_score:
                best_score = auc
                best_pipeline = pipeline
                best_model_name = name
                best_opt_thresh = opt_thresh

        print(f"\n--> Modèle Gagnant : {best_model_name} (ROC-AUC: {best_score:.4f} | Seuil Recommandé: {best_opt_thresh:.2f})")

        export_filename = f"scoring_{credit_type.lower()}.joblib"
        export_path = os.path.join(MODELS_DIR, export_filename)
        joblib.dump(best_pipeline, export_path)
        print(f" Artefact sauvegardé : {export_path}")


if __name__ == "__main__":
    train_and_export_all()