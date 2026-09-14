"""
Module de préparation des données et d'ingénierie des caractéristiques (Feature Engineering).
Ce fichier construit les pipelines de transformation Scikit-Learn pour les variables numériques et catégorielles.
"""

from typing import List, Tuple
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """
    Identifie automatiquement les colonnes numériques et catégorielles d'un DataFrame
    et construit un ColumnTransformer comprenant :
      - Un StandardScaler pour les variables numériques.
      - Un OneHotEncoder pour les variables catégorielles.

    :param X: DataFrame des caractéristiques explicatives.
    :return: Tuple (ColumnTransformer, liste des colonnes numériques, liste des colonnes catégorielles)
    """
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        ]
    )

    return preprocessor, num_cols, cat_cols


def clean_missing_values(X: pd.DataFrame) -> pd.DataFrame:
    """
    Applique une imputation simple et force le typpage des colonnes.
    
    :param X: DataFrame des entrées.
    :return: DataFrame nettoyé.
    """
    X_clean = X.copy()
    num_cols = X_clean.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = X_clean.select_dtypes(include=["object", "category"]).columns

    for c in num_cols:
        X_clean[c] = pd.to_numeric(X_clean[c], errors="coerce")
        X_clean[c] = X_clean[c].fillna(X_clean[c].median() if not X_clean[c].dropna().empty else 0)

    for c in cat_cols:
        X_clean[c] = X_clean[c].fillna("Inconnu").astype(str)

    return X_clean