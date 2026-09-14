"""
Module d'explicabilité compatible avec Scikit-Learn, LightGBM et CatBoost.
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np


def compute_shap_explanations(pipeline: Any, input_df: pd.DataFrame, top_k: int = 5) -> List[Dict[str, Any]]:
    try:
        import shap
        
        preprocessor = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["classifier"]
        
        # Transformation du DataFrame d'entrée
        X_transformed = preprocessor.transform(input_df)
        
        num_features = preprocessor.transformers_[0][2]
        cat_encoder = preprocessor.transformers_[1][1]
        cat_features = cat_encoder.get_feature_names_out().tolist()
        feature_names = list(num_features) + list(cat_features)
        
        # Choix du TreeExplainer pour les algorithmes à base d'arbres (GradientBoosting, LightGBM, CatBoost, RandomForest)
        if hasattr(model, "tree_") or "LGBM" in type(model).__name__ or "CatBoost" in type(model).__name__ or "Forest" in type(model).__name__:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_transformed)
        else:
            explainer = shap.Explainer(model, X_transformed)
            shap_values = explainer(X_transformed).values

        # Gestion des formats de retour SHAP (listes ou matrices selon les bibliothèques)
        if isinstance(shap_values, list):
            values = shap_values[1][0] if len(shap_values) > 1 else shap_values[0]
        elif shap_values.ndim == 3:
            values = shap_values[0, :, 1]
        elif shap_values.ndim == 2:
            values = shap_values[0]
        else:
            values = shap_values

        top_indices = np.argsort(np.abs(values))[::-1][:top_k]
        
        explanations = []
        for rank, idx in enumerate(top_indices, start=1):
            explanations.append({
                "feature_name": feature_names[idx],
                "shap_value": float(values[idx]),
                "importance_rank": rank,
                "direction": "HAUSSE_RISQUE" if values[idx] > 0 else "BAISSE_RISQUE"
            })
            
        return explanations
    except Exception as e:
        return [{"warning": f"Explicabilité SHAP non disponible : {str(e)}"}]