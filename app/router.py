# Endpoint unique /api/v1/scoring/predict (Routage dynamique)

"""
Routeur FastAPI principal.
Contient l'endpoint unique `/predict` pour l'intégration backend avec routage dynamique vers les modèles .joblib.
"""

import os
import joblib
import pandas as pd
from typing import Dict, Any
from fastapi import APIRouter, HTTPException, status

from app.schemas import ScoringRequest, ScoringResponse
from src.explainability import compute_shap_explanations

router = APIRouter(prefix="/api/v1/scoring", tags=["Machine Learning Scoring"])

# Répertoire de stockage des artefacts
MODELS_DIR = "saved_models"
LOADED_MODELS: Dict[str, Any] = {}


def load_all_models():
    """
    Charge en mémoire les artefacts .joblib sauvegardés lors du démarrage du serveur.
    """
    credit_types = ["PME_PMI", "VIREMENT_SALAIRE_PENSION", "SYSCOFOP"]
    for c_type in credit_types:
        model_path = os.path.join(MODELS_DIR, f"scoring_{c_type.lower()}.joblib")
        if os.path.exists(model_path):
            LOADED_MODELS[c_type] = joblib.load(model_path)
            print(f"[ML SERVER] Modèle chargé avec succès : {model_path}")
        else:
            print(f"[ML SERVER] AVERTISSEMENT : Artefact non trouvé : {model_path}")


def categorize_risk(pd_value: float) -> str:
    """
    Associe la Probabilité de Défaut (PD) à une catégorie de risque métier.
    """
    if pd_value < 0.15:
        return "FAIBLE"
    elif pd_value < 0.35:
        return "MODERE"
    return "ELEVE"


@router.post(
    "/predict",
    response_model=ScoringResponse,
    status_code=status.HTTP_200_OK,
    summary="Point de routage unique pour le scoring de crédit"
)
def predict_score(request: ScoringRequest):
    """
    Endpoint unique consommé par l'application Backend :
    1. Récupère le type de crédit (PME_PMI, VIREMENT_SALAIRE_PENSION, SYSCOFOP).
    2. Route la requête vers l'artefact ML adéquat.
    3. Effectue l'inférence pour obtenir la Probabilité de Défaut (PD).
    4. Détermine la catégorie de risque et calcule les explications SHAP.
    """
    credit_type = request.credit_type

    # Vérification si le modèle demandé est chargé
    if credit_type not in LOADED_MODELS:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Le modèle de scoring pour le segment '{credit_type}' n'est pas prêt ou disponible."
        )

    pipeline = LOADED_MODELS[credit_type]

    try:
        # Transformation du dictionnaire d'entrée en DataFrame
        input_df = pd.DataFrame([request.features])

        # Calcul de la Probabilité de Défaut (Classe 1 = Défaut)
        pd_value = float(pipeline.predict_proba(input_df)[0, 1])
        risk_category = categorize_risk(pd_value)

        # Extraction des explications SHAP
        shap_exp = compute_shap_explanations(pipeline, input_df)

        return ScoringResponse(
            credit_type=credit_type,
            pd=round(pd_value, 4),
            risk_category=risk_category,
            explanations=shap_exp if isinstance(shap_exp, list) and "warning" not in shap_exp[0] else None
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Erreur lors de l'exécution de l'inférence ML : {str(e)}"
        )