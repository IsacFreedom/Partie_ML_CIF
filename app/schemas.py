# Modèles Pydantic pour la validation du payload

"""
Module des schémas Pydantic.
Définit la structure et les types stricts des payloads de requête et de réponse de l'API REST.
"""

from typing import Dict, Any, Literal, List, Optional
from pydantic import BaseModel, Field


class ScoringRequest(BaseModel):
    """
    Schéma de la requête envoyée par le backend au service ML.
    """
    credit_type: Literal["PME_PMI", "VIREMENT_SALAIRE_PENSION", "SYSCOFOP"] = Field(
        ..., 
        description="Type de crédit (détermine le modèle ML à exécuter)"
    )
    features: Dict[str, Any] = Field(
        ..., 
        description="Vecteur de caractéristiques (paires clé-valeur correspondant aux variables du formulaire)"
    )


class ShapExplanationSchema(BaseModel):
    feature_name: str
    shap_value: float
    importance_rank: int
    direction: str


class ScoringResponse(BaseModel):
    """
    Schéma normalisé de la réponse renvoyée par le service ML.
    """
    credit_type: str
    pd: float = Field(..., description="Probabilité de Défaut calculée (valeur entre 0 et 1)")
    risk_category: Literal["FAIBLE", "MODERE", "ELEVE"] = Field(
        ..., description="Catégorie de risque métier issue de la PD"
    )
    explanations: Optional[List[ShapExplanationSchema]] = Field(
        default=None, description="Facteurs explicatifs de la prédiction (SHAP)"
    )