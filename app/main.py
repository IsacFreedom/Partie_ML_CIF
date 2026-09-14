# Point d'entrée FastAPI (Serveur REST)

"""
Point d'entrée du serveur web FastAPI.
Initialise l'application, configure le cycle de vie et attache les routeurs.
"""

from fastapi import FastAPI
from app.router import router as scoring_router, load_all_models

app = FastAPI(
    title="Service Machine Learning - Microfinance Credit Scoring",
    description="API de scoring unique exposant les modèles de prédiction de défaut de crédit pour les PME/PMI, Salariés et Syscofop.",
    version="1.0.0"
)


@app.on_event("startup")
def startup_event():
    """
    Événement exécuté au démarrage du serveur : chargement des artefacts de modèles.
    """
    print("[SERVER STARTUP] Chargement des modèles Machine Learning...")
    load_all_models()


# Attachement des routes de l'API
app.include_router(scoring_router)


@app.get("/", tags=["Health Check"])
def health_check():
    """
    Point de contrôle de santé du service API.
    """
    return {
        "status": "ONLINE",
        "service": "ML Credit Scoring API",
        "version": "1.0.0"
    }