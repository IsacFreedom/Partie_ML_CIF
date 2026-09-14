# Service Machine Learning - Système d'Octroi de Crédit Microfinance

Ce service gère la chaîne complète de Machine Learning (prétraitement, entraînement, comparaison de modèles, sélection, explicabilité) ainsi que son exposition REST via FastAPI pour l'intégration backend.

## Structure du Dossier

```text
ml_service/
├── requirements.txt
├── README.md
├── data/
│   ├── donnees_pme_pmi_microfinance_3000.xlsx
│   ├── donnees_salaries_microfinance_3000.xlsx
│   └── donnees_syscofop_tontine_3000.xlsx
├── saved_models/
│   ├── scoring_pme_pmi.joblib
│   ├── scoring_virement_salaire_pension.joblib
│   └── scoring_syscofop.joblib
├── src/
│   ├── __init__.py
│   ├── feature_engineering.py
│   ├── explainability.py
│   └── train.py
└── app/
    ├── __init__.py
    ├── schemas.py
    ├── router.py
    └── main.py

Installation & Déploiement
1. Installation des dépendances
Bash
pip install -r requirements.txt

2. Entraînement et Sélection des Modèles
Placez les fichiers de données dans le dossier data/ puis exécutez :

Bash
python -m src.train

3. Lancement du Service FastAPI
Bash
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

4. Tests & Intégration Coéquipier
Documentation Swagger / OpenAPI : http://localhost:8000/docs

Endpoint d'inférence unique : POST http://localhost:8000/api/v1/scoring/predict


