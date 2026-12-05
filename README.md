# Prédiction du risque de crédit – Machine Learning

Projet personnel : prédire le défaut de paiement d'un emprunteur à partir de son profil et des caractéristiques du prêt, en comparant 3 modèles de classification avec Scikit-learn.

## Données
- Dataset : **Credit Risk Dataset** (Kaggle, ~32 500 observations) – à télécharger et placer dans `data/credit_risk_dataset.csv` (le fichier n'est pas versionné).
- Cible : `loan_status` (1 = défaut, 0 = remboursé).
- Variables : âge, revenu, statut de logement, ancienneté pro, objet du prêt, grade, montant, taux d'intérêt, ratio prêt/revenu, historique de défaut, durée d'historique de crédit.

## Méthodologie
1. **Nettoyage** (Pandas) : doublons, valeurs aberrantes (âge > 100, ancienneté > 60 ans), valeurs manquantes imputées (médiane / modalité la plus fréquente).
2. **Prétraitement** : standardisation des variables numériques, one-hot encoding des catégorielles (dans un `Pipeline`, sans fuite de données).
3. **Modèles comparés** : régression logistique, arbre de décision, random forest (`class_weight="balanced"` car les défauts sont minoritaires).
4. **Réglage** : `GridSearchCV`, validation croisée stratifiée à 5 plis, métrique ROC-AUC.
5. **Évaluation** sur un jeu de test (20 %) : ROC-AUC, Recall, Précision, F1.

## Résultats

| Modèle | ROC-AUC | Recall | Précision | F1 |
|---|---|---|---|---|
| Régression logistique | 0.872 | 0.782 | 0.539 | 0.638 |
| Arbre de décision | 0.904 | 0.730 | 0.868 | 0.793 |
| Random forest | 0.937 | 0.754 | 0.903 | 0.822 |

![Courbes ROC](reports/roc_curves.png)
![Matrice de confusion](reports/confusion_matrix.png)
![Importance des variables](reports/feature_importance.png)

Figures générées dans `reports/` : `roc_curves.png`, `confusion_matrix.png`, `feature_importance.png`.

## Lancer le projet
```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python src/credit_risk.py --data data/credit_risk_dataset.csv
```

## Pistes d'amélioration
Seuil de décision optimisé selon le coût d'un faux négatif, SMOTE, gradient boosting (XGBoost/LightGBM), explicabilité avec SHAP.

## Auteur
MVONDO Hervé – étudiant en école d'ingénieur (Esigelec), dominante Big Data.
