"""Prédiction du risque de crédit - comparaison de 3 modèles (Scikit-learn).

Usage :
    python src/credit_risk.py --data data/credit_risk_dataset.csv

Dataset attendu : "Credit Risk Dataset" (Kaggle, ~32 500 lignes), cible = loan_status
(1 = défaut de paiement, 0 = remboursé).
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

TARGET = "loan_status"
SEED = 42


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Données brutes : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    df = df.drop_duplicates()
    # Valeurs aberrantes évidentes (âge, ancienneté professionnelle)
    df = df[(df["person_age"] <= 100)]
    df = df[(df["person_emp_length"].isna()) | (df["person_emp_length"] <= 60)]
    print(f"Après nettoyage : {df.shape[0]} lignes | taux de défaut = {df[TARGET].mean():.1%}")
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num = X.select_dtypes(include="number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                         ("oh", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num_pipe, num), ("cat", cat_pipe, cat)])


def evaluate(name, model, X_test, y_test) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "modele": name,
        "roc_auc": round(roc_auc_score(y_test, proba), 3),
        "recall": round(recall_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred), 3),
        "f1": round(f1_score(y_test, pred), 3),
    }


def main(data_path: str, out_dir: str = "reports") -> None:
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    df = load_and_clean(data_path)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    pre = build_preprocessor(X)
    # class_weight="balanced" : les défauts sont minoritaires -> on privilégie le recall
    candidates = {
        "Régression logistique": (
            LogisticRegression(max_iter=1000, class_weight="balanced"),
            {"clf__C": [0.1, 1, 10]}),
        "Arbre de décision": (
            DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
            {"clf__max_depth": [5, 8, 12]}),
        "Random forest": (
            RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
            {"clf__n_estimators": [200, 400], "clf__max_depth": [10, 20, None]}),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, fitted = [], {}
    for name, (clf, grid) in candidates.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        gs.fit(X_train, y_train)
        fitted[name] = gs.best_estimator_
        res = evaluate(name, gs.best_estimator_, X_test, y_test)
        res["meilleurs_params"] = gs.best_params_
        results.append(res)
        print(res)

    pd.DataFrame(results).to_csv(out / "resultats_modeles.csv", index=False)
    (out / "resultats_modeles.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    # Meilleur modèle selon le ROC-AUC
    best_name = max(results, key=lambda r: r["roc_auc"])["modele"]
    best = fitted[best_name]
    print(f"\nModèle retenu : {best_name}")
    joblib.dump(best, out / "meilleur_modele.joblib")

    # Courbes ROC comparées
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, model in fitted.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("Courbes ROC - jeu de test")
    fig.tight_layout()
    fig.savefig(out / "roc_curves.png", dpi=150)
    plt.close(fig)

    # Matrice de confusion du meilleur modèle
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(best, X_test, y_test, ax=ax, cmap="Blues")
    ax.set_title(f"Matrice de confusion - {best_name}")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Importance des variables (si random forest ou arbre)
    clf = best.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        names = best.named_steps["pre"].get_feature_names_out()
        imp = pd.Series(clf.feature_importances_, index=names).nlargest(10)[::-1]
        fig, ax = plt.subplots(figsize=(7, 5))
        imp.plot.barh(ax=ax)
        ax.set_title("Top 10 des variables les plus importantes")
        fig.tight_layout()
        fig.savefig(out / "feature_importance.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/credit_risk_dataset.csv")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    main(args.data, args.out)
