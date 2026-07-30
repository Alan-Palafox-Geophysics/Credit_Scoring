import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import matplotlib.pyplot as plt

def calculate_ks(y_true, pd_pred, coef_cutoff=1):
    """
    Calcula el estadístico KS y devuelve la tabla de distribución acumulada.
    
    Parámetros:
    -----------
    y_true : array-like, etiquetas reales (1 = Malo/Moroso, 0 = Bueno/Cumplidor)
    pd_pred : array-like, probabilidades de Default (Score de riesgo o P(Y=1))
    """
    ks_df = pd.DataFrame({
        "target": y_true,
        "pd": pd_pred
    })

    # Ordenamos de mayor riesgo (probabilidad de default alta) a menor riesgo
    ks_df = ks_df.sort_values("pd", ascending=False).reset_index(drop=True)

    # CORRECCIÓN: 1 es Malo (Bad), 0 es Bueno (Good)
    ks_df["bad"] = ( ks_df["target"] == 1 ).astype(int)
    ks_df["good"] = ( ks_df["target"] == 0 ).astype(int)

    # Sumas acumuladas y proporciones
    ks_df["cum_bad"] = ks_df["bad"].cumsum() / ks_df["bad"].sum()
    ks_df["cum_good"] = ks_df["good"].cumsum() / ks_df["good"].sum()

    # La distancia absoluta entre ambas distribuciones
    ks_df["ks_dist"] = np.abs(ks_df["cum_bad"] - ks_df["cum_good"])

    # Encontrar el punto máximo del KS
    max_ks_idx = ks_df["ks_dist"].idxmax()
    ks_value = ks_df["ks_dist"].max()
    
    # El cutoff es la probabilidad en el punto de máxima separación
    cutoff = coef_cutoff*ks_df.loc[max_ks_idx, "pd"]

    return ks_df, ks_value, cutoff


def validate_credit_model(model, X_train, y_train, X_test, y_test, coef_cutoff=1, verbose=True, plot=True):
    """
    Valida un modelo de scoring de crédito calculando las métricas estándar de riesgo:
    AUC, Gini, KS, Matriz de Confusión, Accuracy, Precision, Recall y F1-Score.
    """
    
    # CORRECCIÓN: Asegurar la extracción uniforme de P(Y=1) -> Probabilidad de ser Malo
    pd_train = model.predict_proba(X_train)[:, 1]
    pd_test = model.predict_proba(X_test)[:, 1]

    # Cálculos de AUC y Gini
    auc_train = roc_auc_score(y_train, pd_train)
    auc_test = roc_auc_score(y_test, pd_test)

    gini_train = 2 * auc_train - 1
    gini_test = 2 * auc_test - 1

    # Cálculo de Tablas KS y Cutoff Óptimo
    ks_table_train, ks_train, cutoff = calculate_ks(y_train, pd_train, coef_cutoff)
    ks_table_test, ks_test, _ = calculate_ks(y_test, pd_test)

    # Binarización usando el cutoff correcto
    y_pred_train = (pd_train >= cutoff).astype(int)
    y_pred_test = (pd_test >= cutoff).astype(int)

    # Métricas de clasificación (vistas desde el set de Test)
    cm = confusion_matrix(y_test, y_pred_test)
    accuracy = accuracy_score(y_test, y_pred_test)
    precision = precision_score(y_test, y_pred_test, zero_division=0)
    recall = recall_score(y_test, y_pred_test, zero_division=0)
    f1 = f1_score(y_test, y_pred_test, zero_division=0)

    # Compilación de resultados
    metrics = pd.DataFrame({
        "Metric": [
            "AUC Train", 
            "AUC Test", 
            "Gini Train", 
            "Gini Test", 
            "KS Train", 
            "KS Test", 
            "Cutoff", 
            "Accuracy", 
            "Precision", 
            "Recall", 
            "F1 Score"
        ],
        "Value": [
            auc_train, 
            auc_test, 
            gini_train, 
            gini_test, 
            ks_train, 
            ks_test, 
            cutoff, 
            accuracy, 
            precision, 
            recall, 
            f1
        ]
    })

    if verbose:
        print("=" * 80)
        print("MODEL VALIDATION REPORT")
        print("=" * 80)
        print(metrics.to_string(index=False))
        print("\nConfusion Matrix (Test Set):")
        print( cm )

    if plot:
        fig, ax = plt.subplots(1, 2, figsize=(14, 6))

        # CORRECCIÓN ROC: Graficar usando las mismas probabilidades directas (pd_test)
        fpr, tpr, _ = roc_curve(y_test, pd_test)
        ax[0].plot(fpr, tpr, label=f"ROC Test (AUC = {auc_test:.4f})", color="darkorange", lw=2)
        ax[0].plot([0, 1], [0, 1], color="navy", linestyle="--")
        ax[0].set_xlabel("False Positive Rate")
        ax[0].set_ylabel("True Positive Rate")
        ax[0].set_title("Receiver Operating Characteristic (ROC)")
        ax[0].legend(loc="lower right")
        ax[0].grid(True, alpha=0.3)

        # Gráfico del KS
        ax[1].plot(ks_table_test["cum_bad"], label="Cum Bad (Malos - 1)", color="red", lw=2)
        ax[1].plot(ks_table_test["cum_good"], label="Cum Good (Buenos - 0)", color="green", lw=2)
        ax[1].set_title(f"Kolmogorov-Smirnov Curve (KS = {ks_test:.4f})")
        ax[1].set_xlabel("Registros Ordenados por Riesgo (Descendente)")
        ax[1].set_ylabel("Proporción Acumulada")
        ax[1].legend(loc="lower right")
        ax[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    return {"metrics": metrics, "confusion_matrix": cm, "cutoff": cutoff}