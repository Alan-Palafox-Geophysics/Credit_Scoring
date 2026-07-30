# =============================================================================
# IMPORTS
# =============================================================================
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.discrete.discrete_model import BinaryResultsWrapper
from optbinning import OptimalBinning, BinningProcess
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from typing import Optional, List, Any, Tuple


# =============================================================================
# FUNCIONES DE Correlacion de Variables 
# =============================================================================
def VarsCorrelation( data ):
    # Seleccionar únicamente variables numéricas.
    num_cols = data.select_dtypes(
        include=['number']
    ).columns.tolist()

    try:
        num_cols.remove('target')
    except:
        pass

    # Correlación 
    corr_matrix = (
        data[num_cols]
        .corr()
        .abs()
    )

    # Extraer pares altamente correlacionados
    corr_pairs = (
        corr_matrix
        .where(
            np.triu(
                np.ones(corr_matrix.shape),
                k=1
            ).astype(bool)
        )
        .stack()
        .reset_index()
    )

    corr_pairs.columns = [
        'variable_1',
        'variable_2',
        'correlation'
    ]

    corr_pairs = (
        corr_pairs
        .sort_values(
            'correlation',
            ascending=False
        )
    )

    # Mostrar sólo correlaciones fuertes
    corr_final = corr_pairs[
        corr_pairs['correlation'] >= 0.70
    ]

    return corr_final



# =============================================================================
# FUNCIONES DE ANÁLISIS UNIVARIADO (IV)
# =============================================================================

def calculate_iv_table(
    X: pd.DataFrame,
    y: pd.Series,
    min_prebin_size: float = 0.05
) -> pd.DataFrame:
    """
    Calcula el Information Value (IV) para todas las variables del dataset
    utilizando la librería OptBinning.

    Parameters
    ----------
    X : pd.DataFrame
        Dataframe con las variables predictoras.
    y : pd.Series
        Variable objetivo (binaria, 0/1).
    min_prebin_size : float, default=0.05
        Tamaño mínimo de los pre‑bins para el binning (parámetro de OptBinning).

    Returns
    -------
    pd.DataFrame
        Tabla con columnas: 'variable', 'type' (categorical/numerical) e 'iv'.
        Ordenada de mayor a menor IV.

    Notes
    -----
    - Las variables de tipo 'object' o 'category' se tratan como categóricas;
      el resto como numéricas.
    - En caso de error en una variable, se imprime un mensaje y se omite.
    """
    iv_results = []

    for col in X.columns:
        try:
            dtype = (
                "categorical"
                if str(X[col].dtype) in ["object", "category"]
                else "numerical"
            )

            optb = OptimalBinning(
                name=col,
                dtype=dtype,
                solver="cp",
                min_prebin_size=min_prebin_size
            )

            optb.fit(X[col], y)
            bt = optb.binning_table
            bt.build()
            iv = bt.iv

            iv_results.append({
                "variable": col,
                "type": dtype,
                "iv": iv
            })

        except Exception as e:
            print(f"Error en {col}: {e}")

    iv_df = (
        pd.DataFrame(iv_results)
        .sort_values("iv", ascending=False)
        .reset_index(drop=True)
    )

    return iv_df


def iv_strength(iv: float) -> str:
    """
    Clasifica la fuerza predictiva de una variable según su Information Value.

    Parameters
    ----------
    iv : float
        Valor del Information Value.

    Returns
    -------
    str
        Categoría:
        - 'Inutil'   si iv < 0.02
        - 'Debil'    si 0.02 <= iv < 0.10
        - 'Media'    si 0.10 <= iv < 0.30
        - 'Fuerte'   si 0.30 <= iv < 0.50
        - 'Sospechosa' si iv >= 0.50
    """
    if iv < 0.02:
        return "Inutil"
    elif iv < 0.10:
        return "Debil"
    elif iv < 0.30:
        return "Media"
    elif iv < 0.50:
        return "Fuerte"
    else:
        return "Sospechosa"


# =============================================================================
# FUNCIONES DE MULTICOLINEALIDAD (VIF)
# =============================================================================

def calculate_vif(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula el Factor de Inflación de la Varianza (VIF) para cada variable
    de un dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe con las variables predictoras (deben ser numéricas).

    Returns
    -------
    pd.DataFrame
        Tabla con columnas 'variable' y 'VIF', ordenada de mayor a menor VIF.

    Notes
    -----
    - Se asume que las variables ya están codificadas numéricamente.
    - Utiliza statsmodels.stats.outliers_influence.variance_inflation_factor.
    """
    vif_df = pd.DataFrame()
    vif_df["variable"] = df.columns
    vif_df["VIF"] = [
        variance_inflation_factor(df.values, i)
        for i in range(df.shape[1])
    ]
    return vif_df.sort_values("VIF", ascending=False)


# =============================================================================
# FUNCIONES DE TRANSFORMACIÓN (WOE)
# =============================================================================

def calculate_woe(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    categorical_features: List[str]
) -> pd.DataFrame:
    """
    Transforma las variables en sus correspondientes Weight of Evidence (WOE)
    utilizando la librería OptBinning.

    Parameters
    ----------
    X_train : pd.DataFrame
        Dataframe con las variables predictoras.
    y_train : pd.Series
        Variable objetivo (binaria, 0/1).
    X_test : pd.DataFrame
        Dataframe con las variables predictoras.
    categorical_features : List[str]
        Lista con los nombres de las variables que deben tratarse como categóricas.

    Returns
    -------
    pd.DataFrame
        Dataframe con las mismas columnas, pero transformadas a WOE.
    """
    binning_process = BinningProcess(
        variable_names=X_train.columns.tolist(),
        categorical_variables=categorical_features
    )
    binning_process.fit( X_train, y_train )
    X_train_woe = binning_process.transform(X_train, metric="woe")
    X_test_woe  = binning_process.transform(X_test,  metric="woe") 
    return X_train_woe, X_test_woe


# =============================================================================
# FUNCIONES DE MODELADO (REGRESIÓN LOGÍSTICA)
# =============================================================================

def logistic_regression_report(
    X: pd.DataFrame,
    y: pd.Series,
    add_constant: bool = True
) -> Tuple[BinaryResultsWrapper, pd.DataFrame, pd.DataFrame]:
    """
    Entrena un modelo de regresión logística con StatsModels y devuelve
    un reporte completo de coeficientes, estadísticos y métricas globales.

    Parameters
    ----------
    X : pd.DataFrame
        Variables predictoras.
    y : pd.Series
        Variable objetivo (binaria, 0/1).
    add_constant : bool, default=True
        Si es True, añade una columna de constantes (intercepto) al modelo.

    Returns
    -------
    result : sm.LogitResults
        Objeto resultado del modelo ajustado.
    report : pd.DataFrame
        Tabla con coeficientes, errores estándar, z‑score, p‑valor,
        odds ratio e intervalos de confianza al 95%.
        Ordenada por p‑valor ascendente.
    summary_metrics : pd.DataFrame
        Tabla con métricas globales: número de observaciones, grados de libertad,
        pseudo R², log‑verosimilitud, AIC y BIC.

    Examples
    --------
    >>> result, report, metrics = logistic_regression_report(X_train, y_train)
    >>> print(report.head())
    """
    X_model = X.copy()
    if add_constant:
        X_model = sm.add_constant(X_model)

    model = sm.Logit(y, X_model)
    result = model.fit(disp=False)

    conf_int = result.conf_int()
    report = pd.DataFrame({
        "Variable": result.params.index,
        "Coefficient": result.params.values,
        "Std_Error": result.bse.values,
        "Z_Score": result.tvalues.values,
        "P_Value": result.pvalues.values,
        "Odds_Ratio": np.exp(result.params.values),
        "CI_2.5%": np.exp(conf_int[0]),
        "CI_97.5%": np.exp(conf_int[1])
    })

    report = report.sort_values("P_Value").reset_index(drop=True)

    summary_metrics = pd.DataFrame({
        "Metric": [
            "Observations",
            "DF Model",
            "DF Residuals",
            "Pseudo R2",
            "Log-Likelihood",
            "AIC",
            "BIC"
        ],
        "Value": [
            result.nobs,
            result.df_model,
            result.df_resid,
            result.prsquared,
            result.llf,
            result.aic,
            result.bic
        ]
    })

    return result, report, summary_metrics


def optimize_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_grid: Optional[dict] = None,
    scoring: str = 'roc_auc',
    cv: int = 5,
    max_iter: int = 5000,
    random_state: int = 42,
    n_jobs: int = -1,
    verbose: int = 1
) -> Tuple[LogisticRegression, dict, float, pd.DataFrame, GridSearchCV]:
    """
    Optimiza los hiperparámetros de una regresión logística mediante GridSearchCV.

    Parameters
    ----------
    X_train : pd.DataFrame
        Variables de entrenamiento.
    y_train : pd.Series
        Target de entrenamiento.
    param_grid : dict, optional
        Grid de hiperparámetros. Si no se proporciona, se usa uno por defecto
        que incluye 'penalty', 'C', 'solver' y 'class_weight'.
    scoring : str, default='roc_auc'
        Métrica a optimizar.
    cv : int, default=5
        Número de folds para validación cruzada.
    max_iter : int, default=5000
        Máximo número de iteraciones del optimizador.
    random_state : int, default=42
        Semilla para reproducibilidad.
    n_jobs : int, default=-1
        Número de procesos en paralelo (-1 usa todos los núcleos).
    verbose : int, default=1
        Nivel de verbosidad (0 = silencioso, 1 = información básica).

    Returns
    -------
    best_model : LogisticRegression
        Mejor estimador encontrado.
    best_params : dict
        Mejores hiperparámetros.
    best_score : float
        Puntuación (scoring) del mejor modelo en validación cruzada.
    results_df : pd.DataFrame
        DataFrame con todos los resultados de la búsqueda (cv_results_),
        ordenado por 'rank_test_score'.
    grid : GridSearchCV
        Objeto GridSearchCV ajustado.

    Notes
    -----
    - Por defecto, el grid usa solver='liblinear' para permitir penalización L1.
    - Se imprime por pantalla el mejor resultado (si verbose >= 1).
    """
    if param_grid is None:
        param_grid = {
            'penalty': ['l1', 'l2'],
            'C': [0.001, 0.01, 0.1, 1, 10, 100],
            'solver': ['liblinear'],
            'class_weight': [None, 'balanced']
        }

    base_model = LogisticRegression(
        max_iter=max_iter,
        random_state=random_state
    )

    grid = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=n_jobs,
        verbose=verbose,
        return_train_score=True
    )

    grid.fit(X_train, y_train)

    results_df = (
        pd.DataFrame(grid.cv_results_)
        .sort_values(by='rank_test_score')
        .reset_index(drop=True)
    )

    best_model = grid.best_estimator_
    best_params = grid.best_params_
    best_score = grid.best_score_

    if verbose >= 1:
        print("=" * 80)
        print("MEJOR MODELO")
        print("=" * 80)
        print(f"Best Score ({scoring}): {best_score:.6f}")
        print(f"Best Params: {best_params}")
        print("=" * 80)

    return best_model, best_params, best_score, results_df, grid