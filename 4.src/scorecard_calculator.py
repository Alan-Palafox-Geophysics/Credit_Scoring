import numpy as np
import pandas as pd


# ##################################################################################### 
#   1. Funciones de Calibración
#   Calculan la matemática base del Score FICO.
# #####################################################################################


def calcular_parametros_calibracion(target_score=600, target_odds=50, pdo=20):
    """
    Calcula los parámetros matemáticos Factor y Offset para la escala de Score.
    """
    factor = pdo / np.log(2)
    offset = target_score - (factor * np.log(target_odds))
    return factor, offset


# ##################################################################################### 
#   2. Funciones de Scoring y Probabilidades
#   Se encargan de extraer las probabilidades del modelo y calcular el Score global por cliente.
# #####################################################################################


def calcular_probabilidades(model, X_woe):
    """
    Extrae las probabilidades de clase 0 (Good) y clase 1 (Bad/Default).
    """
    pd_0 = model.predict_proba(X_woe)[:, 0]
    pd_1 = model.predict_proba(X_woe)[:, 1]
    return pd_0, pd_1

def clasificar_clientes(pd_1, cutoff):
    """
    Clasifica a los clientes en Riesgo (1) o No Riesgo (0) según un umbral.
    """
    return (pd_1 >= cutoff).astype(int)

def calcular_score_desde_pd(pd_1, factor, offset, min_score=300, max_score=850):
    """
    Calcula el Score Global directamente desde la Probabilidad de Default (PD_1).
    """
    # Acotar PD para evitar log(0) o división por cero
    pd_clean = np.clip(pd_1, 0.0001, 0.9999)
    
    # Calcular Odds (P(Buen Pagador) / P(Mal Pagador))
    odds = (1 - pd_clean) / pd_clean
    
    # Calcular Score
    scores = offset + (factor * np.log(odds))
    
    return np.clip(np.round(scores), min_score, max_score).astype(int)


# ##################################################################################### 
#   3. Funciones de Puntos por Variable (Scorecard Granular)
#   El motor de la explicabilidad. Asigna los puntos específicos a cada atributo del cliente.
# #####################################################################################

def generar_tarjeta_puntos_base(df_woe_info, intercept, n_variables, factor, offset):
    """
    Crea el diccionario maestro de puntos (Scorecard teórica).
    
    Espera un DataFrame 'df_woe_info' con las columnas:
    - 'Variable': Nombre de la variable.
    - 'Categoria': Atributo original.
    - 'WoE': Peso de la evidencia de esa categoría.
    - 'Coeficiente': Peso Beta asignado por la regresión logística.
    """
    df_scorecard = df_woe_info.copy()
    
    # Distribución equitativa del intercepto y el offset
    contribucion_intercepto = intercept / n_variables
    contribucion_offset = offset / n_variables
    
    # Fórmula: (WoE * Beta + Alpha/n) * Factor + Offset/n
    df_scorecard['Puntos'] = (
        (df_scorecard['Coeficiente'] * df_scorecard['WoE']) + contribucion_intercepto
    ) * factor
    
    df_scorecard['Puntos'] += contribucion_offset
    df_scorecard['Puntos'] = np.round(df_scorecard['Puntos']).astype(int)
    
    return df_scorecard

def aplicar_score_por_variable(X_woe, model, factor, offset):
    """
    Calcula dinámicamente los puntos por variable para cada cliente individual.
    Toma los valores WoE de entrada y aplica la fórmula de FICO.
    """
    coeficientes = model.coef_[0]
    intercepto = model.intercept_[0]
    n_variables = X_woe.shape[1]
    
    # Distribución de intercepto y offset
    contribucion_intercepto = intercepto / n_variables
    contribucion_offset = offset / n_variables
    
    # Multiplicación matricial: Valores WoE * Coeficientes
    df_scores_variable = X_woe * coeficientes
    
    # Añadir constantes y multiplicar por factor
    df_scores_variable = (df_scores_variable + contribucion_intercepto) * factor
    df_scores_variable += contribucion_offset
    
    # Redondear y añadir sufijo '_Score' a los nombres de las columnas
    df_scores_variable = np.round(df_scores_variable).astype(int)
    df_scores_variable.columns = [f"{col}_Score" for col in df_scores_variable.columns]
    
    # Calcular el score sumado a nivel cliente
    score_sumado = df_scores_variable.sum(axis=1)
    
    return df_scores_variable, score_sumado

# ##################################################################################### 
#   4. La Función Orquestadora (El Pipeline Final)
#   Ensambla todas las funciones anteriores en una sola tabla de salida, perfecta para análisis, auditoría regulatoria o ingesta en bases de datos.
# #####################################################################################
def scorecard_pipeline(X_test, X_test_woe, y_test, model, cutoff, target_score=600, target_odds=50, pdo=20):
    """
    Orquesta el cálculo completo del Scorecard para un conjunto de datos, 
    garantizando explicabilidad total y transparencia por variable.
    
    Retorna:
    Un DataFrame consolidado con datos originales, transformados, probabilidades, 
    clasificación, desglose de puntos por variable y comparación de Scores finales.
    """
    # 1. Renombrar sufijos para evitar conflictos de nombres entre Original y WoE
    X_test_renamed = X_test.add_suffix('_Original')
    X_test_woe_renamed = X_test_woe.add_suffix('_WoE')
    
    # 2. Calcular Parámetros Base
    factor, offset = calcular_parametros_calibracion(target_score, target_odds, pdo)
    
    # 3. Calcular Probabilidades y Clasificación
    pd_0, pd_1 = calcular_probabilidades(model, X_test_woe)
    pred_clasificacion = clasificar_clientes(pd_1, cutoff)
    
    # 4. Calcular el Score Global usando la PD
    score_pd = calcular_score_desde_pd(pd_1, factor, offset)
    
    # 5. Calcular los Puntos Desagregados por Variable y la Sumatoria
    df_scores_variables, score_sumado = aplicar_score_por_variable(X_test_woe, model, factor, offset)
    
    # 6. Ensamblar la Tabla Maestra (Explicabilidad Total)
    df_final = pd.concat([X_test_renamed, X_test_woe_renamed], axis=1)
    
    # Añadir metadata de calibración
    df_final['Factor_Calculado'] = factor
    df_final['Offset_Calculado'] = offset
    
    # Añadir Probabilidades y Resultados
    df_final['Target_Real'] = y_test
    df_final['Clasificacion_Pred'] = pred_clasificacion
    df_final['PD_0_Good'] = pd_0
    df_final['PD_1_Bad'] = pd_1
    
    # Añadir desglose de puntos
    df_final = pd.concat([df_final, df_scores_variables], axis=1)
    
    # Añadir Comparativa Final de Scores
    df_final['Score_Global_PD'] = score_pd
    df_final['Score_Suma_Variables'] = score_sumado
    
    return df_final


