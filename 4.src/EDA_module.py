import pandas as pd
import numpy as np
from IPython.display import display, HTML

import warnings

warnings.filterwarnings('ignore')


def dataframe_report(
    df,
    quasi_constant_threshold=0.95,
    id_threshold=0.95
):
    """
    Matriz Maestra de Calidad de Datos.
    Parameters
    ----------
    df : pd.DataFrame
    quasi_constant_threshold : float
        Umbral para detectar variables cuasi-constantes.
    id_threshold : float
        Umbral para detectar posibles IDs.
    Returns
    -------
    report_columns : pd.DataFrame
    report_general : pd.DataFrame
    """
    total_rows = len(df)
    rows = []

    for col in df.columns:
        s = df[col]
        dtype = str(s.dtype)
        total_values = total_rows
        non_nulls = s.notna().sum()
        nulls = s.isna().sum()
        pct_non_nulls = round(non_nulls / total_rows * 100, 2)
        pct_nulls = round(nulls / total_rows * 100, 2)
        unique_values = s.nunique(dropna=True)

        pct_cardinality = round(
            unique_values / total_rows * 100,
            2
        )

        memory_mb = round(
            s.memory_usage(deep=True) / 1024**2,
            4
        )

        example_value = (
            s.dropna().iloc[0]
            if non_nulls > 0
            else np.nan
        )

        # =====================================================
        # CONSTANTES
        # =====================================================
        is_constant = unique_values <= 1

        dominant_value = np.nan
        dominant_pct = np.nan
        is_quasi_constant = False

        if non_nulls > 0:
            vc = s.value_counts(
                normalize=True,
                dropna=False
            )

            if len(vc) > 0:
                dominant_value = vc.index[0]
                dominant_pct = round(
                    vc.iloc[0] * 100,
                    2
                )
                is_quasi_constant = (
                    vc.iloc[0]
                    >= quasi_constant_threshold
                )

        # =====================================================
        # POSIBLE ID
        # =====================================================
        is_possible_id = (
            pct_cardinality >= id_threshold * 100
        )

        # =====================================================
        # NUMERICOS
        # =====================================================
        pct_zeros = np.nan
        outliers = np.nan
        pct_outliers = np.nan

        min_value = np.nan
        p01 = np.nan
        p05 = np.nan
        p25 = np.nan
        p50 = np.nan
        p75 = np.nan
        p95 = np.nan
        p99 = np.nan
        max_value = np.nan

        mean_value = np.nan
        std_value = np.nan

        skewness = np.nan
        kurtosis = np.nan

        if pd.api.types.is_numeric_dtype(s):
            pct_zeros = round(
                (s == 0).mean() * 100,
                2
            )
            clean = s.dropna()

            if len(clean) > 0:
                min_value = clean.min()
                p01 = clean.quantile(0.01)
                p05 = clean.quantile(0.05)
                p25 = clean.quantile(0.25)
                p50 = clean.quantile(0.50)
                p75 = clean.quantile(0.75)
                p95 = clean.quantile(0.95)
                p99 = clean.quantile(0.99)
                max_value = clean.max()
                mean_value = clean.mean()
                std_value = clean.std()
                skewness = clean.skew()
                kurtosis = clean.kurtosis()

                # OUTLIERS IQR
                q1 = clean.quantile(0.25)
                q3 = clean.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr

                outliers = (
                    (
                        (clean < lower)                        |
                        (clean > upper)
                    )
                ).sum()

                pct_outliers = round(
                    outliers / len(clean) * 100,
                    2
                )

        # =====================================================
        # DATETIME
        # =====================================================
        date_min = np.nan
        date_max = np.nan
        date_range_days = np.nan

        if pd.api.types.is_datetime64_any_dtype(s):
            clean = s.dropna()
            if len(clean) > 0:
                date_min = clean.min()
                date_max = clean.max()
                date_range_days = (
                    date_max - date_min
                ).days

        # =====================================================
        # SCORE CALIDAD
        # =====================================================
        quality_score = 100
        quality_score -= pct_nulls * 0.5
        if is_constant:
            quality_score -= 20
        if is_quasi_constant:
            quality_score -= 10
        if (
            pd.notna(pct_outliers)
            and pct_outliers > 20
        ):
            quality_score -= 10
        if is_possible_id:
            quality_score -= 10
        quality_score = max(
            round(quality_score, 2),
            0
        )

        rows.append({
            'variable': col,
            'dtype': dtype,
            'total_valores': total_values,
            'no_nulos': non_nulls,
            'pct_no_nulos': pct_non_nulls,
            'nulos': nulls,
            'pct_nulos': pct_nulls,
            'valores_unicos': unique_values,
            'pct_cardinalidad': pct_cardinality,
            'memoria_MB': memory_mb,
            'ejemplo_valor': example_value,
            'constante': is_constant,
            'quasi_constante': is_quasi_constant,
            'posible_id': is_possible_id,
            'categoria_dominante': dominant_value,
            'pct_categoria_dom': dominant_pct,
            'pct_ceros': pct_zeros,
            'outliers': outliers,
            'pct_outliers': pct_outliers,
            'min': min_value,
            'p01': p01,
            'p05': p05,
            'p25': p25,
            'p50': p50,
            'p75': p75,
            'p95': p95,
            'p99': p99,
            'max': max_value,
            'mean': mean_value,
            'std': std_value,
            'skew': skewness,
            'kurtosis': kurtosis,
            'fecha_min': date_min,
            'fecha_max': date_max,
            'rango_dias': date_range_days,
            'quality_score': quality_score
        })
    report_columns = pd.DataFrame(rows)

    # =========================================================
    # RESUMEN GENERAL
    # =========================================================
    total_memory = round(
        df.memory_usage(deep=True).sum()
        / 1024**2,
        4
    )
    n_numeric = len(
        df.select_dtypes(
            include=np.number
        ).columns
    )
    n_categorical = len(
        df.select_dtypes(
            include=['object', 'category', 'string']
        ).columns
    )
    n_datetime = len(
        df.select_dtypes(
            include=['datetime']
        ).columns
    )
    duplicated_rows = df.duplicated().sum()
    duplicated_pct = round(
        duplicated_rows / total_rows * 100,
        2
    )
    report_general = pd.DataFrame({
        'metrica': [
            'Filas',
            'Columnas',
            'Variables numéricas',
            'Variables categóricas',
            'Variables datetime',
            'Memoria total (MB)',
            'Registros duplicados',
            '% registros duplicados',
            'Variables constantes',
            'Variables quasi-constantes',
            'Posibles IDs',
            'Variables con nulos',
            'Variables con outliers'
        ],
        'valor': [
            total_rows,
            len(df.columns),
            n_numeric,
            n_categorical,
            n_datetime,
            total_memory,
            duplicated_rows,
            duplicated_pct,
            report_columns['constante'].sum(),
            report_columns['quasi_constante'].sum(),
            report_columns['posible_id'].sum(),
            (report_columns['pct_nulos'] > 0).sum(),

            (
                report_columns['pct_outliers']
                .fillna(0)
                .gt(0)
            ).sum()

        ]

    })

    return report_columns, report_general





def show_report(df, return_data=False):

    df_info, df_info_gral = dataframe_report(df)

    display(HTML("""
    <h1 style='color:#1f77b4'>
    📊 DATA QUALITY REPORT
    </h1>
    <hr>
    """))

    display(
        df_info_gral.style
        .hide(axis='index')
        .set_caption("Resumen General")
    )

    display(HTML("<br>"))

    display(
        df_info.style
        .background_gradient(
            subset=['pct_no_nulos'],
            cmap='Greens'
        )
        .background_gradient(
            subset=['pct_nulos'],
            cmap='Reds'
        )
        .format({
            'pct_no_nulos':'{:.2f}%',
            'pct_nulos':'{:.2f}%',
            'memoria_MB':'{:.4f}'
        })
        .set_caption("Detalle por Variable")
    )

    if return_data:
        return df_info, df_info_gral





def optimize_dataframe(
    df,
    category_threshold=0.5,
    convert_datetime=True,
    verbose=True
):
    """
    Optimiza el uso de memoria de un DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
    category_threshold : float, default=0.5
        Si cardinalidad/filas < threshold,
        convierte object -> category.
    convert_datetime : bool
        Intenta detectar fechas.
    verbose : bool

    Returns
    -------
    pd.DataFrame
    """

    df = df.copy()

    mem_before = df.memory_usage(deep=True).sum() / 1024**2

    for col in df.columns:

        col_type = df[col].dtype

        # -------------------------
        # Integers
        # -------------------------
        if pd.api.types.is_integer_dtype(col_type):

            c_min = df[col].min()
            c_max = df[col].max()

            if c_min >= np.iinfo(np.int8).min and c_max <= np.iinfo(np.int8).max:
                df[col] = df[col].astype(np.int8)

            elif c_min >= np.iinfo(np.int16).min and c_max <= np.iinfo(np.int16).max:
                df[col] = df[col].astype(np.int16)

            elif c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                df[col] = df[col].astype(np.int32)

        # -------------------------
        # Floats
        # -------------------------
        elif pd.api.types.is_float_dtype(col_type):

            c_min = df[col].min()
            c_max = df[col].max()

            if (
                c_min > np.finfo(np.float32).min and
                c_max < np.finfo(np.float32).max
            ):
                df[col] = df[col].astype(np.float32)

        # -------------------------
        # Object
        # -------------------------
        elif col_type == "object":

            n_unique = df[col].nunique(dropna=False)
            ratio = n_unique / len(df)

            # Intentar datetime
            if convert_datetime:

                try:
                    converted = pd.to_datetime(
                        df[col],
                        errors='raise'
                    )

                    success_ratio = converted.notna().mean()

                    if success_ratio > 0.95:
                        df[col] = converted
                        continue

                except:
                    pass

            # Convertir a category
            if ratio < category_threshold:
                df[col] = df[col].astype('category')

    mem_after = df.memory_usage(deep=True).sum() / 1024**2

    reduction = (
        (mem_before - mem_after)
        / mem_before
        * 100
    )

    if verbose:

        print("=" * 60)
        print("OPTIMIZACIÓN DE MEMORIA")
        print("=" * 60)
        print(f"Memoria antes : {mem_before:,.2f} MB")
        print(f"Memoria después: {mem_after:,.2f} MB")
        print(f"Reducción      : {reduction:,.2f}%")
        print("=" * 60)

    return df