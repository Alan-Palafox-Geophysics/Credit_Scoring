import pandas as pd
import numpy as np

import locale


def get_vars( df, features ):
    selected_features = features
    data = df.copy()
    data = df[selected_features].copy()
    return data


#### Procesamiento de la Variable emp_length
def process_emp_length( df ):
    data = df.copy()
    data['emp_length_num'] = (
        data['emp_length']
        .astype(str)
        .replace('nan', '0')
        .replace('< 1 year', '0')
        .str.replace(r'[^0-9]', '', regex=True)
        .replace('', '0')
        .astype(int)
    )
    return data


#### Procesamiento de la Variable issue_d 
def process_issue_d(df):
    data = df.copy()
    try: 
        data['fecha_credito'] = pd.to_datetime(data['issue_d'], format='%b-%y')

    except:
        locale.setlocale(locale.LC_TIME, 'en_US.UTF-8')

        data['fecha_credito'] = pd.to_datetime(
            data['issue_d'],
            format='%b-%y'
        )

    fecha_ref = pd.to_datetime('2022-01-01')

    data['meses_credito'] = (
        (fecha_ref.year - data['fecha_credito'].dt.year) * 12 +
        (fecha_ref.month - data['fecha_credito'].dt.month)
    )

    #data['meses_credito'] = (pd.to_datetime('2022-01-01') - data['fecha_credito']) / 30.4375
    data['meses_credito']
    return data


#### Procesamiento de la Variable earliest_cr_line
def process_earliest_cr_line( df ):
    data = df.copy()
    try:
        data['fecha_lineacredito_inicial'] = pd.to_datetime(data['earliest_cr_line'], format = '%b-%y')

    except:
        locale.setlocale(locale.LC_TIME, 'en_US.UTF-8')

        data['fecha_lineacredito_inicial'] = pd.to_datetime(
            data['earliest_cr_line'],
            format='%b-%y'
        )

    fecha_ref = pd.to_datetime('2022-01-01')

    data['meses_lineacredito'] = (
        (fecha_ref.year - data['fecha_lineacredito_inicial'].dt.year) * 12 +
        (fecha_ref.month - data['fecha_lineacredito_inicial'].dt.month)
    )

    data['meses_lineacredito']
    return data


#### Revolving utilization
def process_revol_bal_ratio( df ):
    data = df.copy()
    data['revol_bal_ratio'] = (
        data['revol_bal']
        / data['total_rev_hi_lim']
    )
    return data


#### Loan to Income
def process_loan_to_income( df ):
    data = df.copy()
    data['loan_to_income'] = (
        data['loan_amnt']
        / data['annual_inc']
    )
    return data


#### Installment to Income
def process_installment_to_income( df ):
    data = df.copy()
    data['installment_to_income'] = (
        data['installment']
        / data['annual_inc']
    )
    return data


#### Función para correr el pre-procesamiento de las variables de risk automáticamente
def pre_processing_risk_vars( df, features ):
    data = df.copy()

    data = get_vars( df, features )
    data = process_emp_length( data )
    data = process_issue_d( data )
    data = process_earliest_cr_line( data )
    data = process_revol_bal_ratio( data )
    data = process_loan_to_income( data )
    data = process_installment_to_income( data )

    return data


############################################################################################
############################################################################################


def get_Default_feature( df ):
    data = df.copy()

    # ==========================================
    # Definición de GOOD y BAD
    # ==========================================

    good_status = [
        'Fully Paid',
        'Does not meet the credit policy. Status:Fully Paid'
    ]

    bad_status = [
        'Charged Off',
        'Default',
        'Does not meet the credit policy. Status:Charged Off'
    ]

    # ==========================================
    # Filtrar únicamente registros GOOD/BAD
    # ==========================================

    data = data[
        data['loan_status'].isin(
            good_status + bad_status
        )
    ].copy()

    # ==========================================
    # Crear target
    # 1 = Bad (Default)
    # 0 = Good
    # ==========================================

    data['target'] = (
        data['loan_status']
        .isin(bad_status)#.isin(good_status)#
        .astype('int8')
    )

    return data


def clean_features_preprocess( df ):
    data = df.copy()
    drop_cols = [
        'emp_length',
        'earliest_cr_line',
        'fecha_lineacredito_inicial',
        'issue_d',
        'fecha_credito',
        'loan_status',
        'grade',
        'initial_list_status'#,
        #'mths_since_last_record',
        #'mths_since_last_major_derog'
    ]

    data.drop(
        columns=drop_cols,
        errors='ignore',
        inplace=True
    )

    return data


def missing_data_analysis( df ):
    data = df.copy()

    # ========================================
    # Variables con significado de negocio
    # ========================================
    special_cols = [
        'mths_since_last_delinq',
        'mths_since_last_record',
        'mths_since_last_major_derog'
    ]

    for col in special_cols:

        data[f'has_{col}'] = (
            data[col]
            .notna()
            .astype('int8')
        )

        data[col] = data[col].fillna(999)

    # ========================================
    # Ingreso
    # ========================================

    data['annual_inc'] = (
        data['annual_inc']
        .fillna(
            data['annual_inc'].median()
        )
    )

    # ========================================
    # Límite revolvente
    # ========================================

    data['total_rev_hi_lim'] = (
        data['total_rev_hi_lim']
        .fillna(
            data['total_rev_hi_lim'].median()
        )
    )

    # ========================================
    # Variables de conteo
    # ========================================

    count_cols = [
        'total_acc',
        'open_acc',
        'delinq_2yrs',
        'inq_last_6mths',
        'pub_rec',
        'emp_length_num'
    ]

    for col in count_cols:

        data[col] = data[col].fillna(0)

    # ========================================
    # Antigüedad crediticia
    # ========================================

    data['meses_lineacredito'] = (
        data['meses_lineacredito']
        .fillna(
            data['meses_lineacredito'].median()
        )
    )

    return data

