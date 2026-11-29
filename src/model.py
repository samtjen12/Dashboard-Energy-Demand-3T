"""Persiapan data dan model final WP5 (sama dengan notebook WP5_Modelling_Lengkap.ipynb).

Model final memakai hyperparameter terbaik hasil Grid Search bersarang
(GroupKFold 5 lipatan per provinsi, skor MAE) pada seluruh data 2016–2025.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
MODELS = ['Ridge', 'Random Forest', 'XGBoost']
FITUR = {
    'growth_lag1': 'Pertumbuhan kWh tahun lalu',
    'cust_growth_l1': 'Pertumbuhan pelanggan',
    'rasio_gap_l1': 'Kesenjangan elektrifikasi',
    'share_RT_l1': 'Porsi rumah tangga',
    'share_industri_l1': 'Porsi industri',
    'log_kwh_RT_l1': 'log kWh/pelanggan RT',
    'kva_per_cust_l1': 'kVA per pelanggan',
    'is_3T': 'Wilayah 3T',
}
F = list(FITUR)
BASIS = ['cust_growth', 'rasio_gap', 'share_RT', 'share_industri', 'log_kwh_RT', 'kva_per_cust']

# Hyperparameter terbaik (Grid Search pada seluruh data)
HYPERPARAMETER = {
    'Ridge': {'alpha': 100},
    'Random Forest': {'n_estimators': 500, 'max_depth': 3, 'min_samples_leaf': 3, 'max_features': 0.5},
    'XGBoost': {'n_estimators': 200, 'max_depth': 2, 'learning_rate': 0.01, 'subsample': 1.0,
                'colsample_bytree': 0.8, 'reg_lambda': 5},
}


def siapkan_fitur(df: pd.DataFrame) -> pd.DataFrame:
    """Target = pertumbuhan kWh terjual; 8 fitur lag-1 (tahun sebelumnya)."""
    df = df.sort_values(['provinsi', 'tahun']).reset_index(drop=True).copy()
    g = df.groupby('provinsi')
    df['growth'] = g.terjual_GWh_total.pct_change()
    df['cust_growth'] = g.pelanggan_total.pct_change()
    df.loc[df.break_alokasi_unit == 1, ['growth', 'cust_growth']] = np.nan   # perubahan pembagian unit PLN 2019
    df['rasio_gap'] = 100 - df.rasio_elektrifikasi_pct
    df['share_RT'] = df.terjual_GWh_RT / df.terjual_GWh_total
    df['share_industri'] = df.terjual_GWh_industri / df.terjual_GWh_total
    df['log_kwh_RT'] = np.log(df.kWh_per_pelanggan_RT)
    df['kva_per_cust'] = df.daya_tersambung_MVA_total * 1000 / df.pelanggan_total
    g = df.groupby('provinsi')
    df['growth_lag1'] = g.growth.shift(1)
    for c in BASIS:
        df[c + '_l1'] = g[c].shift(1)
    df['GWh_prev'] = g.terjual_GWh_total.shift(1)
    return df


def data_model(df_fitur: pd.DataFrame) -> pd.DataFrame:
    return df_fitur.dropna(subset=['growth'] + F).reset_index(drop=True)


def buat_model(nama: str):
    hp = HYPERPARAMETER[nama]
    if nama == 'Ridge':
        return Pipeline([('scaler', StandardScaler()), ('model', Ridge(alpha=hp['alpha']))])
    if nama == 'Random Forest':
        return RandomForestRegressor(random_state=SEED, n_jobs=-1, **hp)
    return xgb.XGBRegressor(random_state=SEED, n_jobs=-1, **hp)


def latih_semua(data: pd.DataFrame) -> dict:
    return {m: buat_model(m).fit(data[F], data.growth) for m in MODELS}


def fitur_tahun_depan(df_fitur: pd.DataFrame, tahun: int = 2025) -> pd.DataFrame:
    """Baris fitur untuk memprediksi tahun+1: nilai tahun terakhir menjadi lag-1."""
    last = df_fitur[df_fitur.tahun == tahun].copy()
    for c in BASIS:
        last[c + '_l1'] = last[c]
    last['growth_lag1'] = last.growth
    return last


def beban_puncak_mw(gwh, faktor_beban_pct):
    """MW = GWh x 1000 / (faktor beban x 8760 jam)."""
    return gwh * 1000 / (faktor_beban_pct / 100 * 8760)
