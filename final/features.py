# features.py
import numpy as np, pandas as pd

def add_date_features(df):
    df = df.copy()
    df['month'] = df.date.dt.month
    df['day_of_month'] = df.date.dt.day
    df['day_of_year'] = df.date.dt.dayofyear
    df['week_of_year'] = df.date.dt.isocalendar().week.astype(int)
    df['day_of_week'] = df.date.dt.dayofweek
    df['year'] = df.date.dt.year
    df["is_wknd"] = (df.date.dt.weekday // 4).astype(int)
    df['is_month_start'] = df.date.dt.is_month_start.astype(int)
    df['is_month_end'] = df.date.dt.is_month_end.astype(int)
    return df

def random_noise(n): return np.random.normal(scale=1.6, size=(n,))

def add_lags(df, keys, target, lags):
    df = df.sort_values(keys+['date'])
    g = df.groupby(keys)[target]
    for lag in lags:
        df[f'{target}_lag_{lag}'] = g.shift(lag) + random_noise(len(df))
    return df

def add_roll_means(df, keys, target, windows):
    df = df.sort_values(keys+['date'])
    g = df.groupby(keys)[target]
    for w in windows:
        df[f'{target}_roll_mean_{w}'] = g.shift(1).rolling(window=w, min_periods=10, win_type="triang").mean() + random_noise(len(df))
    return df

def add_ewm(df, keys, target, alphas, lags):
    df = df.sort_values(keys+['date'])
    g = df.groupby(keys)[target]
    for a in alphas:
        for lag in lags:
            df[f'{target}_ewm_alpha_{str(a).replace(".","")}_lag_{lag}'] = g.shift(lag).ewm(alpha=a).mean()
    return df

def one_hot_fixed(df, cols, vocab):
    df = df.copy()
    for c in cols:
        cats = vocab[c]
        dummies = pd.get_dummies(df[c], prefix=c)
        # ensure fixed columns
        for col in [f'{c}_{k}' for k in cats]:
            if col not in dummies: dummies[col] = 0
        dummies = dummies[[f'{c}_{k}' for k in cats]]
        df = pd.concat([df.drop(columns=[c]), dummies], axis=1)
    return df
