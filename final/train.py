# train.py
import numpy as np, pandas as pd, lightgbm as lgb
from features import add_date_features, add_lags, add_roll_means, add_ewm, one_hot_fixed
from artifacts import save_artifacts

def prepare_training(df):
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = add_date_features(df)
    # feature config to persist
    fe_cfg = {
        "keys": ["store","item"],
        "target": "sales",
        "lags": [91, 98, 105, 112, 119, 126, 182, 364, 546, 728],
        "roll_windows": [365, 546, 730],
        "ewm_alphas": [0.99, 0.95, 0.9, 0.8, 0.7, 0.5],
        "ewm_lags": [91, 98, 105, 112, 180, 270, 365, 546, 728],
        "onehot_cols": ["day_of_week","month"]
    }
    df = add_lags(df, fe_cfg["keys"], fe_cfg["target"], fe_cfg["lags"])
    df = add_roll_means(df, fe_cfg["keys"], fe_cfg["target"], fe_cfg["roll_windows"])
    df = add_ewm(df, fe_cfg["keys"], fe_cfg["target"], fe_cfg["ewm_alphas"], fe_cfg["ewm_lags"])
    # build vocab for one-hots from training
    vocab = {
        "day_of_week": sorted(df["day_of_week"].dropna().unique().tolist()),
        "month": sorted(df["month"].dropna().unique().tolist())
    }
    df = one_hot_fixed(df, fe_cfg["onehot_cols"], vocab)
    # log1p target; remember not to transform at test-time output
    df['sales_log1p'] = np.log1p(df['sales'])
    # choose columns
    drop_cols = ['date','id','sales','year','sales_log1p'] # year excluded like original
    feature_cols = [c for c in df.columns if c not in drop_cols]
    # split train/val by date
    tr = df[df['date'] < "2017-01-01"].copy()
    va = df[(df['date'] >= "2017-01-01") & (df['date'] < "2017-04-01")].copy()
    X_tr, y_tr = tr[feature_cols], tr['sales_log1p']
    X_va, y_va = va[feature_cols], va['sales_log1p']
    return (X_tr, y_tr, X_va, y_va, feature_cols, vocab, fe_cfg, df)

def smape(preds, target):
    n = len(preds)
    mask = ~((preds == 0) & (target == 0))
    preds, target = preds[mask], target[mask]
    num = np.abs(preds-target)
    denom = np.abs(preds)+np.abs(target)
    return (200*np.sum(num/denom))/n

def train_and_save(train_csv, artifacts_path="artifacts"):
    raw = pd.read_csv(train_csv, parse_dates=['date'])
    X_tr, y_tr, X_va, y_va, cols, vocab, fe_cfg, df_all = prepare_training(raw)
    params = {
        'metric': {'mae'},
        'num_leaves': 10,
        'learning_rate': 0.02,
        'feature_fraction': 0.8,
        'max_depth': 5,
        'verbose': 0,
        'num_boost_round': 2000,
        'early_stopping_rounds': 200,
        'nthread': -1
    }
    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=cols)
    dva = lgb.Dataset(X_va, label=y_va, feature_name=cols, reference=dtr)
    model = lgb.train(
        params,
        dtr,
        valid_sets=[dtr, dva],
        num_boost_round=params['num_boost_round'],
        callbacks=[
            lgb.callback.early_stopping(params['early_stopping_rounds']),
            lgb.callback.log_evaluation(period=100)
    ])
    
    yhat_va = model.predict(X_va, num_iteration=model.best_iteration)
    val_smape = smape(np.expm1(yhat_va), np.expm1(y_va.values))
    # retrain on all rows that have sales
    train_full = df_all[~df_all['sales'].isna()].copy()
    X_full, y_full = train_full[cols], train_full['sales_log1p']
    params_full = {
        'metric': {'mae'}, 'num_leaves': 10, 'learning_rate': 0.02,
        'feature_fraction': 0.8, 'max_depth': 5, 'verbose': 0, 'nthread': -1,
        'num_boost_round': model.best_iteration
    }
    dfull = lgb.Dataset(X_full, label=y_full, feature_name=cols)
    final_model = lgb.train(params_full, dfull, num_boost_round=params_full['num_boost_round'])
    # persist artifacts
    onehot_spec = {"day_of_week": vocab["day_of_week"], "month": vocab["month"]}
    fe_cfg["feature_cols"] = cols
    save_artifacts(final_model, cols, onehot_spec, fe_cfg, artifacts_path)
    print(f"Saved artifacts. Validation SMAPE: {val_smape:.3f}")



if __name__ == "__main__":
    train_and_save("data/train.csv")

