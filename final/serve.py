# serve.py
import numpy as np, pandas as pd
from artifacts import load_artifacts
from features import add_date_features, add_lags, add_roll_means, add_ewm, one_hot_fixed

# A minimal history store: pass a DataFrame with historical sales for all store-item pairs up to prediction start-1
def build_features_for_inference(history_df, request_df, onehot_spec, fe_cfg):
    df = pd.concat([history_df, request_df], ignore_index=True, sort=False)
    df['date'] = pd.to_datetime(df['date'])
    df = add_date_features(df)
    df = add_lags(df, fe_cfg["keys"], fe_cfg["target"], fe_cfg["lags"])
    df = add_roll_means(df, fe_cfg["keys"], fe_cfg["target"], fe_cfg["roll_windows"])
    df = add_ewm(df, fe_cfg["keys"], fe_cfg["target"], fe_cfg["ewm_alphas"], fe_cfg["ewm_lags"])
    df = one_hot_fixed(df, ["day_of_week","month"], onehot_spec)
    return df

def predict(request_df, history_df, artifacts_path="artifacts"):
    model, cols, onehot_spec, fe_cfg = load_artifacts(artifacts_path)
    # request_df: columns ['date','store','item']; no sales provided
    df = build_features_for_inference(history_df, request_df, onehot_spec, fe_cfg)
    # keep only rows from request_df for prediction
    mask_req = df.index.isin(range(len(history_df), len(history_df)+len(request_df)))
    X = df.loc[mask_req, cols].copy()
    # Fill any missing engineered columns consistently
    for c in cols:
        if c not in X: X[c] = 0
    X = X[cols]
    y_log = model.predict(X, num_iteration=model.best_iteration)
    y = np.expm1(y_log)
    out = request_df.copy()
    out['pred_sales'] = y
    return out
