# artifacts.py
import json, joblib, lightgbm as lgb
from pathlib import Path

def save_artifacts(model, cols, onehot_spec, fe_cfg, path="artifacts"):
    p = Path(path); p.mkdir(parents=True, exist_ok=True)
    model.save_model(str(p/"lgb_model.txt"))
    (p/"cols.json").write_text(json.dumps(cols))
    (p/"onehot.json").write_text(json.dumps(onehot_spec))
    joblib.dump(fe_cfg, p/"feature_cfg.pkl")

def load_artifacts(path="artifacts"):
    p = Path(path)
    model = lgb.Booster(model_file=str(p/"lgb_model.txt"))
    import json, joblib
    cols = json.loads((p/"cols.json").read_text())
    onehot_spec = json.loads((p/"onehot.json").read_text())
    fe_cfg = joblib.load(p/"feature_cfg.pkl")
    return model, cols, onehot_spec, fe_cfg
