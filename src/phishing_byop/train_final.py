"""Train the model used by the Streamlit demo and save it to models/phishing_rf.joblib.

Training data: the cleaned Mendeley data (2020) plus, if present, the cleaned URL-Phish data (2024-25).
The notebooks (03, 04) show that mixing old and new data keeps old performance and matches a new-data-only model on new data.
This final model is trained on ALL available data, so it cannot be scored on held-out data: use the cross-validated results in
reports/ to describe how well it works.

Run from the project root:  python -m phishing_byop.train_final   (with PYTHONPATH=src)
"""
from __future__ import annotations

import datetime as dt
import sys

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

from . import data as D
from . import features as F

MODEL_PATH = D.ROOT / "models" / "phishing_rf.joblib"


def main() -> None:
    parts = [("Mendeley 2020", D.add_keys(D.dedupe(D.load_mendeley())[0]))]
    try:
        parts.append(("URL-Phish 2024-25", D.add_keys(D.dedupe(D.load_url_phish())[0])))
    except FileNotFoundError:
        print("WARNING: URL-Phish not found; training on Mendeley only.", file=sys.stderr)
    X = np.vstack([F.extract_df(d["url"]).to_numpy(float) for _, d in parts])
    y = np.concatenate([d["label"].to_numpy() for _, d in parts])
    model = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, class_weight="balanced",
                                   n_jobs=-1, random_state=42).fit(X, y)
    meta = {"features": F.FEATURE_NAMES, "trained_on": {n: int(len(d)) for n, d in parts}, "n_urls": int(len(y)),
            "phishing_share": float(y.mean()), "trained_at": dt.date.today().isoformat(), "sklearn": sklearn.__version__}
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "meta": meta}, MODEL_PATH, compress=3)
    print(f"saved {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)  {meta['trained_on']}")


if __name__ == "__main__":
    main()
