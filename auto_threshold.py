import pandas as pd
import numpy as np
import requests
import joblib

API = "http://127.0.0.1:5003/predict"

def load_rows(path):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in ["label","pcap_file"] if c in df.columns])
    return [r.to_dict() for _, r in df.iterrows()]

def get_scores(rows):
    scores = []
    for row in rows:
        r = requests.post(API, json={"features": row}, timeout=10).json()
        scores.append(float(r["score"]))
    return np.array(scores)

def pick_threshold(benign_scores, heavy_scores, benign_fp_target=0.01):
    # candidate thresholds from benign score percentiles
    # FP target 1% => use 99th percentile
    pct = 100 * (1 - benign_fp_target)
    thr = float(np.percentile(benign_scores, pct))
    # small safety margin
    thr *= 1.10
    heavy_flagged = float(np.mean(heavy_scores >= thr))
    benign_flagged = float(np.mean(benign_scores >= thr))
    return thr, benign_flagged, heavy_flagged

def main():
    benign = load_rows("dataset/benign_dataset.csv")
    heavy  = load_rows("dataset/heavy_dataset.csv")

    bs = get_scores(benign)
    hs = get_scores(heavy)

    thr, bflag, hflag = pick_threshold(bs, hs, benign_fp_target=0.01)

    print("benign scores: min=%.6f p50=%.6f p90=%.6f max=%.6f" % (bs.min(), np.median(bs), np.percentile(bs,90), bs.max()))
    print("heavy  scores: min=%.6f p50=%.6f p90=%.6f max=%.6f" % (hs.min(), np.median(hs), np.percentile(hs,90), hs.max()))
    print("\nSuggested threshold:", thr)
    print("Benign flagged rate:", bflag)
    print("Heavy  flagged rate:", hflag)

    joblib.dump({"threshold": float(thr)}, "threshold.joblib")
    print("\n[OK] Saved threshold.joblib (restart serve_final.py)")

if __name__ == "__main__":
    main()
