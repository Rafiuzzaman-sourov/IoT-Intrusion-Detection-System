import pandas as pd
import requests

API = "http://127.0.0.1:5002/predict"

def score_csv(path):
    df = pd.read_csv(path)
    df_feat = df.drop(columns=[c for c in ["label","pcap_file"] if c in df.columns])
    scores = []
    for _, row in df_feat.iterrows():
        payload = {"features": row.to_dict()}
        r = requests.post(API, json=payload, timeout=5)
        j = r.json()
        scores.append(j["score"])
    return scores

def summary(name, scores):
    scores = sorted(scores)
    def pct(p):
        k = int((p/100)* (len(scores)-1))
        return scores[k]
    print(f"\n{name}: n={len(scores)}")
    print("  min :", scores[0])
    print("  p50 :", pct(50))
    print("  p90 :", pct(90))
    print("  max :", scores[-1])

def main():
    normal_scores = score_csv("dataset/benign_dataset.csv")
    heavy_scores  = score_csv("dataset/heavy_dataset.csv")

    summary("NORMAL", normal_scores)
    summary("HEAVY ", heavy_scores)

    # How many heavy flagged as anomaly?
    # (API returns threshold too, but here we just read anomaly flags quickly)
    dfh = pd.read_csv("dataset/heavy_dataset.csv")
    dfh_feat = dfh.drop(columns=[c for c in ["label","pcap_file"] if c in dfh.columns])
    anomalies = 0
    for _, row in dfh_feat.iterrows():
        r = requests.post(API, json={"features": row.to_dict()}, timeout=5).json()
        anomalies += 1 if r["anomaly"] else 0
    print(f"\nHEAVY anomaly flags: {anomalies}/{len(dfh_feat)}")

if __name__ == "__main__":
    main()
