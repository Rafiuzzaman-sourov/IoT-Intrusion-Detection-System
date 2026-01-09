import glob
from pathlib import Path
import pandas as pd
import subprocess
import sys

def build(in_glob, out_csv):
    pcaps = sorted(glob.glob(in_glob))
    if not pcaps:
        print("No pcaps found for:", in_glob)
        sys.exit(1)

    all_rows = []
    for p in pcaps:
        tmp = f"dataset/_tmp_{Path(p).stem}_flows.csv"
        subprocess.run(["python", "pcap_to_flows.py", p, tmp], check=True)
        df = pd.read_csv(tmp)
        df["pcap_file"] = Path(p).name
        all_rows.append(df)

    big = pd.concat(all_rows, ignore_index=True)
    big.to_csv(out_csv, index=False)
    print("[OK] wrote", out_csv, "rows=", len(big), "cols=", len(big.columns))
    print(big.head().to_string(index=False))

def main():
    Path("dataset").mkdir(exist_ok=True)
    build("pcaps/*.pcap", "dataset/benign_flows_dataset.csv")
    if Path("pcaps_heavy").exists():
        build("pcaps_heavy/*.pcap", "dataset/heavy_flows_dataset.csv")

if __name__ == "__main__":
    main()
