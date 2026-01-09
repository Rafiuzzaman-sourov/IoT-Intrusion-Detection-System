from scapy.all import rdpcap, TCP, UDP
import pandas as pd
import numpy as np
from pathlib import Path
import glob

def extract_features(pcap_path: str):
    pkts = rdpcap(pcap_path)
    if len(pkts) == 0:
        return None

    times, sizes = [], []
    tcp = udp = 0
    src_ports, dst_ports = set(), set()

    for p in pkts:
        if hasattr(p, "time"):
            times.append(float(p.time))
        sizes.append(len(p))

        if p.haslayer(TCP):
            tcp += 1
            src_ports.add(int(p[TCP].sport))
            dst_ports.add(int(p[TCP].dport))
        elif p.haslayer(UDP):
            udp += 1
            src_ports.add(int(p[UDP].sport))
            dst_ports.add(int(p[UDP].dport))

    pkt_count = len(pkts)
    total_bytes = int(np.sum(sizes))
    duration = (max(times) - min(times)) if len(times) > 1 else 0.0001

    return {
        "pkt_count": pkt_count,
        "total_bytes": total_bytes,
        "duration": float(duration),
        "packets_per_sec": float(pkt_count / duration),
        "bytes_per_sec": float(total_bytes / duration),
        "mean_pkt_size": float(np.mean(sizes)),
        "tcp_ratio": float(tcp / pkt_count),
        "udp_ratio": float(udp / pkt_count),
        "unique_src_ports": int(len(src_ports)),
        "unique_dst_ports": int(len(dst_ports)),
        # benign label for training (anomaly detection: train on normal)
        "label": 0,
        "pcap_file": Path(pcap_path).name,
    }

def main():
    pcaps = sorted(glob.glob("pcaps_more/*.pcap"))
    if not pcaps:
        print("No pcaps found in pcaps/. Run capture step first.")
        return

    rows = []
    for p in pcaps:
        feats = extract_features(p)
        if feats:
            rows.append(feats)

    df = pd.DataFrame(rows)
    Path("dataset").mkdir(parents=True, exist_ok=True)
    out = "dataset/benign_dataset.csv"
    df.to_csv(out, index=False)
    print("[OK] wrote:", out)
    print("rows:", len(df), "cols:", len(df.columns))
    print(df.head().to_string(index=False))

if __name__ == "__main__":
    main()
