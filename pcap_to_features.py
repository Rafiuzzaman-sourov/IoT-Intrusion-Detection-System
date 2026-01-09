from scapy.all import rdpcap, TCP, UDP, IP
import pandas as pd
import numpy as np
import sys
from pathlib import Path

def extract_features(pcap_path: str):
    pkts = rdpcap(pcap_path)
    if len(pkts) == 0:
        raise ValueError("No packets found in pcap")

    times = []
    sizes = []
    tcp = 0
    udp = 0
    src_ports = set()
    dst_ports = set()

    for p in pkts:
        # timestamp + size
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
    duration = max(times) - min(times) if len(times) > 1 else 0.0001

    pps = pkt_count / duration
    bps = total_bytes / duration
    mean_pkt = float(np.mean(sizes))

    tcp_ratio = tcp / pkt_count
    udp_ratio = udp / pkt_count

    feats = {
        "pkt_count": pkt_count,
        "total_bytes": total_bytes,
        "duration": float(duration),
        "packets_per_sec": float(pps),
        "bytes_per_sec": float(bps),
        "mean_pkt_size": mean_pkt,
        "tcp_ratio": float(tcp_ratio),
        "udp_ratio": float(udp_ratio),
        "unique_src_ports": len(src_ports),
        "unique_dst_ports": len(dst_ports),
    }
    return feats

def main():
    if len(sys.argv) < 2:
        print("Usage: python pcap_to_features.py <pcap_file> [out_csv]")
        sys.exit(1)

    pcap_file = sys.argv[1]
    out_csv = sys.argv[2] if len(sys.argv) > 2 else "real_features.csv"

    feats = extract_features(pcap_file)
    df = pd.DataFrame([feats])
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print("[OK] wrote:", out_csv)
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
