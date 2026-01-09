from scapy.all import rdpcap, IP, TCP, UDP
import pandas as pd
import numpy as np
import sys
from collections import defaultdict

def flow_key(p):
    if not p.haslayer(IP):
        return None
    ip = p[IP]
    proto = "OTHER"
    sport = dport = 0
    if p.haslayer(TCP):
        proto = "TCP"
        sport = int(p[TCP].sport)
        dport = int(p[TCP].dport)
    elif p.haslayer(UDP):
        proto = "UDP"
        sport = int(p[UDP].sport)
        dport = int(p[UDP].dport)
    return (ip.src, ip.dst, sport, dport, proto)

def main():
    if len(sys.argv) < 3:
        print("Usage: python pcap_to_flows.py <pcap> <out_csv>")
        sys.exit(1)

    pcap_path = sys.argv[1]
    out_csv = sys.argv[2]

    pkts = rdpcap(pcap_path)
    flows = defaultdict(lambda: {
        "pkt_count": 0,
        "total_bytes": 0,
        "start": None,
        "end": None,
        "tcp": 0,
        "udp": 0,
        "sizes": []
    })

    for p in pkts:
        k = flow_key(p)
        if k is None:
            continue
        t = float(getattr(p, "time", 0.0))
        sz = len(p)

        f = flows[k]
        f["pkt_count"] += 1
        f["total_bytes"] += sz
        f["sizes"].append(sz)
        if f["start"] is None or t < f["start"]:
            f["start"] = t
        if f["end"] is None or t > f["end"]:
            f["end"] = t

        if p.haslayer(TCP):
            f["tcp"] += 1
        elif p.haslayer(UDP):
            f["udp"] += 1

    rows = []
    for (src, dst, sport, dport, proto), f in flows.items():
        dur = (f["end"] - f["start"]) if (f["start"] is not None and f["end"] is not None and f["end"] > f["start"]) else 0.0001
        pkt = f["pkt_count"]
        byt = f["total_bytes"]
        sizes = f["sizes"]

        rows.append({
            "src": src,
            "dst": dst,
            "sport": sport,
            "dport": dport,
            "proto": proto,
            "pkt_count": pkt,
            "total_bytes": byt,
            "duration": float(dur),
            "packets_per_sec": float(pkt/dur),
            "bytes_per_sec": float(byt/dur),
            "mean_pkt_size": float(np.mean(sizes)) if sizes else 0.0,
            "tcp_ratio": float(f["tcp"]/pkt) if pkt else 0.0,
            "udp_ratio": float(f["udp"]/pkt) if pkt else 0.0,
            "label": 0
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print("[OK] wrote", out_csv, "rows=", len(df))
    print(df.head().to_string(index=False))

if __name__ == "__main__":
    main()
