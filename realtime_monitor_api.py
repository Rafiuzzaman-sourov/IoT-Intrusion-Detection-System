import time, subprocess
from pathlib import Path
import requests
import numpy as np
from scapy.all import rdpcap, TCP, UDP
from datetime import datetime
LOG_FILE = "alerts.log"

# ====== CONFIG ======
IFACE = "wlan0"            # change to eth0 if needed
INTERVAL_SEC = 20          # capture duration each loop
SLEEP_SEC = 2              # rest between loops
API = "http://127.0.0.1:5003/predict"
OUT_DIR = Path("rt_caps")
OUT_DIR.mkdir(exist_ok=True)
# ====================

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
    duration = duration if duration > 0 else 0.0001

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
    }

def capture_once(out_pcap: Path):
    subprocess.run(
        ["sudo", "tcpdump", "-i", IFACE, "-w", str(out_pcap), "-G", str(INTERVAL_SEC), "-W", "1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )

def main():
    print("[RT] API:", API)
    print("[RT] IFACE:", IFACE, "| interval:", INTERVAL_SEC, "sec")
    print("Press Ctrl+C to stop.\n")

    i = 0
    try:
        while True:
            i += 1
            pcap = OUT_DIR / f"cap_{int(time.time())}.pcap"
            capture_once(pcap)

            feats = extract_features(str(pcap))
            if feats is None:
                print(f"[{i}] no packets captured")
                time.sleep(SLEEP_SEC)
                continue

            r = requests.post(API, json={"features": feats}, timeout=10)
            j = r.json()

            status = "ALERT 🚨" if j.get("anomaly") else "OK ✅"

            line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {status} " \
                   f"score={j.get('score'):.6f} thr={j.get('threshold'):.6f} " \
                   f"pkt={feats['pkt_count']} bytes={feats['total_bytes']}"

            print(line)

# log only when alert
            if j.get("anomaly"):
                with open(LOG_FILE, "a") as f:
                    f.write(line + "\n")

            time.sleep(SLEEP_SEC)

    except KeyboardInterrupt:
        print("\n[STOPPED]")

if __name__ == "__main__":
    main()
