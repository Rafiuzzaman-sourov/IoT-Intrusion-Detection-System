# IoT Intrusion Detection System

This is an AI-powered Intrusion Detection System (IDS) designed to identify anomalous network traffic and potential cyber-attacks in IoT environments in real-time. It utilizes a Deep Learning Autoencoder (AE) model to analyze network flows and trigger alerts when suspicious patterns are detected.



## Key Features


**Real-time Monitoring:**  Captures and analyzes live traffic directly from network interfaces (e.g., wlan0)

**AI-Powered Detection:** Uses a PyTorch-based Autoencoder model for high-accuracy anomaly detection.

**Interactive Dashboard:** A Flask-based web interface to visualize live alerts and system status.

**Automated Logging:** Saves all suspicious activities automatically into an alerts.log file for forensic analysis.

**Dynamic Thresholding:** Includes tools to tune and update detection thresholds based on network environment changes.





## System Screenshots

### 1. Real-time Terminal Monitoring

The system scans live traffic and displays OK for normal traffic or ALERT with an anomaly score for suspicious packets.
<img width="968" height="790" alt="Screenshot_2026-01-05_01-16-54" src="https://github.com/user-attachments/assets/c304b588-9508-413e-8e58-c4a3f1546f1c" />






### 2. Web Dashboard

A user-friendly web interface showing recent alerts, including timestamps, scores, packet counts, and byte sizes.

<img width="868" height="837" alt="Screenshot_2026-01-05_01-17-50" src="https://github.com/user-attachments/assets/cba20fbd-37dc-4130-be71-b0a7da0ccd2b" />






### 3. Backend Alert Logs

A view of the Flask server processing incoming detection data and managing the alert history.






<img width="772" height="991" alt="Screenshot_2026-01-05_01-17-39" src="https://github.com/user-attachments/assets/c2b81a31-370e-46f8-9047-cff7c1f48554" />




## Installation & Setup

### 1. Clone the Repository


`git clone https://github.com/Rafiuzzaman-sourov/IoT-Intrusion-Detection-System.git`

`cd IoT-Intrusion-Detection-System`

### 2. Setup Virtual Environment


Activate your existing venv

` source venv/bin/activate `

Install dependencies

`pip install -r requirements.txt`

### 3. Run the Detection Engine

Start the real-time monitor to begin sniffing network traffic:

`sudo python realtime_monitor_api.py`

### 4. Launch the Dashboard

Open another terminal and run the dashboard:

`python dashboard.py`

Then, visit `http://127.0.0.1:8000` in your web browser.
## Tech Stack

    Language: Python

    ML Framework: PyTorch (Autoencoder Model)

    Web Framework: Flask (Dashboard & API)

    Networking: Scapy, PCAP Processing

    OS: Kali Linux

## Contribution

Contributions are welcome! If you have suggestions for improving the detection model or the dashboard, feel free to open an issue or submit a pull request.

Author: `Md Rafiuzzaman Sourov`

Contact: `rafiuzzamansourov@gmail.com`



















