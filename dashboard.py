from flask import Flask, jsonify
from pathlib import Path
import time

app = Flask(__name__)

LOG_FILE = Path("alerts.log")
MAX_LINES = 200

HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>GenEdgeGuard Dashboard</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 20px; }
    .card { padding: 12px; border: 1px solid #ddd; border-radius: 10px; margin-bottom: 12px; }
    .ok { color: #0a7; font-weight: bold; }
    .alert { color: #c00; font-weight: bold; }
    pre { background: #f7f7f7; padding: 12px; border-radius: 10px; overflow-x: auto; }
    .muted { color: #666; }
  </style>
</head>
<body>
  <h2>GenEdgeGuard Dashboard</h2>

  <div class="card">
    <div>Status: <span id="status" class="muted">Loading...</span></div>
    <div class="muted">Auto refresh: every 5s</div>
  </div>

  <div class="card">
    <h3>Recent Alerts (alerts.log)</h3>
    <pre id="log">Loading...</pre>
  </div>

<script>
async function refresh() {
  const res = await fetch("/api/log");
  const data = await res.json();

  const status = document.getElementById("status");
  if (data.last_alert_seconds_ago === null) {
    status.textContent = "OK (no alerts yet)";
    status.className = "ok";
  } else if (data.last_alert_seconds_ago <= 60) {
    status.textContent = "ALERT (recent)";
    status.className = "alert";
  } else {
    status.textContent = "OK (last alert " + data.last_alert_seconds_ago + "s ago)";
    status.className = "ok";
  }

  document.getElementById("log").textContent = (data.lines.length ? data.lines.join("\\n") : "(no alerts logged yet)");
}

refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""

def tail_lines(path: Path, n: int):
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()
    return lines[-n:]

def last_alert_age_seconds(lines):
    # format: [YYYY-MM-DD HH:MM:SS] ...
    if not lines:
        return None
    last = lines[-1]
    try:
        ts = last.split("]")[0].strip("[")
        t = time.mktime(time.strptime(ts, "%Y-%m-%d %H:%M:%S"))
        return int(time.time() - t)
    except Exception:
        return None

@app.get("/")
def home():
    return HTML

@app.get("/api/log")
def api_log():
    lines = tail_lines(LOG_FILE, MAX_LINES)
    age = last_alert_age_seconds(lines)
    return jsonify({"lines": lines, "last_alert_seconds_ago": age})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)
