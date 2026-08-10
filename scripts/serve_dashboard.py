"""
IMDB Analysis Dashboard Generator & Server
===========================================
Generates/serves a self-contained HTML dashboard from all analysis outputs
and serves it on http://localhost:8080
"""

import base64
import os
import sys
import http.server
import socketserver
import threading
import webbrowser
from pathlib import Path

# Paths relative to script directory
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
PLOTS_DIR = PROJECT_DIR / "outputs" / "plots"
HTML_PATH = PROJECT_DIR / "dashboard.html"

REQUIRED_PLOTS = [
    "imdb_score_distribution.png",
    "actual_vs_predicted_model3.png",
    "rmse_comparison.png",
    "genre_vs_imdb.png",
    "regression_leaderboard.png",
    "classification_leaderboard.png",
    "feature_importance.png",
    "confusion_matrix.png",
    "roc_curves.png",
    "cross_validation.png",
    "master_leaderboard.png",
]

def img_b64(filename):
    path = PLOTS_DIR / filename
    if path.exists():
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return ""

imgs = {p: img_b64(p) for p in REQUIRED_PLOTS}

# Serve dashboard
PORT = 8080
os.chdir(PROJECT_DIR)

class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

print(f"\n  Starting server at http://localhost:{PORT}/dashboard.html ...")
print(f"  Press Ctrl+C to stop.\n")

def open_browser():
    import time; time.sleep(1.2)
    webbrowser.open(f"http://localhost:{PORT}/dashboard.html")

threading.Thread(target=open_browser, daemon=True).start()

with socketserver.TCPServer(("", PORT), Handler) as httpd:
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n  Server stopped.")
