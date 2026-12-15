#!/usr/bin/env python3
"""Servidor local de pruebas para el dashboard (azure/) y el cliente CUDA (cuda/).

Sirve los archivos estáticos de azure/ en http://127.0.0.1:8000 y expone:
  - GET  /api/resultados -> devuelve el historial en JSON (más reciente primero)
  - POST /api/resultados -> recibe {usuario, fase, parametros, resultados} desde kernel.cu
"""

from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "resultados_local.json"
HOST = "127.0.0.1"
PORT = 8000


def load_results():
    if DATA_FILE.exists():
        try:
            return json.loads(DATA_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
    return []


def save_results(items):
    DATA_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BASE_DIR), **kwargs)

    def _send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_GET(self):
        if self.path.split("?")[0] == "/api/resultados":
            self._send_json(load_results(), 200)
            return
        super().do_GET()

    def do_POST(self):
        if self.path.split("?")[0] != "/api/resultados":
            self._send_json({"error": "Endpoint no encontrado"}, 404)
            return

        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            self._send_json({"error": "JSON inválido"}, 400)
            return

        entry = {
            "usuario": str(data.get("usuario", "Anonimo")),
            "fase": str(data.get("fase", "")),
            "parametros": str(data.get("parametros", "")),
            "resultados": str(data.get("resultados", "")),
            "fecha": datetime.now(timezone.utc).isoformat(),
        }

        items = load_results()
        items.insert(0, entry)  # más reciente primero para el dashboard
        save_results(items)

        self._send_json({"ok": True, "saved": entry}, 201)


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), DashboardHandler)
    print(f"Servidor local listo en http://{HOST}:{PORT}")
    print(f"API disponible en  http://{HOST}:{PORT}/api/resultados")
    print("Pulsa Ctrl+C para detenerlo.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")
