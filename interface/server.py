"""A small web page around engine.py, only reachable from this computer.

Start from the project folder, then open http://localhost:8123
    .venv/Scripts/python.exe interface/server.py
"""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import engine

PAGE = Path(__file__).with_name("page.html")
HERE = {"127.0.0.1", "localhost"}
one_at_a_time = threading.Lock()  # the model can only do one thing at a time


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def from_here(self):
        """Refuse other websites that try to use this page through the browser."""
        origin = self.headers.get("Origin")
        return (urlsplit("//" + self.headers.get("Host", "")).hostname in HERE
                and (origin is None or urlsplit(origin).hostname in HERE))

    def do_GET(self):
        if not self.from_here():
            return self.reply(403, {"error": "Only for this computer."})
        if self.path != "/":
            return self.reply(404, {"error": "Not found."})
        self.reply(200, PAGE.read_bytes(), "text/html")

    def do_POST(self):
        body = self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 100_000))
        if not self.from_here():
            return self.reply(403, {"error": "Only for this computer."})
        jobs = {"/look": lambda a: engine.look(a.get("prompt")),
                "/cells": lambda a: engine.cells(a.get("prompt")),
                "/swap": lambda a: engine.swap(a.get("prompt"), a.get("position"), a.get("word"), a.get("stage"))}
        if self.path not in jobs:
            return self.reply(404, {"error": "Not found."})
        try:
            asked = json.loads(body)
            if not isinstance(asked, dict):
                raise ValueError
            with one_at_a_time:
                result = jobs[self.path](asked)
        except engine.Refused as why:
            return self.reply(400, {"error": str(why)})
        except ValueError:
            return self.reply(400, {"error": "The request could not be read."})
        self.reply(200, result)

    def log_message(self, *_):
        pass  # prompts and requests are not logged


def make_server(port):
    # Only this computer, unless LISTEN says otherwise (needed inside a container, see compose.yaml).
    return ThreadingHTTPServer((os.environ.get("LISTEN", "127.0.0.1"), port), Handler)


if __name__ == "__main__":
    engine.look("The capital city of France is called")  # the page opens with this one, so have it ready
    server = make_server(8123)
    print("Ready: http://localhost:8123  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
