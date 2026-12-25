"""Local server. Sends the same headers as site/_headers, so local behaves like a real host."""

import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from common import ROOT

HEADERS = [line.strip().split(": ", 1)
           for line in (ROOT / "site" / "_headers").read_text().splitlines()[1:] if line.strip()]


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".js": "text/javascript",
                      ".wasm": "application/wasm", ".onnx": "application/octet-stream"}

    def end_headers(self):
        for name, value in HEADERS:
            self.send_header(name, value)
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


port = int(sys.argv[1]) if len(sys.argv) > 1 else 8144
print(f"page:   http://localhost:{port}/site/\nchecks: http://localhost:{port}/tests/parity.html")
ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=ROOT)).serve_forever()
