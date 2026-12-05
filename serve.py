"""Tiny dev server for the demo. Same as `python3 -m http.server`, but tells the browser never to
cache files, so a new step is never mixed with old cached modules. Usage: python3 serve.py [port]"""
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


class NoCache(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store, max-age=0")
        super().end_headers()


port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
print(f"Serving on http://localhost:{port}/demo/ (no caching)")
ThreadingHTTPServer(("0.0.0.0", port), NoCache).serve_forever()
