#!/usr/bin/env python3
"""Serve the two browser pages for an exported model and record what the speed test reports.

    python3 training/phone_test/server.py --model data/train/exports/<name> --runtime data/train/ort-web

``/live`` reads lips with the exported files, from the device's camera or from a face in a video. All of it
happens in the browser: the page sends nothing back, and takes a video only as a file, which stays on the device.
It is served here as a host of plain files would serve it (``build.py`` writes those files): the large files in
parts, and without the two headers that let a page use several CPU threads, which the page's service worker adds.

``/`` is the speed test: it downloads the same files and times them in the browser on made-up video. It posts its
numbers back, which are appended to ``phone-results.jsonl`` in the model folder: timings and the browser's name,
nothing else. ``--runtime`` holds the files of onnxruntime-web, MediaPipe and the rest (docs/TRAINING.md).

It listens on localhost only. A phone needs HTTPS, which Tailscale gives the tailnet:
``tailscale serve --bg --https=8453 http://127.0.0.1:8471``.
"""
import argparse
import json
import sys
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.phone_test.build import PAGE, listing

HERE = Path(__file__).resolve().parent
# The speed test and its worker (model.js), and the live page with all it loads, which is the site build.py writes.
PAGES = {'': 'index.html', 'index.html': 'index.html', 'model.js': 'model.js', **PAGE, 'live': PAGE['index.html']}


def handler(model: Path, runtime: Path):
    folders = {'model': model, 'ort': runtime}
    files, places = listing(model, runtime)

    class Handler(SimpleHTTPRequestHandler):
        def translate_path(self, path):
            parts = path.split('?')[0].strip('/').split('/')
            if len(parts) == 1 and parts[0] in PAGES:
                return str(HERE / PAGES[parts[0]])
            # One file name inside one of the two folders; anything else is not found.
            if len(parts) == 2 and parts[0] in folders and parts[1] not in ('', '.', '..'):
                return str(folders[parts[0]] / parts[1])
            return str(HERE / 'missing')

        def do_GET(self):
            address = self.path.split('?')[0].strip('/')
            if address == 'files.json':
                self.send_bytes('application/json', json.dumps(files).encode())
            elif address in places:
                path, first, length = places[address]
                with open(path, 'rb') as whole:
                    whole.seek(first)
                    self.send_bytes('application/octet-stream', whole.read(length))
            else:
                super().do_GET()

        def send_bytes(self, kind, body):
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # The browser has gone.

        def do_POST(self):
            if self.path != '/result':
                self.send_error(404)
                return
            body = self.rfile.read(min(int(self.headers.get('Content-Length', 0)), 20000))
            try:
                row = json.loads(body)
            except ValueError:
                self.send_error(400)
                return
            row['received'] = time.strftime('%Y-%m-%d %H:%M:%S')
            with open(model / 'phone-results.jsonl', 'a') as output:
                output.write(json.dumps(row) + '\n')
            self.send_response(204)
            self.end_headers()

        def end_headers(self):
            # Nothing may come from the browser's own cache: a phone once timed the model of an earlier export
            # that way. The pages keep the large files themselves, each part under a name made from its contents.
            self.send_header('Cache-Control', 'no-store')
            super().end_headers()

        def log_message(self, *_):
            pass

    return Handler


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, required=True, help='Folder training/export.py wrote.')
    parser.add_argument('--runtime', type=Path, required=True, help='Folder with the runtimes (docs/TRAINING.md).')
    parser.add_argument('--port', type=int, default=8471)
    args = parser.parse_args()
    ThreadingHTTPServer(('127.0.0.1', args.port), handler(args.model.resolve(), args.runtime.resolve())).serve_forever()
