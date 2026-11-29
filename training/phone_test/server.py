#!/usr/bin/env python3
"""Serve the browser speed test for an exported model and record what each device reports.

    python3 training/phone_test/server.py --model data/train/exports/<name> --runtime data/train/ort-web

The page downloads the exported files, runs them in the browser on made-up video and posts its
timings back; they are appended to ``phone-results.jsonl`` in the model folder: numbers and the
browser's name, nothing else. ``--runtime`` holds three files of onnxruntime-web (docs/TRAINING.md).
It listens on localhost only. A phone needs HTTPS, which Tailscale gives the tailnet:
``tailscale serve --bg --https=8453 http://127.0.0.1:8471``.
"""
import argparse
import json
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent


def handler(model: Path, runtime: Path):
    folders = {'model': model, 'ort': runtime}

    class Handler(SimpleHTTPRequestHandler):
        def translate_path(self, path):
            parts = path.split('?')[0].strip('/').split('/')
            if parts in ([''], ['index.html']):
                return str(HERE / 'index.html')
            if parts == ['model.js']:  # The worker the page runs the model in.
                return str(HERE / 'model.js')
            # One file name inside one of the two folders; anything else is not found.
            if len(parts) == 2 and parts[0] in folders and parts[1] not in ('', '.', '..'):
                return str(folders[parts[0]] / parts[1])
            return str(HERE / 'missing')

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
            # that way. The page keeps the model itself, under the file's date and size.
            self.send_header('Cache-Control', 'no-store')
            # An isolated page may use several CPU threads.
            self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
            self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
            super().end_headers()

        def log_message(self, *_):
            pass

    return Handler


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, required=True, help='Folder training/export.py wrote.')
    parser.add_argument('--runtime', type=Path, required=True, help='Folder with onnxruntime-web\'s three files.')
    parser.add_argument('--port', type=int, default=8471)
    args = parser.parse_args()
    ThreadingHTTPServer(('127.0.0.1', args.port), handler(args.model.resolve(), args.runtime.resolve())).serve_forever()
