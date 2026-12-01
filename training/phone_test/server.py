#!/usr/bin/env python3
"""Serve the two browser pages for an exported model and record what each device reports.

    python3 training/phone_test/server.py --model data/train/exports/<name> --runtime data/train/ort-web

``/`` is the speed test: it downloads the exported files and times them in the browser on made-up
video. ``/live`` reads lips with them, from the device's camera or from a face in a video; the
reading is done in the browser. Both post numbers back, which are appended to ``phone-results.jsonl``
in the model folder: timings and the browser's name, nothing else. ``--runtime`` holds the files of
onnxruntime-web and MediaPipe (docs/TRAINING.md).

A browser plays few kinds of video and may not read one from another site, so ``/video`` makes this
server's own copy of a file the browser could not play, or of the video at a link, in the one form
every browser plays. That needs ``ffmpeg``, ``ffprobe`` and, for links, ``yt-dlp`` on the PATH.

It listens on localhost only. A phone needs HTTPS, which Tailscale gives the tailnet:
``tailscale serve --bg --https=8453 http://127.0.0.1:8471``.
"""
import argparse
import json
import re
import secrets
import subprocess
import tempfile
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The two pages, the worker each runs the model in (model.js, live.js), the live page's face worker (eyes.js) and
# what those load.
PAGES = {'': 'index.html', 'index.html': 'index.html', 'live': 'live.html', 'model.js': 'model.js', 'live.js': 'live.js',
         'eyes.js': 'eyes.js', 'loader.js': 'loader.js', 'reading.js': 'reading.js', 'mouth.js': 'mouth.js'}

# What every copy is: whole frames (a camcorder's half-frames joined), the model's 25 frames a second, square
# pixels, video's usual range of grey, and no larger than the pictures the page hands its face tracking (1280 on
# the longer side).
PICTURE = ("bwdif=mode=send_frame:deint=interlaced,fps=25,"
           "scale='2*trunc(iw*sar*min(1,1280/max(iw*sar,ih))/2)':'2*trunc(ih*min(1,1280/max(iw*sar,ih))/2)':out_range=limited,setsar=1")
# High-dynamic-range video (a newer phone's) brought to ordinary brightness first, or its greys come out flat.
# This way gives back the greys of an ordinary video that was made high-range (docs/TRAINING.md).
HDR = 'zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=mobius:desat=0,zscale=t=bt709:m=bt709:r=tv,'
COPY = re.compile(r'[0-9a-f]{32}\.mp4')


class Refused(Exception):
    """No copy can be made. ``reason`` is one of a few fixed phrases; ``detail`` is the tool's own complaint, which
    may name the link, so it is for the person's eyes and not for a report."""

    def __init__(self, reason, detail=''):
        super().__init__(reason)
        self.reason, self.detail = reason, detail


def run(command, heard):
    """Run a tool to its end, giving ``heard`` each line it prints, complaints too. Whether it succeeded.
    When ``heard`` raises, because the page that asked has gone, the tool is stopped."""
    tool = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    try:
        for line in tool.stdout:
            heard(line.strip())
        return tool.wait() == 0
    finally:
        tool.kill()
        tool.wait()


def fetch(link, folder, say):
    """Download the video at ``link`` into ``folder``: a video file's address, or a page of any site yt-dlp knows.
    Pictures only, since no sound is used, and close to the size the page works at. The downloaded file."""
    if not re.match(r'https?://\S+$', link):
        raise Refused('that is not a link')
    complaint = ['']

    def heard(line):
        share = re.fullmatch(r'([\d.]+)%', line)
        if share:
            say(f'Fetching the video… {float(share[1]):.0f}%')
        elif line.startswith('ERROR: '):
            complaint[0] = line[7:].split('. ')[0][:200]  # Its first sentence; the rest is advice on yt-dlp's options.

    say('Fetching the video…')
    done = run(['yt-dlp', '-q', '--progress', '--newline', '--progress-template', '%(progress._percent_str)s',
                '--no-playlist', '--playlist-items', '1', '--match-filter', '!is_live', '--js-runtimes', 'node',
                '-f', 'bv*/b', '-S', 'res:720', '-o', str(folder / 'fetched.%(ext)s'), '--', link], heard)
    found = [path for path in folder.glob('fetched.*') if path.suffix != '.part']
    if not done or not found:
        raise Refused('the link could not be fetched', complaint[0] or 'no video there, or one still being broadcast')
    return found[0]


def convert(source, copy, say):
    """Write the video in ``source``, whatever kind it is, to ``copy`` as H.264 in MP4 without its sound."""
    asked = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'V:0', '-show_entries', 'stream=color_transfer:format=duration',
                            '-of', 'json', str(source)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    try:
        about = json.loads(asked.stdout)
        transfer = about['streams'][0].get('color_transfer')
    except (ValueError, LookupError):
        raise Refused('no video could be read from it') from None
    try:
        seconds = float(about['format']['duration'])
    except (KeyError, ValueError):
        seconds = 0  # Some kinds of file do not say how long they are: then no share done is shown.
    complaint = ['']

    def heard(line):
        if line.startswith('out_time_us=') and seconds and line[12:].isdigit():
            say(f'Converting the video… {min(99, 100 * int(line[12:]) / 1e6 / seconds):.0f}%')
        elif not re.match(r'\w+=', line):
            complaint[0] = line[:300]

    say('Converting the video…')
    pictures = (HDR if transfer in ('smpte2084', 'arib-std-b67') else '') + PICTURE
    if not run(['ffmpeg', '-nostdin', '-v', 'error', '-progress', 'pipe:1', '-i', str(source), '-map', '0:V:0', '-an', '-sn', '-dn',
                '-vf', pictures, '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', '-f', 'mp4', '-y', str(copy)], heard):
        raise Refused('the video could not be converted', complaint[0])


def handler(model: Path, runtime: Path, videos: Path):
    """``videos``: where the copies ``/video`` makes are kept, for a day."""
    folders = {'model': model, 'ort': runtime}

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
            parts = self.path.split('?')[0].strip('/').split('/')
            if len(parts) == 2 and parts[0] == 'video' and COPY.fullmatch(parts[1]):
                self.send_copy(videos / parts[1])
            else:
                super().do_GET()

        def send_copy(self, path):
            """A copy, or the part of it the browser asks for: that is how a video is moved to another moment."""
            try:
                size = path.stat().st_size
            except OSError:
                self.send_error(404)
                return
            first, last = 0, size - 1
            part = re.fullmatch(r'bytes=(\d+)-(\d*)', self.headers.get('Range', ''))
            if part:
                first, last = int(part[1]), min(int(part[2] or last), last)
                if first > last:
                    self.send_error(416)
                    return
            self.send_response(206 if part else 200)
            self.send_header('Content-Type', 'video/mp4')
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(last - first + 1))
            if part:
                self.send_header('Content-Range', f'bytes {first}-{last}/{size}')
            self.end_headers()
            with open(path, 'rb') as copy:
                copy.seek(first)
                left = last - first + 1
                try:
                    while left:
                        left -= self.wfile.write(copy.read(min(left, 1 << 20)))
                except (BrokenPipeError, ConnectionResetError):
                    pass  # The browser has what it wanted.

        def do_POST(self):
            if self.path == '/result':
                self.record()
            elif self.path == '/video':
                self.make_copy()
            else:
                self.send_error(404)

        def record(self):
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

        def make_copy(self):
            """The body is a video file, or as JSON ``{"link": ...}``. The answer is lines of JSON as the work goes:
            ``{"say": ...}`` for the person to read, then ``{"video": <the copy's address>}`` or ``{"failed": <reason>,
            "detail": ...}``. Neither the file nor the link is written to any log."""
            videos.mkdir(mode=0o700, exist_ok=True)
            for old in videos.glob('*.mp4'):
                if time.time() - old.stat().st_mtime > 86400:
                    old.unlink()
            name = f'{secrets.token_hex(16)}.mp4'
            said = [None]

            def say(text):
                if text != said[0]:
                    said[0] = text
                    tell(say=text)

            def tell(**row):
                self.wfile.write((json.dumps(row) + '\n').encode())
                self.wfile.flush()

            try:
                with tempfile.TemporaryDirectory(dir=videos) as folder:
                    # All of the request is read before any of the answer is sent: what passes requests on to here
                    # (Tailscale) may stop sending a file once an answer has begun.
                    left, source = int(self.headers.get('Content-Length', 0)), Path(folder) / 'source'
                    with open(source, 'wb') as output:
                        while left:
                            received = self.rfile.read(min(left, 1 << 20))
                            if not received:
                                return
                            left -= output.write(received)
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/x-ndjson')
                    self.end_headers()
                    try:
                        if self.headers.get('Content-Type') == 'application/json':
                            try:
                                link = str(json.loads(source.read_bytes()[:5000])['link']).strip()
                            except (ValueError, LookupError, TypeError):
                                raise Refused('that is not a link') from None
                            source = fetch(link, Path(folder), say)
                        convert(source, videos / name, say)
                        tell(video=f'video/{name}')
                    except Refused as refused:
                        tell(failed=refused.reason, detail=refused.detail)
            except (BrokenPipeError, ConnectionResetError):
                (videos / name).unlink(missing_ok=True)  # The page that asked has gone.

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
    videos = Path(tempfile.gettempdir()) / 'lipreading-videos'
    ThreadingHTTPServer(('127.0.0.1', args.port), handler(args.model.resolve(), args.runtime.resolve(), videos)).serve_forever()
