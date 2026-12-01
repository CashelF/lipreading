import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from training.phone_test.server import handler


@pytest.fixture
def served(tmp_path):
    model, runtime = tmp_path / 'model', tmp_path / 'runtime'
    model.mkdir()
    runtime.mkdir()
    (model / 'export.json').write_text('{"resolution": 64}')
    (runtime / 'ort.webgpu.min.js').write_text('// runtime')
    (tmp_path / 'secret.txt').write_text('not served')
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler(model, runtime, tmp_path / 'videos'))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{server.server_port}', model
    server.shutdown()


def test_serves_the_page_the_model_and_the_runtime_with_thread_headers(served):
    address, _ = served
    page = urllib.request.urlopen(address + '/?auto')
    assert b'Lipreader speed test' in page.read()
    assert b'Lipreader live test' in urllib.request.urlopen(address + '/live').read()
    # Each worker, and everything a page or a worker loads from here.
    scripts = {name: urllib.request.urlopen(f'{address}/{name}').read().decode() for name in ('model.js', 'live.js', 'eyes.js', 'loader.js', 'reading.js', 'mouth.js')}
    for worker, needs in (('model.js', ['loader.js']), ('live.js', ['loader.js', 'reading.js']), ('eyes.js', ['mouth.js'])):
        assert re.search(r'importScripts\(([^)]*)\)', scripts[worker]).group(1).replace("'", '').split(', ') == needs
    for either, needs in (('/', ['mouth.js']), ('/live', [])):
        html = urllib.request.urlopen(address + either).read().decode()
        assert re.findall(r'<script src="([^"]+)">', html) == needs
        assert all(worker in scripts for worker in re.findall(r"new Worker\('([^']+)'\)", html))
    # Without these two headers a browser gives the page one CPU thread.
    assert page.headers['Cross-Origin-Opener-Policy'] == 'same-origin'
    assert page.headers['Cross-Origin-Embedder-Policy'] == 'require-corp'
    assert json.load(urllib.request.urlopen(address + '/model/export.json')) == {'resolution': 64}
    assert urllib.request.urlopen(address + '/ort/ort.webgpu.min.js').read() == b'// runtime'
    # Nothing may be kept by the browser's own cache, or a phone can time the model of an earlier export.
    for path in ('/', '/model/export.json', '/ort/ort.webgpu.min.js'):
        assert urllib.request.urlopen(address + path).headers['Cache-Control'] == 'no-store'


@pytest.mark.parametrize('path', ['/secret.txt', '/model/../secret.txt', '/model/%2e%2e/secret.txt', '/server.py', '/live.html', '/model/', '/other/export.json',
                                  '/video/../secret.txt', '/video/secret.txt', '/video/' + 32 * '0' + '.mp4'])
def test_serves_nothing_else(served, path):
    address, _ = served
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(address + path)
    assert error.value.code == 404


def test_records_each_report_and_rejects_what_is_not_json(served):
    address, model = served
    send = lambda body, path='/result': urllib.request.urlopen(urllib.request.Request(address + path, data=body, method='POST'))
    assert send(json.dumps({'total_ms_per_video_second': 450}).encode()).status == 204
    assert send(json.dumps({'error': 'out of memory'}).encode()).status == 204
    rows = [json.loads(line) for line in (model / 'phone-results.jsonl').read_text().splitlines()]
    assert [row.get('total_ms_per_video_second') for row in rows] == [450, None] and all('received' in row for row in rows)
    for body, path in ((b'not json', '/result'), (b'{}', '/elsewhere')):
        with pytest.raises(urllib.error.HTTPError):
            send(body, path)
    assert len((model / 'phone-results.jsonl').read_text().splitlines()) == 2


# A browser plays few kinds of video, so /video makes a copy every browser plays: of a file, or of the video at a link.
needs_ffmpeg = pytest.mark.skipif(not (shutil.which('ffmpeg') and shutil.which('ffprobe')), reason='needs ffmpeg and ffprobe')


@pytest.fixture
def clip(tmp_path):
    """Two seconds of a kind no browser plays: MPEG-4 in AVI, 30 frames a second, an odd width, wide pixels, with sound."""
    path = tmp_path / 'clip.avi'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=101x76:rate=30:duration=2', '-f', 'lavfi', '-i', 'sine=duration=2',
                    '-vf', 'setsar=2', '-c:v', 'mpeg4', '-c:a', 'mp2', str(path)], check=True)
    return path


def ask(address, body, kind):
    """What /video answers: its lines, in order."""
    answer = urllib.request.urlopen(urllib.request.Request(address + '/video', data=body, headers={'Content-Type': kind}, method='POST'))
    return [json.loads(line) for line in answer.read().decode().splitlines()]


def facts(path):
    asked = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-show_entries', 'stream=codec_type,codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames,sample_aspect_ratio',
                            '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    return json.loads(asked.stdout)['streams']


@needs_ffmpeg
def test_makes_a_copy_every_browser_plays_and_serves_parts_of_it(served, clip, tmp_path):
    address, _ = served
    *said, last = ask(address, clip.read_bytes(), 'application/octet-stream')
    assert said and all(set(row) == {'say'} and row['say'].startswith('Converting the video') for row in said)
    assert re.fullmatch(r'video/[0-9a-f]{32}\.mp4', last['video'])
    # Only the copy is kept: not the file that was sent.
    assert [path.name for path in (tmp_path / 'videos').iterdir()] == [last['video'].split('/')[1]]
    whole = urllib.request.urlopen(f'{address}/{last["video"]}').read()
    (tmp_path / 'copy.mp4').write_bytes(whole)
    # H.264 pictures and no sound, at the model's 25 frames a second, in square pixels with even sides.
    assert facts(tmp_path / 'copy.mp4') == [{'codec_type': 'video', 'codec_name': 'h264', 'pix_fmt': 'yuv420p', 'width': 202, 'height': 76,
                                             'r_frame_rate': '25/1', 'nb_read_frames': '50', 'sample_aspect_ratio': '1:1'}]
    # A browser moves a video to another moment by asking for a part of the file.
    part = urllib.request.urlopen(urllib.request.Request(f'{address}/{last["video"]}', headers={'Range': 'bytes=100-299'}))
    assert part.status == 206 and part.headers['Content-Range'] == f'bytes 100-299/{len(whole)}' and part.read() == whole[100:300]
    rest = urllib.request.urlopen(urllib.request.Request(f'{address}/{last["video"]}', headers={'Range': f'bytes={len(whole) - 10}-'}))
    assert rest.read() == whole[-10:]
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(urllib.request.Request(f'{address}/{last["video"]}', headers={'Range': f'bytes={len(whole)}-'}))
    assert error.value.code == 416


@needs_ffmpeg
def test_a_large_video_is_copied_no_larger_than_the_page_works_at(served, tmp_path):
    address, _ = served
    big = tmp_path / 'big.mkv'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=1080x1920:rate=25:duration=0.4', '-c:v', 'libx264', '-preset', 'ultrafast', str(big)], check=True)
    last = ask(address, big.read_bytes(), 'application/octet-stream')[-1]
    (picture,) = facts(tmp_path / 'videos' / last['video'].split('/')[1])
    assert (picture['width'], picture['height']) == (720, 1280)


@needs_ffmpeg
@pytest.mark.skipif(not shutil.which('yt-dlp'), reason='needs yt-dlp')
def test_copies_the_video_at_a_link(served, clip, tmp_path):
    address, _ = served
    elsewhere = ThreadingHTTPServer(('127.0.0.1', 0), partial(SimpleHTTPRequestHandler, directory=str(clip.parent)))
    threading.Thread(target=elsewhere.serve_forever, daemon=True).start()
    try:
        *said, last = ask(address, json.dumps({'link': f'http://127.0.0.1:{elsewhere.server_port}/clip.avi'}).encode(), 'application/json')
        gone = ask(address, json.dumps({'link': f'http://127.0.0.1:{elsewhere.server_port}/nothing.avi'}).encode(), 'application/json')[-1]
    finally:
        elsewhere.shutdown()
    assert said[0] == {'say': 'Fetching the video…'} and 'video' in last
    assert [stream['codec_name'] for stream in facts(tmp_path / 'videos' / last['video'].split('/')[1])] == ['h264']
    assert gone['failed'] == 'the link could not be fetched' and gone['detail']


@pytest.mark.parametrize('body,kind,reason', [
    (b'not a video at all', 'application/octet-stream', 'no video could be read from it'),
    (b'{"link": "file:///etc/passwd"}', 'application/json', 'that is not a link'),
    (b'{"link": "https://example.com/a b"}', 'application/json', 'that is not a link'),
    (b'{"address": "https://example.com/a.mp4"}', 'application/json', 'that is not a link'),
    (b'not json', 'application/json', 'that is not a link')])
def test_says_why_no_copy_can_be_made(served, tmp_path, body, kind, reason):
    if kind == 'application/octet-stream' and not shutil.which('ffprobe'):
        pytest.skip('needs ffprobe')
    address, _ = served
    assert ask(address, body, kind)[-1]['failed'] == reason
    assert list((tmp_path / 'videos').iterdir()) == []


def test_copies_are_kept_for_a_day(served, tmp_path):
    address, _ = served
    videos = tmp_path / 'videos'
    videos.mkdir()
    old, recent = videos / (32 * 'a' + '.mp4'), videos / (32 * 'b' + '.mp4')
    for path, hours in ((old, 25), (recent, 23)):
        path.write_bytes(b'a copy')
        os.utime(path, (time.time() - hours * 3600,) * 2)
    ask(address, b'{"link": "not one"}', 'application/json')
    assert [path.name for path in videos.iterdir()] == [recent.name]
    assert urllib.request.urlopen(f'{address}/video/{recent.name}').read() == b'a copy'
