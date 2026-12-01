import json
import re
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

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
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler(model, runtime))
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


@pytest.mark.parametrize('path', ['/secret.txt', '/model/../secret.txt', '/model/%2e%2e/secret.txt', '/server.py', '/live.html', '/model/', '/other/export.json'])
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
