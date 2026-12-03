import json
import re
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from training.phone_test import build
from training.phone_test.server import handler

SITE = build.HERE


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """A model folder and a runtime folder with made-up files, the large ones a little over two parts long."""
    monkeypatch.setattr(build, 'PART', 1000)
    model, runtime = tmp_path / 'model', tmp_path / 'runtime'
    for folder, small in ((model, build.MODEL), (runtime, build.RUNTIME)):
        folder.mkdir()
        for name in small:
            (folder / name).write_text(f'// {name}')
        for number, name in enumerate(build.LARGE['model' if folder == model else 'ort']):
            (folder / name).write_bytes(bytes((number + index) % 251 for index in range(2100 + number)))
    (model / 'export.json').write_text('{"resolution": 64}')
    (runtime / 'portrait.jpg').write_bytes(b'a portrait')
    (tmp_path / 'secret.txt').write_text('not served')
    return model, runtime


@pytest.fixture
def served(folders):
    model, runtime = folders
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler(model, runtime))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{server.server_port}', model
    server.shutdown()


def test_serves_the_pages_the_model_and_the_runtime(served):
    address, _ = served
    page = urllib.request.urlopen(address + '/?auto')
    assert b'Lipreader speed test' in page.read()
    assert b'<title>Lipreader: lip reading in your browser</title>' in urllib.request.urlopen(address + '/live').read()
    # Each worker, and everything a page or a worker loads from here.
    scripts = {name: urllib.request.urlopen(f'{address}/{name}').read().decode()
               for name in ('model.js', 'live.js', 'eyes.js', 'convert.js', 'loader.js', 'reading.js', 'mouth.js', 'person.js', 'isolate.js', 'sw.js')}
    for worker, needs in (('model.js', ['loader.js']), ('live.js', ['loader.js', 'reading.js']), ('eyes.js', ['mouth.js', 'loader.js', 'person.js']), ('convert.js', ['loader.js'])):
        assert re.search(r'importScripts\(([^)]*)\)', scripts[worker]).group(1).replace("'", '').split(', ') == needs
    for either, needs in (('/', ['isolate.js', 'mouth.js']), ('/live', ['isolate.js'])):
        html = urllib.request.urlopen(address + either).read().decode()
        assert re.findall(r'<script src="([^"]+)">', html) == needs
        assert all(worker in scripts for worker in re.findall(r"new Worker\('([^']+)'\)", html))
    # As a host of plain files serves them: without the two headers that give a page several CPU threads, which
    # the pages' service worker adds.
    assert page.headers['Cross-Origin-Opener-Policy'] is None and page.headers['Cross-Origin-Embedder-Policy'] is None
    assert "'Cross-Origin-Opener-Policy', 'same-origin'" in scripts['sw.js'] and "'Cross-Origin-Embedder-Policy', 'require-corp'" in scripts['sw.js']
    assert "register('sw.js')" in scripts['isolate.js']
    assert json.load(urllib.request.urlopen(address + '/model/export.json')) == {'resolution': 64}
    assert urllib.request.urlopen(address + '/ort/portrait.jpg').read() == b'a portrait'
    # Nothing may be kept by the browser's own cache, or a phone can time the model of an earlier export.
    for path in ('/', '/model/export.json', '/ort/portrait.jpg', '/files.json'):
        assert urllib.request.urlopen(address + path).headers['Cache-Control'] == 'no-store'


def test_serves_the_large_files_in_parts(served, folders):
    address, _ = served
    model, runtime = folders
    files = json.load(urllib.request.urlopen(address + '/files.json'))
    assert set(files) == {f'model/{name}' for name in build.LARGE['model']} | {f'ort/{name}' for name in build.LARGE['ort']}
    for file, listed in files.items():
        whole = ((model if file.startswith('model/') else runtime) / file.split('/')[1]).read_bytes()
        parts = [urllib.request.urlopen(f'{address}/{part}').read() for part in listed['parts']]
        assert [len(part) for part in parts] == [1000, 1000, len(whole) - 2000] and b''.join(parts) == whole and listed['bytes'] == len(whole)


@pytest.mark.parametrize('path', ['/secret.txt', '/model/../secret.txt', '/model/%2e%2e/secret.txt', '/server.py', '/build.py', '/live.html', '/model/', '/other/export.json',
                                  '/parts/', '/parts/../secret.txt', '/parts/' + 20 * '0' + '.bin', '/video', '/result'])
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


def test_takes_nothing_but_the_speed_tests_numbers(served, tmp_path):
    """A video, or a link to one, has nowhere to go here: the live page reads files on the device."""
    address, model = served
    for path in ('/video', '/live', '/files.json'):
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(urllib.request.Request(address + path, data=b'{"link": "https://example.com/a.mp4"}', method='POST'))
        assert error.value.code == 404
    assert not (model / 'phone-results.jsonl').exists()


def test_the_live_page_sends_nothing_and_loads_nothing_from_elsewhere():
    """Every file of the site: no request that carries anything, and no address of another site but the links a
    person may follow from the foot of the page."""
    for name in set(build.PAGE.values()):
        text = (SITE / name).read_text()
        for word in ('POST', 'XMLHttpRequest', 'sendBeacon', 'WebSocket', 'EventSource'):
            assert word not in text, (name, word)
        before = re.findall(r'(.{9})https?://', text)
        assert all(found.endswith(('<a href="', "xmlns='")) for found in before), (name, before)
    # The browser itself is told to refuse what is not the site's own: a host can add to a page on its way out.
    policy = re.search(r'<meta http-equiv="Content-Security-Policy" content="([^"]+)">', (SITE / build.PAGE['index.html']).read_text()).group(1)
    assert policy.startswith("default-src 'self' blob: data:;") and 'http' not in policy and '*' not in policy


def test_builds_the_site_as_plain_files(folders, tmp_path):
    model, runtime = folders
    out = tmp_path / 'site'
    (out / '.git').mkdir(parents=True)  # The folder may be a checkout of the branch a host publishes.
    files = build.build(model, runtime, out)
    assert (out / 'index.html').read_bytes() == (SITE / 'live.html').read_bytes()
    assert {path.name for path in out.iterdir()} == {'.git', '.nojekyll', 'files.json', 'model', 'ort', 'parts', *build.PAGE}
    assert {path.name for path in (out / 'model').iterdir()} == set(build.MODEL) and {path.name for path in (out / 'ort').iterdir()} == set(build.RUNTIME)
    assert json.loads((out / 'files.json').read_text()) == files
    for file, listed in files.items():
        whole = ((model if file.startswith('model/') else runtime) / file.split('/')[1]).read_bytes()
        assert b''.join((out / part).read_bytes() for part in listed['parts']) == whole and len(listed['parts']) == 3
    # A part is named after its contents, so two files that share one share its file.
    assert {f'parts/{path.name}' for path in (out / 'parts').iterdir()} == {part for listed in files.values() for part in listed['parts']}
    # Built again after a file changed, the folder holds the new site and nothing of the old one.
    (model / build.LARGE['model'][0]).write_bytes(b'another export')
    (out / 'gone.js').write_text('// of an earlier page')
    again = build.build(model, runtime, out)
    assert not (out / 'gone.js').exists() and (out / '.git').is_dir()
    assert [(out / part).read_bytes() for part in again[f"model/{build.LARGE['model'][0]}"]['parts']] == [b'another export']
    assert {f'parts/{path.name}' for path in (out / 'parts').iterdir()} == {part for listed in again.values() for part in listed['parts']}


def test_does_not_build_over_something_else(folders, tmp_path):
    model, runtime = folders
    (tmp_path / 'notes').mkdir()
    (tmp_path / 'notes' / 'mine.txt').write_text('kept')
    with pytest.raises(SystemExit):
        build.build(model, runtime, tmp_path / 'notes')
    assert (tmp_path / 'notes' / 'mine.txt').read_text() == 'kept'
