#!/usr/bin/env python3
"""Write the lipreading page as a folder of plain files, for any web host to serve.

    python3 training/phone_test/build.py --model data/train/exports/<name> --runtime data/train/ort-web --out data/train/site

The folder holds the page (``index.html``) and its scripts, the exported model, and the runtimes the page runs it
with (docs/TRAINING.md). Nothing in it runs on a server, and the page sends nothing back.

A host of plain files takes none over 100 MB (GitHub Pages), so the large ones are cut into parts, which
``files.json`` lists with each file's size. A part is named after its contents: a browser that has one never
fetches it again, whatever else of the site changed. ``server.py`` serves the same parts for testing.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The page and what it loads, by the names they are served under.
PAGE = {'index.html': 'live.html', **{name: name for name in ('isolate.js', 'sw.js', 'live.js', 'eyes.js', 'mouth.js', 'person.js', 'reading.js',
                                                              'loader.js', 'convert.js')}}
# Of the model's folder and the runtimes', what the page fetches whole.
MODEL = ('export.json', 'pieces.json', 'check.bin')
RUNTIME = ('ort.wasm.min.js', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm', 'vision_bundle.mjs', 'vision_wasm_internal.js',
           'vision_wasm_internal.wasm', 'face_landmarker.task', 'ffmpeg-core.js')
# And what it fetches in parts and keeps (loader.js): the model, what tells faces apart, the video converter.
LARGE = {'model': ('encoder-int8.ort', 'frontend-int8.ort', 'memory.onnx', 'decoder.onnx'),
         'ort': ('face_recognition_sface_2021dec.onnx', 'ffmpeg-core.wasm')}
PART = 48 << 20  # Bytes in a part: under the size GitHub warns about.


def listing(model: Path, runtime: Path):
    """What ``files.json`` says, ``{file: {'bytes': its size, 'parts': [their addresses]}}``, and where each part's
    bytes lie: ``{address: (path, first byte, length)}``."""
    files, places = {}, {}
    for folder, source in (('model', model), ('ort', runtime)):
        for name in LARGE[folder]:
            path, parts = source / name, []
            with open(path, 'rb') as whole:
                while piece := whole.read(PART):
                    address = f'parts/{hashlib.sha256(piece).hexdigest()[:20]}.bin'
                    places[address] = (path, whole.tell() - len(piece), len(piece))
                    parts.append(address)
            files[f'{folder}/{name}'] = {'bytes': path.stat().st_size, 'parts': parts}
    return files, places


def build(model: Path, runtime: Path, out: Path):
    """Write the site to ``out``, in place of the site it held. Entries starting with a dot stay: the folder may be
    a Git checkout of the branch a host publishes."""
    held = [entry for entry in out.iterdir() if not entry.name.startswith('.')] if out.exists() else []
    if held and not (out / 'files.json').exists():
        raise SystemExit(f'{out} holds something other than a site built here')
    for entry in held:
        shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
    for folder in ('model', 'ort', 'parts'):
        (out / folder).mkdir(parents=True)
    for name, source in PAGE.items():
        shutil.copyfile(HERE / source, out / name)
    for folder, source, names in (('model', model, MODEL), ('ort', runtime, RUNTIME)):
        for name in names:
            shutil.copyfile(source / name, out / folder / name)
    files, places = listing(model, runtime)
    for address, (path, first, length) in places.items():
        with open(path, 'rb') as whole:
            whole.seek(first)
            (out / address).write_bytes(whole.read(length))
    (out / 'files.json').write_text(json.dumps(files, indent=1) + '\n')
    (out / '.nojekyll').touch()  # GitHub Pages then serves the files as they are.
    return files


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, required=True, help='Folder training/export.py wrote.')
    parser.add_argument('--runtime', type=Path, required=True, help='Folder with the runtimes (docs/TRAINING.md).')
    parser.add_argument('--out', type=Path, required=True, help='Folder to write the site to.')
    args = parser.parse_args()
    written = build(args.model.resolve(), args.runtime.resolve(), args.out.resolve())
    megabytes = sum(path.stat().st_size for path in args.out.rglob('*') if path.is_file() and '.git' not in path.parts) / 1e6
    print(f'{args.out}: {megabytes:.0f} MB, {sum(len(one["parts"]) for one in written.values())} parts, the largest file {PART >> 20} MB')
