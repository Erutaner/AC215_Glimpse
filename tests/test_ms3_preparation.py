"""Guard image-grouped split membership and downloader byte-range resumption."""
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def module(name):
    path = Path(__file__).resolve().parents[1] / 'scripts/ms3' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_openai_clip_uses_training_activation():
    from glimpse_eval.models import REGISTRY
    assert REGISTRY['clip-vit-b32'] == ('ViT-B-32-quickgelu', 'openai')
    assert REGISTRY['clip-vit-l14'] == ('ViT-L-14-quickgelu', 'openai')


def test_split_keeps_all_captions_and_is_order_independent():
    records = [dict(image_id=str(i), captions=[f'{i}-a', f'{i}-b']) for i in range(1001)]
    split = module('prepare_textcaps').split_records
    actual = split(records)
    assert actual == split(list(reversed(records)))
    assert [len(actual[k]) for k in ('train', 'development', 'smoke100')] == [900, 101, 100]
    train = {r['image_id'] for r in actual['train']}
    dev = {r['image_id'] for r in actual['development']}
    assert not train & dev
    assert train | dev == {r['image_id'] for r in records}
    assert {r['image_id'] for r in actual['smoke100']} <= dev
    for r in actual['train'] + actual['development']:
        assert r['captions'] == [r['image_id'] + '-a', r['image_id'] + '-b']


def test_ranged_download_resumes_existing_prefix_and_partial_chunk(tmp_path):
    payload = bytes(range(256)) * 16
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            start, end = map(int, self.headers['Range'].removeprefix('bytes=').split('-'))
            seen.append((start, end))
            body = payload[start:end+1]
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{end}/{len(payload)}')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f'http://127.0.0.1:{server.server_port}/data'
        partial = tmp_path / 'data.part'
        partial.write_bytes(payload[:100])
        partial.with_suffix('.ranges.json').write_text(json.dumps(dict(
            url=url, size=len(payload), prefix=100, ranges=[[100, len(payload)-1]])))
        partial.with_suffix('.range-100').write_bytes(payload[100:300])
        module('download').parallel_download(url, partial, len(payload))
        assert seen == [(300, len(payload)-1)]
        assert partial.read_bytes() == payload
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
