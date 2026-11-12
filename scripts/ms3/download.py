"""Resume official TextCaps downloads; verify size and publisher MD5 when supplied."""
import hashlib
import json
import re
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / 'data/textcaps/downloads'
REPORT = ROOT / 'reports/ms3/sources.json'
BASE = 'https://dl.fbaipublicfiles.com/textvqa/'
SOURCES = [f'data/textcaps/TextCaps_0.1_{s}.json' for s in ('train', 'val')] + [
    f'data/TextVQA_Rosetta_OCR_v0.2_{s}.json' for s in ('train', 'val')
] + ['images/train_val_images.zip']


def parallel_download(url, partial, size):
    """Preserve the existing prefix; resume fixed ranges beside it."""
    plan_file = partial.with_suffix('.ranges.json')
    if plan_file.exists():
        plan = json.loads(plan_file.read_text())
        assert plan['url'] == url and plan['size'] == size
    else:
        prefix = partial.stat().st_size if partial.exists() else 0
        plan = dict(url=url, size=size, prefix=prefix,
                    ranges=[(start, min(start + 128 * 1024**2, size) - 1)
                            for start in range(prefix, size, 128 * 1024**2)])
        plan_file.write_text(json.dumps(plan))

    def fetch(item):
        start, end = item
        path = partial.with_suffix(f'.range-{start}')
        count = end - start + 1
        if path.exists() and path.stat().st_size == count:
            return path
        failures = 0
        while True:
            have = path.stat().st_size if path.exists() else 0
            if have == count:
                break
            assert have < count, path
            request_end = min(start + have + 8 * 1024**2 - 1, end)
            request = urllib.request.Request(url, headers={'Range': f'bytes={start + have}-{request_end}'})
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    assert response.status == 206, 'Server ignored byte range'
                    assert response.headers['Content-Range'].startswith(f'bytes {start + have}-{request_end}/')
                    with path.open('ab') as dest:
                        deadline = time.monotonic() + 60
                        while block := response.read1(256 * 1024):
                            dest.write(block)
                            if time.monotonic() > deadline:
                                raise TimeoutError('Transfer exceeded 60 seconds')
                failures = 0
            except (OSError, TimeoutError) as error:
                failures += 1
                if failures == 6:
                    raise
                print(f'Retrying range {start}: {type(error).__name__}', flush=True)
                time.sleep(2)
        assert path.stat().st_size == count, path
        return path

    with ThreadPoolExecutor(max_workers=8) as pool:
        chunks = list(pool.map(fetch, plan['ranges']))
    import shutil
    with partial.open('r+b' if partial.exists() else 'wb') as dest:
        dest.truncate(plan['prefix'])
        dest.seek(plan['prefix'])
        for chunk in chunks:
            with chunk.open('rb') as source:
                shutil.copyfileobj(source, dest, 8 * 1024**2)
    assert partial.stat().st_size == size
    for chunk in chunks:
        chunk.unlink()
    plan_file.unlink()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    records = []
    for source in SOURCES:
        url = BASE + source
        path = DEST / source.split('/')[-1]
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60) as r:
            headers = dict(r.headers)
        lower = {k.lower(): v for k, v in headers.items()}
        size = int(lower['content-length'])
        partial = path.with_suffix(path.suffix + '.part')
        if not path.exists():
            print(f'Downloading/resuming {path.name}: {size:,} bytes', flush=True)
            if size > 1024**3:
                parallel_download(url, partial, size)
            else:
                subprocess.run(['curl.exe', '--fail', '--location', '--silent', '--show-error',
                                '--retry', '5', '--retry-delay', '5', '--continue-at', '-',
                                '--connect-timeout', '30', '--speed-time', '60', '--speed-limit', '1024',
                                '--output', str(partial), url], check=True)
            if partial.stat().st_size != size:
                raise ValueError(f'Incomplete download: {partial}')
            partial.rename(path)
        sha, md5 = hashlib.sha256(), hashlib.md5()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
                sha.update(block)
                md5.update(block)
        expected = re.search(r'md5:([0-9a-f]{32})', lower.get('x-amz-meta-s3cmd-attrs', ''))
        assert path.stat().st_size == size, path
        assert expected is None or expected.group(1) == md5.hexdigest(), path
        records.append(dict(url=url, file=str(path.relative_to(ROOT)), bytes=size,
                            sha256=sha.hexdigest(), md5=md5.hexdigest(),
                            publisher_md5=expected.group(1) if expected else None,
                            etag=lower.get('etag'), last_modified=lower.get('last-modified')))
        REPORT.write_text(json.dumps(records, indent=2), encoding='utf-8')
        print(f'Verified {path.name}', flush=True)


if __name__ == '__main__':
    main()
