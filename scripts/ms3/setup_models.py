"""Install verified Windows CUDA wheels without the failing alternate index host."""
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from download import parallel_download

ROOT = Path(__file__).resolve().parents[2]
WHEELS = ROOT / '.cache/wheels'
WHEEL_NAMES = [
    'torch-2.6.0+cu124-cp312-cp312-win_amd64.whl',
    'torchvision-0.21.0+cu124-cp312-cp312-win_amd64.whl',
]


def main():
    assert sys.platform == 'win32' and sys.version_info[:2] == (3, 12)
    WHEELS.mkdir(parents=True, exist_ok=True)
    provenance = []
    for name in WHEEL_NAMES:
        package = name.split('-')[0]
        index = f'https://download.pytorch.org/whl/cu124/{package}/'
        with urllib.request.urlopen(index, timeout=60) as response:
            body = response.read().decode()
        matches = [html.unescape(link) for link in re.findall(r'href="([^"]+)"', body)
                   if urllib.parse.unquote(link.split('#')[0]).endswith('/' + name)]
        assert len(matches) == 1, matches
        expected = urllib.parse.parse_qs(urllib.parse.urlsplit(matches[0]).fragment)['sha256'][0]
        url = 'https://download.pytorch.org/whl/cu124/' + urllib.parse.quote(name)
        path = WHEELS / name
        if not path.exists():
            with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60) as response:
                size = int(response.headers['Content-Length'])
            partial = path.with_suffix('.part')
            parallel_download(url, partial, size)
            partial.rename(path)
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        assert actual == expected, f'Wheel checksum mismatch: {name}'
        provenance.append(dict(file=name, url=url, index=index, sha256=actual))
    (ROOT / 'reports/ms3/wheel_sources.json').write_text(json.dumps(provenance, indent=2))
    env = dict(os.environ, UV_CACHE_DIR=str(ROOT.parent / '.cache/uv'),
               UV_CONCURRENT_DOWNLOADS='1', UV_CONCURRENT_INSTALLS='1')
    requirements = ROOT / 'reports/ms3/requirements-windows.txt'
    pinned = ['-r', str(requirements)] if requirements.exists() else []
    subprocess.run(['uv', 'pip', 'install', '--python', str(ROOT / '.venv/Scripts/python.exe'),
                    '--link-mode', 'copy', '-e', str(ROOT / 'src/glimpse-eval') + '[models]',
                    *[str(WHEELS / name) for name in WHEEL_NAMES], *pinned, 'pytest'], env=env, check=True)


if __name__ == '__main__':
    main()
