"""Fresh-process, serial full pixel decoding with bounded memory and diagnostics."""
import argparse
import ctypes
from ctypes import wintypes
import hashlib
import heapq
import json
from pathlib import Path
import time
import traceback
import zipfile

from PIL import Image, ImageFile

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/textcaps'
REPORT = ROOT / 'reports/ms3'


class ProcessMemory(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
        'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
        'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage', 'PrivateUsage')]


class SystemMemory(ctypes.Structure):
    _fields_ = [('dwLength', wintypes.DWORD), ('dwMemoryLoad', wintypes.DWORD)] + [
        (name, ctypes.c_ulonglong) for name in ('ullTotalPhys', 'ullAvailPhys',
        'ullTotalPageFile', 'ullAvailPageFile', 'ullTotalVirtual', 'ullAvailVirtual', 'ullAvailExtendedVirtual')]


def memory():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD]
    p = ProcessMemory()
    p.cb = ctypes.sizeof(p)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(p), p.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    s = SystemMemory()
    s.dwLength = ctypes.sizeof(s)
    if not kernel.GlobalMemoryStatusEx(ctypes.byref(s)):
        raise ctypes.WinError(ctypes.get_last_error())
    return dict(rss_bytes=p.WorkingSetSize, peak_rss_bytes=p.PeakWorkingSetSize,
                private_bytes=p.PrivateUsage, system_available_bytes=s.ullAvailPhys)


def inventory():
    with zipfile.ZipFile(DATA / 'downloads/train_val_images.zip') as archive:
        names = sorted(m.filename for m in archive.infolist() if m.filename.lower().endswith('.jpg'))
    actual = {p.relative_to(DATA / 'images').as_posix() for p in (DATA / 'images').rglob('*.jpg')}
    assert set(names) == actual, 'Extracted image inventory differs from verified archive'
    return [DATA / 'images' / name for name in names]


def run(mode):
    assert not ImageFile.LOAD_TRUNCATED_IMAGES
    paths = inventory()
    if mode == 'pilot':
        largest = []
        for path in paths:
            with Image.open(path) as im:
                heapq.heappush(largest, (im.width * im.height, str(path), im.size, im.mode))
                if len(largest) > 20:
                    heapq.heappop(largest)
        (REPORT / 'largest_images.json').write_text(json.dumps(sorted(largest, reverse=True), indent=2))
        selected = {Path(item[1]) for item in largest} | set(paths[::max(1, len(paths)//100)])
        paths = sorted(selected)
    start = time.perf_counter()
    samples = [dict(completed=0, **memory())]
    current = None
    completed = 0
    log_path = REPORT / f'image_validation_{mode}.jsonl'
    try:
        with log_path.open('w', encoding='utf-8') as log:
            for path in paths:
                current = dict(image_id=path.stem, path=path.relative_to(ROOT).as_posix())
                with path.open('rb') as stream:
                    current['sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
                current['bytes'] = path.stat().st_size
                with Image.open(path) as im:
                    current.update(width=im.width, height=im.height, mode=im.mode)
                    log.write(json.dumps(dict(event='before_decode', **current)) + '\n')
                    log.flush()
                    try:
                        im.load()  # Full native-mode decoding; no RGB/NumPy copies.
                    finally:
                        im.close()
                completed += 1
                log.write(json.dumps(dict(event='decoded', **current)) + '\n')
                if completed % (10 if mode == 'pilot' else 500) == 0:
                    sample = dict(completed=completed, **memory())
                    samples.append(sample)
                    print(json.dumps(sample), flush=True)
        samples.append(dict(completed=completed, **memory()))
        result = dict(status='passed', mode=mode, completed=completed, expected=len(paths),
                      full_pixel_decode=True, workers=1, memory=samples,
                      elapsed_seconds=time.perf_counter()-start,
                      identity_log=log_path.relative_to(ROOT).as_posix())
    except Exception:
        result = dict(status='failed', mode=mode, completed=completed, current_image=current,
                      memory=samples + [dict(completed=completed, **memory())], traceback=traceback.format_exc())
        (REPORT / f'image_validation_{mode}.json').write_text(json.dumps(result, indent=2))
        raise
    (REPORT / f'image_validation_{mode}.json').write_text(json.dumps(result, indent=2))
    print(f'{mode}: {completed}/{len(paths)} images fully decoded', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['pilot', 'full'])
    run(parser.parse_args().mode)
