"""Download selected ChartBench ZIP members without storing the full train archive."""

import argparse
import io
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import REVISION, TYPES

ROOT = f"https://huggingface.co/datasets/SincereX/ChartBench/resolve/{REVISION}/"
# Central directory offset and archive size for this immutable revision.
LAYOUT = {"test": (226378830, 227669226), "train": (10069608432, 10113407723)}
MEMBERS = ("QA.json", "table.json", "meta.json", "image.png")


def download(name, start=None, end=None):
    headers = {} if start is None else {"Range": f"bytes={start}-{end - 1}"}
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))))
        with session.get(ROOT + name, headers=headers, stream=True, timeout=120) as response:
            response.raise_for_status()
            if start is not None:
                expected = f"bytes {start}-{end - 1}/"
                if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                    raise ValueError(f"{name}: server did not return requested range")
            content = response.content
            if start is not None and len(content) != end - start:
                raise ValueError(f"{name}: incomplete range")
            return content


class ArchiveView(io.RawIOBase):
    """Seekable view of the directory and one contiguous group of ZIP members."""

    def __init__(self, start, index):
        self.start, self.index = start, index
        self.size = start + len(index)
        self.offset = self.pos = 0
        self.block = b""

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        origin, data = (self.start, self.index) if self.pos >= self.start else (self.offset, self.block)
        i = self.pos - origin
        if not 0 <= i <= len(data):
            raise OSError("ZIP read outside the downloaded range")
        chunk = data[i:] if size < 0 else data[i:i + size]
        self.pos += len(chunk)
        return chunk


def fetch_split(dest, split, candidates):
    start, size = LAYOUT[split]
    name = f"data/{split}.zip"
    index = dest / f"{split}.index"
    if not index.exists() or index.stat().st_size != size - start:
        index.write_bytes(download(name, start, size))
    view = ArchiveView(start, index.read_bytes())
    with zipfile.ZipFile(view) as archive:
        groups = {kind: [] for kind in TYPES}
        for info in archive.infolist():
            m = re.fullmatch(fr"{split}/bar/([^/]+)/chart_([0-9]+)/QA.json", info.filename)
            if m and m[1] in groups:
                groups[m[1]].append(info.filename[:-len("QA.json")])
        for i, (kind, folders) in enumerate(groups.items()):
            # Different contiguous windows avoid the same table across train variants.
            offset = i * len(folders) // len(TYPES) if split == "train" else 0
            selected = folders[offset:offset + candidates] if split == "train" else folders
            if len(selected) < (10 if split == "train" else 50):
                raise ValueError(f"Insufficient charts for {split}/{kind}")
            items = [archive.getinfo(folder + filename) for folder in selected for filename in MEMBERS]
            missing = [x for x in items if not (dest / x.filename).is_file()
                       or (dest / x.filename).stat().st_size != x.file_size]
            print(f"{split}/{kind}: {len(folders)} charts, fetching {len(missing)} members", flush=True)
            if not missing:
                continue
            view.offset = min(x.header_offset for x in items)
            last = max(items, key=lambda x: x.header_offset)
            end = min(start, last.header_offset + last.compress_size + 1024)
            view.block = download(name, view.offset, end)
            for info in missing:
                content = archive.read(info)  # zipfile verifies the member CRC
                path = dest / info.filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--candidates", type=int, default=24)
    args = p.parse_args()
    args.source.mkdir(parents=True, exist_ok=True)
    index = args.source / "test.jsonl"
    if not index.exists():
        index.write_bytes(download("test.jsonl"))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda split: fetch_split(args.source, split, args.candidates), LAYOUT))


if __name__ == "__main__":
    main()
