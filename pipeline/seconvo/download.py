"""Download SEConvo from Zenodo into data/seconvo/raw/ and verify md5 checksums.

Skips any file already present with the right checksum. If the host can't be reached,
the error names it and the script stops.

Run:  python -m pipeline.seconvo.download
"""

import hashlib
import os
import urllib.request

from pipeline.seconvo.paths import FILES, RAW, ZENODO


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, want in FILES.items():
        out = RAW / name
        if out.exists() and md5(out) == want:
            print(f"  ok (cached)  {name}")
            continue
        tmp = RAW / f".tmp-{name}"
        try:
            urllib.request.urlretrieve(ZENODO.format(name=name), tmp)
        except OSError as e:
            raise SystemExit(f"download failed for {name} from zenodo.org: {e}")
        got = md5(tmp)
        if got != want:
            tmp.unlink()
            raise SystemExit(f"md5 mismatch for {name}: got {got}, want {want}")
        os.replace(tmp, out)
        print(f"  ok           {name} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
