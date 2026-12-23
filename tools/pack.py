"""Build a portable archive without local file attributes or user IDs."""

import gzip
import sys
import tarfile
from pathlib import Path

src = Path(sys.argv[1])
with (
    open(sys.argv[2], "wb") as f,
    gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as g,
    tarfile.open(fileobj=g, mode="w", format=tarfile.USTAR_FORMAT) as tar,
):
    for path in sorted(src.iterdir()):
        info = tarfile.TarInfo("Vivian/" + path.name)
        info.mode = 0o755 if path.name == "vivian" else 0o644
        info.size = path.stat().st_size
        with path.open("rb") as data:
            tar.addfile(info, data)
