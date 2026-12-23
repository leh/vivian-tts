"""Collect license texts for all Cargo dependencies resolved for Linux."""

import json
import subprocess
import sys
from pathlib import Path


def texts(root):
    for path in sorted(root.iterdir()):
        if not path.name.upper().startswith(
            ("LICENSE", "LICENCE", "COPYING", "NOTICE", "UNLICENSE")
        ):
            continue
        if path.is_file():
            yield path
        elif path.is_dir():
            yield from sorted(x for x in path.rglob("*") if x.is_file())


meta = json.loads(
    subprocess.check_output(
        [
            "cargo",
            "metadata",
            "--locked",
            "--offline",
            "--format-version",
            "1",
            "--filter-platform",
            sys.argv[2] if len(sys.argv) > 2 else "x86_64-unknown-linux-gnu",
        ]
    )
)
with Path(sys.argv[1]).open("w", encoding="utf-8") as output:
    for package in sorted(meta["packages"], key=lambda p: (p["name"], p["version"])):
        if package["id"] in meta["workspace_members"]:
            continue
        root = Path(package["manifest_path"]).parent
        files = list(texts(root))
        if not any(path.stat().st_size for path in files):
            raise SystemExit(f"Missing license text for {package['name']}")
        print(
            "\n====",
            package["name"],
            package["version"],
            package["license"],
            package["repository"] or "",
            "====",
            file=output,
        )
        for path in files:
            print(path.relative_to(root), file=output)
            print(path.read_text(encoding="utf-8"), file=output)
