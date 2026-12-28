"""Measure the packaged server locally using only the Python standard library."""

import argparse
import hashlib
import json
import math
import socket
import statistics
import subprocess
import time
from pathlib import Path


def measure(port, text):
    request = json.dumps({"type": "synthesize", "data": {"text": text}}).encode()
    pcm = bytearray()
    with (
        socket.create_connection(("127.0.0.1", port), timeout=30) as sock,
        sock.makefile("rb") as reader,
    ):
        start = time.perf_counter()
        sock.sendall(request + b"\n")
        while True:
            event = json.loads(reader.readline())
            if event["type"] == "audio-stop":
                break
            if event["type"] not in ("audio-start", "audio-chunk"):
                raise RuntimeError(event)
            pcm.extend(reader.read(event["payload_length"]))
        elapsed = time.perf_counter() - start
    if not pcm:
        raise RuntimeError("Empty audio")
    return elapsed, pcm


def run(binary, threads, runs, pause, precision):
    cmd = [binary, "--server", "--port", "0", "--kerne", str(threads)]
    if precision:
        cmd.append(precision)
    times = []
    digest = hashlib.sha256()
    seconds = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as server:
        try:
            ready = server.stdout.readline()
            if not ready:
                raise SystemExit("Server did not start")
            port = int(ready.rsplit(b":", 1)[-1])
            measure(port, "Guten Morgen.")
            for i in range(runs):
                time.sleep(pause)
                elapsed, pcm = measure(port, f"Der Akku ist zu {i % 101} % geladen.")
                times.append(elapsed)
                seconds += len(pcm) / 48000
                digest.update(pcm)
        finally:
            server.terminate()
    p95 = sorted(times)[math.ceil(0.95 * runs) - 1]
    print(
        f"{threads} thread(s), median {statistics.median(times) * 1000:.2f} ms, "
        f"P95 {p95 * 1000:.2f} ms, {seconds / sum(times):.3f}x real time"
    )
    return digest.digest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument(
        "--pause", type=float, default=0, help="Idle seconds before each request"
    )
    modes = parser.add_mutually_exclusive_group()
    for flag, help_text in [
        ("--smlad", "Require the integer audio head and adapter (automatic on ARM32 hard-float)"),
        ("--fp32", "Force floating-point synthesis"),
        ("--int8", "Require the ARM64 INT8 audio head"),
        ("--int8-decoder", "Also use the experimental ARM64 INT8 decoder"),
    ]:
        modes.add_argument(
            flag, dest="precision", action="store_const", const=flag, help=help_text
        )
    args = parser.parse_args()
    if args.runs < 1 or args.pause < 0:
        parser.error("Use positive runs and nonnegative pause")
    executable = Path(__file__).resolve().with_name("vivian")
    hashes = [run(executable, n, args.runs, args.pause, args.precision) for n in (1, 2)]
    if hashes[0] != hashes[1]:
        raise SystemExit("Audio differs between thread counts")
    print("Identical PCM for both thread counts.")
