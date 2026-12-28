"""Pass the Rust binary path or python for the Vivian-HA 1.2 reference."""

import argparse
import asyncio
import hashlib
import math
import os
import re
import resource
import statistics
import sys
import time
from pathlib import Path

from prueflauf import AsyncClient, AudioChunk, SynthesizeVoice, exercise, server, speak


class TimedClient:
    """Observe the first audio chunk without changing reference validation."""

    def __init__(self, client):
        self.client = client
        self.first = None

    async def write_event(self, event):
        self.start = time.perf_counter()
        await self.client.write_event(event)

    async def read_event(self):
        event = await self.client.read_event()
        if self.first is None and event and AudioChunk.is_type(event.type):
            self.first = time.perf_counter() - self.start
        return event


def request_text(i, workload):
    clock = f"Es ist {i % 24:02d}:{(i * 7) % 60:02d} Uhr."
    battery = f"Der Akku ist zu {i % 101} % geladen."
    if workload == "mixed":
        return " ".join(
            [
                "Achtung.",
                f"Der Akku ist zu {i % 101} % geladen und das Fenster im Wohnzimmer ist noch offen.",
                "Danke.",
                "Bitte schalte das Licht im Obergeschoss und im Wohnzimmer aus.",
                "Alles klar.",
                clock,
                "Guten Morgen.",
                battery,
            ]
        )
    if workload == "long":
        return f"Der Akku ist zu {i % 101} % geladen und das Fenster im Badezimmer steht seit gestern Abend noch offen."
    return " ".join(clock if j % 2 == 0 else battery for j in range(int(workload)))


def summary(samples):
    p95 = sorted(samples)[math.ceil(len(samples) * 0.95) - 1]
    return f"Median {statistics.median(samples) * 1000:.2f} P95 {p95 * 1000:.2f} ms"


async def run(binary, cores, check=False, workload="2", runs=100, precision=None):
    ref = binary == "python"
    cmd = [sys.executable, "-B", server.__file__] if ref else [binary, "--server"]
    if precision:
        cmd.append(precision)
    now = time.perf_counter
    start = now()
    proc = await asyncio.create_subprocess_exec(
        *cmd, "--kerne", cores, "--port", "0", stdout=asyncio.subprocess.PIPE
    )
    try:
        line = await asyncio.wait_for(proc.stdout.readline(), 20)
        port = re.search(rb"(?:127\.0\.0\.1', |127\.0\.0\.1:)(\d+)", line)
        assert port, line
        uri = "tcp://127.0.0.1:" + port[1].decode()
        ready = now() - start
        if check:
            await exercise(uri, None)
            return
        times, first, complete = [], [], []
        digest = hashlib.sha256()
        duration = 0

        def cpu():
            if not Path("/proc/self/stat").exists():
                return 0
            return sum(
                map(int, Path(f"/proc/{proc.pid}/stat").read_text().split()[13:15])
            ) / os.sysconf("SC_CLK_TCK")

        for i in range(runs + 1):
            text = request_text(i, workload)
            voice = SynthesizeVoice(name=server.ALLTAG)
            t = now()
            async with AsyncClient.from_uri(uri, read_timeout=10) as client:
                timed = TimedClient(client)
                data, elapsed, level = await speak(timed, text, voice)
            assert timed.first is not None
            assert -24 < level < -20.95, level
            digest.update(data)
            if not i:
                cold = now() - start
                initial = cpu()
            else:
                times.append(now() - t)
                first.append(timed.first)
                complete.append(elapsed)
                duration += len(data) / 48000
        used = cpu() - initial
        print(
            binary,
            cores,
            f"workload {workload} runs {runs} ready {ready * 1000:.1f} ms cold {cold * 1000:.1f} ms "
            f"{summary(times)} "
            f"{duration:.2f} s audio {duration / sum(times):.1f}x CPU warm {used:.2f} s",
            flush=True,
        )
        print("First chunk", summary(first), "complete", summary(complete))
        if Path("/proc/self/status").exists():
            print(
                [
                    x
                    for x in Path(f"/proc/{proc.pid}/status").read_text().splitlines()
                    if x.startswith(("VmRSS:", "VmHWM:"))
                ]
            )
        print("PCM", digest.hexdigest())
    finally:
        if proc.returncode is None:
            proc.terminate()
        await proc.wait()
        r = resource.getrusage(resource.RUSAGE_CHILDREN)
        print(f"CPU total {r.ru_utime + r.ru_stime:.3f} s, maxrss {r.ru_maxrss}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("cores", choices=["1", "2"])
    parser.add_argument("check", nargs="?", choices=["check"])
    parser.add_argument(
        "--workload", choices=["1", "2", "3", "8", "32", "long", "mixed"], default="2"
    )
    parser.add_argument("--runs", type=int, default=100)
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
    if args.precision and args.binary == "python":
        parser.error("Precision flags require the Rust binary")
    if args.runs < 1:
        parser.error("--runs must be positive")
    asyncio.run(run(**vars(args)))
