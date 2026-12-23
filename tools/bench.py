"""Pass the Rust binary path or python for the Vivian-HA 1.2 reference."""

import asyncio
import hashlib
import os
import re
import resource
import statistics
import sys
import time
from pathlib import Path

from prueflauf import AsyncClient, SynthesizeVoice, exercise, server, speak


async def run(binary, cores, check=False):
    ref = binary == "python"
    cmd = [sys.executable, "-B", server.__file__] if ref else [binary, "--server"]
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
        times = []
        digest = hashlib.sha256()
        duration = 0

        def cpu():
            if not Path("/proc/self/stat").exists():
                return 0
            return sum(
                map(int, Path(f"/proc/{proc.pid}/stat").read_text().split()[13:15])
            ) / os.sysconf("SC_CLK_TCK")

        for i in range(101):
            text = f"Es ist {i % 24:02d}:{(i * 7) % 60:02d} Uhr. Der Akku ist zu {i} % geladen."
            voice = SynthesizeVoice(name=server.HAUCH if i % 2 else server.ALLTAG)
            t = now()
            async with AsyncClient.from_uri(uri, read_timeout=10) as client:
                data, _, level = await speak(client, text, voice)
            assert -24 < level < -20.95, level
            digest.update(data)
            if not i:
                cold = now() - start
                initial = cpu()
            else:
                times.append(now() - t)
                duration += len(data) / 48000
        used = cpu() - initial
        print(
            binary,
            cores,
            f"ready {ready * 1000:.1f} ms cold {cold * 1000:.1f} ms "
            f"Median {statistics.median(times) * 1000:.1f} P95 {sorted(times)[94] * 1000:.1f} ms "
            f"{duration:.2f} s audio {duration / sum(times):.1f}x CPU warm {used:.2f} s",
            flush=True,
        )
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
    asyncio.run(run(*sys.argv[1:]))
