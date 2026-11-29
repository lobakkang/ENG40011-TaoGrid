"""Run a list of jobs N at a time (laptop worker). Each line of the job file is `name|arguments of lite.py`, or `name|script.py arguments` for another script that takes --out.
Usage: python jobq.py jobs.txt 18 (or the number in jobq_workers.txt, read every 2 s) [threads per job, default 1] [time steps per solve, default 1460]        Output: results/lite/<name>.jsonl, .log and .err per job.
Jobs start at high priority: on the worker laptop (Windows 11, 6 performance and 8 efficiency cores) a job started
from an ssh session at normal priority is kept on the efficiency cores only. The venv launcher starts the real
interpreter as a child at normal priority, so the job also raises itself when TAOGRID_HIGH_PRIORITY is set (lite.py)."""
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
jobs = [l.strip().split("|", 1) for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()]
n = int(sys.argv[2])
out = HERE / "results" / "lite"
out.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, TAOGRID_HIGH_PRIORITY="1", NUMBA_NUM_THREADS=sys.argv[3] if len(sys.argv) > 3 else "1",
           LITE_CHUNK=sys.argv[4] if len(sys.argv) > 4 else "1460")
running, t0, done = [], time.time(), 0
while jobs or running:
    running = [(name, pr) for name, pr in running if pr.poll() is None or print(f"{time.time() - t0:7.0f} s done {name} rc={pr.returncode}", flush=True)]
    try:                                            # the worker count can be changed while the queue runs
        n = int((HERE / "jobq_workers.txt").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        pass
    while jobs and len(running) < n:
        name, args = jobs.pop(0)
        words = args.split()
        script = words.pop(0) if words[0].endswith(".py") else "lite.py"
        pr = subprocess.Popen([sys.executable, script, *words, "--out", str(out / f"{name}.jsonl")], cwd=HERE, env=env, creationflags=getattr(subprocess, "HIGH_PRIORITY_CLASS", 0),
                              stdout=open(out / f"{name}.log", "w"), stderr=open(out / f"{name}.err", "w"))
        running.append((name, pr))
    time.sleep(2)
print(f"all jobs done in {time.time() - t0:.0f} s", flush=True)
