"""
Progress of running campaigns.

    python3 progress.py bostp.csv grand3.csv

For each file: rows written, expected total, elapsed time of the process,
rate and estimated remaining time. The expected total is inferred from the
problem and the sizes already completed.
"""

import csv
import os
import subprocess
import sys
import time


def elapsed_of(pattern):
    """Duree ecoulee du processus campaign correspondant, en secondes."""
    try:
        pids = subprocess.run(["pgrep", "-f", pattern], capture_output=True,
                              text=True).stdout.split()
        if not pids:
            return None
        out = subprocess.run(["ps", "-o", "etime=", "-p", pids[0]],
                             capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    # formats: MM:SS, HH:MM:SS, D-HH:MM:SS
    days = 0
    if "-" in out:
        d, out = out.split("-", 1)
        days = int(d)
    parts = [int(x) for x in out.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts
    return days * 86400 + h * 3600 + m * 60 + s


def hms(sec):
    if sec is None:
        return "?"
    sec = int(sec)
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def expected(problem, sizes_seen, path):
    """Expected number of instances, from the defaults of campaign.py."""
    if problem == "bostp":
        return 63
    # bokp: 30 repetitions per size unless the campaign is restricted
    if sizes_seen:
        reps = max(1, max(sizes_seen.values()))
        # a completed size gives the number of repetitions
        done_sizes = [v for v in sizes_seen.values() if v == reps]
        if len(sizes_seen) > 1 and len(done_sizes) < len(sizes_seen):
            return None  # the number of remaining sizes is unknown
    return None


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    for path in sys.argv[1:]:
        print(f"\n=== {path} ===")
        if not os.path.exists(path):
            print("  file not found: no instance completed yet")
            continue
        rows = list(csv.DictReader(open(path)))
        if not rows:
            print("  header only: no instance completed")
            continue

        problem = rows[0].get("problem", "?")
        sizes = {}
        for r in rows:
            sizes[int(r["n"])] = sizes.get(int(r["n"]), 0) + 1

        el = elapsed_of(f"campaign.py {problem}")
        total = expected(problem, sizes, path)
        n = len(rows)

        print(f"  problem         {problem}")
        print(f"  instances       {n}" + (f" / {total}" if total else ""))
        print(f"  sizes done      " +
              ", ".join(f"{k}:{v}" for k, v in sorted(sizes.items())))
        if el:
            print(f"  running for     {hms(el)}   rate "
                  f"{n/el*60:.1f} instances/min")
            if total and n < total:
                print(f"  remaining       {hms((total-n)*el/n)}")
        else:
            print("  process not found: the campaign has finished or "
                  "was interrupted")
            print(f"  last write      "
                  f"{hms(time.time()-os.path.getmtime(path))}")

        last = rows[-1]
        print(f"  last row        n={last['n']} rep={last['rep']} "
              f"ks={last.get('ks_point','')}")


if __name__ == "__main__":
    main()
