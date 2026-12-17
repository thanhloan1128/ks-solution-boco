"""
Progression des campagnes en cours.

    python3 progress.py bostp.csv grand3.csv

Pour chaque fichier : lignes ecrites, total attendu, duree ecoulee du
processus, cadence et estimation du temps restant. Le total attendu est
deduit du nom du probleme et des tailles deja vues, donc il s'affine au fil
de la campagne.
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
    """Nombre d'instances attendu, d'apres les defauts de campaign.py."""
    if problem == "bostp":
        return 63
    # bokp : 30 repetitions par taille, sauf campagne restreinte
    if sizes_seen:
        reps = max(1, max(sizes_seen.values()))
        # si une taille est finie, elle donne le nombre de repetitions
        done_sizes = [v for v in sizes_seen.values() if v == reps]
        if len(sizes_seen) > 1 and len(done_sizes) < len(sizes_seen):
            return None  # on ne sait pas combien de tailles restent
    return None


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    for path in sys.argv[1:]:
        print(f"\n=== {path} ===")
        if not os.path.exists(path):
            print("  fichier absent : aucune instance terminee pour l'instant")
            continue
        rows = list(csv.DictReader(open(path)))
        if not rows:
            print("  en-tete seul : aucune instance terminee")
            continue

        problem = rows[0].get("problem", "?")
        sizes = {}
        for r in rows:
            sizes[int(r["n"])] = sizes.get(int(r["n"]), 0) + 1

        el = elapsed_of(f"campaign.py {problem}")
        total = expected(problem, sizes, path)
        n = len(rows)

        print(f"  probleme        {problem}")
        print(f"  instances       {n}" + (f" / {total}" if total else ""))
        print(f"  tailles faites  " +
              ", ".join(f"{k}:{v}" for k, v in sorted(sizes.items())))
        if el:
            print(f"  en cours depuis {hms(el)}   cadence "
                  f"{n/el*60:.1f} instances/min")
            if total and n < total:
                print(f"  reste estime    {hms((total-n)*el/n)}")
        else:
            print("  processus introuvable : la campagne est terminee ou "
                  "a ete interrompue")
            print(f"  derniere ecriture il y a "
                  f"{hms(time.time()-os.path.getmtime(path))}")

        last = rows[-1]
        print(f"  derniere ligne  n={last['n']} rep={last['rep']} "
              f"ks={last.get('ks_point','')}")


if __name__ == "__main__":
    main()
