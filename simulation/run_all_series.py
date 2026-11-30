"""
Uruchamia równolegle obie serie eksperymentów (A i B) i czeka na ich zakończenie.

    python -m simulation.run_all_series --seeds 0 1 2 3 4 --jobs 11

Seria A: trening przy nominalnej przyczepności          -> experiments/v2     (log_seria_A.txt)
Seria B: trening z losową przyczepnością mu x0.5-1.0    -> experiments/v2_mu  (log_seria_B.txt)
Stan zapisywany jest w STATUS_BADAN.txt (SERIE_A_B ... / KONIEC / BLAD ...).
Gotowe treningi i aktualne ewaluacje są pomijane (--resume), więc po przerwaniu można uruchomić ponownie.
"""
import argparse
import subprocess
import sys
import time


def write_status(text: str) -> None:
    with open("STATUS_BADAN.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    p = argparse.ArgumentParser(description="Obie serie eksperymentów równolegle")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--jobs", type=int, default=4, help="Równoległe zadania w każdej serii")
    p.add_argument("--steps", type=int, default=1_500_000)
    args = p.parse_args()

    seeds = [str(s) for s in args.seeds]
    common = ["--seeds", *seeds, "--jobs", str(args.jobs), "--workers", "1", "--steps", str(args.steps), "--resume"]
    series = {
        "A": [sys.executable, "-m", "simulation.run_experiments", "--out", "experiments/v2", "--baseline", *common],
        "B": [sys.executable, "-m", "simulation.run_experiments", "--out", "experiments/v2_mu",
              "--train-mu-range", "0.5", "1.0", *common],
    }
    t0 = time.time()
    procs, logs = {}, {}
    for name, cmd in series.items():
        logs[name] = open(f"log_seria_{name}.txt", "w", encoding="utf-8")
        logs[name].write("$ " + " ".join(cmd) + "\n\n")
        logs[name].flush()
        procs[name] = subprocess.Popen(cmd, stdout=logs[name], stderr=subprocess.STDOUT)
        print(f"Seria {name} uruchomiona (log_seria_{name}.txt)")
    write_status(f"SERIE_A_B ziarna={','.join(seeds)} zadania={args.jobs}x2 start={time.strftime('%H:%M')}")

    codes = {}
    while len(codes) < len(procs):
        for name, proc in procs.items():
            if name not in codes and proc.poll() is not None:
                codes[name] = proc.returncode
                print(f"Seria {name} zakończona (kod {proc.returncode}) po {(time.time() - t0) / 60:.1f} min")
        time.sleep(10)
    for f in logs.values():
        f.close()

    minutes = (time.time() - t0) / 60
    if any(codes.values()):
        write_status(f"BLAD kody={codes} czas={minutes:.0f}min - szczegoly w log_seria_A.txt / log_seria_B.txt")
        sys.exit(1)
    write_status(f"KONIEC czas={minutes:.0f}min")


if __name__ == "__main__":
    main()
