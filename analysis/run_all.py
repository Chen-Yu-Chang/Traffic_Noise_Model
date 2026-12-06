"""Run every step and the report in order:  python run_all.py
A step that fails stops the run. Step 5 skips itself when the public clips are missing; the report then leaves that part out.
`python run_all.py --from 3` starts at step 3 (earlier outputs are reused)."""
import subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["step1_data_labels", "step2_bus_vs_car", "step3_noise_source", "step4_trucks", "step5_public_truck_clips",
         "step6_counting", "step7_streaming", "report"]

if __name__ == "__main__":
    first = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 1
    t0 = time.time()
    for i, s in enumerate(STEPS, 1):
        if i < first and s != "report":
            continue
        print(f"\n######## {s} ########", flush=True)
        t = time.time()
        if subprocess.call([sys.executable, str(ROOT / s / "run.py")]) != 0:
            sys.exit(f"{s} failed")
        print(f"({time.time() - t:.0f} s)", flush=True)
    print(f"\nall done in {time.time() - t0:.0f} s - open report/out/REPORT_full.html, POSTER_data.html and EVIDENCE.html")
