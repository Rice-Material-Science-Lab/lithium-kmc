"""Python vs C++ Stage 5 stats on the same lattice. Needs ./h_new (see run_all.sh). Usage: python3 parity.py <base.py> <new.py>"""
import sys, json, subprocess, os, numpy as np
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "py_harness.py")).read().split("fails = []")[0])
S = os.path.dirname(os.path.abspath(__file__)); OUT = os.environ.get("OUTDIR", S + "/out"); bad = 0
for cfg in ["6 1 20000", "6 0 20000", "6 1 20000 2", "10 1 30000 0", "13 0 40000 1", "0 1 5000"]:
    out = subprocess.run([S + "/h_new", *cfg.split()], capture_output=True, text=True, env={**os.environ, "OUTDIR": OUT}).stdout
    lat = next(l for l in out.splitlines() if l.startswith("lattice="))[8:]
    cj = json.loads(next(l for l in out.splitlines() if l.startswith("json="))[5:])
    a = cfg.split(); cap = int(a[3]) if len(a) > 3 else -1
    sim = new.ElectrodepositionKMC(new.KMCParams(Nx=20, Ny=16, periodic_x=bool(int(a[1])), save_snapshots=False, save_npy_states=False,
        output_dir=OUT + "/py", intercalation_capacity=None if cap < 0 else cap))
    sim.lattice[:, :] = np.array([int(c) for c in lat], dtype=np.int8).reshape(16, 20)
    ok = sim.intercalation_stats() == cj; bad += not ok
    print(("PASS" if ok else "FAIL"), f"Python==C++ stage5 stats [{cfg}] plating_total={cj['plating_total']}")
sys.exit(bad)
