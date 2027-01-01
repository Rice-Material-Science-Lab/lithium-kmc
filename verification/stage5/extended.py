"""Stage 5 extended verification matrix. Usage (run_all.sh does this in a temp dir holding h_orig / h_new):
    python3 extended.py <base.py> <new.py>
Per C++ config (carbon height x periodic x capacity x seed x Nx x intercalation_barrier):
  A. C++ final step/time/lattice identical to the baseline build (main without these fixes)
  B. C++ JSON == Python intercalation_stats() == independent numpy oracle from the definitions
  C. counter totals vs lattice; capacity 0 => all plating; no carbon => empty
  D. classify_site labels agree with per-column stats; non-gap Li is 'surface'
  E. C++ v1 and v2 blobs restore lattice/step/counters
Plus an offset-carbon layout (column 0 a gap column only via the periodic left wrap) and
Python trajectory + save/load cases. barrier 0 restores pre-#82 kinetics so Li reaches the gaps.
"""
import json, os, subprocess, sys, pickle, tempfile, pathlib
import numpy as np
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "py_harness.py")).read().split("fails = []")[0])
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.environ.get("OUTDIR", os.path.join(HERE, "out"))
LI, CARBON = (1, 2, 4), 5
fails, cov = [], {"configs": 0, "plating>0": 0, "saturated>0": 0, "no_gap": 0}
def check(cond, msg):
    if not cond: fails.append(msg); print("FAIL", msg)
    return cond
def run_bin(binary, args):
    r = subprocess.run([os.path.join(HERE, binary), *map(str, args)], capture_output=True, text=True, env={**os.environ, "OUTDIR": OUT})
    d = {}
    for line in r.stdout.splitlines():
        if line.startswith(("step=", "lattice=", "json=")):
            k, _, v = line.partition("="); d[k] = v
        elif line.startswith(("v1_restore", "v2_restore")):
            d[line.split("=")[0]] = line
    return d
def oracle(lat, periodic, cap):
    Ny, Nx = lat.shape
    ccols = {x for x in range(Nx) if (lat[1:, x] == CARBON).any()}
    nbrs = lambda x: {(x - 1) % Nx, (x + 1) % Nx} if periodic else {n for n in (x - 1, x + 1) if 0 <= n < Nx}
    gaps = [x for x in range(Nx) if x not in ccols and nbrs(x) & ccols]
    caps, counts = [], []
    for x in gaps:
        nc = [n for n in nbrs(x) if n in ccols]
        caps.append(cap if cap >= 0 else int(sum(any(lat[y, n] == CARBON for n in nc) for y in range(1, Ny))))
        counts.append(int(np.isin(lat[:, x], LI).sum()))
    inter = [min(n, c) for n, c in zip(counts, caps)]; plat = [max(0, n - c) for n, c in zip(counts, caps)]
    return {"gap_columns": gaps, "capacities": caps, "counts": counts, "intercalated": inter, "plating": plat,
            "intercalated_total": sum(inter), "plating_total": sum(plat),
            "saturated_columns": [x for x, n, c in zip(gaps, counts, caps) if c > 0 and n >= c]}
def py_sim(Nx, Ny, periodic, cap, lat):
    s = new.ElectrodepositionKMC(new.KMCParams(Nx=Nx, Ny=Ny, periodic_x=bool(periodic), save_snapshots=False, save_npy_states=False,
        output_dir=os.path.join(OUT, "py"), intercalation_capacity=None if cap < 0 else cap))
    s.lattice[:, :] = lat; return s
def one(tag, args, Nx, Ny, periodic, cap, full=True):
    a, b = run_bin("h_orig", args), run_bin("h_new", args); cov["configs"] += 1
    check(a.get("step") == b.get("step") and a.get("lattice") == b.get("lattice") and "lattice" in b, f"A cpp trajectory vs baseline [{tag}]")
    lat = np.array([int(c) for c in b["lattice"]], dtype=np.int8).reshape(Ny, Nx)
    cj, oj = json.loads(b["json"]), oracle(lat, periodic, cap)
    sim = py_sim(Nx, Ny, periodic, cap, lat)
    check(cj == oj, f"B C++ json == oracle [{tag}]"); check(sim.intercalation_stats() == oj, f"B Python == oracle [{tag}]")
    cov["plating>0"] += cj["plating_total"] > 0; cov["saturated>0"] += bool(cj["saturated_columns"]); cov["no_gap"] += not cj["gap_columns"]
    if not full: return cj
    li_total = int(np.isin(lat, LI).sum()); li_gap = sum(int(np.isin(lat[:, x], LI).sum()) for x in cj["gap_columns"])
    check(sum(cj["counts"]) == li_gap and li_gap + int(np.isin(np.delete(lat, cj["gap_columns"], axis=1), LI).sum()) == li_total,
          f"C gap Li + other Li == lattice Li [{tag}]")
    check(cj["intercalated_total"] == sum(cj["intercalated"]) and cj["plating_total"] == sum(cj["plating"])
          and all(i + p == n for i, p, n in zip(cj["intercalated"], cj["plating"], cj["counts"])), f"C totals [{tag}]")
    check(sim.plating_count() == cj["plating_total"], f"C plating_count() [{tag}]")
    if cap == 0: check(cj["intercalated_total"] == 0 and cj["plating_total"] == li_gap and cj["saturated_columns"] == [], f"C cap=0 [{tag}]")
    if args[0] == 0: check(cj["gap_columns"] == [] and cj["plating_total"] == 0, f"C no carbon => empty [{tag}]")
    ok = True
    for i, x in enumerate(cj["gap_columns"]):
        labels = [sim.classify_site(x, y) for y in range(Ny)]
        ok &= labels.count("intercalated") == cj["intercalated"][i] and labels.count("plating") == cj["plating"][i]
    gaps = set(cj["gap_columns"])
    ok &= all(sim.classify_site(x, y) == "surface" for x in range(Nx) if x not in gaps for y in range(Ny) if lat[y, x] in LI)
    check(ok, f"D classify_site agrees [{tag}]")
    check("lattice_match=1 step_match=1" in b.get("v2_restore", "") and "json_match=1" in b["v2_restore"]
          and "v1_restore=1" in b.get("v1_restore", "") and "lattice_match=1" in b["v1_restore"], f"E cpp v1/v2 restore [{tag}]")
    return cj

STEPS = 20000
for barrier in (-1, 0):                      # -1 = main's default (0.30 eV), 0 = no gallery barrier
    for h in (0, 4, 10, 13):
        for periodic in (0, 1):
            for cap in (-1, 0, 3, 8):
                for seed in (1234, 98765):
                    for Nx in (20, 21):
                        one(f"bar={barrier} h={h} per={periodic} cap={cap} seed={seed} {Nx}x16",
                            (h, periodic, STEPS, cap, seed, Nx, 16, 0, barrier), Nx, 16, periodic, cap)
for h in (4, 10):                            # offset carbon: column 0 a gap column only via the periodic left wrap
    for periodic in (0, 1):
        for cap in (-1, 0, 3):
            for Nx in (20, 21):
                tag = f"xoff=3 h={h} per={periodic} cap={cap} {Nx}x16"
                cj = one(tag, (h, periodic, STEPS, cap, 777, Nx, 16, 3, 0), Nx, 16, periodic, cap, full=False)
                check((0 in cj["gap_columns"]) == bool(periodic and Nx == 20), f"B column 0 gap only via periodic wrap [{tag}]")
print(f"C++ matrix: {cov['configs']} configs; coverage {cov}")

tmp = pathlib.Path(tempfile.mkdtemp())
def mk(mod, h=None, **kw):
    base = dict(Nx=20, Ny=16, max_steps=10**9, max_time=1e9, rng_seed=1234, log_every=500, save_snapshots=False,
                save_npy_states=False, validation_enabled=True, validation_every=1000, output_dir=str(tmp / mod.__name__))
    base.update(kw); s = mod.ElectrodepositionKMC(mod.KMCParams(**base))
    if h: s.add_graphite_lattice(mod.graphite_column_sites(base["Nx"], base["Ny"], h, 1, base.get("periodic_x", True)))
    return s
def steps(s, n):
    for _ in range(n):
        if not s.execute_step(): break
npy = 0
for h, per, cap, seed, Nx, bar in [(4, True, None, 98765, 21, 0.30), (10, False, 0, 1234, 20, 0.0), (13, True, 3, 555, 20, 0.0),
                                   (0, False, 5, 98765, 21, 0.30), (10, True, 8, 4242, 21, 0.0)]:
    tag = f"h={h} per={per} cap={cap} seed={seed} Nx={Nx} barrier={bar}"
    a = mk(orig, h, periodic_x=per, rng_seed=seed, Nx=Nx, intercalation_barrier=bar)
    b = mk(new, h, periodic_x=per, rng_seed=seed, Nx=Nx, intercalation_barrier=bar, intercalation_capacity=cap)
    steps(a, 4000); steps(b, 4000)
    check(a.step == b.step and a.time == b.time and np.array_equal(a.lattice, b.lattice)
          and np.array_equal(a.event_rates, b.event_rates), f"PY trajectory vs baseline [{tag}]")
    check(b.intercalation_stats() == oracle(b.lattice, per, -1 if cap is None else cap), f"PY stats == oracle [{tag}]"); npy += 1
for cap in (None, 0, 5):
    s = mk(new, 10, intercalation_capacity=cap, intercalation_barrier=0.0); steps(s, 3000)
    p = tmp / f"v2_{cap}.pkl"; s.save_state(p); blob = pickle.load(open(p, "rb"))
    r = new.ElectrodepositionKMC.load_state(p)
    check(blob["save_format_version"] == 2 and blob["intercalation_capacity"] == cap
          and blob["column_plating"] == s.intercalation_stats()["plating"], f"PY v2 blob contents [cap={cap}]")
    check(np.array_equal(r.lattice, s.lattice) and (r.step, r.time) == (s.step, s.time) and r.p.intercalation_capacity == cap
          and r.intercalation_stats() == s.intercalation_stats(), f"PY v2 round trip [cap={cap}]")
    blob["column_plating"] = [999] * len(blob["column_plating"]); pickle.dump(blob, open(p, "wb"))
    check(new.ElectrodepositionKMC.load_state(p).intercalation_stats() == s.intercalation_stats(), f"PY v2 audit counters ignored on load [cap={cap}]")
    npy += 3
print(f"Python-only checks: {npy} groups")
print(f"EXTENDED FAILURES: {len(fails)}")
sys.exit(1 if fails else 0)
