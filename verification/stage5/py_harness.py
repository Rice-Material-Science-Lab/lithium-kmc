"""Stage 5 verification harness (Python). Usage: python3 py_harness.py <base.py> <new.py>
<base.py> is the baseline script (default in run_all.sh: origin/main d94be05, without these fixes)."""
import sys, types, importlib.util, tempfile, pickle, pathlib
import numpy as np
# --- stub tkinter (not installed in this container); GUI is not exercised ---
tk = types.ModuleType("tkinter"); tk.Tk = object; tk.Frame = object; tk.Canvas = object
for n in ("StringVar","IntVar","DoubleVar","BooleanVar","Toplevel","Label","Button","Scale","Entry"): setattr(tk, n, object)
tk.messagebox = types.ModuleType("tkinter.messagebox"); tk.ttk = types.ModuleType("tkinter.ttk")
tk.filedialog = types.ModuleType("tkinter.filedialog")
sys.modules.update({"tkinter": tk, "tkinter.messagebox": tk.messagebox, "tkinter.ttk": tk.ttk, "tkinter.filedialog": tk.filedialog})
import matplotlib; matplotlib.use("Agg")
bk = types.ModuleType("matplotlib.backends.backend_tkagg"); bk.FigureCanvasTkAgg = object
sys.modules["matplotlib.backends.backend_tkagg"] = bk

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m
orig, new = load(sys.argv[1], "orig"), load(sys.argv[2], "new")
fails = []
def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond: fails.append(msg)

tmp = pathlib.Path(tempfile.mkdtemp())
def mk(mod, carbon_h=None, **kw):
    base = dict(Nx=20, Ny=16, max_steps=6000, max_time=1e9, rng_seed=1234, log_every=500,
                save_snapshots=False, save_npy_states=False, validation_enabled=True,
                validation_every=1000, output_dir=str(tmp / mod.__name__))
    base.update(kw)
    sim = mod.ElectrodepositionKMC(mod.KMCParams(**base))
    if carbon_h is not None:
        sim.add_graphite_lattice(mod.graphite_column_sites(base["Nx"], base["Ny"], carbon_h, 1, base.get("periodic_x", True)))
    return sim

def run(sim, n):
    for _ in range(n):
        if not sim.execute_step(): break

# 1. Trajectory identity baseline vs new (with built-in full-rebuild validation on)
for label, kw in [("no carbon", dict()), ("carbon h=6 periodic", dict(carbon_h=6)),
                  ("carbon h=6 non-periodic", dict(carbon_h=6, periodic_x=False)),
                  ("carbon h=10, T=400", dict(carbon_h=10, T=400.0))]:
    a, b = mk(orig, **kw), mk(new, **kw)
    run(a, 6000); run(b, 6000)
    check(a.step == b.step and a.time == b.time and np.array_equal(a.lattice, b.lattice)
          and np.array_equal(a.event_rates, b.event_rates),
          f"trajectory identical base vs new [{label}] step={b.step} time={b.time:.6e}")

# 1b. Stage-5 query calls mid-run must not perturb the trajectory
a, b = mk(new, carbon_h=6), mk(new, carbon_h=6)
for i in range(3000):
    a.execute_step(); b.execute_step()
    if i % 100 == 0:
        b.intercalation_stats(); b.plating_count(); b.classify_site(1, 3)
check(np.array_equal(a.lattice, b.lattice) and a.time == b.time, "stats queries do not perturb trajectory")

# 1c. run_cli (pure-python path) identical incl. history
a = mk(orig, carbon_h=6, max_steps=4000); b = mk(new, carbon_h=6, max_steps=4000)
a.run_cli(); b.run_cli()
check(a.history == b.history and np.array_equal(a.lattice, b.lattice), "run_cli history identical base vs new")

# 2. Counter invariants on a run with carbon
sim = mk(new, carbon_h=6); run(sim, 6000)
st = sim.intercalation_stats()
check(st["gap_columns"] == [x for x in range(1, 20, 2)], f"gap columns = odd x for Nx=20 periodic: {st['gap_columns']}")
check(all(c == 6 for c in st["capacities"]), f"derived capacity = carbon height 6: {set(st['capacities'])}")
ok = all(i + p == n and i == min(n, c) for i, p, n, c in zip(st["intercalated"], st["plating"], st["counts"], st["capacities"]))
check(ok, "intercalated + plating == count, intercalated == min(count, cap) per column")
check(st["plating_total"] == sim.plating_count() == sum(st["plating"]), "plating_count() == plating_total == sum(plating)")
cls_ok = True
for x in st["gap_columns"]:
    labels = [sim.classify_site(x, y) for y in range(sim.p.Ny)]
    if labels.count("intercalated") != st["intercalated"][st["gap_columns"].index(x)]: cls_ok = False
    if labels.count("plating") != st["plating"][st["gap_columns"].index(x)]: cls_ok = False
check(cls_ok, "classify_site per-column labels agree with intercalation_stats")

# 3. No carbon -> no gap columns, zero counters
sim = mk(new); run(sim, 2000); st = sim.intercalation_stats()
check(st["gap_columns"] == [] and st["plating_total"] == 0, "no carbon -> empty stats")

# 4. Override capacity
sim = mk(new, carbon_h=6, intercalation_capacity=2); run(sim, 6000); st = sim.intercalation_stats()
check(all(c == 2 for c in st["capacities"]), "intercalation_capacity override applied to every gap column")
try:
    mk(new, intercalation_capacity=-1); check(False, "negative capacity rejected in constructor")
except ValueError: check(True, "negative capacity rejected in constructor")

# 5. update_params(intercalation_capacity=...) must not perturb the trajectory (bookkeeping-only param)
a, b = mk(new, carbon_h=6), mk(new, carbon_h=6)
run(a, 2000); run(b, 2000)
b.update_params(intercalation_capacity=3)
run(a, 4000); run(b, 4000)
check(np.array_equal(a.lattice, b.lattice) and a.time == b.time and a.step == b.step,
      "update_params(intercalation_capacity) leaves trajectory unchanged")
b2 = mk(new, carbon_h=6)
try:
    b2.update_params(intercalation_capacity=-5)
    check(b2.p.intercalation_capacity is None, f"update_params rejects negative capacity (got {b2.p.intercalation_capacity})")
except ValueError: check(True, "update_params rejects negative capacity")
# other live params still work (incl. main's nu_p cap)
b3 = mk(new, carbon_h=6); b3.update_params(nu_p=5e6, intercalation_capacity=4)
check(b3.p.nu_p == new.NU_P_MAX and b3.p.intercalation_capacity == 4, "update_params: nu_p cap and capacity together")

# 6. save/load v2 round trip, and a v1-layout pickle (no save_format_version) loads
sim = mk(new, carbon_h=6, intercalation_capacity=4); run(sim, 3000)
p = tmp / "v2.pkl"; sim.save_state(p)
blob = pickle.load(open(p, "rb"))
check(blob.get("save_format_version") == 2 and blob["intercalation_capacity"] == 4, "v2 blob carries version + capacity")
r = new.ElectrodepositionKMC.load_state(p)
check(np.array_equal(r.lattice, sim.lattice) and r.step == sim.step and r.time == sim.time
      and r.intercalation_stats() == sim.intercalation_stats(), "v2 round trip restores lattice + counters")
v1 = {k: blob[k] for k in ("params", "step", "time", "lattice")}
p1 = tmp / "v1.pkl"; pickle.dump(v1, open(p1, "wb"))
r1 = new.ElectrodepositionKMC.load_state(p1)
check(np.array_equal(r1.lattice, sim.lattice) and r1.intercalation_stats() == sim.intercalation_stats(),
      "v1-layout pickle (no version key) loads and derives counters")

# 7. scan file accepts intercalation_capacity (parity with C++ load_config)
sf = tmp / "scan.txt"; sf.write_text("Nx = 20\nintercalation_capacity = 3\nT = 300.0, 400.0\n")
pl = new.parse_scan_file(str(sf))
check(len(pl) == 2 and all(q.intercalation_capacity == 3 for q in pl), "scan file parses intercalation_capacity")

print("\nFAILURES:", len(fails)); [print("  -", f) for f in fails]
sys.exit(1 if fails else 0)
