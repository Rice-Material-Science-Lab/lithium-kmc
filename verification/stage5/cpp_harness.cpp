// Native harness. args: carbon_h periodic steps [capacity seed Nx Ny xoff barrier]. g++ -DSRC='"path"' ; prints step/time/lattice and (if STAGE5) intercalation json + restore checks
#define main lkmc_main
#include SRC
#undef main
#include <cstdio>
int main(int argc, char **argv) {
    int carbon_h = atoi(argv[1]); int periodic = atoi(argv[2]); int steps = atoi(argv[3]);
    int cap = argc > 4 ? atoi(argv[4]) : -1;
    int seed = argc > 5 ? atoi(argv[5]) : 1234;            // optional: seed, Nx, Ny (defaults 1234, 20, 16)
    int NX = argc > 6 ? atoi(argv[6]) : 20, NY = argc > 7 ? atoi(argv[7]) : 16;
    int xoff = argc > 8 ? atoi(argv[8]) : 0;
    double barrier = argc > 9 ? atof(argv[9]) : -1.0;  // optional: intercalation_barrier (eV); <0 keeps the default  // optional: >0 places carbon columns at xoff, xoff+2, ... (< Nx) instead of add_graphite_lattice
    KMCParams p; p.Nx = NX; p.Ny = NY; p.max_steps = 1 << 30; p.max_time = 1e9;
    p.periodic_x = periodic; p.set_rng_seed(seed); p.save_snapshots = false; p.save_npy = false;
    p.output_dir = std::string(getenv("OUTDIR"));
    if (barrier >= 0) p.intercalation_barrier = barrier;
#ifdef STAGE5
    p.intercalation_capacity = cap;
#endif
    ElectrodepositionKMC sim(p);
    if (carbon_h > 0 && xoff == 0) sim.add_graphite_lattice(carbon_h);
    if (carbon_h > 0 && xoff > 0) {
        for (int x = xoff; x < p.Nx; x += 2)
            for (int y = 1; y <= carbon_h; ++y) sim.set_carbon_site(x, y);
        sim.finalize_carbon_placement();
    }
    for (int i = 0; i < steps; ++i) if (!sim.execute_step()) break;
    printf("step=%lld time=%.17g\nlattice=", (long long)sim.step(), sim.time());
    for (int i = 0; i < sim.width() * sim.height(); ++i) printf("%d", sim.lattice_data()[i]);
    printf("\n");
#ifdef STAGE5
    printf("json=%s\n", sim.intercalation_stats_json().c_str());
    std::string blob = sim.serialize_state();
    KMCParams q = p; q.intercalation_capacity = -1; ElectrodepositionKMC r(q);
    bool ok = r.restore_state(blob);
    int nx = 0, ny = 0; bool dims = ElectrodepositionKMC::deserialize_dimensions(blob, nx, ny);
    printf("v2_restore=%d dims=%d,%d,%d json_match=%d lattice_match=%d step_match=%d\n", ok, dims, nx, ny,
           r.intercalation_stats_json() == sim.intercalation_stats_json(),
           memcmp(r.lattice_data(), sim.lattice_data(), p.Nx * p.Ny) == 0, r.step() == sim.step());
    // v1 blob (original layout: nx, ny, step, time, lattice)
    std::string v1; int32_t a = p.Nx, b = p.Ny; auto s = sim.step(); auto tt = sim.time();
    v1.append((char*)&a, 4); v1.append((char*)&b, 4); v1.append((char*)&s, sizeof(s)); v1.append((char*)&tt, sizeof(tt));
    v1.append((const char*)sim.lattice_data(), p.Nx * p.Ny);
    ElectrodepositionKMC r1(q); bool ok1 = r1.restore_state(v1);
    dims = ElectrodepositionKMC::deserialize_dimensions(v1, nx, ny);
    printf("v1_restore=%d dims=%d,%d,%d lattice_match=%d\n", ok1, dims, nx, ny,
           memcmp(r1.lattice_data(), sim.lattice_data(), p.Nx * p.Ny) == 0);
#endif
    return 0;
}
