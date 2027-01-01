/**
 * lkmc-wasm.cpp  —  Lattice Kinetic Monte Carlo Electrodeposition Simulator
 *
 * WASM version of C++ port of LKMC_v2_commented_b.py.
 *
 * v2 update (2026-09-27):
 *   Fixed pre-hop destination energy evaluation. The moving atom's hypothetical
 *   FREE/DEPOSITED state is now determined from the destination neighborhood
 *   before e_final is calculated, without requiring the empty destination site
 *   to already contain the atom.
 *   Fixed RNG initialization so rng_seed now determines the PCG64 sequence for
 *   native, configuration-file, WASM, and batch runs.
 *   Fixed fill percentage so permanently unavailable SUBSTRATE and CARBON sites
 *   are excluded from the denominator.
 *   Added centralized parameter validation before allocation/rate calculation
 *   to reject values that could overflow, divide by zero, or corrupt KMC rates.
 *
 *  * Build (canonical command lives in scripts/build-wasm.sh; this line must match it
 *    exactly -- scripts/check_wasm_build_config.py enforces it in CI):
 * em++ lkmc-wasm.cpp -o public/lkmc-wasm.js -O3 -std=c++17 -fexceptions -sINITIAL_MEMORY=268435456 -sALLOW_MEMORY_GROWTH=1 -sEXPORT_ES6=1 -sMODULARIZE=1 -sEXPORTED_FUNCTIONS="['_set_params','_update_simulation_params','_init_simulation','_mark_carbon','_unmark_carbon','_finalize_carbon_placement','_add_graphite_lattice','_run_steps','_get_lattice_data','_get_width','_get_stats_json','_get_stats_json_len','_get_intercalation_json','_get_intercalation_json_len','_get_height','_get_lattice','_get_lattice_size','_get_fill','_get_passivated','_get_step','_get_time','_get_wall_time','_play','_pause','_stop','_step_once','_playback_tick','_set_batch_size','_set_stats_interval','_get_stats_interval','_get_playback_state','_get_terminated','_get_cell_coordination','_get_snapshot_count','_get_snapshot_step','_get_snapshot_lattice','_save_state','_get_save_state_len','_load_state','_peek_state_dimensions','_run_batch_begin','_run_batch_single','_run_batch_end','_run_batch','_get_batch_json','_cleanup_simulation','_force_update_frontend','_malloc','_free']" -sEXPORTED_RUNTIME_METHODS="['ccall','cwrap','HEAP8','HEAPU8','HEAP32','HEAPF64','wasmMemory']" -sALLOW_TABLE_GROWTH=1
 * Exported WASM stuff:
 *   _set_params(int Nx, int Ny, double d0, double T, double e0, double e1, double nu_f, double nu_d, double nu_p, double carbon_energy, int seed)
 *   _update_simulation_params(double d0, double T, double nu_f, double nu_d, double nu_p, double e0, double e1, double carbon_energy)
 *   _get_lattice_data()
 *   _get_width()
 *   _get_height()
 *   _get_step()
 *   _get_time()
 *   _get_fill()
 *   _cleanup_simulation()
 *
 * Then, you should be able to use this on the web
 *
 * Emscripten docs (if you're confused):
 * https://emscripten.org/docs/index.html
 *
 *
 *  Params (all fields are optional; unrecognised keys are ignored):
 *
 *   Nx          = 40
 *   Ny          = 25
 *   T           = 300.0
 *   d0          = 1e3
 *   e0          = -0.2
 *   e1          = -0.5
 *   nu_f        = 5e9
 *   nu_d        = 1e9
 *   nu_p        = 1e6
 *   max_steps   = 400000
 *   max_time    = 100.0
 *   rng_seed    = 394583
 *   periodic_x  = 1
 *   log_every   = 1000
 *   snapshot_every = 10000
 *   save_snapshots = 1
 *   save_npy    = 1
 *   output_dir  = kmc_output
 *   history_file = time_series.csv
 *
 * Output files are written to output_dir/.
 */

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#ifndef __EMSCRIPTEN__
#include <filesystem>
#endif
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
extern "C"
{
    EM_JS(void, updateFrontend, (int step), {
        if (typeof window.updateSimulation === "function")
        {
            window.updateSimulation(step);
        }
    });

    EM_JS(void, notifySimTerminated, (), {
        if (typeof window.onSimulationTerminated === "function")
        {
            window.onSimulationTerminated();
        }
    });

    EM_JS(void, notifyBatchProgress, (int done, int total), {
        if (typeof window.onBatchRunProgress === "function")
        {
            window.onBatchRunProgress(done, total);
        }
    });
}
#endif
#ifndef __EMSCRIPTEN__
namespace fs = std::filesystem;
#endif

// ---------------------------------------------------------------------------
// PCG64 compatible output generator.
// Exact NumPy PCG64 reproduction requires importing the state/inc values.
//
// numpy uses PCG64 with a 128-bit LCG and XSL-RR output function.
// This class reproduces exactly the same sequence when initialized with
// the state/inc extracted from numpy via get_pcg64_state.py.
//
// Algorithm: advance state via 128-bit LCG, then apply XSL-RR output.
//   state = state * MUL + inc  (mod 2^128)
//   output = xsl_rr(new_state)  -> top 53 bits -> double in [0,1)
//
// To get the correct state/inc for a given Python seed, run:
//   python3 get_pcg64_state.py <seed>
// and paste the printed values into params.cfg as pcg_state_hi, etc.
// ---------------------------------------------------------------------------
struct PCG64State
{
    uint64_t state_hi = 0x50c3ed493ae78588ULL; // default: numpy seed=394583
    uint64_t state_lo = 0x2c8bef01c72f99e5ULL;
    uint64_t inc_hi = 0x71a5befeec2f5ccaULL;
    uint64_t inc_lo = 0x4df2b37d5d7aa1cbULL;

    // expand passed int into 256 bits needed
    void seed(uint64_t s)
    {
        auto splitmix64 = [](uint64_t &state) -> uint64_t
        {
            uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };

        state_hi = splitmix64(s);
        state_lo = splitmix64(s);
        inc_hi = splitmix64(s);
        inc_lo = splitmix64(s) | 1ULL;
    }
};

class PCG64
{
public:
    explicit PCG64(const PCG64State &s)
        : s_hi_(s.state_hi), s_lo_(s.state_lo),
          i_hi_(s.inc_hi), i_lo_(s.inc_lo) {}

    double next_double()
    {
        advance();
        return (double)(xsl_rr() >> 11u) * (1.0 / 9007199254740992.0);
    }

private:
    uint64_t s_hi_, s_lo_, i_hi_, i_lo_;

    void advance()
    {
        // 128-bit LCG multiplier (same as numpy):
        // MUL = 0x2360ed051fc65da4_4385df649fccf645
        __uint128_t s = ((__uint128_t)s_hi_ << 64) | s_lo_;
        __uint128_t inc = ((__uint128_t)i_hi_ << 64) | i_lo_;
        const uint64_t MUL_HI = 0x2360ed051fc65da4ULL;
        const uint64_t MUL_LO = 0x4385df649fccf645ULL;
        const __uint128_t MUL =
            ((__uint128_t)MUL_HI << 64) | (__uint128_t)MUL_LO;
        s = s * MUL + inc;
        s_hi_ = (uint64_t)(s >> 64);
        s_lo_ = (uint64_t)s;
    }

    uint64_t xsl_rr() const
    {
        uint64_t xsl = s_hi_ ^ s_lo_;
        uint32_t rot = (uint32_t)(s_hi_ >> 58u);
        return (xsl >> rot) | (xsl << ((-rot) & 63u));
    }
};

// ---------------------------------------------------------------------------
// Lattice state codes
// ---------------------------------------------------------------------------
constexpr int8_t EMPTY = 0;
constexpr int8_t FREE = 1;
constexpr int8_t DEPOSITED = 2;
constexpr int8_t SUBSTRATE = 3;
constexpr int8_t PASSIVATED = 4;
constexpr int8_t CARBON = 5; // graphite anode site -- rigid, permanent, like SUBSTRATE
// ---------------------------------------------------------------------------
// Hexagonal lattice neighbour offsets (odd-r horizontal layout)
// ---------------------------------------------------------------------------

static constexpr int EVEN_DX[6] = {
    1, -1,
    0, -1,
    0, -1};

static constexpr int EVEN_DY[6] = {
    0, 0,
    -1, -1,
    1, 1};

static constexpr int ODD_DX[6] = {
    1, -1,
    1, 0,
    1, 0};

static constexpr int ODD_DY[6] = {
    0, 0,
    -1, -1,
    1, 1};

struct KMCParams
{
    int Nx = 100;
    int Ny = 100;
    double T = 300.0;
    double d0 = 1000.0;
    double e0 = -0.28;
    double e1 = -0.50;
    double carbon_energy = -0.35; // eV — graphite bond. Softer than -0.6 so a
    // surface cluster can compete with a gallery; still deeper than one
    // Li-Li bond (e0). Matches Python KMCParams.carbon_energy.
    // Activation energy (eV) for entering or leaving a gallery (a site
    // with two or more carbon neighbours), measured from the higher well.
    // 0 would keep the historical symmetric saddle. Matches Python.
    double intercalation_barrier = 0.30;
    int intercalation_capacity = -1; // Stage 5: per gap-column Li capacity; -1 = derive from neighbouring carbon height (row count), >=0 overrides
    double nu_f = 5e9;  // matches Python KMCParams default
    double nu_d = 5e9;  // matches Python KMCParams default
    double nu_p = 1e3;  // matches Python KMCParams default
    double kB = 8.617333262145e-5; // eV / K
    int max_steps = 400000;
    double max_time = 100.0;
    double stop_fill_fraction = -1.0;
    int stop_fill_total_sites = 0;
    int rng_seed = 394583;
    // Explicit PCG64 state fields remain available for exact state imports.
    // Normal initialization derives this state from rng_seed.
    PCG64State pcg = {};
    bool periodic_x = true;
    int log_every = 1000;
    int snapshot_every = 100;
    bool save_snapshots = true;
    bool save_npy = true;
    std::string output_dir = "kmc_output";
    std::string history_filename = "time_series.csv";

    KMCParams()
    {
        set_rng_seed(rng_seed);
    }

    void set_rng_seed(int seed)
    {
        rng_seed = seed;
        pcg.seed(static_cast<uint64_t>(seed));
    }
};

// Parse a simple "key = value" config file.
static inline int toInt(const std::string &s, int def = 0)
{
    try
    {
        return s.empty() ? def : std::stoi(s);
    }
    catch (...)
    {
        return def;
    }
}

static inline double toDouble(const std::string &s, double def = 0.0)
{
    try
    {
        return s.empty() ? def : std::stod(s);
    }
    catch (...)
    {
        return def;
    }
}

static inline uint64_t toHex(const std::string &s, uint64_t def = 0)
{
    try
    {
        return s.empty() ? def : std::stoull(s, nullptr, 16);
    }
    catch (...)
    {
        return def;
    }
}
KMCParams load_config(const std::string &path, KMCParams p = {})
{
    std::ifstream f(path);
    if (!f)
        throw std::runtime_error("Cannot open config file: " + path);
    std::string line;
    while (std::getline(f, line))
    {
        // Strip comments and leading/trailing whitespace.
        auto hash = line.find('#');
        if (hash != std::string::npos)
            line.erase(hash);
        auto eq = line.find('=');
        if (eq == std::string::npos)
            continue;
        std::string key = line.substr(0, eq);
        std::string val = line.substr(eq + 1);
        // Trim whitespace.
        auto trim = [](std::string &s)
        {
            size_t b = s.find_first_not_of(" \t\r\n");
            size_t e = s.find_last_not_of(" \t\r\n");
            s = (b == std::string::npos) ? "" : s.substr(b, e - b + 1);
        };
        trim(key);
        trim(val);
        if (key == "Nx")
            p.Nx = toInt(val, p.Nx);
        else if (key == "Ny")
            p.Ny = toInt(val, p.Ny);
        else if (key == "T")
            p.T = toDouble(val, p.T);
        else if (key == "d0")
            p.d0 = toDouble(val, p.d0);
        else if (key == "e0")
            p.e0 = toDouble(val, p.e0);
        else if (key == "e1")
            p.e1 = toDouble(val, p.e1);
        else if (key == "nu_f")
            p.nu_f = toDouble(val, p.nu_f);
        else if (key == "nu_d")
            p.nu_d = toDouble(val, p.nu_d);
        else if (key == "nu_p")
            p.nu_p = toDouble(val, p.nu_p);
        else if (key == "max_steps")
            p.max_steps = toInt(val, p.max_steps);
        else if (key == "max_time")
            p.max_time = toDouble(val, p.max_time);

        else if (key == "rng_seed")
            p.set_rng_seed(toInt(val, p.rng_seed));

        else if (key == "pcg_state_hi")
            p.pcg.state_hi = toHex(val, p.pcg.state_hi);
        else if (key == "pcg_state_lo")
            p.pcg.state_lo = toHex(val, p.pcg.state_lo);
        else if (key == "pcg_inc_hi")
            p.pcg.inc_hi = toHex(val, p.pcg.inc_hi);
        else if (key == "pcg_inc_lo")
            p.pcg.inc_lo = toHex(val, p.pcg.inc_lo);

        else if (key == "periodic_x")
            p.periodic_x = (toInt(val, 1) != 0);
        else if (key == "log_every")
            p.log_every = toInt(val, p.log_every);
        else if (key == "snapshot_every")
            p.snapshot_every = toInt(val, p.snapshot_every);
        else if (key == "save_snapshots")
            p.save_snapshots = (toInt(val, 1) != 0);
        else if (key == "save_npy")
            p.save_npy = (toInt(val, 1) != 0);
        else if (key == "intercalation_barrier")
            p.intercalation_barrier = toDouble(val, p.intercalation_barrier);
        else if (key == "intercalation_capacity")
            p.intercalation_capacity = toInt(val, p.intercalation_capacity);

        else if (key == "output_dir")
            p.output_dir = val;
        else if (key == "history_file")
            p.history_filename = val;
    }
    return p;
}

// ---------------------------------------------------------------------------
// Fenwick Tree (Binary Indexed Tree) — mirrors Python FenwickTree class
// ---------------------------------------------------------------------------
class FenwickTree
{
public:
    explicit FenwickTree(int size)
        : size_(size), tree_(size + 1, 0.0) {}

    void reset(int size)
    {
        size_ = size;
        tree_.assign(size + 1, 0.0);
    }

    // Add delta to the element at 0-based index idx.
    void update(int idx, double delta)
    {
        for (int i = idx + 1; i <= size_; i += i & -i)
            tree_[i] += delta;
    }

    // Return total sum of all elements.
    double total() const
    {
        int i = size_;
        double s = 0.0;
        while (i > 0)
        {
            s += tree_[i];
            i -= i & -i;
        }
        return s;
    }

    // Return smallest 0-based index whose prefix sum >= target.
    int find_prefix_index(double target) const
    {
        int idx = 0;
        int bit = 1;
        while (bit < size_)
            bit <<= 1;
        bit >>= 1;
        while (bit > 0)
        {
            int nxt = idx + bit;
            if (nxt <= size_ && tree_[nxt] < target)
            {
                target -= tree_[nxt];
                idx = nxt;
            }
            bit >>= 1;
        }
        // Clamp: idx here is 0-based "last index whose prefix < target",
        // so the returned event index is idx, but it must never reach size_.
        if (idx >= size_)
            idx = size_ - 1;
        return idx;
    }

private:
    int size_;
    std::vector<double> tree_;
};

// ---------------------------------------------------------------------------
// Event descriptor (compact, avoids heap allocation per event)
// ---------------------------------------------------------------------------
struct Event
{
    bool is_drop;
    bool is_passivation;
    bool is_depassivation;
    int16_t sx, sy;
    int16_t dx, dy;
};

// for stats stuff

struct StatsRow
{
    int step;
    double time;
    int empty;
    int free;
    int deposited;
    int passivated;
    int substrate;
    double fill;
    double total_rate;
    double nu_p_used;     // debug: the nu_p value active at this step
};

// ---------------------------------------------------------------------------
// History record
// ---------------------------------------------------------------------------
struct HistoryRow
{
    std::string label;
    int step;
    double time;
    int n_free;
    int n_deposited;
    int n_total;
    double total_rate;
};

// ---------------------------------------------------------------------------
// Main simulator class (mirrors ElectrodepositionKMC)
// ---------------------------------------------------------------------------
class ElectrodepositionKMC
{
public:
    ~ElectrodepositionKMC() = default;
    // Events per lattice site: 6 hop directions + 1 passivation + 1
    // de-passivation (SEI breakdown, reverts PASSIVATED -> DEPOSITED).
    static constexpr int kEventsPerSite = 8;
    // How often (in steps) to fully recompute every rate from scratch,
    // correcting the floating-point drift that accumulates from
    // incremental Fenwick-tree updates over long runs.
    static constexpr int kRebuildInterval = 50000;
    static constexpr double kExactRateLimit = 1e14;
    // Upper cap on passivation rate nu_p (s^-1). 0 is valid and applies
    // no barrier / produces no passivated atoms.
    static constexpr double kNuPMax = 1e6;
    bool rates_dirty_ = false;

    static KMCParams validate_parameters(const KMCParams &p)
    {
        if (p.Nx < 1)
            throw std::invalid_argument("Nx must be >= 1.");
        if (p.Ny < 2)
            throw std::invalid_argument("Ny must be >= 2.");
        if (p.Nx > std::numeric_limits<int16_t>::max() ||
            p.Ny > std::numeric_limits<int16_t>::max())
        {
            throw std::invalid_argument(
                "Nx and Ny must be <= 32767 because event coordinates use int16_t."
            );
        }

        const int64_t site_count =
            static_cast<int64_t>(p.Nx) * static_cast<int64_t>(p.Ny);
        const int64_t event_count =
            static_cast<int64_t>(p.Nx) + site_count * kEventsPerSite;
        if (event_count > std::numeric_limits<int>::max())
        {
            throw std::invalid_argument(
                "Lattice dimensions create too many events for 32-bit indexing."
            );
        }

        auto require_finite = [](double value, const char *name)
        {
            if (!std::isfinite(value))
                throw std::invalid_argument(std::string(name) + " must be finite.");
        };
        auto require_nonnegative = [&](double value, const char *name)
        {
            require_finite(value, name);
            if (value < 0.0)
                throw std::invalid_argument(std::string(name) + " must be >= 0.");
        };

        require_finite(p.T, "T");
        if (p.T <= 0.0)
            throw std::invalid_argument("T must be > 0.");
        require_finite(p.kB, "kB");
        if (p.kB <= 0.0)
            throw std::invalid_argument("kB must be > 0.");

        require_nonnegative(p.d0, "d0");
        require_nonnegative(p.nu_f, "nu_f");
        require_nonnegative(p.nu_d, "nu_d");
        require_nonnegative(p.nu_p, "nu_p");
        require_finite(p.e0, "e0");
        require_finite(p.e1, "e1");
        require_finite(p.carbon_energy, "carbon_energy");
        require_nonnegative(p.intercalation_barrier, "intercalation_barrier");

        if (p.max_steps < 0)
            throw std::invalid_argument("max_steps must be >= 0.");
        require_finite(p.max_time, "max_time");
        if (p.max_time < 0.0)
            throw std::invalid_argument("max_time must be >= 0.");
        if (p.log_every <= 0)
            throw std::invalid_argument("log_every must be >= 1.");
        if (p.snapshot_every <= 0)
            throw std::invalid_argument("snapshot_every must be >= 1.");
        if (p.intercalation_capacity < -1)
            throw std::invalid_argument("intercalation_capacity must be >= 0, or -1 to derive.");

        require_finite(p.stop_fill_fraction, "stop_fill_fraction");
        if (p.stop_fill_fraction > 1.0)
            throw std::invalid_argument("stop_fill_fraction must be <= 1.");
        if (p.output_dir.empty())
            throw std::invalid_argument("output_dir must not be empty.");
        if (p.history_filename.empty())
            throw std::invalid_argument("history_filename must not be empty.");

        KMCParams out = p;
        if (out.nu_p > kNuPMax)
            out.nu_p = kNuPMax;
        return out;
    }

    explicit ElectrodepositionKMC(const KMCParams &p)
        : p_(validate_parameters(p)),
          rng_(p_.pcg),
          lattice_(static_cast<size_t>(p_.Ny) * p_.Nx, EMPTY),
          num_drop_(p_.Nx),
          num_hop_(p_.Nx * p_.Ny * kEventsPerSite),
          max_events_(p_.Nx + p_.Nx * p_.Ny * kEventsPerSite),
          event_rates_(p_.Nx + p_.Nx * p_.Ny * kEventsPerSite, 0.0),
          ftree_(p_.Nx + p_.Nx * p_.Ny * kEventsPerSite),
          idx_to_event_(p_.Nx + p_.Nx * p_.Ny * kEventsPerSite)
    {
        wall_start_ = std::chrono::steady_clock::now();

        // Substrate row (row 0).
        for (int x = 0; x < p_.Nx; ++x)
            at(x, 0) = SUBSTRATE;

        memset(energy_lookup_, 0, sizeof(energy_lookup_));
        energy_lookup_[DEPOSITED][DEPOSITED] = p_.e0;
        energy_lookup_[DEPOSITED][SUBSTRATE] = p_.e1;
        energy_lookup_[SUBSTRATE][DEPOSITED] = p_.e1;
        energy_lookup_[SUBSTRATE][SUBSTRATE] = p_.e1;
        energy_lookup_[PASSIVATED][DEPOSITED] = p_.e0;
        energy_lookup_[DEPOSITED][PASSIVATED] = p_.e0;
        energy_lookup_[PASSIVATED][PASSIVATED] = p_.e0;
        energy_lookup_[PASSIVATED][SUBSTRATE] = p_.e1;
        energy_lookup_[SUBSTRATE][PASSIVATED] = p_.e1;
	//        energy_lookup_[FREE][CARBON] = p_.carbon_energy;
	//        energy_lookup_[CARBON][FREE] = p_.carbon_energy;
        energy_lookup_[DEPOSITED][CARBON] = p_.carbon_energy;
        energy_lookup_[CARBON][DEPOSITED] = p_.carbon_energy;
        energy_lookup_[PASSIVATED][CARBON] = p_.carbon_energy;
        energy_lookup_[CARBON][PASSIVATED] = p_.carbon_energy;

// Prepare output directory.
#ifndef __EMSCRIPTEN__
        out_dir_ = fs::path(p_.output_dir);
        fs::create_directories(out_dir_);
        if (p_.save_snapshots)
            fs::create_directories(out_dir_ / "snapshots");
#endif
        // Pre-size reusable scratch buffers once, up front, so steady-state
        // simulation never triggers a vector/map reallocation.
        refresh_visited_.assign((size_t)p_.Nx * p_.Ny, false);
        relax_in_queue_.assign((size_t)p_.Nx * p_.Ny, false);
        refresh_targets_.reserve(64);
        refresh_bfs_queue_.reserve(64);
        relax_queue_.reserve(64);
        relax_changed_.reserve(64);
        step_directly_changed_.reserve(4);
        step_all_changed_.reserve(64);

        // Build event index table.
        setup_indices();

        // Build initial rate table.
        rebuild_all_rates();

        // Record initial state.
        record_history("initial");
        record_stats();
#ifndef __EMSCRIPTEN__
        if (p_.save_snapshots)
            save_snapshot("initial");
        if (p_.save_npy)
            save_lattice_npy("initial");
#endif
    }

    const int8_t *lattice_data() const
    {
        return lattice_.data();
    }

    int width() const
    {
        return p_.Nx;
    }

    int height() const
    {
        return p_.Ny;
    }

    // -----------------------------------------------------------------------
    // Public API
    // -----------------------------------------------------------------------
    void run_cli()
    {
        while (step_ < p_.max_steps && time_ < p_.max_time)
        {

            if (p_.stop_fill_fraction > 0.0)
            {
                if (fill_percentage() >= p_.stop_fill_fraction * 100.0)
                    break;
            }
            if (!execute_step())
                break;
            if (step_ % p_.log_every == 0)
            {
                record_history("regular");

                std::cout
                    << "step=" << step_
                    << " time=" << std::scientific << time_
                    << " fill=" << fill_percentage()
                    << "% rate=" << ftree_.total()
                    << "\n";
            }
#ifndef __EMSCRIPTEN__
            if (p_.save_snapshots && step_ % p_.snapshot_every == 0)
            {
                char tag[32];
                snprintf(tag, sizeof(tag), "step_%07d", step_);

                std::cout 
                    << "Saving snapshot: "
                    << tag
                    << "  step="
                    << step_
                    << "  time="
                    << std::scientific
                    << time_
                    << std::endl;

                save_snapshot(tag);
            }
            if (p_.save_npy && step_ % p_.snapshot_every == 0)
            {
                char tag[32];
                snprintf(tag, sizeof(tag), "step_%07d", step_);
                save_lattice_npy(tag);
            }
#endif
        }
        finalize_outputs();
    }

    int step() const { return step_; }
    bool is_terminated() const { return terminated_; }
    double time() const { return time_; }

    // Public wrapper so the frontend can inspect a clicked cell without
    // exposing the whole private energetics API.
    int get_coordination_at(int x, int y) const
    {
        if (x < 0 || x >= p_.Nx || y < 0 || y >= p_.Ny)
            return -1;
        return coordination_number(x, y);
    }

    int snapshot_count() const
    {
        return (int)lattice_snapshots_.size();
    }

    int snapshot_step_at(int idx) const
    {
        if (idx < 0 || idx >= (int)lattice_snapshots_.size())
            return -1;
        return lattice_snapshots_[idx].step;
    }

    const int8_t *snapshot_lattice_at(int idx) const
    {
        if (idx < 0 || idx >= (int)lattice_snapshots_.size())
            return nullptr;
        return lattice_snapshots_[idx].data.data();
    }
    // Serializes everything needed to resume a run: dimensions, step/time,
    // the raw lattice, and current params. Format is a flat buffer the
    // frontend can base64/store and hand back later.
    // Stage 5 save format v2: magic "LKMC" + version 2, then Nx, Ny,
    // step, time, intercalation_capacity, lattice, and per-column
    // capacities (audit-only; restore recomputes them from the lattice).
    // Blobs without the magic are the original v1 layout and still load.
    std::string serialize_state() const
    {
        std::ostringstream out(std::ios::binary);
        auto write = [&](const void *ptr, size_t n) {
            out.write(reinterpret_cast<const char *>(ptr), n);
        };
        const char magic[4] = {'L', 'K', 'M', 'C'};
        int32_t version = 2;
        int32_t nx = p_.Nx, ny = p_.Ny;
        int32_t capacity = p_.intercalation_capacity;
        write(magic, 4);
        write(&version, sizeof(version));
        write(&nx, sizeof(nx));
        write(&ny, sizeof(ny));
        write(&step_, sizeof(step_));
        write(&time_, sizeof(time_));
        write(&capacity, sizeof(capacity));
        write(lattice_.data(), lattice_.size());
        ColumnLayout layout = column_layout(); // once, not once per column
        for (int x = 0; x < p_.Nx; ++x)
        {
            int32_t cap = layout.capacity[x];
            write(&cap, sizeof(cap));
        }
        return out.str();
    }

    static bool deserialize_dimensions(const std::string &blob, int &nx, int &ny)
    {
        if (blob.size() >= 4 && blob.compare(0, 4, "LKMC") == 0)
        {
            if (blob.size() < 16)
                return false;
            memcpy(&nx, blob.data() + 8, sizeof(int32_t));
            memcpy(&ny, blob.data() + 12, sizeof(int32_t));
            return true;
        }
        if (blob.size() < sizeof(int32_t) * 2)
            return false;
        memcpy(&nx, blob.data(), sizeof(int32_t));
        memcpy(&ny, blob.data() + sizeof(int32_t), sizeof(int32_t));
        return true;
    }

    // Restores lattice/step/time from a blob produced by serialize_state(),
    // matching this instance's Nx/Ny (caller must construct with the right
    // dimensions first via set_params + init_simulation).
    bool restore_state(const std::string &blob)
    {
        if (blob.size() >= 4 && blob.compare(0, 4, "LKMC") == 0)
        {
            int32_t version = 0;
            memcpy(&version, blob.data() + 4, sizeof(version));
            if (version != 2)
                return false;
            size_t header = 16 + sizeof(step_) + sizeof(time_) + sizeof(int32_t);
            if (blob.size() < header + lattice_.size())
                return false;
            size_t offset = 16;
            memcpy(&step_, blob.data() + offset, sizeof(step_));
            offset += sizeof(step_);
            memcpy(&time_, blob.data() + offset, sizeof(time_));
            offset += sizeof(time_);
            int32_t capacity = 0;
            memcpy(&capacity, blob.data() + offset, sizeof(capacity));
            offset += sizeof(capacity);
            p_.intercalation_capacity = capacity;
            memcpy(lattice_.data(), blob.data() + offset, lattice_.size());
            // Trailing per-column capacities are audit-only; counters
            // are recomputed from the lattice, so they are not trusted.
            rebuild_all_rates();
            return true;
        }
        size_t header = sizeof(int32_t) * 2 + sizeof(step_) + sizeof(time_);
        if (blob.size() < header + lattice_.size())
            return false;

        size_t offset = sizeof(int32_t) * 2;
        memcpy(&step_, blob.data() + offset, sizeof(step_));
        offset += sizeof(step_);
        memcpy(&time_, blob.data() + offset, sizeof(time_));
        offset += sizeof(time_);
        memcpy(lattice_.data(), blob.data() + offset, lattice_.size());

        rebuild_all_rates();
        return true;
    }
    double wall_time() const
    {
        return std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wall_start_
        ).count();
    }

private:
    // -----------------------------------------------------------------------
    // Lattice access helpers
    // -----------------------------------------------------------------------
    int8_t &at(int x, int y) { return lattice_[y * p_.Nx + x]; }
    int8_t at(int x, int y) const { return lattice_[y * p_.Nx + x]; }

    // Wrap x for periodic BC; returns -1 when out of bounds (non-periodic).
    int wrap_x(int x) const
    {
        if (p_.periodic_x)
            return ((x % p_.Nx) + p_.Nx) % p_.Nx;
        if (x >= 0 && x < p_.Nx)
            return x;
        return -1;
    }

    // Neighbour iteration helper: calls f(nx, ny) for each valid neighbour of (x,y).
    template <typename F>
    void for_each_neighbour(int x, int y, F &&f) const
    {

        const int *DX;
        const int *DY;

        if (y & 1)
        {
            DX = ODD_DX;
            DY = ODD_DY;
        }
        else
        {
            DX = EVEN_DX;
            DY = EVEN_DY;
        }

        for (int i = 0; i < 6; i++)
        {

            int nx = wrap_x(x + DX[i]);
            int ny = y + DY[i];

            if (nx == -1)
                continue;

            if (ny < 0 || ny >= p_.Ny)
                continue;

            f(nx, ny);
        }
    }

    // -----------------------------------------------------------------------
    // Event indexing (mirrors Python _setup_indices, drop_index, hop_base_index)
    // -----------------------------------------------------------------------
    void setup_indices()
    {
        int top_y = p_.Ny - 1;
        // Drop events: indices [0, Nx)
        for (int x = 0; x < p_.Nx; ++x)
        {
            idx_to_event_[x] =
            {
                true,
                false,
                false,
                0,
                0,
                (int16_t)x,
                (int16_t)top_y
            };
        }
        int base = num_drop_;
        for (int y = 0; y < p_.Ny; ++y)
        {
            for (int x = 0; x < p_.Nx; ++x)
            {
                int site_off = (y * p_.Nx + x) * kEventsPerSite;
                for (int d = 0; d < 6; ++d)
                {
                    int idx = base + site_off + d;

                    const int *DX = (y & 1) ? ODD_DX : EVEN_DX;
                    const int *DY = (y & 1) ? ODD_DY : EVEN_DY;

                    idx_to_event_[idx] =
                    {
                        false,
                        false,
                        false,
                        (int16_t)x,
                        (int16_t)y,
                        (int16_t)(x + DX[d]),
                        (int16_t)(y + DY[d])
                    };
                }

                // passivation event
                idx_to_event_[base + site_off + 6] =
                {
                    false,
                    true,
                    false,
                    (int16_t)x,
                    (int16_t)y,
                    0,
                    0
                };

                // de-passivation (SEI breakdown) event
                idx_to_event_[base + site_off + 7] =
                {
                    false,
                    false,
                    true,
                    (int16_t)x,
                    (int16_t)y,
                    0,
                    0
                };
            }
        }
    }

    int drop_index(int x) const { return x; }
    int hop_base_index(int x, int y) const
    {
        return num_drop_ + (y * p_.Nx + x) * kEventsPerSite;
    }

    // -----------------------------------------------------------------------
    // Energetics
    // -----------------------------------------------------------------------
    bool in_gallery(int x, int y) const
    {
        int n_carbon = 0;
        for_each_neighbour(x, y, [&](int nx, int ny)
        {
            if (at(nx, ny) == CARBON)
                n_carbon++;
        });
        // Two or more carbon neighbours: sandwiched between sheets.
        // One carbon neighbour is the outer face of a stack.
        return n_carbon >= 2;
    }

    double calc_local_energy(int x, int y, int8_t atom_type) const
    {
        double e = 0.0;
        int dep_neighbors_at_site = -1;
        if (atom_type == DEPOSITED)
            dep_neighbors_at_site = deposited_only_neighbor_count(x, y);

        for_each_neighbour(x, y, [&](int nx, int ny)
        {
            int8_t n = at(nx, ny);

            if (atom_type == DEPOSITED && n == PASSIVATED)
            {
                if (dep_neighbors_at_site >= 2)
                    e += energy_lookup_[DEPOSITED][PASSIVATED];
            }
            else if (atom_type == PASSIVATED && n == DEPOSITED)
            {
                if (deposited_only_neighbor_count(nx, ny) >= 2)
                    e += energy_lookup_[PASSIVATED][DEPOSITED];
            }
            else
            {
                e += energy_lookup_[atom_type][n];
            }
        });

        return e;
    }

    int coordination_number(int x, int y) const
    {
        int coord = 0;

        for_each_neighbour(x, y, [&](int nx, int ny)
        {
            int8_t s = at(nx, ny);

            if (s == DEPOSITED || s == PASSIVATED)
                coord++;
        });

        return coord;
    }

    int deposited_only_neighbor_count(int x, int y) const
    {
        int n_dep = 0;
        for_each_neighbour(x, y, [&](int nx, int ny)
        {
            if (at(nx, ny) == DEPOSITED)
                n_dep++;
        });
        return n_dep;
    }

    double bond_energy(int coordination) const
    {
        // Simple version

        return p_.e0 * coordination;
    }

    // Determine the state a hypothetical mobile atom would have at a site.
    // Unlike desired_bond_state(), this does not inspect the site's current
    // occupancy, so it can be used while an empty site is evaluated as a hop
    // destination.
    int8_t desired_mobile_state_at_site(int x, int y) const
    {
        bool bonded = false;
        for_each_neighbour(x, y, [&](int nx, int ny)
        {
            int8_t neighbor = at(nx, ny);
            if (neighbor == DEPOSITED ||
                neighbor == SUBSTRATE ||
                neighbor == CARBON)
            {
                bonded = true;
            }
        });
        return bonded ? DEPOSITED : FREE;
    }

    // Ordinary hops, including adsorption on the outside of a carbon stack,
    // use the symmetric saddle nu * exp(-dE / 2kT). Gallery hops (entering
    // or leaving a site with two or more carbon neighbours) use a fixed
    // activation energy measured from the higher well, so the deep gallery
    // does not pull lithium in faster than the attempt frequency:
    //   nu * exp(-(max(dE, 0) + intercalation_barrier) / kT)
    // Same saddle both ways, so the ratio of the two rates is exp(-dE / kT).
    // A zero barrier leaves every hop on the historical formula.
    double get_event_rate(const Event &ev) const
    {
        if (ev.is_drop)
        {
            int x1 = ev.dx;
            int y1 = ev.dy;
            return (at(x1, y1) == EMPTY) ? p_.d0 : 0.0;
        }

        // de-passivation does not exist in the Python kernel -- always 0.
        if (ev.is_depassivation)
            return 0.0;

        int x0 = ev.sx, y0 = ev.sy;
        int8_t atype = at(x0, y0);

        if (ev.is_passivation)
        {
            if (atype != DEPOSITED)
                return 0.0;
            bool exposed = false;
            for_each_neighbour(x0, y0, [&](int nx, int ny)
            {
                if (at(nx, ny) == EMPTY)
                    exposed = true;
            });
            return exposed ? p_.nu_p : 0.0;
        }

        if (atype != FREE && atype != DEPOSITED)
            return 0.0;

        int x1 = wrap_x(ev.dx);
        int y1 = ev.dy;
        if (x1 == -1 || y1 < 0 || y1 >= p_.Ny)
            return 0.0;
        if (at(x1, y1) != EMPTY)
            return 0.0;

        double nu = (atype == FREE) ? p_.nu_f : p_.nu_d;
        double e_init = calc_local_energy(x0, y0, atype);

        int8_t old = const_cast<ElectrodepositionKMC *>(this)->at(x0, y0);
        const_cast<ElectrodepositionKMC *>(this)->at(x0, y0) = EMPTY;

        // Determine the moving atom's hypothetical state at the empty
        // destination before evaluating its final local energy.
        int8_t final_type = desired_mobile_state_at_site(x1, y1);
        double e_final = calc_local_energy(x1, y1, final_type);

        const_cast<ElectrodepositionKMC *>(this)->at(x0, y0) = old;

        if (!std::isfinite(e_final) || !std::isfinite(e_init))
            return 0.0;

        double dE = e_final - e_init;
        if (p_.intercalation_barrier > 0.0 &&
            in_gallery(x0, y0) != in_gallery(x1, y1))
        {
            double barrier = dE > 0.0 ? dE : 0.0;
            return nu * exp(-(barrier + p_.intercalation_barrier) / (p_.kB * p_.T));
        }
        return nu * exp(-dE / (2.0 * p_.kB * p_.T));
    }

    void update_rate_at(int idx)
    {
        double new_rate = get_event_rate(idx_to_event_[idx]);

        if(!std::isfinite(new_rate))
        {
#ifndef __EMSCRIPTEN__
            printf(
                "INVALID RATE idx=%d rate=%e\n",
                idx,
                new_rate
            );
#endif
            new_rate = 0.0;
        }

        if(new_rate > 1e100)
        {
#ifndef __EMSCRIPTEN__
            printf(
                "RATE TOO LARGE idx=%d rate=%e\n",
                idx,
                new_rate
            );
#endif
            new_rate = 1e100;
        }
        double delta = new_rate - event_rates_[idx];
        // Adding/removing a very large rate in the Fenwick tree loses the
        // small rates (e.g. drops, ~d0) to floating-point cancellation; the
        // running total can then drift to <= 0 and the sim falsely reports
        // a jam. Flag it so the step ends with an exact rebuild.
        if (std::abs(delta) > kExactRateLimit)
            rates_dirty_ = true;
        if (std::abs(delta) > 1.0e-18)
        {
            event_rates_[idx] = new_rate;
            ftree_.update(idx, delta);
        }
    }

    void rebuild_all_rates()
    {
        std::fill(event_rates_.begin(), event_rates_.end(), 0.0);
        ftree_.reset(max_events_);
        for (int i = 0; i < max_events_; ++i)
            update_rate_at(i);
        rates_dirty_ = false;
    }

    // -----------------------------------------------------------------------
    // Local rate refresh (radius-2 neighbourhood — mirrors refresh_local_rates)
    // -----------------------------------------------------------------------
    void refresh_local_rates(const std::vector<std::pair<int, int>> &changed)
    {
        // Reuse member scratch buffers instead of allocating fresh
        // containers every step (prevents WASM heap fragmentation on
        // very long runs).
        refresh_targets_.clear();
        std::fill(refresh_visited_.begin(), refresh_visited_.end(), false);
        refresh_dist_.clear();
        refresh_bfs_queue_.clear();

        for (auto [sx, sy] : changed)
        {
            refresh_bfs_queue_.emplace_back(sx, sy);
            refresh_dist_[sy * p_.Nx + sx] = 0;
        }

        size_t head = 0;
        while (head < refresh_bfs_queue_.size())
        {
            auto [x, y] = refresh_bfs_queue_[head++];
            int d = refresh_dist_[y * p_.Nx + x];
            int linear = y * p_.Nx + x;
            if (!refresh_visited_[linear])
            {
                refresh_visited_[linear] = true;
                refresh_targets_.emplace_back(x, y);
            }
            if (d == 2)
                continue;
            for_each_neighbour(x, y, [&](int nx, int ny)
                               {
                    int key = ny * p_.Nx + nx;
                    if (!refresh_dist_.count(key)) {
                        refresh_dist_[key] = d + 1;
                        refresh_bfs_queue_.emplace_back(nx, ny);
                    } });
        }

        int top_y = p_.Ny - 1;
        for (auto [x, y] : refresh_targets_)
        {
            if (y == top_y)
                update_rate_at(drop_index(x));
            int base = hop_base_index(x, y);
            for (int d = 0; d < kEventsPerSite; ++d)
                update_rate_at(base + d);
        }
    }

    // Writes results into member relax_changed_ instead of returning by
    // value, so no vector is allocated/copied on every step.
    int8_t desired_bond_state(int x, int y) const
    {
        int8_t st = at(x, y);
        if (st != FREE && st != DEPOSITED)
            return st;
        return desired_mobile_state_at_site(x, y);
    }

    void update_bonding_relaxation(
        const std::vector<std::pair<int, int>> &seeds)
    {
        relax_queue_.clear();
        std::fill(relax_in_queue_.begin(), relax_in_queue_.end(), false);
        relax_changed_.clear();

        // Seed with each site and its direct neighbours.
        auto enqueue = [&](int x, int y)
        {
            int lin = y * p_.Nx + x;
            if (!relax_in_queue_[lin])
            {
                relax_in_queue_[lin] = true;
                relax_queue_.emplace_back(x, y);
            }
        };
        for (auto [sx, sy] : seeds)
        {
            enqueue(sx, sy);
            for_each_neighbour(sx, sy, [&](int nx, int ny)
                               { enqueue(nx, ny); });
        }

        size_t head = 0;
        while (head < relax_queue_.size())
        {
            auto [x, y] = relax_queue_[head++];
            int lin = y * p_.Nx + x;
            relax_in_queue_[lin] = false; // allow re-enqueue if needed

            int8_t cur = at(x, y);
            if (cur != FREE && cur != DEPOSITED)
                continue;

            int8_t desired = desired_bond_state(x, y);
            if (desired == cur)
                continue;

            at(x, y) = desired;
            relax_changed_.emplace_back(x, y);

            // Re-enqueue neighbours and self.
            for_each_neighbour(x, y, [&](int nx, int ny)
                               { enqueue(nx, ny); });
            enqueue(x, y);
        }
    }

public:
    // -----------------------------------------------------------------------
    // KMC step (mirrors execute_step)
    // -----------------------------------------------------------------------
    bool execute_step()
    {
        if (terminated_)
            return false;

        if(parameters_changed_)
        {
            rebuild_all_rates();
            parameters_changed_ = false;
        }
        else if (step_ > 0 && step_ % kRebuildInterval == 0)
        {
            rebuild_all_rates();
        }
        double r_tot = ftree_.total();
#ifndef __EMSCRIPTEN__
        // Respect the configured logging interval. Printing every 100 steps
        // floods subprocess-driven GUIs and can starve their event loops.
        if(step_ % p_.log_every == 0)
        {
            printf(
                "STEP %d RATE %.6e TIME %.6e FILL %.3f%%\n",
                step_,
                r_tot,
                time_,
                fill_percentage()
            );
        }
#endif

        constexpr double kMinRate = 1e-9;
        if (r_tot <= kMinRate || !std::isfinite(r_tot))
        {
            // Never declare a jam from a drifted incremental total:
            // recompute exactly first, and only stop if it's really zero.
            rebuild_all_rates();
            r_tot = ftree_.total();
        }
        if (r_tot <= kMinRate)
        {
            int empty = 0;
            int free = 0;
            int deposited = 0;
            int passivated = 0;

            for (auto v : lattice_)
            {
                if (v == EMPTY) empty++;
                else if (v == FREE) free++;
                else if (v == DEPOSITED) deposited++;
                else if (v == PASSIVATED) passivated++;
            }

            // printf (stdout) instead of std::cerr (stderr) -- Emscripten's
            // default glue code routes stderr straight to console.error,
            // which is what was showing up as a JS console error.
            printf(
                "KMC STOP: total event rate reached zero step=%d time=%f EMPTY=%d FREE=%d DEPOSITED=%d PASSIVATED=%d\n",
                step_, time_, empty, free, deposited, passivated
            );

            terminated_ = true;
            return false;
        }

        // Time increment.
        double u1 = std::max(rng_.next_double(), 1.0e-15);
        double dt = -std::log(u1) / r_tot;

        // Select event.
        double u2 = std::max(rng_.next_double(), 1.0e-15);
        double target = u2 * r_tot;
        int idx = ftree_.find_prefix_index(target);
        if (idx < 0) idx = 0;
        if (idx >= max_events_) idx = max_events_ - 1;

        // Selected an event whose true rate is zero -> the tree has drifted.
        // Rebuild and retry next call rather than executing an invalid event.
        if (event_rates_[idx] <= 0.0)
        {
            rebuild_all_rates();
            return true;
        }

        const Event &ev = idx_to_event_[idx];
        step_directly_changed_.clear();

        if (ev.is_drop)
        {
            int x1 = ev.dx, y1 = ev.dy;
            at(x1, y1) = FREE;
            step_directly_changed_.emplace_back(x1, y1);
        }
        else
        {
            int x0 = ev.sx, y0 = ev.sy;

            if (ev.is_passivation)
            {
                if (at(x0, y0) == DEPOSITED)
                {
                    at(x0, y0) = PASSIVATED;
                    step_directly_changed_.emplace_back(x0, y0);
                }
            }
            else if (ev.is_depassivation)
            {
                if (at(x0, y0) == PASSIVATED)
                {
                    at(x0, y0) = DEPOSITED;
                    step_directly_changed_.emplace_back(x0, y0);
                }
            }
            else
            {
                int x1 = wrap_x(ev.dx);
                int y1 = ev.dy;

                if (x1 == -1 || y1 < 0 || y1 >= p_.Ny)
                {
                    // Stale/invalid event (rate table out of sync) — skip safely.
                    return true;
                }

                int8_t atype = at(x0, y0);
                at(x0, y0) = EMPTY;
                at(x1, y1) = atype;
                step_directly_changed_.emplace_back(x0, y0);
                step_directly_changed_.emplace_back(x1, y1);
            }
        }

        update_bonding_relaxation(step_directly_changed_); // fills relax_changed_

        // Merge changed sets (reused buffer, no fresh allocation).
        step_all_changed_.clear();
        step_all_changed_.insert(step_all_changed_.end(),
                                  step_directly_changed_.begin(), step_directly_changed_.end());
        step_all_changed_.insert(step_all_changed_.end(),
                                  relax_changed_.begin(), relax_changed_.end());
        refresh_local_rates(step_all_changed_);
        if (rates_dirty_)
            rebuild_all_rates();
        time_ += dt;
        ++step_;
        if(step_ % stats_interval_ == 0)
        {
            record_stats();
        }
        return true;
    }
    void update_params(
        double d0,
        double T,
        double nu_f,
        double nu_d,
        double nu_p,
        double e0,
        double e1,
        double carbon_energy
    )
    {
        KMCParams updated = p_;
        updated.d0 = d0;
        updated.T = T;
        updated.nu_f = nu_f;
        updated.nu_d = nu_d;
        updated.nu_p = nu_p;
        updated.e0 = e0;
        updated.e1 = e1;
        updated.carbon_energy = carbon_energy;
        // intercalation_barrier intentionally preserved across live updates
        // until the website exposes a control for it.
        p_ = validate_parameters(updated);

        // energy_lookup_ entries that depend on p_.e0 / p_.e1 / p_.carbon_energy
        // must all be refreshed live -- mirrors Python's update_params exactly.
        energy_lookup_[DEPOSITED][DEPOSITED] = p_.e0;
        energy_lookup_[DEPOSITED][SUBSTRATE] = p_.e1;
        energy_lookup_[SUBSTRATE][DEPOSITED] = p_.e1;
        energy_lookup_[SUBSTRATE][SUBSTRATE] = p_.e1;
        energy_lookup_[DEPOSITED][PASSIVATED] = p_.e0;
        energy_lookup_[PASSIVATED][DEPOSITED] = p_.e0;
        energy_lookup_[PASSIVATED][PASSIVATED] = p_.e0;
        energy_lookup_[PASSIVATED][SUBSTRATE] = p_.e1;
        energy_lookup_[SUBSTRATE][PASSIVATED] = p_.e1;
        energy_lookup_[FREE][CARBON] = p_.carbon_energy;
        energy_lookup_[CARBON][FREE] = p_.carbon_energy;
        energy_lookup_[DEPOSITED][CARBON] = p_.carbon_energy;
        energy_lookup_[CARBON][DEPOSITED] = p_.carbon_energy;
        energy_lookup_[PASSIVATED][CARBON] = p_.carbon_energy;
        energy_lookup_[CARBON][PASSIVATED] = p_.carbon_energy;

        // Important: old rates are now invalid
        parameters_changed_ = true;
    }
    int passivated_count() const
    {
        int count = 0;

        for (auto v : lattice_)
        {
            if (v == PASSIVATED)
                count++;
        }

        return count;
    }

    // Marks a single lattice cell as a graphite anode site. Call this for
    // each user-drawn carbon cell after init_simulation(), then call
    // finalize_carbon_placement() once at the end -- rebuilding the rate
    // table per-cell would be wasteful for a large drawn region.
    // Only EMPTY cells are converted -- overwriting the substrate or an
    // existing atom would silently delete it. Returns true if placed.
    bool set_carbon_site(int x, int y)
    {
        if (x < 0 || x >= p_.Nx || y < 0 || y >= p_.Ny)
            return false;
        if (at(x, y) != EMPTY)
            return false;
        at(x, y) = CARBON;
        pending_carbon_changes_.emplace_back(x, y);
        return true;
    }

    // Reverts a cell that was previously marked carbon back to EMPTY.
    // Used for live toggle-off; only safe to call on a cell that is
    // actually CARBON (a site with an atom already bonded to it is left
    // alone rather than silently deleting that atom).
    void unset_carbon_site(int x, int y)
    {
        if (x < 0 || x >= p_.Nx || y < 0 || y >= p_.Ny)
            return;
        if (at(x, y) == CARBON)
        {
            at(x, y) = EMPTY;
            pending_carbon_changes_.emplace_back(x, y);
        }
    }

    // Re-run bonding relaxation around every edited cell before rebuilding:
    // a FREE atom next to new carbon must become DEPOSITED (and one that
    // lost its only carbon neighbour must revert to FREE).
    void finalize_carbon_placement()
    {
        if (!pending_carbon_changes_.empty())
        {
            update_bonding_relaxation(pending_carbon_changes_);
            pending_carbon_changes_.clear();
        }
        rebuild_all_rates();
    }

    // Vertical, parallel carbon columns on the substrate, one empty lattice
    // column between each, all `height` atoms tall (capped so the top two
    // rows stay free). Fixed layout -- mirrors graphite_column_sites().
    int add_graphite_lattice(int height)
    {
        int h = std::min(std::max(1, height), std::max(1, p_.Ny - 3));
        int last = ((p_.Nx - 1) / 2) * 2;
        if (p_.periodic_x && last > 0 && (p_.Nx - last) <= 1)
            last -= 2;
        int placed = 0;
        for (int x = 0; x <= last; x += 2)
            for (int y = 1; y <= h; ++y)
                if (set_carbon_site(x, y))
                    ++placed;
        finalize_carbon_placement();
        return placed;
    }
    // ------------------------------------------------------------------
    // Stage 5: intercalation / capacity / plating (per-column counter)
    // Mirrors the Python implementation exactly. No new lattice value:
    // intercalated and plating atoms keep their existing values, energies
    // and rates. Counters are derived from the lattice on demand.
    // P_N = total plating atoms in gap columns (excess over capacity).
    // ------------------------------------------------------------------
    // Column layout derived from the lattice in ONE pass (O(Nx*Ny)).
    // Previously every column_capacity() call rescanned the whole lattice
    // twice (gap_columns + carbon_columns) and the JSON builder called it up
    // to four times per gap column, i.e. O(gaps * Nx * Ny) per frame
    // (~1.5 s at 400x200). Results are identical; only the cost changed.
    struct ColumnLayout
    {
        std::vector<char> is_carbon_col; // x has CARBON at some y >= 1
        std::vector<int> gaps;           // ascending
        std::vector<int> capacity;       // per x; 0 for non-gap columns
    };

    ColumnLayout column_layout() const
    {
        ColumnLayout L;
        L.is_carbon_col.assign(p_.Nx, 0);
        L.capacity.assign(p_.Nx, 0);
        for (int y = 1; y < p_.Ny; ++y)
            for (int x = 0; x < p_.Nx; ++x)
                if (at(x, y) == CARBON)
                    L.is_carbon_col[x] = 1;

        for (int x = 0; x < p_.Nx; ++x)
        {
            if (L.is_carbon_col[x])
                continue;
            int left = p_.periodic_x ? ((x - 1 + p_.Nx) % p_.Nx) : x - 1;
            int right = p_.periodic_x ? ((x + 1) % p_.Nx) : x + 1;
            bool left_c = left >= 0 && left < p_.Nx && L.is_carbon_col[left];
            bool right_c = right >= 0 && right < p_.Nx && L.is_carbon_col[right];
            if (!left_c && !right_c)
                continue;
            L.gaps.push_back(x);
            if (p_.intercalation_capacity >= 0)
            {
                L.capacity[x] = p_.intercalation_capacity;
                continue;
            }
            int rows = 0;
            for (int y = 1; y < p_.Ny; ++y)
                if ((left_c && at(left, y) == CARBON) || (right_c && at(right, y) == CARBON))
                    ++rows;
            L.capacity[x] = rows;
        }
        return L;
    }

    std::vector<int> carbon_columns() const
    {
        ColumnLayout L = column_layout();
        std::vector<int> cols;
        for (int x = 0; x < p_.Nx; ++x)
            if (L.is_carbon_col[x])
                cols.push_back(x);
        return cols;
    }

    std::vector<int> gap_columns() const
    {
        return column_layout().gaps;
    }

    int column_capacity(int x) const
    {
        if (x < 0 || x >= p_.Nx)
            return 0;
        return column_layout().capacity[x];
    }

    int column_atom_count(int x) const
    {
        int n = 0;
        for (int y = 0; y < p_.Ny; ++y)
        {
            int8_t v = at(x, y);
            if (v == FREE || v == DEPOSITED || v == PASSIVATED)
                ++n;
        }
        return n;
    }

    int plating_count() const
    {
        ColumnLayout L = column_layout();
        int total = 0;
        for (int x : L.gaps)
            total += std::max(0, column_atom_count(x) - L.capacity[x]);
        return total;
    }

    std::string intercalation_stats_json() const
    {
        ColumnLayout L = column_layout();
        const std::vector<int> &gaps = L.gaps;
        std::vector<int> caps(gaps.size()), counts(gaps.size());
        for (size_t i = 0; i < gaps.size(); ++i)
        {
            caps[i] = L.capacity[gaps[i]];
            counts[i] = column_atom_count(gaps[i]);
        }
        auto list = [&](std::ostringstream &json, auto value) {
            for (size_t i = 0; i < gaps.size(); ++i)
            {
                if (i) json << ",";
                json << value(i);
            }
        };
        int intercalated_total = 0, plating_total = 0;
        for (size_t i = 0; i < gaps.size(); ++i)
        {
            intercalated_total += std::min(counts[i], caps[i]);
            plating_total += std::max(0, counts[i] - caps[i]);
        }
        std::ostringstream json;
        json << "{\"gap_columns\":[";
        list(json, [&](size_t i) { return gaps[i]; });
        json << "],\"capacities\":[";
        list(json, [&](size_t i) { return caps[i]; });
        json << "],\"counts\":[";
        list(json, [&](size_t i) { return counts[i]; });
        json << "],\"intercalated\":[";
        list(json, [&](size_t i) { return std::min(counts[i], caps[i]); });
        json << "],\"plating\":[";
        list(json, [&](size_t i) { return std::max(0, counts[i] - caps[i]); });
        json << "],\"intercalated_total\":" << intercalated_total
             << ",\"plating_total\":" << plating_total
             << ",\"saturated_columns\":[";
        bool first = true;
        for (size_t i = 0; i < gaps.size(); ++i)
        {
            if (caps[i] > 0 && counts[i] >= caps[i])
            {
                if (!first) json << ",";
                json << gaps[i];
                first = false;
            }
        }
        json << "]}";
        return json.str();
    }

    // Guarantees a JSON-safe number token -- never emits nan/inf, which
    // are invalid JSON and break JSON.parse on the frontend.
    static double json_safe(double v)
    {
        return std::isfinite(v) ? v : 0.0;
    }

    std::string get_stats_json() const
    {
        std::ostringstream json;

        json << "[";    

        for(size_t i = 0; i < stats_history_.size(); i++)
        {
            const auto &s = stats_history_[i];

            json << "{"
                << "\"step\":" << s.step << ","
                << "\"time\":" << s.time << ","
                << "\"empty\":" << s.empty << ","
                << "\"free\":" << s.free << ","
                << "\"deposited\":" << s.deposited << ","
                << "\"passivated\":" << s.passivated << ","
                << "\"substrate\":" << s.substrate << ","
                << "\"fill\":" << s.fill << ","
                << "\"total_rate\":" << json_safe(s.total_rate) << ","
                << "\"nu_p_used\":" << json_safe(s.nu_p_used)
                << "}";

            if(i + 1 < stats_history_.size())
                json << ",";
        }

        json << "]";

        return json.str();
    }
    double fill_percentage() const
    {
        int occupied_sites = 0;
        int available_sites = 0;

        for (auto v : lattice_)
        {
            if (v == SUBSTRATE || v == CARBON)
                continue;

            available_sites++;
            if (
                v == FREE ||
                v == DEPOSITED ||
                v == PASSIVATED
            )
                occupied_sites++;
        }

        if (available_sites == 0)
            return 0.0;

        return 100.0 * occupied_sites / available_sites;
    }
    void play()
    {
        playback_state_ = PlaybackState::PLAYING;
    }

    void pause()
    {
        playback_state_ = PlaybackState::PAUSED;
    }

    void stop()
    {
        playback_state_ = PlaybackState::STOPPED;
        stop_requested_ = true;
    }

    void step_once()
    {
        execute_step();
    }

    void playback_tick()
    {
        if(playback_state_ != PlaybackState::PLAYING)
            return;

        for(int i = 0; i < playback_batch_; i++)
        {
            if(stop_requested_)
            {
                stop_requested_ = false;
                playback_state_ = PlaybackState::STOPPED;
                break;
            }

            if(!execute_step())
            {
                playback_state_ = PlaybackState::STOPPED;
                break;
            }
        }
    }

    void set_batch_size(int batch)
    {
        playback_batch_ = std::max(1, batch);
    }

    void set_stats_interval(int interval)
    {
        stats_interval_ = std::max(1, interval);
    }

    int stats_interval() const { return stats_interval_; }

    int playback_state() const
    {
        return static_cast<int>(playback_state_);
    }

private:
    // -----------------------------------------------------------------------
    // Output helpers
    // -----------------------------------------------------------------------
    struct Counts
    {
        int free, dep, total;
    };

    void record_stats()
    {
        int empty = 0;
        int free = 0;
        int deposited = 0;
        int passivated = 0;
        int substrate = 0;

        for(auto v : lattice_)
        {
            switch(v)
            {
                case EMPTY:
                    empty++;
                    break;

                case FREE:
                    free++;
                    break;

                case DEPOSITED:
                    deposited++;
                    break;

                case PASSIVATED:
                    passivated++;
                    break;

                case SUBSTRATE:
                    substrate++;
                    break;
            }
        }

        double total_rate = 0.0;

        for(auto r : event_rates_)
            total_rate += r;

        stats_history_.push_back({
            step_,
            time_,
            empty,
            free,
            deposited,
            passivated,
            substrate,
            fill_percentage(),
            total_rate,
            p_.nu_p
        });

        // Prevent unbounded memory growth on indefinite/very long runs:
        // once the cap is hit, halve the history by keeping every other
        // row and double the sampling interval going forward. This keeps
        // memory bounded while preserving the overall shape of the curve.
        if (stats_history_.size() > kMaxStatsRows)
        {
            std::vector<StatsRow> compacted;
            compacted.reserve(stats_history_.size() / 2 + 1);
            for (size_t i = 0; i < stats_history_.size(); i += 2)
                compacted.push_back(stats_history_[i]);
            stats_history_.swap(compacted);
            stats_interval_ *= 2;
        }

        // Snapshot the full lattice at the same cadence as stats, so the
        // frontend can scrub back through history rather than only seeing
        // the live state. Bounded the same way -- halve and keep going
        // once the cap is hit.
        lattice_snapshots_.push_back({step_, time_, lattice_});
        if (lattice_snapshots_.size() > kMaxLatticeSnapshots)
        {
            std::vector<LatticeSnapshot> compacted;
            compacted.reserve(lattice_snapshots_.size() / 2 + 1);
            for (size_t i = 0; i < lattice_snapshots_.size(); i += 2)
                compacted.push_back(std::move(lattice_snapshots_[i]));
            lattice_snapshots_.swap(compacted);
        }
    }

    Counts counts() const
    {
        int nf = 0, nd = 0;
        for (auto v : lattice_)
        {
            if (v == FREE)
                ++nf;
            else if (v == DEPOSITED || v == PASSIVATED)
                ++nd;
        }
        return {nf, nd, nf + nd};
    }

    void record_history(const std::string &label)
    {
        auto [nf, nd, nt] = counts();
        double tr = 0.0;
        for (double r : event_rates_)
            tr += r;
        history_.push_back({label, step_, time_, nf, nd, nt, tr});
    }

    void append_results_csv()
    {

        std::ofstream f("AllResults.csv", std::ios::app);

        if (!f)
        {
            throw std::runtime_error("Cannot open AllResults.csv");
        }

        // Write header if file is empty
        if (f.tellp() == 0)
        {
            f << "d0,T,e0,pv,vf,vd,seed,percentage,Steps,Time\n";
        }

        f
            << p_.d0 << ","
            << p_.T << ","
            << p_.e0 << ","
            << p_.nu_p << ","
            << p_.nu_f << ","
            << p_.nu_d << ","
            << p_.rng_seed << ","
            << fill_percentage() << ","
            << step_ << ","
            << time_
            << "\n";
    }

#ifndef __EMSCRIPTEN__
    void write_history_csv() const
    {
        fs::path out = out_dir_ / p_.history_filename;
        std::ofstream f(out);
        if (!f)
            throw std::runtime_error("Cannot write history CSV: " + out.string());
        f << "label,step,time,free,deposited,total_mobile_plus_deposited,total_rate\n";
        for (const auto &row : history_)
        {
            f << row.label << ','
              << row.step << ','
              << std::scientific << std::setprecision(6) << row.time << ','
              << row.n_free << ','
              << row.n_deposited << ','
              << row.n_total << ','
              << row.total_rate << '\n';
        }
    }
#endif

// Write a colour PPM (P6) snapshot scaled up so each lattice cell is CELL_PX pixels.
// PPM is supported by most image viewers, GIMP, Photoshop, and IrfanView without plugins.
// Colors: black=EMPTY  steel-blue=FREE  amber=DEPOSITED  dark-grey=SUBSTRATE
#ifndef __EMSCRIPTEN__
    void save_snapshot(const std::string &tag) const
    {
        const int CELL_PX = std::max(8, std::min(24, 400 / std::max(p_.Nx, p_.Ny)));
        const int IMG_W = p_.Nx * CELL_PX;
        const int IMG_H = p_.Ny * CELL_PX;

        fs::path out = out_dir_ / "snapshots" / (tag + ".ppm");
        std::ofstream f(out, std::ios::binary);
        if (!f)
        {
            std::cerr << "Warning: cannot write snapshot " << out << '\n';
            return;
        }

        // PPM header with metadata comment.
        f << "P6\n"
          << "# LKMC | " << tag
          << " | step=" << step_
          << " | time=" << std::scientific << std::setprecision(3) << time_
          << " | T=" << p_.T << "K | Nx=" << p_.Nx << " Ny=" << p_.Ny << "\n"
          << "# Colors: black=empty  blue=free  orange=deposited  darkgrey=substrate\n"
          << IMG_W << ' ' << IMG_H << "\n255\n";

        struct RGB
        {
            uint8_t r, g, b;
        };
        static const RGB PAL[6] = {
            {0x11, 0x11, 0x11}, // EMPTY
            {0x55, 0x99, 0xdd}, // FREE       (steel blue)
            {0xdd, 0x88, 0x33}, // DEPOSITED  (amber)
            {0x22, 0x22, 0x22}, // SUBSTRATE  (dark grey)
            {0x99, 0x33, 0xcc}, // PASSIVATED (purple)
            {0xdd, 0x22, 0x22}, // CARBON     (red)
        };

        // Write rows top-to-bottom (lattice row 0 = substrate = bottom of image).
        for (int ly = p_.Ny - 1; ly >= 0; --ly)
        {
            std::vector<uint8_t> row_buf(IMG_W * 3);
            for (int lx = 0; lx < p_.Nx; ++lx)
            {
                const RGB &c = PAL[(uint8_t)at(lx, ly)];
                for (int px = 0; px < CELL_PX; ++px)
                {
                    int base = (lx * CELL_PX + px) * 3;
                    row_buf[base + 0] = c.r;
                    row_buf[base + 1] = c.g;
                    row_buf[base + 2] = c.b;
                }
            }
            for (int py = 0; py < CELL_PX; ++py)
                f.write(reinterpret_cast<const char *>(row_buf.data()), row_buf.size());
        }
    }
#endif

// Write the raw lattice as a simple binary file: 4-byte header (Ny, Nx),
// then Ny*Nx int8 values in row-major order (row 0 = substrate).
#ifndef __EMSCRIPTEN__
    void save_lattice_npy(const std::string &tag) const
    {
        fs::path out = out_dir_ / ("lattice_" + tag + ".bin");
        std::ofstream f(out, std::ios::binary);
        if (!f)
        {
            std::cerr << "Warning: cannot write lattice bin " << out << '\n';
            return;
        }
        int32_t header[2] = {(int32_t)p_.Ny, (int32_t)p_.Nx};
        f.write(reinterpret_cast<const char *>(header), sizeof(header));
        f.write(reinterpret_cast<const char *>(lattice_.data()), lattice_.size());
    }
#endif

    void finalize_outputs()
    {
        record_history("final");

#ifndef __EMSCRIPTEN__
        std::ostringstream tag_stream;

        tag_stream
            << "d" << p_.d0
            << "T" << p_.T
            << "e" << p_.e0
            << "pv" << p_.nu_p
            << "vf" << p_.nu_f
            << "vd" << p_.nu_d
            << "s" << p_.rng_seed
            << "p" << fill_percentage();

        std::string tag = tag_stream.str();

        if (p_.save_snapshots)
        {
            std::cout 
                << "Saving final snapshot step="
                << step_
                << " time="
                << time_
                << std::endl;

            save_snapshot(tag);
        }
        if (p_.save_npy)
            save_lattice_npy(tag);
        write_history_csv();
        append_results_csv();
#endif
    }

    // -----------------------------------------------------------------------
    // Member data
    // -----------------------------------------------------------------------
    KMCParams p_;
    PCG64 rng_;
    std::chrono::steady_clock::time_point wall_start_;

    std::vector<int8_t> lattice_; // [y*Nx + x]
    double energy_lookup_[6][6];
    int num_drop_;
    int num_hop_;
    int max_events_;

    std::vector<double> event_rates_;
    FenwickTree ftree_;
    std::vector<Event> idx_to_event_;

    // Reusable scratch buffers — avoids per-step heap allocation/free churn,
    // which fragments the WASM heap over very long (unbounded) runs and
    // eventually causes an allocation failure / crash.
    std::vector<bool> refresh_visited_;
    std::vector<std::pair<int, int>> refresh_targets_;
    std::unordered_map<int, int> refresh_dist_;
    std::vector<std::pair<int, int>> refresh_bfs_queue_;

    std::vector<bool> relax_in_queue_;
    std::vector<std::pair<int, int>> relax_queue_;
    std::vector<std::pair<int, int>> relax_changed_;

    std::vector<std::pair<int, int>> step_directly_changed_;
    std::vector<std::pair<int, int>> pending_carbon_changes_;
    std::vector<std::pair<int, int>> step_all_changed_;

    static constexpr size_t kMaxStatsRows = 5000;
    static constexpr size_t kMaxLatticeSnapshots = 300;

    struct LatticeSnapshot
    {
        int step;
        double time;
        std::vector<int8_t> data;
    };
    std::vector<LatticeSnapshot> lattice_snapshots_;

    double time_ = 0.0;
    int step_ = 0;
    bool parameters_changed_ = false;
    enum class PlaybackState
    {
        STOPPED,
        PLAYING,
        PAUSED
    };

    PlaybackState playback_state_ = PlaybackState::STOPPED;

    bool stop_requested_ = false;
    bool terminated_ = false;

    int playback_batch_ = 100;

    int stats_interval_ = 10000;
#ifndef __EMSCRIPTEN__
    fs::path out_dir_;
#endif
    std::vector<HistoryRow> history_;
    // Stores chart data every 10k steps
    std::vector<StatsRow> stats_history_;
};

#ifdef __EMSCRIPTEN__

extern "C"
{

    static ElectrodepositionKMC *wasm_sim = nullptr;
    static KMCParams wasm_params = KMCParams{};

    EMSCRIPTEN_KEEPALIVE
    void set_params(
        int Nx,
        int Ny,
        double d0,
        double T,
        double e0,
        double e1,
        double nu_f,
        double nu_d,
        double nu_p,
        double carbon_energy,
        int seed)
    {
        wasm_params.Nx = Nx;
        wasm_params.Ny = Ny;
        wasm_params.d0 = d0;
        wasm_params.T = T;
        wasm_params.e0 = e0;
        wasm_params.e1 = e1;
        wasm_params.nu_f = nu_f;
        wasm_params.nu_d = nu_d;
        wasm_params.nu_p = nu_p;
        wasm_params.carbon_energy = carbon_energy;
        // intercalation_barrier keeps the KMCParams default (0.30 eV).
        wasm_params.set_rng_seed(seed);
    }

    EMSCRIPTEN_KEEPALIVE
   void update_simulation_params(
        double d0,
        double T,
        double nu_f,
        double nu_d,
        double nu_p,
        double e0,
        double e1,
        double carbon_energy
    )
    {
        if (!wasm_sim)
            return;

        wasm_sim->update_params(
            d0,
            T,
            nu_f,
            nu_d,
            nu_p,
            e0,
            e1,
            carbon_energy
        );
    }

    EMSCRIPTEN_KEEPALIVE
    void init_simulation()
    {

        if (wasm_sim != nullptr)
        {
            delete wasm_sim;
            wasm_sim = nullptr;
        }

        try
        {
            wasm_sim = new ElectrodepositionKMC(wasm_params);
        }
        catch (const std::exception &e)
        {
            printf("CRITICAL ERROR: init_simulation failed: %s\n", e.what());
            wasm_sim = nullptr;
        }
    }

    EMSCRIPTEN_KEEPALIVE
    void mark_carbon(int x, int y)
    {
        if (wasm_sim)
            wasm_sim->set_carbon_site(x, y);
    }

    EMSCRIPTEN_KEEPALIVE
    void unmark_carbon(int x, int y)
    {
        if (wasm_sim)
            wasm_sim->unset_carbon_site(x, y);
    }

    EMSCRIPTEN_KEEPALIVE
    void finalize_carbon_placement()
    {
        if (wasm_sim)
            wasm_sim->finalize_carbon_placement();
    }

    EMSCRIPTEN_KEEPALIVE
    int add_graphite_lattice(int height)
    {
        return wasm_sim ? wasm_sim->add_graphite_lattice(height) : 0;
    }

    EMSCRIPTEN_KEEPALIVE
    void run_steps(int steps)
    {
        if (!wasm_sim)
        {
            printf("CRITICAL ERROR: wasm_sim is NULL at the start of run_steps!\n");
            return;
        }

        for (int i = 0; i < steps; i++)
        {
            bool success = false;
            try
            {
                success = wasm_sim->execute_step();
            }
            catch (...)
            {
                printf("CRITICAL ERROR: Exception thrown inside execute_step()!\n");
                break;
            }

            if (!success)
                break;
        }
#ifdef __EMSCRIPTEN__
        if (wasm_sim != nullptr)
        {
            // Update the frontend on every run_steps() call rather than
            // gating on step % 10000. The frontend already batches its own
            // calls (currently 1000 simulated steps per animation frame in
            // tick()), so this naturally ties visual refresh rate to that
            // loop instead of double-throttling on top of it. This matters
            // for transient states like FREE: an atom is only FREE for a
            // single step before update_bonding_relaxation() promotes it to
            // DEPOSITED, so infrequent snapshots almost always miss it.
            updateFrontend(wasm_sim->step());
            if (wasm_sim->is_terminated())
                notifySimTerminated();
        }
        else
        {
            printf("CRITICAL ERROR: wasm_sim became NULL right before updateFrontend!\n");
        }
#endif
    }

    EMSCRIPTEN_KEEPALIVE
    const int8_t *get_lattice_data()
    {
        if (!wasm_sim)
        {
            printf("CRITICAL ERROR: wasm_sim is NULL during get_lattice_data!\n");
            return nullptr;
        }
        return wasm_sim->lattice_data();
    }

    EMSCRIPTEN_KEEPALIVE
    int get_width()
    {
        return wasm_sim ? wasm_sim->width() : 0;
    }

    // Shared buffer so the frontend can query the EXACT byte length before
    // reading WASM memory, instead of guessing a fixed max length (which
    // can read past the end of the heap and throw an uncaught RangeError
    // in JS -- crashing the whole WASM instance mid-call).
    static std::string g_stats_json_buf;

    EMSCRIPTEN_KEEPALIVE
    const char *get_stats_json()
    {
        if (!wasm_sim)
        {
            g_stats_json_buf = "{}";
            return g_stats_json_buf.c_str();
        }

        g_stats_json_buf = wasm_sim->get_stats_json();

        return g_stats_json_buf.c_str();
    }

    EMSCRIPTEN_KEEPALIVE
    int get_stats_json_len()
    {
        return (int)g_stats_json_buf.size();
    }

    static std::string g_intercalation_json_buf;

    EMSCRIPTEN_KEEPALIVE
    const char *get_intercalation_json()
    {
        if (!wasm_sim)
        {
            g_intercalation_json_buf = "{}";
            return g_intercalation_json_buf.c_str();
        }
        g_intercalation_json_buf = wasm_sim->intercalation_stats_json();
        return g_intercalation_json_buf.c_str();
    }

    EMSCRIPTEN_KEEPALIVE
    int get_intercalation_json_len()
    {
        return (int)g_intercalation_json_buf.size();
    }

    EMSCRIPTEN_KEEPALIVE
    int get_height()
    {
        return wasm_sim ? wasm_sim->height() : 0;
    }

    EMSCRIPTEN_KEEPALIVE
    const int8_t *get_lattice()
    {
        return wasm_sim ? wasm_sim->lattice_data() : nullptr;
    }

    EMSCRIPTEN_KEEPALIVE
    int get_lattice_size()
    {
        return wasm_sim ? wasm_sim->width() * wasm_sim->height() : 0;
    }

    EMSCRIPTEN_KEEPALIVE
    double get_fill()
    {
        return wasm_sim ? wasm_sim->fill_percentage() : 0.0;
    }
    EMSCRIPTEN_KEEPALIVE
    int get_passivated()
    {
        return wasm_sim ? wasm_sim->passivated_count() : 0;
    }
    EMSCRIPTEN_KEEPALIVE
    int get_step()
    {
        if (!wasm_sim)
            return 0;
        return wasm_sim->step();
    }

    EMSCRIPTEN_KEEPALIVE
    double get_time()
    {
        if (!wasm_sim)
            return 0.0;
        return wasm_sim->time();
    }

    EMSCRIPTEN_KEEPALIVE
    double get_wall_time()
    {
        if (!wasm_sim)
            return 0.0;
        return wasm_sim->wall_time();
    }

    EMSCRIPTEN_KEEPALIVE
    void play()
    {
        if(wasm_sim)
            wasm_sim->play();
    }

    EMSCRIPTEN_KEEPALIVE
    void pause()
    {
        if(wasm_sim)
            wasm_sim->pause();
    }

    EMSCRIPTEN_KEEPALIVE
    void stop()
    {
        if(wasm_sim)
            wasm_sim->stop();
    }

    EMSCRIPTEN_KEEPALIVE
    void step_once()
    {
        if(wasm_sim)
            wasm_sim->step_once();
    }

    EMSCRIPTEN_KEEPALIVE
    void playback_tick()
    {
        if(wasm_sim)
            wasm_sim->playback_tick();
    }

    EMSCRIPTEN_KEEPALIVE
    void set_batch_size(int batch)
    {
        if(wasm_sim)
            wasm_sim->set_batch_size(batch);
    }

    EMSCRIPTEN_KEEPALIVE
    void set_stats_interval(int interval)
    {
        if(wasm_sim)
            wasm_sim->set_stats_interval(interval);
    }

    EMSCRIPTEN_KEEPALIVE
    int get_stats_interval()
    {
        return wasm_sim ? wasm_sim->stats_interval() : -1;
    }

    EMSCRIPTEN_KEEPALIVE
    int get_playback_state()
    {
        return wasm_sim ? wasm_sim->playback_state() : 0;
    }

    EMSCRIPTEN_KEEPALIVE
    int get_terminated()
    {
        return (wasm_sim && wasm_sim->is_terminated()) ? 1 : 0;
    }

    EMSCRIPTEN_KEEPALIVE
    int get_cell_coordination(int x, int y)
    {
        return wasm_sim ? wasm_sim->get_coordination_at(x, y) : -1;
    }

    EMSCRIPTEN_KEEPALIVE
    int get_snapshot_count()
    {
        return wasm_sim ? wasm_sim->snapshot_count() : 0;
    }

    EMSCRIPTEN_KEEPALIVE
    int get_snapshot_step(int idx)
    {
        return wasm_sim ? wasm_sim->snapshot_step_at(idx) : -1;
    }

    EMSCRIPTEN_KEEPALIVE
    const int8_t *get_snapshot_lattice(int idx)
    {
        return wasm_sim ? wasm_sim->snapshot_lattice_at(idx) : nullptr;
    }
    
    static std::string g_save_state_buf;

    EMSCRIPTEN_KEEPALIVE
    const char *save_state()
    {
        if (!wasm_sim)
        {
            g_save_state_buf.clear();
            return g_save_state_buf.c_str();
        }
        g_save_state_buf = wasm_sim->serialize_state();
        return g_save_state_buf.c_str();
    }

    EMSCRIPTEN_KEEPALIVE
    int get_save_state_len()
    {
        return (int)g_save_state_buf.size();
    }

    // Caller must have already called set_params (with matching Nx/Ny read
    // from the blob) and init_simulation before calling this.
    EMSCRIPTEN_KEEPALIVE
    int load_state(const char *data, int len)
    {
        if (!wasm_sim || !data || len <= 0)
            return 0;
        std::string blob(data, len);
        return wasm_sim->restore_state(blob) ? 1 : 0;
    }

    EMSCRIPTEN_KEEPALIVE
    int peek_state_dimensions(const char *data, int len, int *out_nx, int *out_ny)
    {
        if (!data || len <= 0)
            return 0;
        std::string blob(data, len);
        int nx = 0, ny = 0;
        if (!ElectrodepositionKMC::deserialize_dimensions(blob, nx, ny))
            return 0;
        if (out_nx) *out_nx = nx;
        if (out_ny) *out_ny = ny;
        return 1;
    }


    static std::string g_batch_json_buf;
    static bool g_batch_first_entry = true;

    // Per-run entry point: no pointer/array arguments, so no _malloc/_free
    // needed on the JS side. Call this once per sweep point from JS, then
    // run_batch_end() to close the JSON array.
    EMSCRIPTEN_KEEPALIVE
    void run_batch_begin()
    {
        g_batch_json_buf = "[";
        g_batch_first_entry = true;
    }

    EMSCRIPTEN_KEEPALIVE
    void run_batch_single(
        int index,
        double d0,
        double T,
        double e0,
        double e1,
        int nx,
        int ny,
        int steps_per_run,
        int seed,
        double nu_f,
        double nu_d,
        double nu_p)
    {
        KMCParams p = wasm_params; // inherit carbon_energy, etc.
        p.Nx = nx;
        p.Ny = ny;
        p.d0 = d0;
        p.T = T;
        p.e0 = e0;
        p.e1 = e1;
        p.nu_f = nu_f;
        p.nu_d = nu_d;
        p.nu_p = nu_p;
        p.set_rng_seed(seed);

        if (!g_batch_first_entry)
            g_batch_json_buf += ",";
        g_batch_first_entry = false;

        auto t0 = std::chrono::steady_clock::now();
        try
        {
            ElectrodepositionKMC sim(p);
            int actual_steps = 0;
            for (int s = 0; s < steps_per_run; s++)
            {
                if (!sim.execute_step())
                    break;
                actual_steps++;
            }
            double wall = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0
            ).count();

            std::ostringstream entry;
            entry << "{"
                  << "\"index\":" << index << ","
                  << "\"d0\":" << p.d0 << ","
                  << "\"T\":" << p.T << ","
                  << "\"e0\":" << p.e0 << ","
                  << "\"e1\":" << p.e1 << ","
                  << "\"steps_run\":" << actual_steps << ","
                  << "\"final_step\":" << sim.step() << ","
                  << "\"final_time\":" << sim.time() << ","
                  << "\"fill_pct\":" << sim.fill_percentage() << ","
                  << "\"passivated\":" << sim.passivated_count() << ","
                  << "\"terminated\":" << (sim.is_terminated() ? 1 : 0) << ","
                  << "\"wall_time\":" << wall
                  << "}";
            g_batch_json_buf += entry.str();
        }
        catch (const std::exception &e)
        {
            printf("run_batch_single: run %d failed (%s), skipping\n", index, e.what());
            std::ostringstream entry;
            entry << "{"
                  << "\"index\":" << index << ","
                  << "\"d0\":" << p.d0 << ","
                  << "\"T\":" << p.T << ","
                  << "\"e0\":" << p.e0 << ","
                  << "\"e1\":" << p.e1 << ","
                  << "\"steps_run\":0,"
                  << "\"final_step\":0,"
                  << "\"final_time\":0,"
                  << "\"fill_pct\":0,"
                  << "\"passivated\":0,"
                  << "\"terminated\":1,"
                  << "\"wall_time\":0"
                  << "}";
            g_batch_json_buf += entry.str();
        }
    }

    EMSCRIPTEN_KEEPALIVE
    void run_batch_end()
    {
        g_batch_json_buf += "]";
    }

    EMSCRIPTEN_KEEPALIVE
    void run_batch(
        double *d0_arr,
        double *T_arr,
        double *e0_arr,
        double *e1_arr,
        int num_runs,
        int nx,
        int ny,
        int steps_per_run,
        int base_seed,
        double nu_f,
        double nu_d,
        double nu_p)
    {
        std::ostringstream json;
        json << "[";

        for (int i = 0; i < num_runs; i++)
        {
            KMCParams p = wasm_params; // inherit carbon_energy, etc.
            p.Nx = nx;
            p.Ny = ny;
            p.d0 = d0_arr[i];
            p.T = T_arr[i];
            p.e0 = e0_arr[i];
            p.e1 = e1_arr[i];
            p.nu_f = nu_f;
            p.nu_d = nu_d;
            p.nu_p = nu_p;
            p.set_rng_seed(base_seed + i);

            auto t0 = std::chrono::steady_clock::now();
            try
            {
                ElectrodepositionKMC sim(p);
                int actual_steps = 0;
                for (int s = 0; s < steps_per_run; s++)
                {
                    if (!sim.execute_step())
                        break;
                    actual_steps++;
                }
                double wall = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t0
                ).count();

                json << "{"
                     << "\"index\":" << i << ","
                     << "\"d0\":" << p.d0 << ","
                     << "\"T\":" << p.T << ","
                     << "\"e0\":" << p.e0 << ","
                     << "\"e1\":" << p.e1 << ","
                     << "\"steps_run\":" << actual_steps << ","
                     << "\"final_step\":" << sim.step() << ","
                     << "\"final_time\":" << sim.time() << ","
                     << "\"fill_pct\":" << sim.fill_percentage() << ","
                     << "\"passivated\":" << sim.passivated_count() << ","
                     << "\"terminated\":" << (sim.is_terminated() ? 1 : 0) << ","
                     << "\"wall_time\":" << wall
                     << "}";
            }
            catch (const std::exception &e)
            {
                printf("run_batch: run %d failed (%s), skipping\n", i, e.what());
                json << "{"
                     << "\"index\":" << i << ","
                     << "\"d0\":" << p.d0 << ","
                     << "\"T\":" << p.T << ","
                     << "\"e0\":" << p.e0 << ","
                     << "\"e1\":" << p.e1 << ","
                     << "\"steps_run\":0,"
                     << "\"final_step\":0,"
                     << "\"final_time\":0,"
                     << "\"fill_pct\":0,"
                     << "\"passivated\":0,"
                     << "\"terminated\":1,"
                     << "\"wall_time\":0"
                     << "}";
            }
            if (i + 1 < num_runs)
                json << ",";

#ifdef __EMSCRIPTEN__
            notifyBatchProgress(i + 1, num_runs);
#endif
        }

        json << "]";
        g_batch_json_buf = json.str();
    }

    EMSCRIPTEN_KEEPALIVE
    const char *get_batch_json()
    {
        return g_batch_json_buf.c_str();
    }

    EMSCRIPTEN_KEEPALIVE
    void cleanup_simulation()
    {
        delete wasm_sim;
        wasm_sim = nullptr;
    }

    EMSCRIPTEN_KEEPALIVE
    void force_update_frontend()
    {
        if (wasm_sim)
        {
            updateFrontend(wasm_sim->step());
        }
    }
}

#endif

#ifndef __EMSCRIPTEN__
// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char *argv[])
{
    KMCParams params;

    for (int i = 1; i < argc; i++)
    {
        std::string arg = argv[i];
        if (arg == "--d0")
        {
            params.d0 = std::stod(argv[++i]);
        }
        else if (arg == "--T")
        {
            params.T = std::stod(argv[++i]);
        }
        else if (arg == "--e0")
        {
            params.e0 = std::stod(argv[++i]);
        }
        else if (arg == "--pv")
        {
            params.nu_p = std::stod(argv[++i]);
        }
        else if (arg == "--vf")
        {
            params.nu_f = std::stod(argv[++i]);
        }
        else if (arg == "--vd")
        {
            params.nu_d = std::stod(argv[++i]);
        }
        else if (arg == "--maxStep")
        {
            params.max_steps = std::stoi(argv[++i]);
        }
        else if (arg == "--maxTime")
        {
            params.max_time = std::stod(argv[++i]);
        }
        else if (arg == "--snapshotEvery")
        {
            params.snapshot_every = std::stoi(argv[++i]);
        }
        else if (arg == "--seed")
        {
            params.set_rng_seed(std::stoi(argv[++i]));
        }
        else if (arg == "--p")
        {
            double percentage = std::stod(argv[++i]);

            if (percentage < 1 || percentage > 100)
                throw std::invalid_argument("--p must be between 1 and 100");

            params.stop_fill_fraction = percentage / 100.0;
            params.stop_fill_total_sites = params.Nx * params.Ny;
        }
        else if (arg == "--config")
        {
            params = load_config(argv[++i], params);
        }
    }

    std::cout << "LKMC Electrodeposition  (C++ port)\n"
              << "  Lattice : " << params.Nx << " x " << params.Ny << '\n'
              << "  T       : " << params.T << " K\n"
              << "  d0      : " << params.d0 << "  e0 : " << params.e0
              << "  e1 : " << params.e1 << '\n'
              << "  max_steps : " << params.max_steps
              << "  max_time : " << params.max_time << " s\n"
              << "  pcg state: " << std::hex << params.pcg.state_hi << "_" << params.pcg.state_lo << std::dec << '\n'
              << std::flush;

    auto t0 = std::chrono::steady_clock::now();

    try
    {
        ElectrodepositionKMC sim(params);
        sim.run_cli();

        auto t1 = std::chrono::steady_clock::now();
        double ws = std::chrono::duration<double>(t1 - t0).count();

        std::cout << "\nDone.  step=" << sim.step()
                  << "  time=" << std::scientific << std::setprecision(4) << sim.time()
                  << "  wall=" << std::fixed << std::setprecision(2) << ws << " s"
                  << "  passivated=" << sim.passivated_count() << '\n';
    }
    catch (const std::exception &e)
    {
        std::cerr << "Simulation error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
#endif
