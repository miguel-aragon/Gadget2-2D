# Gadget-2D: 2D N-body Cosmological Simulation Suite

**Author:** Miguel Angel Aragon Calvo (maragon@astro.unam.mx)  
**Goal:** 2D TreePM N-body code for studying the cosmic web in a plane — structure
formation, voids, filaments, halos — as a fast, visualizable alternative to full 3D simulations.

---

## Quick orientation

The active production code is **`Gadget2-2d-MPI/`** — a 2D TreePM N-body code with full
MPI parallelism, derived from Gadget-2.0.7. It has been validated against the Python PM
reference code `nbody2d/` to <1.3% in power spectrum growth at all epochs.

The most recent completed run is the **256 Mpc, 4096² run** in `run_256mpc/`, which
produced 20 snapshots from a=0.05 to a=1.0.

---

## Physics

### 2D gravity (critical details)

| Property | Value |
|----------|-------|
| Force law | F = 2Gm / (r²+h²) — 2D Plummer softened |
| Poisson convention | ∇²Φ = 4πGΣ — uses the 3D coupling constant in 2D |
| PM Green's function | G(k) = G·PMGRID²·smth / (π·k²_grid) |
| TreePM short-range | `1 - exp(-u²)` where u = r/(2·Asmth) |
| Gravkick integrand | `1 / (H·a²)` — standard comoving, **do not change** |
| G internal | 43.007 Mpc·(km/s)²/(10¹⁰ M☉) |
| H₀ internal | 100 km/s/Mpc (hardcoded in Gadget regardless of HubbleParam) |

**Why 4πG not 2πG?** The mathematically correct 2D Poisson uses 2πG. The reference
codes (Ray 2004, jhidding/nbody2d) both use 4πG (the 3D convention applied in 2D). With
2πG, large-scale growth is too slow for visible structure even at σ₈=10. This is a
deliberate physics convention choice.

**The shortrange table** is the complement of the Gaussian PM filter. In 2D, the PM
applies `exp(-k²·Asmth²)` in k-space, so the tree must supply `1 - exp(-u²)`. The 3D
Gadget formula `erfc(u) + 2u/√π·exp(-u²)` is WRONG here — at cosmic web scales
(r~1 Mpc) it gives only 2–6% of the correct tree force, severely suppressing structure.

**Gravkick:** keep `1/(H·a²)`. A previous attempt to change it to `1/(H·a)` (argued by
analogy with the 2D force law) was proven wrong — it reduced growth by a factor of a
per step. Confirmed correct by twin comparison with nbody2d.

### TreePM force split

```
Asmth = 1.25 × BoxSize / PMGRID    [comoving Mpc]
Rcut  = 4.5  × Asmth               [PM contribution < 1% beyond Rcut]
```

| Run | PMGRID | Asmth | Rcut |
|-----|--------|-------|------|
| 100 Mpc 1024² | 512 | 0.244 Mpc | 1.10 Mpc |
| 256 Mpc 4096² | 1024 | 0.3125 Mpc | 1.41 Mpc |

**PMGRID is a compile-time constant** — must recompile to change it.

### Snapshot format (Gadget format-1, 2D)

All snapshots use Gadget binary format 1 with 2D vectors:

| Block | Content | Type |
|-------|---------|------|
| Header | 256-byte Gadget header (npart[1] = N, time=scale factor a) | struct |
| POS | N × 2 comoving positions [Mpc] | float32 |
| VEL | N × 2 velocities = a²·ẋ_c / a^{3/2} [km/s·√a] | float32 |
| ID | N particle IDs | int32 |

Read example (Python):
```python
import numpy as np, struct
with open(fname, 'rb') as f:
    f.read(4); hdr = f.read(256); f.read(4)
    h = struct.unpack('6i 6d d d i i 6I i i d d d d i i 6I i 60s', hdr)
    N = h[1]; a = h[12]
    f.read(4)
    pos = np.frombuffer(f.read(N*2*4), dtype=np.float32).reshape(-1, 2)
    f.read(4)
```

---

## Directory structure

### `Gadget-2.0.7/`
Unmodified upstream Gadget-2.0.7 source. **Do not edit.** Used only as reference when
tracing what was changed in the 2D conversions. Contains the original 3D MPI SPH+N-body
code by Springel (2005).

### `Gadget2-2d/`
**Serial 2D N-body code** (single process). Derived from `Gadget2-serial/` by converting
all 3D physics to 2D. Fully working and validated. Used for initial development and
smaller test runs. Binary: `Gadget2-2d/Gadget2-2d`.

Key files:
- `CONVERSION_LLM.md` — complete per-file change log for reproducing the 3D→2D conversion
- `CONVERSION_PHYSICS.md` — physics rationale: why 2D gravity changes, quadtree, Morton curve
- `mpi_stub.h` — makes MPI calls no-ops for single-process compilation
- `Gadget2-serial` — symlink to serial binary (convenience)

Makefile flags: `-DPERIODIC -DUNEQUALSOFTENINGS -DPEANOHILBERT -DWALLCLOCK -DPMGRID=256`

### `Gadget2-2d-MPI/`
**Production MPI 2D N-body code.** Full MPI parallelism from Gadget-2.0.7 + 2D physics.
This is the code to use for all production runs. Binary: `Gadget2-2d-MPI/Gadget2-2d`.

Key design choices vs serial:
- PM uses serial FFTW per rank (each rank computes full PMGRID² FFT), density gathered
  via MPI_Allreduce. FFTW-MPI was tried but had correctness bugs with >1 rank — reverted.
- FFTW3 local install at `~/Libraries/fftw3-install/`; Makefile has rpath set.

Key files:
- `PLAN.md` — step-by-step conversion log with all bugs found and fixed (15 steps)
- `Makefile` — compile with `make -j32`; current `PMGRID=1024` (for 256 Mpc run)
- `forcetree.c` — shortrange table at line ~2196: `1.0 - exp(-u*u)` (was 3D erfc)
- `init.c` — check_omega at line ~174: uses `BoxSize*BoxSize` (was BoxSize³)
- `pm_periodic.c` — 2D serial FFTW PM with Green's function `G*PMGRID²*smth/(π*k²)`
- `driftfac.c` — gravkick: `return 1/(h*a*a)` — correct, do not change
- `test_run/` — small non-comoving 2D test (32² particles, box=1) used during development
- `parameterfiles/` — original Gadget example param files (galaxy, cluster, etc.) — not 2D

Compile and run:
```bash
cd Gadget2-2d-MPI && make -j32
mpirun --oversubscribe -np 32 ./Gadget2-2d <param_file> > run.log 2>&1 &
```

The `--oversubscribe` flag is needed with OpenMPI on a 32-core machine when requesting 32 ranks.

### `ICs/`
Python IC generators producing Gadget format-1 2D initial conditions via the Zeldovich
approximation with an Eisenstein-Hu ΛCDM power spectrum.

| File | Produces | Parameters |
|------|---------|------------|
| `generate_lcdm_ic.py` | `run_100mpc/ic.dat` | NSIDE=1024, L=100 Mpc, σ₈=1 |
| `generate_lcdm_ic_256mpc.py` | `run_256mpc/ic.dat` | NSIDE=4096, L=256 Mpc, σ₈=10 |
| `ic_2d.py` | Older EdS (Ω_m=1) ICs | Not used for production |
| `test_ic_physics.py` | IC validation diagnostics | Tests power spectrum, displacements |

**Particle mass formula (2D):**
```
rho_crit_2D = 3·H₀²/(8πG)    [H₀=100 Gadget-internal]
M_total = Ω_m · rho_crit_2D · L²
m_part  = M_total / N²
```
This ensures the `check_omega` in `init.c` passes: ω = (M_total/L²)/rho_crit = Ω_m.

### `nbody2d/` (not in repo — external dependency)
Python PM N-body reference code by jhidding (DOI: 10.5281/zenodo.4158731).
**Not included in this repository.** Clone it into the project root before running
the twin comparison scripts:

```bash
git clone https://github.com/jhidding/nbody2d nbody2d
```

The twin runner (`run_twin_50mpc/run_nbody2d_twin.py`) imports from `../nbody2d/`
relative to the script location. It uses a local `PoissonVlasov2` class (defined in
the script) rather than the upstream `PoissonVlasov` directly, because the upstream
class references `cft` which is only imported inside `if __name__ == "__main__":`.

The nbody2d default cosmology uses H₀=70, Ω_m=1 (EdS). The twin runner overrides
this by reading H₀ from the IC header to match Gadget's internal H₀=100.

### `run_twin_50mpc/`
Validation suite comparing Gadget2-2d-MPI against nbody2d on identical ICs.

| File/Dir | Purpose |
|----------|---------|
| `generate_twin_ic.py` | Generate shared ΛCDM ICs: 50 Mpc, 256², σ₈=10 (both formats) |
| `twin_ic_gadget.dat` | Shared IC in Gadget format |
| `twin_ic_nbody2d.npz` | Shared IC in nbody2d format |
| `twin_ic.param` | Gadget2-2d (serial) param file |
| `twin_ic_mpi.param` | Gadget2-2d-MPI param file → output to `output_gadget_mpi/` |
| `run_nbody2d_twin.py` | Runs nbody2d with twin ICs, writes `.npz` snapshots |
| `compare_twin.py` | Density maps + power spectra for matched snapshots |
| `check_growth_rate.py` | P(k,a)/P(k,a_init) vs D(a)² linear growth check |
| `output_gadget/` | Serial Gadget2-2d results (original, correct gravkick) |
| `output_gadget_gravkick_wrong/` | Serial Gadget2-2d results with wrong gravkick (archived) |
| `output_gadget_mpi/` | Gadget2-2d-MPI results (validated, matches nbody2d <1.3%) |
| `output_nbody2d/` | nbody2d reference results |
| `output_nbody2d_fine/` | nbody2d with finer timestep (Δa=0.005) |
| `plots_mpi/` | Density + power spectrum comparisons for MPI run |
| `plots_growth_mpi/` | Growth rate diagnostic for MPI run |

**Validation result (Gadget2-2d-MPI vs nbody2d, 50 Mpc 256², σ₈=10):**
```
a=0.050: Gadget/nbody2d = 0.988   (G/linear=0.975, expected sub-unity at σ₈=10)
a=0.300: Gadget/nbody2d = 0.991
a=1.000: Gadget/nbody2d = 1.001   (<1.3% at all epochs)
```

### `run_100mpc/`
Completed ΛCDM production run: 100 Mpc, 1024², σ₈=1, Planck 2018 cosmology.

| File/Dir | Content |
|----------|---------|
| `ic.dat` | IC file, 21 MB, 1,048,576 particles |
| `ic_1024.param` | Gadget param: BoxSize=100, PMGRID=512, TreeAllocFactor=2.0 |
| `output_times.txt` | 13 snapshot times: a=0.05,0.10,...,1.00 (step 0.05, skip 0.35,0.45,...) |
| `output_1024_sigma1/` | 14 snapshots snap_000–snap_013 at a=0.05 to a=1.0 |
| `run_1024.log` | Run log |
| `output/` | Older/incomplete output directories (not the primary results) |

Note: binary used was compiled with PMGRID=512. The current binary (PMGRID=1024) will not
work with this run without recompiling. To restart: `make PMGRID=512` in `Gadget2-2d-MPI/`.

### `run_256mpc/`
Completed ΛCDM production run: 256 Mpc, 4096², σ₈=10, Planck 2018 cosmology.

| File/Dir | Content |
|----------|---------|
| `ic.dat` | IC file, 320 MB, 16,777,216 particles |
| `ic_4096.param` | Gadget param: BoxSize=256, PMGRID=1024, TreeAllocFactor=2.0, TimeLimitCPU=604800 |
| `output_times.txt` | 20 snapshot times: a=0.05,0.10,...,1.00 (step 0.05) |
| `output_4096_sigma10/` | 21 files: snap_000–snap_019 (a=0.05–1.0) + snap_020 (duplicate of snap_019 at TimeMax) |
| `run_4096.log` | Run log, 1266 steps, completed in one session |

IC summary: rms displacement = 0.105 Mpc = 1.68 grid spacings at z=49. This is mildly
non-linear at start (expected with σ₈=10; reference codes use similar boosted amplitudes).

### `view_snapshots.ipynb`
Jupyter notebook for visualizing snapshots. Currently points to `run_100mpc/output/`.
Contains a `read_snap()` function and produces log-density maps for 6 epochs.
Update `outdir` to point to the desired output directory before use.

---

## Key bugs fixed (chronological)

These are non-obvious issues that a new developer must know:

1. **check_omega BoxSize³→BoxSize²** (`Gadget2-2d-MPI/init.c:174`): The 2D omega
   sanity check used volume (BoxSize³) instead of area (BoxSize²). With BoxSize=100
   this gave omega=0.003 instead of 0.311, causing immediate abort.

2. **PMGRID left at test value** (`Gadget2-2d-MPI/Makefile`): Was 128 after test runs.
   For 100 Mpc this gave Asmth=0.98 Mpc (too coarse). Set to 512 for 100 Mpc run,
   then to 1024 for 256 Mpc run.

3. **Shortrange table 3D erfc** (`Gadget2-2d-MPI/forcetree.c:~2196`): 3D formula
   `erfc(u) + 2u/√π·exp(-u²)` left from Gadget-2.0.7. Correct 2D formula: `1-exp(-u²)`.
   With the wrong table, pair force at r~1 Mpc was only 2–6% of correct → no LSS.

4. **Gravkick to 1/(H·a)** (`Gadget2-2d/driftfac.c`): Changed in Gadget2-2d under the
   false argument that 2D F∝1/r requires a different integrator. Correct value is
   `1/(H·a²)` (standard comoving). The wrong change reduced growth by factor a per step,
   giving P(k)∝a^0.65 instead of a^2. Reverted; serial and MPI codes now both use `1/(H·a²)`.

5. **FFTW-MPI correctness bug** (`Gadget2-2d-MPI/pm_periodic.c`): With >1 MPI rank,
   reusing the same `fftw_mpi_plan_dft_c2r_2d` plan for the y-force backward transform
   after computing the x-force produced wrong results. Fixed by using serial FFTW on each
   rank with full PMGRID² grid (density gathered via MPI_Allreduce).

6. **MPI broadcast timing** (`Gadget2-2d-MPI/begrun.c`): `MPI_Bcast(All,...)` was placed
   after parameter validation inside `if(ThisTask==0)`. All non-zero ranks had uninitialized
   `All` struct and crashed during validation. Fixed: broadcast before validation.

---

## Cosmology conventions

```
Planck 2018: Ω_m=0.3111  Ω_Λ=0.6889  h=0.6766  σ₈=0.8102  n_s=0.9665

Gadget internal: H₀ = 100 km/s/Mpc  (HubbleParam=h only scales cgs conversions)
G_eff = 1.5 × Ω_m × H₀_internal²
      = 1.5 × 0.3111 × 100² = 4666.5   [used by nbody2d twin with same convention]
```

IC power spectrum: 3D Eisenstein-Hu (1998) no-wiggles, normalized to target σ₈ via
3D top-hat at R=8 Mpc/h, then evaluated at z=0 and scaled by D(a_init)².

---

## How to run a new simulation

1. **Generate ICs** (copy and modify one of the IC generators in `ICs/`):
   ```python
   NSIDE  = ...   # particles per side
   L_BOX  = ...   # box size [Mpc]
   SIGMA8 = ...   # amplitude
   # Output dir hardcoded in main() — update to new run directory
   ```
   ```bash
   python3 ICs/generate_lcdm_ic_XXX.py
   ```

2. **Compile** (if PMGRID needs to change):
   ```bash
   # Edit Gadget2-2d-MPI/Makefile line: OPT += -DPMGRID=<value>
   cd Gadget2-2d-MPI && make clean && make -j32
   ```
   PMGRID recommendation: `Asmth = 1.25 × BoxSize/PMGRID ≈ 2.5 × mean_separation`

3. **Create param file** (copy `run_256mpc/ic_4096.param`, update paths and BoxSize).
   Softening: `ε = BoxSize / (40 × NSIDE)` (1/40 of mean separation).

4. **Launch:**
   ```bash
   mpirun --oversubscribe -np 32 Gadget2-2d-MPI/Gadget2-2d run_XXX/ic.param \
     > run_XXX/run.log 2>&1 &
   ```

5. **Monitor:**
   ```bash
   grep "Begin Step\|writing snapshot" run_XXX/run.log | tail -20
   ```

---

## Snapshot reader (quick reference)

```python
import numpy as np, struct

def read_snap(fname):
    with open(fname, 'rb') as f:
        f.read(4); hdr = f.read(256); f.read(4)
        h = struct.unpack('6i 6d d d i i 6I i i d d d d i i 6I i 60s', hdr)
        N = h[1]; a = h[12]
        f.read(4)
        pos = np.frombuffer(f.read(N*2*4), dtype=np.float32).reshape(-1, 2)
        f.read(4)
    return pos, a
```

The `view_snapshots.ipynb` notebook has a full reader plus density map visualization.
The `run_twin_50mpc/compare_twin.py` and `check_growth_rate.py` have power spectrum
analysis routines (CIC + 2D FFT) that can be adapted for any run.
