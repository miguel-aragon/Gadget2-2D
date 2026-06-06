# run_twin_50mpc — Twin Simulation Validation Suite

Validates Gadget2-2d and Gadget2-2d-MPI against the Python PM reference code `nbody2d`
by running both codes from **identical initial conditions** and comparing the results.

**Setup:** 50 Mpc box, 256² = 65,536 particles, Planck 2018 ΛCDM (Ω_m=0.3111, h=0.677),
σ₈=10, a_init=0.02 (z≈49). Both codes use H₀=100 km/s/Mpc internally.

**Result (2026-06-06):** Gadget2-2d-MPI matches nbody2d to <1.3% at all epochs.

---

## Files

### ICs (shared between both codes)

| File | Description |
|------|-------------|
| `twin_ic_gadget.dat` | Gadget format-1 IC (1.25 MB, 65,536 particles, float32 2D) |
| `twin_ic_nbody2d.npz` | Same ICs in numpy format for nbody2d (pos, mom arrays) |
| `twin_ic.param` | Gadget param file → `output_gadget/` |
| `twin_ic_mpi.param` | Gadget param file → `output_gadget_mpi/`, TreeAllocFactor=2.0 |
| `output_times.txt` | 13 snapshot epochs: a=0.05,0.10,0.15,0.20,0.25,0.30,0.40,...,1.00 |

### Scripts

| Script | Purpose | Key CLI options |
|--------|---------|-----------------|
| `generate_twin_ic.py` | Generate shared ICs (run once) | none |
| `run_nbody2d_twin.py` | Run nbody2d with twin ICs | `--da 0.005` `--outdir DIR` |
| `compare_twin.py` | Density maps + power spectra vs nbody2d | `--gadget-dir DIR` `--plots-dir DIR` `--snap N` |
| `check_growth_rate.py` | P(k,a)/P(k,a_init) vs linear growth D(a)² | `--gadget-dir DIR` `--plots-dir DIR` |
| `compare_timestep.py` | Timestep sensitivity: coarse vs fine nbody2d | hardcoded dirs (no CLI) |
| `run_linear_test.py` | Tiny amplitude (σ₈=0.001) linear regime check | `--gen` `--nbody` `--compare` |

### Output directories

| Directory | Contents | Status |
|-----------|----------|--------|
| `output_gadget/` | Gadget2-2d serial, 14 snaps, correct physics | Complete |
| `output_gadget_mpi/` | Gadget2-2d-MPI, 14 snaps, validated | Complete |
| `output_gadget_gravkick_wrong/` | Gadget2-2d with wrong gravkick (archived) | Historic |
| `output_nbody2d/` | nbody2d da=0.005, 13 snaps at a=0.05–1.0 | Complete |
| `output_nbody2d_fine/` | nbody2d da=0.0005, finer timestep | Complete |
| `output_linear/` | Linear test (σ₈=0.001) outputs | Complete |
| `plots/` | Density maps + P(k) for serial Gadget vs nbody2d | Complete |
| `plots_mpi/` | Density maps + P(k) for MPI Gadget vs nbody2d | Complete |
| `plots_growth/` | Growth rate check for serial Gadget | Complete |
| `plots_growth_mpi/` | Growth rate check for MPI Gadget | Complete |
| `plots_timestep/` | Timestep sensitivity comparison | Complete |

---

## Momentum convention

The two codes store initial momenta differently — this conversion is required when
loading Gadget ICs into nbody2d:

```
Gadget IC velocity:   V_g = sqrt(a) · H(a) · f(a) · D(a) · Ψ₀   [km/s]
nbody2d momentum:     P   = a² · v_c = a² · H(a) · f(a) · D(a) · Ψ₀

→  P_nbody2d = a_init^{3/2} · V_gadget   (at a_init = 0.02)
```

This conversion is already handled inside `generate_twin_ic.py` and `run_nbody2d_twin.py`.
Both codes also use H₀=100 km/s/Mpc internally (confirmed in twin runner).

---

## Validated result

```
a=0.050: D²=6.249   Gadget(MPI)=6.094   nbody2d=6.168   G/theory=0.975  N/theory=0.987
a=0.100: D²=24.98   Gadget(MPI)=23.61   nbody2d=23.77   G/theory=0.945  N/theory=0.952
a=0.300: D²=220.3   Gadget(MPI)=148.4   nbody2d=149.7   G/theory=0.674  N/theory=0.679
a=1.000: D²=1542.8  Gadget(MPI)=461.6   nbody2d=461.1   G/theory=0.299  N/theory=0.299
```

- Early-time values below linear theory (G/theory < 1) are expected: σ₈=10 means the
  box is already nonlinear at a=0.05.
- Gadget and nbody2d track each other to <1.3% at all epochs — physics is consistent.
- The ratio D²(theory) / P(k) declining over time reflects nonlinear growth suppression
  (power moved to small scales not captured in the large-scale k<0.2 average).

---

## How to run a complete twin comparison

### Step 1 — Generate ICs (already done; skip if files exist)

```bash
cd /EDC/maragon/DATA_ALL/CODES/CLAUDE/gadget-2d
python3 run_twin_50mpc/generate_twin_ic.py
```

Writes `twin_ic_gadget.dat`, `twin_ic_nbody2d.npz`, `twin_ic.param`, `output_times.txt`.

### Step 0 — Clone nbody2d (once, if not present)

```bash
cd /EDC/maragon/DATA_ALL/CODES/CLAUDE/gadget-2d   # project root
git clone https://github.com/jhidding/nbody2d nbody2d
```

The scripts import from `../nbody2d/` relative to `run_twin_50mpc/`.

### Step 2 — Run nbody2d

```bash
python3 run_twin_50mpc/run_nbody2d_twin.py --da 0.005 --outdir output_nbody2d
```

Writes `output_nbody2d/snap_a0.0500.npz` … `snap_a1.0000.npz` (13 files).
For a finer reference run:
```bash
python3 run_twin_50mpc/run_nbody2d_twin.py --da 0.0005 --outdir output_nbody2d_fine
```

### Step 3 — Run Gadget2-2d-MPI

```bash
cd /EDC/maragon/DATA_ALL/CODES/CLAUDE/gadget-2d
mpirun --oversubscribe -np 32 Gadget2-2d-MPI/Gadget2-2d \
    run_twin_50mpc/twin_ic_mpi.param > run_twin_50mpc/run_gadget_mpi.log 2>&1
```

Writes `output_gadget_mpi/snap_000` … `snap_013`.  
Note: the binary must be compiled with PMGRID=512 for this 50 Mpc box.
Currently the binary uses PMGRID=1024 (for the 256 Mpc run). To recompile:
```bash
# Edit Gadget2-2d-MPI/Makefile: -DPMGRID=1024 → -DPMGRID=512
cd Gadget2-2d-MPI && make clean && make -j32
```

### Step 4 — Compare density maps and power spectra

```bash
# Compare MPI Gadget vs nbody2d
python3 run_twin_50mpc/compare_twin.py \
    --gadget-dir output_gadget_mpi \
    --plots-dir  plots_mpi
```

Writes per-epoch `density_aX.XXX.png` and `powerspectrum_aX.XXX.png` plus `summary.png`.
The `--snap N` option processes only snapshot index N (0-based) for a quick check.

Default (no `--gadget-dir`) reads from `output_gadget` (serial code results).

**Note:** `compare_twin.py` always reads nbody2d from the hardcoded `output_nbody2d/`.

### Step 5 — Check linear growth rate

```bash
python3 run_twin_50mpc/check_growth_rate.py \
    --gadget-dir output_gadget_mpi \
    --plots-dir  plots_growth_mpi
```

Reads nbody2d from the hardcoded `output_nbody2d_fine/` (fine timestep).
Prints a table of P(k,a)/P(k,a_init) vs D(a)² at each epoch.
Writes `plots_growth_mpi/growth_rate_check.png`.

### Step 6 — Timestep sensitivity (optional)

```bash
python3 run_twin_50mpc/compare_timestep.py
```

Hardcoded: reads `output_gadget`, `output_nbody2d`, `output_nbody2d_fine`.
Writes to `plots_timestep/`.

---

## Script details

### `generate_twin_ic.py`
Generates Zeldovich ICs with Eisenstein-Hu ΛCDM power spectrum. Writes both the Gadget
binary format and the nbody2d `.npz` format from the same random seed, ensuring identical
particle positions. Also writes `twin_ic.param` and `output_times.txt`.

### `run_nbody2d_twin.py`
Requires `nbody2d` cloned at the project root (see below).
Wraps nbody2d's `PoissonVlasov` in a fixed class `PoissonVlasov2` that pre-computes the
potential kernel `Potential()(box.K)` at init time. This is necessary because the original
`PoissonVlasov.momentumEquation` references `cft` which is only imported inside
`if __name__ == "__main__":` in nbody2d — importing it as a module would fail.

Force grid: 2× the particle grid (512² for 256² particles).
Particle mass set to `force_grid_factor²` = 4 (code units, matched to Gadget via H₀=100).

### `compare_twin.py`
For each matched snapshot epoch (Gadget `snap_NNN` matched to nbody2d `snap_aX.XXXX.npz`
by scale factor rounded to 3 decimal places), produces:
- Density map panel (Gadget | nbody2d | ratio), log scale 0.1–100
- Power spectrum P(k) on a 256×256 CIC grid, plus P_Gadget/P_nbody2d ratio

### `check_growth_rate.py`
Uses the IC file as the P(k) reference at a_init. At each epoch computes
P(k,a)/P(k,a_init) and compares to the theoretical (D(a)/D(a_init))².
Large-scale (k<0.2 Mpc⁻¹) average is the headline number.

### `run_linear_test.py`
Standalone test with σ₈=0.001 (linear regime). Generates separate ICs in `output_linear/`,
runs nbody2d, and plots the ratio P_nbody2d/P_Gadget vs a. A flat ratio=1 confirms
identical force normalization between the codes.
