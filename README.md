# Gadget2-2D

A 2D TreePM N-body code for cosmological simulations, derived from
[Gadget-2.0.7](https://wwwmpa.mpa-garching.mpg.de/gadget/) (Springel 2005).
Simulates the formation of the cosmic web — voids, filaments, and halos — in
a 2D plane as a fast, visualizable complement to full 3D simulations.

---

## Physics

In 2D, gravity obeys a different force law than in 3D:

| Property | 3D Gadget | This code (2D) |
|----------|-----------|----------------|
| Force law | F = Gm/r² | F = 2Gm/(r²+h²) (Plummer softened) |
| Poisson equation | ∇²Φ = 4πGρ | ∇²Φ = 4πGΣ |
| Tree type | octree (8 children) | quadtree (4 children) |
| Space-filling curve | 3D Peano-Hilbert | 2D Morton Z-order |
| PM short-range filter | erfc(u) | 1 − exp(−u²) |
| Gravkick integrand | 1/(H·a²) | 1/(H·a²) — unchanged |

The `4πG` coupling convention (rather than the mathematically strict `2πG`) matches
Ray (2004) and [jhidding/nbody2d](https://github.com/jhidding/nbody2d) and produces
visible large-scale structure at σ₈=10.

---

## Repository structure

```
Gadget2-2d/           Serial 2D code (single process). Validated.
  CONVERSION_LLM.md     Complete per-file change log from Gadget-2.0.7
  CONVERSION_PHYSICS.md Physics rationale: 2D gravity, quadtree, Morton curve

Gadget2-2d-MPI/       MPI 2D code (production). Full MPI parallelism.
  PLAN.md               15-step conversion log with all bugs found and fixed
  test_run/             Small non-comoving 2D test (32² particles) for development

ICs/                  Python IC generators
  generate_lcdm_ic.py           100 Mpc, 1024², σ₈=1
  generate_lcdm_ic_256mpc.py    256 Mpc, 4096², σ₈=10

run_twin_50mpc/       Validation suite: Gadget2-2d-MPI vs nbody2d on identical ICs
  CLAUDE.md             Full usage instructions

CLAUDE.md             Full project reference
view_snapshots.ipynb  Jupyter notebook for visualizing snapshots
```

The original Gadget-2.0.7 source is not included; it is available at
https://wwwmpa.mpa-garching.mpg.de/gadget/.

---

## Dependencies

**Gadget2-2d (serial):**
- gcc, GSL, FFTW3

**Gadget2-2d-MPI:**
- mpicc (OpenMPI or MPICH), GSL
- FFTW3 (serial only — FFTW-MPI is not used; see `Gadget2-2d-MPI/PLAN.md` Step 13)
- Edit `Makefile` to point `FFTW_INCL` / `FFTW_LIBS` to your FFTW3 install

**ICs and analysis:**
- Python ≥ 3.9, numpy, scipy, matplotlib

**Validation (nbody2d):**
- The `run_twin_50mpc/` scripts import from [jhidding/nbody2d](https://github.com/jhidding/nbody2d).
  Clone it into the project root before running the twin comparison:
  ```bash
  git clone https://github.com/jhidding/nbody2d nbody2d
  ```

---

## Compilation

PMGRID is a **compile-time constant** that sets the PM grid size and the
tree-PM force split scale `Asmth = 1.25 × BoxSize / PMGRID`.
Rule of thumb: `Asmth ≈ 2.5 × mean_particle_separation`.

```bash
# Serial 2D code
cd Gadget2-2d && make -j4

# MPI 2D code — edit Makefile to set PMGRID before compiling
# OPT += -DPMGRID=512    (50–100 Mpc boxes)
# OPT += -DPMGRID=1024   (256 Mpc boxes)
cd Gadget2-2d-MPI && make -j32
```

---

## Generating initial conditions

```bash
python3 ICs/generate_lcdm_ic.py           # 100 Mpc, 1024², σ₈=1  → run_100mpc/
python3 ICs/generate_lcdm_ic_256mpc.py    # 256 Mpc, 4096², σ₈=10 → run_256mpc/
```

ICs use the Zeldovich approximation with an Eisenstein & Hu (1998) no-wiggles transfer
function, normalised to a target σ₈ via the 3D top-hat integral at z=0.
Softening: `ε = BoxSize / (40 × NSIDE)`.

---

## Running

```bash
mpirun --oversubscribe -np 32 \
    Gadget2-2d-MPI/Gadget2-2d run_XXX/ic.param > run.log 2>&1 &
```

`--oversubscribe` is needed with OpenMPI when the task count equals the core count.

---

## Snapshot format

Gadget binary format 1 with 2D float32 vectors:

```
Header  256 bytes   standard Gadget header; time field = scale factor a
POS     N × 2 × float32   comoving positions [Mpc]
VEL     N × 2 × float32   V = sqrt(a)·H·f·D·Ψ₀  [km/s]
ID      N × int32
```

Quick reader:

```python
import numpy as np, struct

def read_snap(fname):
    with open(fname, 'rb') as f:
        f.read(4); hdr = f.read(256); f.read(4)
        h = struct.unpack('6i 6d d d i i 6I i i d d d d i i 6I i 60s', hdr)
        N, a = h[1], h[12]
        f.read(4)
        pos = np.frombuffer(f.read(N * 2 * 4), dtype=np.float32).reshape(-1, 2)
    return pos, a
```

---

## Validation

Gadget2-2d-MPI was validated against [jhidding/nbody2d](https://github.com/jhidding/nbody2d)
on a 50 Mpc, 256², σ₈=10 twin run (identical ICs, same cosmology).
Power spectrum growth matches to **<1.3% at all epochs** from a=0.05 to a=1.0:

```
a=0.05:  Gadget / nbody2d = 0.988
a=0.30:  Gadget / nbody2d = 0.991
a=1.00:  Gadget / nbody2d = 1.001
```

See `run_twin_50mpc/CLAUDE.md` for full reproduction instructions.

---

## Key physics notes (what not to change)

1. **Short-range table** (`forcetree.c`): must be `1 - exp(-u²)`.
   The 3D Gadget formula `erfc(u) + 2u/√π·exp(-u²)` gives only 2–6% of
   the correct tree force at cosmic web scales (~1 Mpc).

2. **Gravkick** (`driftfac.c`): must stay `1/(H·a²)`.
   Changing to `1/(H·a)` was tried and reduces growth by a factor of `a`
   per timestep, giving P(k) ∝ a^0.65 instead of the correct a^2.

3. **PM Green's function** (`pm_periodic.c`): uses `G·PMGRID²·smth / (π·k²)` —
   the normalisation factor is PMGRID², not BoxSize².

---

## References

- Springel V. (2005), MNRAS 364, 1105 — original Gadget-2
- Ray S. (2004), [astro-ph/0406009](https://arxiv.org/abs/astro-ph/0406009) — 2D TreePM
- Hidding J. (2020), [jhidding/nbody2d](https://github.com/jhidding/nbody2d), DOI: [10.5281/zenodo.4158731](https://doi.org/10.5281/zenodo.4158731) — Python PM reference used for validation
- Eisenstein & Hu (1998), ApJ 496, 605 — transfer function used in IC generator
