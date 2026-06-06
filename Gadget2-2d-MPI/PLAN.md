# Gadget-2.07 → Gadget2-2d-MPI Conversion Plan

**Goal:** Convert Gadget-2.0.7 (full 3D MPI) into a 2D TreePM + SPH code.  
**Key constraints:**
- MPI parallelism fully preserved (domain decomp, tree build, force export, PM)
- Tree and brute-force gravity from Gadget-2.07 (not simplified serial versions)
- 2D SPH included (2D cubic spline kernel, 10/7π normalization)
- Internal precision: always `double` (no `FLOAT`/float32 option)
- Snapshot I/O: float32 (as in original Gadget)
- Morton Z-order (2D) instead of 3D Peano-Hilbert
- Quadtree (4 children) instead of octree (8 children)
- 2D gravity: F = 2Gm/(r²+h²), 4πG Poisson convention
- gravkick integrand: keep 1/(H·a²) — do NOT change (change to 1/(H·a) was wrong, see Gadget2-2d history)
- Base folder: Gadget2-2d-MPI/ (copy of Gadget-2.0.7/Gadget2/)

**Reference docs:**
- `CONVERSION_LLM.md` — detailed per-file change log (serial conversion; MPI changes documented in this file)
- `CONVERSION_PHYSICS.md` — physics rationale

---

## Step Status

| Step | Subject | Status |
|------|---------|--------|
| 0 | Copy source + write PLAN.md | ✅ DONE |
| 1 | Remove FLOAT/float32 option | ✅ DONE |
| 2 | Structural dimension changes (allvars.h/c, proto.h) | ✅ DONE |
| 3 | peano.c → 2D Morton Z-order | ✅ DONE |
| 4 | domain.c — keep MPI, update for 2D | ✅ DONE |
| 5 | forcetree.c — octree→quadtree, 2D kernel, Ewald stubs | ✅ DONE |
| 6 | gravtree.c + gravtree_forcetest.c — keep MPI, strip z | ✅ DONE |
| 7 | density.c + ngb.c — 2D SPH kernel | ✅ DONE |
| 8 | hydra.c — 2D SPH force | ✅ DONE |
| 9 | pm_periodic.c — 2D FFTW3-MPI rewrite | ✅ DONE |
| 10 | Remaining files (predict, timestep, init, global, potential, longrange, io, read_ic, restart, driftfac, accel) | ✅ DONE |
| 11 | Makefile | ✅ DONE |
| 12 | First clean compile + bug fixes (kernel constants, array sizes) | ✅ DONE |
| 13 | Test run + multi-task PM bug fix | ✅ DONE |
| 14 | Production run: check_omega BoxSize³→BoxSize², PMGRID=512 | ✅ DONE |
| 15 | Twin comparison vs nbody2d + 256 Mpc production run (PMGRID=1024) | ✅ DONE |

---

## Step 0 — Setup ✅

- Copied `Gadget-2.0.7/Gadget2/` → `Gadget2-2d-MPI/`
- Wrote this PLAN.md

---

## Step 1 — Remove FLOAT/float32 option ✅

**Rule:** All internal computation is `double`. Snapshot I/O buffers stay `float`.

### `allvars.h`
Replace:
```c
#ifdef DOUBLEPRECISION
#define FLOAT double
#else
#define FLOAT float
#endif
```
With:
```c
#define FLOAT double
```

### `forcetree.c` line ~33
```c
/* Old: */ static float tabfac, shortrange_table[NTAB], shortrange_table_potential[NTAB];
/* New: */ static double tabfac, shortrange_table[NTAB], shortrange_table_potential[NTAB];
```

### `Makefile`
- Comment out or remove `-DDOUBLEPRECISION` and `-DDOUBLEPRECISION_FFTW` option lines.

### `io.c` and `read_ic.c`
- Keep `float *fp` snapshot buffers — these are the float32 boundary.
- No change needed.

### `begrun.c`
- Keep `sizeof(float) != 4` check — it guards the snapshot format, not internal precision.

---

## Step 2 — Structural dimension changes (allvars.h/c, proto.h)

### `allvars.h` — particle_data struct
```
Pos[3]           → Pos[2]
Vel[3]           → Vel[2]
GravAccel[3]     → GravAccel[2]
GravPM[3]        → GravPM[2]
GravAccelDirect[3] → GravAccelDirect[2]
```

### `allvars.h` — NODE struct
```
center[3]    → center[2]
suns[8]      → suns[4]        (octree → quadtree)
u.d.s[3]     → u.d.s[2]
```

### `allvars.h` — extNODE struct
```
vs[3]        → vs[2]
```

### `allvars.h` — DomainNODE struct
```
s[3]         → s[2]
vs[3]        → vs[2]
```

### `allvars.h` — sph_particle_data struct
```
HydroAccel[3]  → HydroAccel[2]
VelPred[3]     → VelPred[2]
Rot[3]         → Rot[1]    (curl of 2D velocity field is a scalar)
```

### `allvars.h` — global constants
```
PEANOCELLS: (1<<(3*18)) → (1<<(2*18))
```

### `allvars.h` — global_data_all_processes struct
```
Corner[2][3]      → Corner[2][2]
UpperCorner[2][3] → UpperCorner[2][2]
Xmintot[2][3]    → Xmintot[2][2]
Xmaxtot[2][3]    → Xmaxtot[2][2]
```

### `allvars.h` — gravdata_in struct
```
Pos[3]   → Pos[2]
Acc[3]   → Acc[2]
```

### `allvars.c`
```c
double DomainCorner[3] → double DomainCorner[2]
double DomainCenter[3] → double DomainCenter[2]
```

### `proto.h`
```c
/* Old: */ peanokey peano_hilbert_key(int x, int y, int z, int bits);
/* New: */ peanokey peano_hilbert_key(int x, int y, int bits);

/* Old: */ void force_create_empty_nodes(int no, int topnode, int bits, int x, int y, int z, int *nc, int *nf);
/* New: */ void force_create_empty_nodes(int no, int topnode, int bits, int x, int y, int *nc, int *nf);
```

---

## Step 3 — peano.c → 2D Morton Z-order

Replace entire 3D Peano-Hilbert implementation with 2D bit-interleave:

```c
peanokey peano_hilbert_key(int x, int y, int bits)
{
  int i; peanokey key = 0;
  for(i = bits - 1; i >= 0; i--) {
    key <<= 2;
    if(x & (1 << i)) key |= 1;
    if(y & (1 << i)) key |= 2;
  }
  return key;
}
```

`peano_hilbert_order()`: sort all NumPart particles (no gas-first reordering needed —
all particles are the same type from the SPH perspective for ordering).

---

## Step 4 — domain.c (keep MPI, update for 2D)

- All `j < 3` loops over DomainCorner/Center/Xmintot/Xmaxtot → `j < 2`
- Peano key computation: remove z, use 2D Morton key
- `TopNodes[].Size/8` → `/4`
- Top-level walk: `Daughter + (key-StartKey)/(Size/8)` → `/4`
- DomainMoment s/vs: remove [2] index references
- Keep all MPI collective calls (Allgather, Allreduce, Sendrecv for particle exchange)

---

## Step 5 — forcetree.c (octree→quadtree, 2D kernel, Ewald stubs, keep MPI)

### Tree build
- Root node `suns[j]=-1` loop: `j<8 → j<4`
- `center[j]` init loop: `j<3 → j<2`
- `force_create_empty_nodes` call: remove z=0 arg
- Top-level walk: `/8 → /4`
- Peano key: 2D (remove z)
- Subnode: remove `if(Pos[2]>center[2]) subnode += 4`
- New node center: remove `center[2]` update
- Tie-breaking: `8.0→4.0`, `>=8 → >=4`

### force_create_empty_nodes
- Signature: remove z param
- Triple loop i,j,k → double loop i,j
- `count = i+2*j+4*k → i+2*j`
- Remove `center[2]` update
- `suns[n]` init: `n<8 → n<4`
- Key: 2D; `/8 → /4` in node offset

### force_insert_pseudo_particles / force_treeupdate_pseudos
- Remove `if(s[2]>center[2]) subnode += 4`
- Arrays `sold[3]→[2]`; loops `k<3→k<2`

### force_update_node_recursive
- Arrays `s[2], vs[2]`
- `suns[j]` loop `j<8→j<4`; sibling `jj<8→jj<4`
- **CRITICAL BUG FIX**: `if(jj < 8)` → `if(jj < 4)` (sibling pointer self-loop fix)
- Remove all s[2]/vs[2] lines

### force_treeevaluate + force_treeevaluate_shortrange
- Remove pos_z, dz, acc_z
- `r2 = dx*dx + dy*dy`
- "Inside cell" check: `j<3→j<2`; wrap with `NEAREST()` on both axes
- **2D Plummer kernel (4πG convention)**:
  ```c
  h2 = h * h;
  fac = 2.0 * mass / (r2 + h2);
  ```
- Shortrange table: `1.0 - exp(-u*u)` (not erfc)
- Ewald call: replace with `(void)ewaldcountsum;`

### Ewald — stubs
Replace all Ewald functions (force_treeevaluate_ewald_correction, ewald_init,
ewald_corr, ewald_pot_corr, ewald_psi, ewald_force) with empty stubs returning 0.
Remove 3D Ewald tables (fcorrx/fcorry/fcorrz/potcorr).

### MPI functions — keep intact
- force_exchange_pseudodata (MPI_Sendrecv)
- force_update_len (MPI_Sendrecv)
- force_update_hmax (MPI_Sendrecv)

---

## Step 6 — gravtree.c + gravtree_forcetest.c (keep MPI, strip z)

### gravtree.c
- Remove az, GravAccel[2], GravPM[2] references
- `OldAcc = sqrt(ax*ax + ay*ay)`
- All `j<3 → j<2` loops
- **Keep full MPI export loop (MPI_Sendrecv)** — no simplification

### gravtree_forcetest.c
- Remove dz, remove z force component
- 2D force formula: `fac = 2.0 * mass / (r2 + h*h)`
- `r2 = dx*dx + dy*dy`

---

## Step 7 — density.c + ngb.c (2D SPH kernel)

### density.c
- Remove dz from r²: `r2 = dx*dx + dy*dy`
- Kernel normalization: `hinv3 = hinv*hinv*hinv` → `hinv2 = hinv*hinv`
- Kernel value: `wk = hinv2 * (norm_2d) * f(u)` where `norm_2d = 10.0/(7.0*M_PI)`
  - u < 0.5: `wk = hinv2 * (10.0/(7.0*M_PI)) * (1.0 - 6.0*u*u + 6.0*u*u*u)`
  - u < 1.0: `wk = hinv2 * (10.0/(7.0*M_PI)) * 2.0*(1.0-u)*(1.0-u)*(1.0-u)`
  - else: wk = 0
- `dwk` (kernel gradient factor): same spline derivative, scaled by `hinv2*norm_2d/h`
- DivVel: `dx*dv[0] + dy*dv[1]` only (no dz*dv[2])
- CurlVel (scalar in 2D): `fabs(dx*dv[1] - dy*dv[0])` → store in `SphP[i].Rot[0]`

### ngb.c
- `r2 = dx*dx + dy*dy` (no dz)
- Node bounding box: remove z extent check
- Keep MPI structure

---

## Step 8 — hydra.c (2D SPH force)

- Remove dz, vz from all separations and vdotr
- `vdotr = dvx*dx + dvy*dy`
- `HydroAccel[0], HydroAccel[1]` only (no [2])
- Remove `acc[2]` and `P[j].HydroAccel[2]` lines
- Same kernel normalization change: `hinv3→hinv2`, `norm_2d = 10/(7π)`
- Artificial viscosity: same formula (mu = vdotr/r, unchanged in form)
- Keep MPI export loop intact

---

## Step 9 — pm_periodic.c (2D FFTW3-MPI rewrite)

Complete rewrite using fftw_mpi_plan_dft_r2c_2d with slab decomposition.

### Key design
```c
#define PMGRID2 (PMGRID/2 + 1)

static double       *rhogrid;    /* PMGRID×PMGRID real grid */
static fftw_complex *fftgrid;    /* PMGRID×PMGRID2 complex (Φ_k) */
static fftw_complex *fftwork;    /* PMGRID×PMGRID2 scratch (F_k) */
```

### Initialization (pm_init_periodic)
```c
All.Asmth[0] = ASMTH * All.BoxSize / PMGRID;
All.Rcut[0]  = RCUT  * All.Asmth[0];
fft_forward_plan  = fftw_mpi_plan_dft_r2c_2d(PMGRID,PMGRID, rhogrid, fftgrid, MPI_COMM_WORLD, FFTW_ESTIMATE);
fft_backward_plan = fftw_mpi_plan_dft_c2r_2d(PMGRID,PMGRID, fftwork, rhogrid, MPI_COMM_WORLD, FFTW_ESTIMATE);
```

### pmforce_periodic
1. CIC assign (local particles → rhogrid)
2. MPI_Allreduce(SUM) to gather full density grid
3. Forward FFT
4. Apply 4πG Green's function:
   `green = G * PMGRID² * smth / (π * k²_grid)` — note PMGRID² not BoxSize²
5. For d ∈ {x,y}: multiply by -i*k_d, IFFT, CIC readout → GravPM[d]
6. MPI_Allgatherv to distribute GravPM back (or each rank reads its own particles)

### pm_nonperiodic.c
Stub (non-periodic PM not needed for periodic cosmological box).

---

## Step 10 — Remaining files

### predict.c
- Drift: `j<3→j<2` for Pos and VelPred
- `do_box_wrapping()`: `j<3→j<2`, remove LONG_Z handling

### timestep.c
- Remove az, `GravAccel[2]` ref
- `ac = sqrt(ax*ax + ay*ay)`
- Velocity RMS: `v[0]²+v[1]²` only
- All kick/drift loops: `j<3→j<2`
- SPH Courant: uses csnd (unchanged), HydroAccel[2] removed

### driftfac.c
- **NO CHANGE to gravkick_integ** — keep `return 1/(h*a*a)`
- This was confirmed correct; the change to 1/(h*a) was wrong (see Gadget2-2d bug log)

### init.c
- Velocity/acceleration loops: `j<3→j<2`
- `check_omega()`: use `BoxSize*BoxSize` (2D area)
- SPH init: keep `ngb_treeallocate`, `ngb_treebuild`, `setup_smoothinglengths`
- SPH particle init loop: `j<3→j<2` for VelPred

### global.c
- KE: `vel[0]²+vel[1]²`
- Angular momentum: keep only `AngMom[2] = m*(Pos[0]*vel[1]-Pos[1]*vel[0])`
- All loops: `j<3→j<2`
- Internal energy terms: keep (SPH is active)

### potential.c
- `j<3→j<2` for r² and GravAccel multiply loops
- Keep full MPI export loop

### longrange.c
- GravPM zeroing: `GravPM[0]=GravPM[1]=0` (no [2])
- Background force loop: `j<3→j<2`

### io.c
- `bytes_per_blockelement`: POS/VEL/ACCEL → `2*sizeof(float)` (was 3)
- `values_per_blockelement`: POS/VEL/ACCEL → 2 (was 3)
- `fill_write_buffer`: loops `k<3→k<2`; `fp+=3→fp+=2`
- Snapshot buffer stays `float *fp`

### read_ic.c
- `empty_read_buffer`: loops `k<3→k<2` for POS/VEL
- Buffer stays `float *fp`

### restart.c
- `byten(DomainCorner, 2*sizeof(double), modus)` (was 3)
- `byten(DomainCenter, 2*sizeof(double), modus)` (was 3)

### allvars.c
- `DomainCorner[2]`, `DomainCenter[2]` definitions (already done in Step 2 for header)

### accel.c
- Keep intact (just calls density, hydro_force, gravity — all adapted in other steps)

---

## Step 11 — Makefile

```makefile
CC        = mpicc
EXEC      = Gadget2-2d-MPI
OPTIMIZE  = -O3 -Wall -Wno-unused-result

OPT  = -DPERIODIC
OPT += -DUNEQUALSOFTENINGS
OPT += -DPEANOHILBERT
OPT += -DWALLCLOCK
OPT += -DSYNCHRONIZATION
OPT += -DPMGRID=512

FFTW_INCL = -I$(HOME)/Libraries/fftw3-install/include
FFTW_LIBS = -L$(HOME)/Libraries/fftw3-install/lib -lfftw3_mpi -lfftw3 \
            -Wl,-rpath,$(HOME)/Libraries/fftw3-install/lib

GSL_INCL  = $(shell gsl-config --cflags)
GSL_LIBS  = $(shell gsl-config --libs)

OBJS = main.o run.o predict.o begrun.o endrun.o global.o \
       timestep.o init.o restart.o io.o \
       accel.o read_ic.o \
       system.o allocate.o \
       gravtree.o gravtree_forcetest.o driftfac.o \
       domain.o allvars.o potential.o \
       forcetree.o peano.o \
       density.o hydra.o ngb.o \
       pm_periodic.o pm_nonperiodic.o longrange.o

CFLAGS = $(OPT) $(OPTIMIZE) $(GSL_INCL) $(FFTW_INCL)
LIBS   = $(GSL_LIBS) $(FFTW_LIBS) -lm

$(EXEC): $(OBJS)
	$(CC) $(OPTIMIZE) -o $@ $(OBJS) $(LIBS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(EXEC)
```

---

## Physics Summary

| Feature | Gadget-2.07 (3D) | Gadget2-2d-MPI (2D) |
|---------|-----------------|-------------------|
| Force law | G·m/r² | 2G·m/r (4πG convention) |
| Softened force | G·m/(r²+h²)^{3/2} | 2G·m/(r²+h²) |
| Poisson eq | ∇²Φ = 4πGρ | ∇²Φ = 4πGΣ |
| SPH kernel | 3D cubic spline σ=1/π | 2D cubic spline σ=10/7π |
| SPH density | volume ρ (M/L³) | surface Σ (M/L²) |
| Curl of v | 3-vector Rot[3] | scalar Rot[0] = ∂vy/∂x−∂vx/∂y |
| Tree | octree (8 children) | quadtree (4 children) |
| Space-filling | 3D Peano-Hilbert | 2D Morton Z-order |
| Gravkick | 1/(H·a²) | 1/(H·a²) — UNCHANGED |
| PM | 3D MPI FFTW | 2D FFTW3-MPI slab |
| Short-range filter | erfc | 1−exp(−u²) |
| FLOAT type | float or double | always double |
| Snapshots | float32 | float32 |

---

---

## Step 12 — First clean compile + bug fixes ✅

Issues found and fixed during first `make`:

1. **FFTW3-MPI not found**: Added paths to Local SYSTYPE in Makefile:
   ```makefile
   FFTW_INCL= -I/home/maragon/Libraries/fftw3-install/include
   FFTW_LIBS= -L/home/maragon/Libraries/fftw3-install/lib
   ```

2. **2D kernel constants gated on `TWODIMS`**: The `#ifndef TWODIMS / #else / #endif`
   block in `allvars.h` defaulted to 3D coefficients since `TWODIMS` was not defined.
   Fixed by unconditionally hardcoding the 2D values (σ=10/7π, NORM_COEFF=π).

3. **Oversized local arrays**: `dv[3]→dv[2]` in timestep.c, `vel[3]→vel[2]` in global.c,
   `boxsize[3]→boxsize[2]` in predict.c. Removed dead `#ifdef LONG_Z` block from predict.c.

Binary: `Gadget2-2d` (572 KB), compiles clean with 0 errors, warnings only.

---

## Step 13 — Test run + multi-task PM bug fix ✅

**ICs:** `test_run/make_ic.py` — 32×32=1024 type-1 particles, BoxSize=1, G=1, amp=0.3 perturbation.
**Params:** `test_run/2d_test.param` — non-comoving, periodic, PMGRID=128, T=0..0.5.

### Bugs found and fixed during test runs

1. **Unused Ewald arrays** (`forcetree.c`): Removed static `fcorrx/y/z/potcorr[EN+1][EN+1][EN+1]`
   arrays that were declared inside `#ifdef PERIODIC` but never populated (all Ewald
   functions are stubs). Also removed `wp` from `force_treeevaluate_potential` declaration.

2. **`searchmin`/`searchmax` set but not used** (`ngb.c`): In PERIODIC builds these arrays
   were declared and filled but the PERIODIC code path uses `xtmp` instead. Wrapped in
   `#ifndef PERIODIC`.

3. **Quadtree loops still iterating 8 children** (`domain.c`): Three loops in
   `domain_walktoptree`, `domain_topsplit_local`, and `domain_topsplit` used `i < 8`.
   Changed all to `i < 4`.

4. **Tree node overflow with 4 MPI tasks**: `force_treeallocate` was called *before*
   `domain_Decomposition()`, so `NTopnodes=0` → allocated too few nodes.
   Fixed in `init.c`, `pm_periodic.c`, `restart.c`: moved allocation after domain decomp
   and added `+ NTopnodes` to the count.

5. **PM force scales with NTask** (critical): With FFTW-MPI, the y-force backward c2r
   transform produced wrong results for NTask>1 (local_slab[0] = 0.8 for 1 task
   vs −9436 for 4 tasks). The x-force was correct (used FFTW-MPI only once before
   FFTW state was modified). Root cause: FFTW-MPI's in-place c2r plan produces
   incorrect results when the same plan is reused for a second execution in the same
   PM step with 4-task slab decomposition.

   **Fix:** Replaced FFTW-MPI with serial FFTW (`fftw_plan_dft_r2c/c2r_2d`). Each
   rank computes the full PMGRID×PMGRID force grid independently; density is assembled
   via `MPI_Allreduce` (as before). The extra N²/NTask redundant work per rank is
   negligible for PMGRID=128. Also removed `-lfftw3_mpi` from Makefile.

   **Verification:** Ekin(t=0.5) = 0.00213332 identically for NTask=1, 2, and 4.
   Tree-only (no PM) also gives identical results across NTask.

*Last updated: Step 13 complete — simulation runs correctly for NTask=1,2,4*

---

## Step 14 — Production run: check_omega fix + PMGRID=512 ✅

**Bug found on first production run** (`run_100mpc/` with 1024² ICs):

1. **`check_omega` used BoxSize³ instead of BoxSize²** (`init.c:174`):
   The Omega sanity check computed `omega = masstot / BoxSize³ / rho_crit`, which
   gives Omega/BoxSize = 0.00311 instead of 0.3111 for a 100 Mpc box.
   **Fix:** Changed to `masstot / (BoxSize * BoxSize) / rho_crit` (2D surface density).

2. **PMGRID too coarse**: Makefile had `PMGRID=128` (left from test run). For 1024² in
   100 Mpc, this gives Asmth≈0.98 Mpc, far too coarse. Changed to `PMGRID=512`
   (Asmth≈0.24 Mpc, matching the serial `Gadget2-2d` production setting).

**Bug 2 — Shortrange table was 3D erfc instead of 2D Gaussian complement** (`forcetree.c:2196`):
The tree applied `erfc(u) + 2u/√π exp(-u²)` (3D Ewald formula). The correct 2D complement
of the Gaussian PM filter is `1 - exp(-u²)`. With the wrong table, the pair force at
r ≈ Rcut (0.5–1.1 Mpc, cosmic web scales) was only 2–6% of the correct value →
LSS severely underdeveloped. Fixed to `1.0 - exp(-u * u)` (matching Gadget2-2d serial).

**Production run settings:**
- ICs: `run_100mpc/ic.dat` — 1024² = 1,048,576 type-1 particles, BoxSize=100 Mpc
- Param: `run_100mpc/ic_1024.param`
- Output: `run_100mpc/output_1024_sigma1/`
- Log: `run_100mpc/run_1024.log`
- Command: `mpirun --oversubscribe -np 32 Gadget2-2d ic_1024.param`
- Output times: `run_100mpc/output_times.txt` (13 snapshots: a=0.05..1.0)

---

## Step 15 — Twin comparison vs nbody2d + 256 Mpc production run ✅

### Twin comparison (run_twin_50mpc/)

Validated Gadget2-2d-MPI against `nbody2d` (Python PM reference) using shared ΛCDM ICs:
50 Mpc box, 256² particles, σ₈=10. Results after shortrange fix:

```
a=0.050: D²=6.249   Gadget=6.094   nbody2d=6.168   G/theory=0.975  N/theory=0.987
a=0.300: D²=220.268 Gadget=148.354 nbody2d=149.661  G/theory=0.674  N/theory=0.679
a=1.000: D²=1542.757 Gadget=461.603 nbody2d=461.144  G/theory=0.299  N/theory=0.299
```

Gadget2-2d-MPI matches nbody2d to <1.3% at all epochs (early-time sub-unity vs linear
theory is expected for σ₈=10; late-time agreement confirms correct force normalization).

Directory: `run_twin_50mpc/output_gadget_mpi/`
Plots: `run_twin_50mpc/plots_mpi/`, `run_twin_50mpc/plots_growth_mpi/`

### 256 Mpc production run

**Motivation:** Large box, high resolution, σ₈=10 to visualize 2D cosmic web at all epochs.

**IC generation** (`ICs/generate_lcdm_ic_256mpc.py`):
- NSIDE=4096 (4096²=16,777,216 particles), L_BOX=256 Mpc, σ₈=10
- rms displacement = 0.105 Mpc = 1.68 grid spacings at a=0.02
- Particle mass: 3.37 × 10⁹ M☉ (0.033729 × 1e10 M☉)
- IC file: `run_256mpc/ic.dat` (320 MB)

**Recompile:** Changed `PMGRID=512 → PMGRID=1024` in Makefile.
- PMGRID=1024: Asmth=0.3125 Mpc, Rcut=1.406 Mpc (consistent with 100 Mpc run scale)
- Each rank: serial FFTW on full 1024² grid (~24 MB per rank for PM arrays)

**Run settings:**
- Param: `run_256mpc/ic_4096.param`
- Output: `run_256mpc/output_4096_sigma10/`
- Log: `run_256mpc/run_4096.log`
- Snapshots: 20 at a=0.05,0.10,...,1.00
- Softening: 0.001563 Mpc (= L/(40N)), TreeAllocFactor=2.0, TimeLimitCPU=604800s (7d)
- Command: `mpirun --oversubscribe -np 32 Gadget2-2d-MPI/Gadget2-2d run_256mpc/ic_4096.param`
