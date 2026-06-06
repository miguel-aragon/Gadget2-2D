# Gadget-2 → Gadget-2D: Complete Conversion Reference

**For:** Another LLM or developer reproducing this conversion from scratch.  
**Source:** Gadget-2.0.7 (https://wwwmpa.mpa-garching.mpg.de/gadget/gadget-2.0.7.tar.gz)  
**Output:** A serial 2D collisionless N-body code using a quadtree + 2D gravity.  
**Done in two phases:** (1) strip MPI → serial code; (2) strip SPH + convert 3D→2D.

---

## Prerequisites

- gcc (no MPI compiler needed)
- GSL library
- FFTW3 (for 2D PM force; local install at `~/Libraries/fftw3-install/` works)

---

## Phase 1 — Strip MPI (serial code)

### Strategy

Gadget-2 uses MPI everywhere. For NTask=1, all MPI collective calls reduce to trivial local operations. The approach is:

1. Write a `mpi_stub.h` header that defines all MPI types as ints and replaces all MPI functions with no-ops or memcpy.
2. Replace `#include <mpi.h>` with `#include "mpi_stub.h"` in files with complex MPI usage.
3. For files that use MPI only in collective operations (allreduce, bcast), rewrite those operations as direct copies.
4. Simplify `domain.c` to a trivial single-node top-level tree (no particle exchange).
5. Simplify `gravtree.c` / `potential.c` to a direct serial force loop (no export to other processors).

### New file: `mpi_stub.h`

```c
#ifndef MPI_STUB_H
#define MPI_STUB_H
#include <string.h>
#include <stdlib.h>

typedef int MPI_Status;
typedef int MPI_Comm;
typedef int MPI_Datatype;
typedef int MPI_Op;

#define MPI_COMM_WORLD  0
#define MPI_INT         1
#define MPI_DOUBLE      4
#define MPI_FLOAT       5
#define MPI_BYTE        6
#define MPI_SUM         0
#define MPI_MIN         1
#define MPI_MAX         2

/* inline helpers so allreduce / allgather work correctly for NTask=1 */
static inline int _mpi_allreduce(const void *s, void *r, int c, ...) { memcpy(r,s,c*sizeof(double)); return 0; }
static inline int _mpi_allgather(const void *s, int sc, ...) { /* copies sc ints */ return 0; }

#define MPI_Init(a,b)           0
#define MPI_Finalize()          0
#define MPI_Comm_rank(c,r)      (*(r)=0, 0)
#define MPI_Comm_size(c,s)      (*(s)=1, 0)
#define MPI_Barrier(c)          0
#define MPI_Bcast(b,c,t,r,com)  0
#define MPI_Allreduce(sb,rb,c,t,op,com) (memcpy(rb,sb,(c)*sizeof(double)),0)
#define MPI_Reduce(sb,rb,c,t,op,r,com)  (memcpy(rb,sb,(c)*sizeof(double)),0)
#define MPI_Allgather(sb,sc,st,rb,rc,rt,com) (memcpy(rb,sb,(sc)*sizeof(int)),0)
#define MPI_Gather(sb,sc,st,rb,rc,rt,r,com)  (memcpy(rb,sb,(sc)*sizeof(double)),0)
#define MPI_Send(b,c,t,d,tag,com)   0
#define MPI_Recv(b,c,t,s,tag,com,st) 0
#define MPI_Ssend(b,c,t,d,tag,com)  0
#define MPI_Sendrecv(...)           0
#define MPI_Abort(com,err)          exit(err)
#define MPI_Wtime()                 0.0
#endif
```

### Files rewritten from scratch (MPI logic replaced)

#### `main.c`
- Remove `MPI_Init`, `MPI_Comm_rank`, `MPI_Comm_size`, `MPI_Finalize`.
- Hardcode: `ThisTask = 0; NTask = 1; PTask = 0;`
- Keep the rest of `main()` intact.

#### `system.c`
- Replace `MPI_Wtime()` with `gettimeofday()`:
  ```c
  #include <sys/time.h>
  double second(void) {
  #ifdef WALLCLOCK
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1.0e-6;
  #else
    return ((double)clock()) / CLOCKS_PER_SEC;
  #endif
  }
  ```
- Remove `#include <mpi.h>`.

#### `endrun.c`
- Replace `MPI_Abort(MPI_COMM_WORLD, ierr)` with `exit(ierr)`.
- Replace `MPI_Finalize()` with nothing (just `exit(0)`).

#### `run.c`
Rewrite `find_next_sync_point_and_drift()` replacing:
- `MPI_Allreduce(&min, &min_glob, 1, MPI_INT, MPI_MIN, ...)` → `min_glob = min`
- `MPI_Allreduce(&flag, &Flag_FullStep, 1, MPI_INT, MPI_MIN, ...)` → `Flag_FullStep = flag`
- `MPI_Allgather(&NumForceUpdate, 1, MPI_INT, temp, ...)` → `All.NumForcesSinceLastDomainDecomp += NumForceUpdate`
- `MPI_Bcast(&stopflag, ...)` → remove (already the single value)
- `MPI_Barrier(...)` → remove

#### `global.c`
Remove all `MPI_Reduce(...)` and `MPI_Bcast(...)` calls.  
Replace with: data is already final (single processor), so `SysState.*` are computed directly from the local particle loop. Remove the `sys` temporary struct; write directly to `SysState`.

#### `gravtree.c` — MOST IMPORTANT SIMPLIFICATION
The parallel force export loop (the `while(ntotleft > 0)` block with `MPI_Allgather`, `MPI_Sendrecv`) is replaced by a simple serial loop:
```c
for(i = 0; i < NumPart; i++)
  if(P[i].Ti_endstep == All.Ti_Current)
    {
#ifndef PMGRID
      costtotal += force_treeevaluate(i, 0, &ewaldcount);
#else
      costtotal += force_treeevaluate_shortrange(i, 0);
#endif
    }
```
All `MPI_Gather`, `MPI_Reduce`, `MPI_Allgather` for timing/diagnostic reporting are replaced by computing local values directly.

#### `potential.c`
Same simplification as `gravtree.c`: replace the parallel export loop with a direct serial loop:
```c
for(i = 0; i < NumPart; i++)
  {
    Exportflag[0] = 0;
    force_treeevaluate_potential(i, 0);
  }
```

#### `domain.c` — COMPLETE REWRITE
Gadget-2's domain decomposition is a complex parallel algorithm. For serial:
```c
void domain_Decomposition(void)
{
  /* 1. Check if decomposition is needed */
  if(All.NumForcesSinceLastDomainDecomp <=
     All.TotNumPart * All.TreeDomainUpdateFrequency) return;

  /* 2. Wrap periodic coordinates */
  do_box_wrapping();  /* if PERIODIC */

  /* 3. Find bounding box */
  for all particles: find xmin[j], xmax[j];
  DomainLen = max_extent * 1.001;
  DomainCorner[j] = xmin[j] - 0.0005 * DomainLen;
  DomainCenter[j] = 0.5*(xmin[j]+xmax[j]);
  DomainFac = (1<<BITS_PER_DIMENSION) / DomainLen;

  /* 4. Set up trivial single-node top-level tree */
  NTopnodes = 1; NTopleaves = 1;
  TopNodes[0].Daughter = -1;      /* leaf */
  TopNodes[0].Leaf = 0;
  TopNodes[0].StartKey = 0;
  TopNodes[0].Size = PEANOCELLS;
  TopNodes[0].Count = NumPart;
  DomainNodeIndex[0] = All.MaxPart;  /* root of grav tree */
  DomainTask[0] = 0;
  DomainMyStart = 0; DomainMyLast = 0;

  /* 5. Compute Peano keys and sort */
  Key[i] = peano_hilbert_key((P[i].Pos[0]-DomainCorner[0])*DomainFac,
                              (P[i].Pos[1]-DomainCorner[1])*DomainFac,
                              BITS_PER_DIMENSION);  /* 2D key */
  peano_hilbert_order();  /* sorts particles by key */
}
```
All the other `domain_*` functions become empty stubs.

**Key insight about `DomainNodeIndex[0]`:** This must be pre-set to `All.MaxPart` (the root gravity tree node) BEFORE `force_treebuild_single` is called. The original code sets it inside `force_create_empty_nodes`, but since the single-node top-level tree has `Daughter=-1`, that function exits immediately without setting it.

#### `forcetree.c` — MPI removal
Three functions use MPI; replace with serial equivalents:

`force_exchange_pseudodata()` — was: `MPI_Sendrecv` to exchange DomainMoment.  
Now: just copy local node data into DomainMoment (the only entries are DomainMyStart..DomainMyLast):
```c
void force_exchange_pseudodata(void)
{
  int i, no;
  for(i = DomainMyStart; i <= DomainMyLast; i++) {
    no = DomainNodeIndex[i];
    DomainMoment[i].s[0] = Nodes[no].u.d.s[0];
    DomainMoment[i].s[1] = Nodes[no].u.d.s[1];
    DomainMoment[i].mass  = Nodes[no].u.d.mass;
    // etc.
  }
}
```

`force_update_len()` and `force_update_hmax()` — same pattern: remove `MPI_Sendrecv`, keep only the local update portion.

#### `allocate.c`
Unchanged logic. Just removes SPH comm buffer sizes from diagnostic prints (these still need to be allocated since the struct `sph_particle_data` is still used by the binary layout).

#### `begrun.c`
Remove:
```c
MPI_Bcast(&errorFlag, 1, MPI_INT, 0, MPI_COMM_WORLD);
if(errorFlag) { MPI_Finalize(); exit(0); }
MPI_Bcast(&All, sizeof(struct global_data_all_processes), MPI_BYTE, 0, MPI_COMM_WORLD);
```
Replace with:
```c
if(errorFlag) exit(0);
```

#### `timestep.c`
Remove:
- `MPI_Allreduce(&ti_step, &All.PresentMinStep, ...)` → `All.PresentMinStep = ti_step`
- `MPI_Allreduce(v, v_sum, ...)` → `memcpy(v_sum, v, ...)`
- `MPI_Allgather(count, ...)` → direct copy

#### `init.c`
Remove `MPI_Allreduce(&mass, &masstot, ...)` in `check_omega()` → `masstot = mass`

### Files that just need `#include <mpi.h>` stripped

These files either have no actual MPI calls or their MPI calls are inside branches that never execute for NTask=1:
- `predict.c` — no MPI calls (just include)
- `accel.c` — no MPI calls
- `peano.c` — no MPI calls
- `longrange.c` — no MPI calls (all inside `#ifdef PMGRID`)
- `driftfac.c` — no MPI calls

### Files using `mpi_stub.h`

These files have MPI calls in multi-processor branches that NEVER execute when NTask=1 (because `writeTask == lastTask == ThisTask == 0`). Replace `#include <mpi.h>` with `#include "mpi_stub.h"`:
- `io.c` — `MPI_Send`/`Recv` inside `for(task = writeTask+1; task <= lastTask; task++)` — never executes
- `restart.c` — `MPI_Bcast` inside `if(modus>0 && groupTask==0)` — no-op with stub
- `density.c`, `hydra.c`, `ngb.c` — SPH parallel loops (will be removed from build)
- `gravtree_forcetest.c` — test code
- `forcetree.c` — Ewald init uses `MPI_Bcast` for distributing table computation

### `Makefile` changes
```makefile
CC = gcc               # was: mpicc
EXEC = Gadget2-serial
# Remove all FFTW_LIB references (no PMGRID)
# Remove MPICHLIB
LIBS = $(GSL_LIBS) -lgsl -lgslcblas -lm
```

---

## Phase 2 — Strip SPH

### Files removed from build
Remove from `OBJS` in Makefile:
- `density.o` (density.c)
- `hydra.o` (hydra.c)
- `ngb.o` (ngb.c)

### `init.c` changes
Remove:
```c
ngb_treeallocate(MAX_NGB);
ngb_treebuild();
setup_smoothinglengths();
```
And the entire SPH initialization loop:
```c
for(i = 0; i < N_gas; i++) {  /* REMOVE entirely */
  SphP[i].VelPred[j] = ...;
  SphP[i].HydroAccel[j] = 0;
  ...
}
```
Add: `N_gas = 0;`

### `accel.c` changes
Remove:
```c
if(All.TotN_gas > 0) {
  density();
  force_update_hmax();
  hydro_force();
}
```

### `timestep.c` changes
Remove the Courant condition block (guard with SPH, or just remove since N_gas=0 always):
```c
if(P[p].Type == 0) {      /* REMOVE */
  csnd = sqrt(GAMMA * SphP[p].Pressure / SphP[p].Density);
  dt_courant = ...;
  if(dt_courant < dt) dt = dt_courant;
}                          /* REMOVE */
```
Remove SPH kick from the main loop:
```c
if(P[i].Type == 0) {      /* REMOVE */
  dv[j] += SphP[i].HydroAccel[j] * dt_hydrokick;
  P[i].Vel[j] += SphP[i].HydroAccel[j] * dt_hydrokick;
  SphP[i].VelPred[j] = ...;
  SphP[i].Entropy += ...;
  ...
}                          /* REMOVE */
```

### `predict.c` changes
Remove:
```c
if(P[i].Type == 0) {      /* REMOVE */
  SphP[i].VelPred[j] += ...;
  SphP[i].Density *= exp(-SphP[i].DivVel * dt_drift);
  ...
}                          /* REMOVE */
```

### `global.c` changes
Remove:
```c
if(P[i].Type == 0) entr = SphP[i].Entropy + ...;  /* REMOVE */
if(P[i].Type == 0) {                               /* REMOVE */
  egyspec = entr / ...;
  SysState.EnergyIntComp[0] += P[i].Mass * egyspec;
}                                                  /* REMOVE */
vel[j] += SphP[i].HydroAccel[j] * dt_hydrokick;  /* REMOVE (Type==0 guarded) */
```

### `allvars.h` changes — SPH struct
Keep the `sph_particle_data` struct but minimize it (so `SphP` pointer remains valid):
```c
extern struct sph_particle_data {
  FLOAT Entropy, Density, Hsml, Left, Right, NumNgb, Pressure, DtEntropy;
  FLOAT HydroAccel[2], VelPred[2], DivVel, CurlVel, Rot[2];
  FLOAT DhsmlDensityFactor, MaxSignalVel;
} *SphP, *DomainSphBuf;
```

### `restart.c` changes
Remove: `ngb_treeallocate(MAX_NGB);`

---

## Phase 3 — 2D Conversion

### Core physics change

**3D gravity:** `F/M = -G·m·r̂/r²`, potential `Φ = -G·m/r`  
**2D gravity:** `F/M = -G·m·r̂/r`, potential `Φ = G·m·ln(r)`

With Plummer softening (length `h`):  
**3D softened:** `F_factor = m/(r²+h²)^(3/2)`, so `a_vec = -G·m·r_vec/(r²+h²)^(3/2)`  
**2D softened:** `F_factor = m/(r²+h²)`, so `a_vec = -G·m·r_vec/(r²+h²)`

Potential:  
**2D softened:** `Φ = G·m/2·ln(r²+h²)`

### `allvars.h` — structural changes

```
PEANOCELLS: (1<<(3*18)) → (1<<(2*18))   /* 2D Morton curve */

struct particle_data:
  FLOAT Pos[3]       → Pos[2]
  FLOAT Vel[3]       → Vel[2]
  FLOAT GravAccel[3] → GravAccel[2]
  FLOAT GravPM[3]    → GravPM[2]
  FLOAT GravAccelDirect[3] → GravAccelDirect[2]

struct NODE:
  FLOAT center[3]    → center[2]
  int suns[8]        → suns[4]      /* octree → quadtree */
  FLOAT s[3]         → s[2]         /* 2D centre-of-mass */

struct extNODE:
  FLOAT vs[3]        → vs[2]

struct DomainNODE:
  FLOAT s[3]         → s[2]
  FLOAT vs[3]        → vs[2]

DomainCorner[3]      → DomainCorner[2]
DomainCenter[3]      → DomainCenter[2]

All.Corner[2][3]     → Corner[2][2]    /* PM grid corners */
All.UpperCorner[2][3]→ UpperCorner[2][2]
All.Xmintot[2][3]   → Xmintot[2][2]
All.Xmaxtot[2][3]   → Xmaxtot[2][2]

struct gravdata_in:
  FLOAT Pos[3]       → Pos[2]
  FLOAT Acc[3]       → Acc[2]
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

/* Old: */ void force_create_empty_nodes(int no, int topnode, int bits, int x, int y, int z, ...);
/* New: */ void force_create_empty_nodes(int no, int topnode, int bits, int x, int y, ...);
```

### `peano.c` — complete rewrite

Replace 3D Peano-Hilbert key with 2D Morton (Z-order) key:
```c
peanokey peano_hilbert_key(int x, int y, int bits)
{
  int i, mask;
  peanokey key = 0;
  for(i = bits-1, mask = 1<<i; i >= 0; i--, mask >>= 1) {
    key <<= 2;
    if(x & mask) key |= 1;
    if(y & mask) key |= 2;
  }
  return key;
}
```
The key interleaves bits of x and y: even bits = x bits, odd bits = y bits.

`peano_hilbert_order()` is simplified: since all particles are collisionless (no gas), sort all NumPart particles (no special gas-first block). Remove `reorder_gas()` (empty stub).

### `domain.c` changes

DomainCorner/Center loops: `j < 3` → `j < 2`

Peano key computation:
```c
/* Old: */
Key[i] = peano_hilbert_key((P[i].Pos[0]-DomainCorner[0])*DomainFac,
                            (P[i].Pos[1]-DomainCorner[1])*DomainFac,
                            (P[i].Pos[2]-DomainCorner[2])*DomainFac,
                            BITS_PER_DIMENSION);
/* New: */
Key[i] = peano_hilbert_key(
  (int)((P[i].Pos[0]-DomainCorner[0])*DomainFac),
  (int)((P[i].Pos[1]-DomainCorner[1])*DomainFac),
  BITS_PER_DIMENSION);
```

DomainMoment initialization: remove `s[2]` and `vs[2]` entries.

### `forcetree.c` — most changes

#### `force_treebuild_single()`

Root node initialization:
```c
/* Old: */ for(j=0;j<3;j++) nfreep->center[j] = DomainCenter[j];
/* New: */ for(j=0;j<2;j++) nfreep->center[j] = DomainCenter[j];

/* Old: */ for(j=0;j<8;j++) nfreep->u.suns[j] = -1;
/* New: */ for(j=0;j<4;j++) nfreep->u.suns[j] = -1;
```

Call to `force_create_empty_nodes`:
```c
/* Old: */ force_create_empty_nodes(All.MaxPart, 0, 1, 0, 0, 0, &numnodes, &nfree);
/* New: */ force_create_empty_nodes(All.MaxPart, 0, 1, 0, 0,    &numnodes, &nfree);
```

Top-level tree walk:
```c
/* Old: */ no = TopNodes[no].Daughter + (key-TopNodes[no].StartKey)/(TopNodes[no].Size/8);
/* New: */ no = TopNodes[no].Daughter + (key-TopNodes[no].StartKey)/(TopNodes[no].Size/4);
```

2D key computation in particle insertion:
```c
/* Old: */
key = peano_hilbert_key((P[i].Pos[0]-DomainCorner[0])*DomainFac,
                        (P[i].Pos[1]-DomainCorner[1])*DomainFac,
                        (P[i].Pos[2]-DomainCorner[2])*DomainFac, BITS_PER_DIMENSION);
/* New: */
key = peano_hilbert_key(
  (int)((P[i].Pos[0]-DomainCorner[0])*DomainFac),
  (int)((P[i].Pos[1]-DomainCorner[1])*DomainFac),
  BITS_PER_DIMENSION);
```

Subnode selection (particle insertion into quadtree):
```c
/* Old: */
subnode = 0;
if(P[i].Pos[0] > Nodes[th].center[0]) subnode += 1;
if(P[i].Pos[1] > Nodes[th].center[1]) subnode += 2;
if(P[i].Pos[2] > Nodes[th].center[2]) subnode += 4;  /* REMOVE */

/* New: */
subnode = 0;
if(P[i].Pos[0] > Nodes[th].center[0]) subnode += 1;
if(P[i].Pos[1] > Nodes[th].center[1]) subnode += 2;
```

New node center (node splitting):
```c
/* Remove: */
if(subnode & 4) nfreep->center[2] = Nodes[parent].center[2] + lenhalf;
else            nfreep->center[2] = Nodes[parent].center[2] - lenhalf;

/* Change: */
nfreep->u.suns[0]=nfreep->u.suns[1]=nfreep->u.suns[2]=nfreep->u.suns[3]=-1;
/* (was 8 entries: suns[4..7]=-1 removed) */
```

Randomized tie-breaking:
```c
/* Old: */ subnode = (int)(8.0 * get_random_number(...)); if(subnode >= 8) subnode = 7;
/* New: */ subnode = (int)(4.0 * get_random_number(...)); if(subnode >= 4) subnode = 3;
```

#### `force_create_empty_nodes()`

Signature change (remove `z` parameter):
```c
/* Old: */ void force_create_empty_nodes(int no, int topnode, int bits, int x, int y, int z, int *nc, int *nf)
/* New: */ void force_create_empty_nodes(int no, int topnode, int bits, int x, int y,          int *nc, int *nf)
```

Loop change (8 octants → 4 quadrants):
```c
/* Old: */
for(i=0;i<2;i++) for(j=0;j<2;j++) for(k=0;k<2;k++) {
  sub = 7 & peano_hilbert_key((x<<1)+i, (y<<1)+j, (z<<1)+k, bits);
  count = i + 2*j + 4*k;
  Nodes[no].u.suns[count] = *nextfree;
  Nodes[*nextfree].center[2] = Nodes[no].center[2] + (2*k-1)*0.25*Nodes[no].len;
  for(n=0;n<8;n++) Nodes[*nextfree].u.suns[n] = -1;
  force_create_empty_nodes(*nextfree-1, ..., bits+1, 2*x+i, 2*y+j, 2*z+k, nc, nf);
}

/* New: */
for(i=0;i<2;i++) for(j=0;j<2;j++) {
  sub = 3 & peano_hilbert_key((x<<1)+i, (y<<1)+j, bits);
  count = i + 2*j;
  Nodes[no].u.suns[count] = *nextfree;
  /* no center[2] */
  for(n=0;n<4;n++) Nodes[*nextfree].u.suns[n] = -1;
  force_create_empty_nodes(*nextfree-1, ..., bits+1, 2*x+i, 2*y+j, nc, nf);
}
```

#### `force_insert_pseudo_particles()` and `force_treeupdate_pseudos()`

Remove z from subnode computation:
```c
/* Old: */ if(DomainMoment[i].s[2] > Nodes[th].center[2]) subnode += 4;
/* New: */ (line removed)
```

Change loop bounds: `k < 3` → `k < 2`, array sizes `sold[3]` → `sold[2]`.

#### `force_update_node_recursive()`

Local accumulator arrays:
```c
/* Old: */ double s[3], vs[3], mass;
/* New: */ double s[2], vs[2], mass;
```

Loop: `for(j=0;j<8;j++) suns[j]` → `for(j=0;j<4;j++) suns[j]`  
Sibling loop: `for(jj=j+1;jj<8;jj++)` → `for(jj=j+1;jj<4;jj++)`

Remove z accumulation lines:
```c
/* Remove: */
s[2] = 0;  vs[2] = 0;
s[2] += Nodes[p].u.d.mass * Nodes[p].u.d.s[2];
vs[2] += Nodes[p].u.d.mass * Extnodes[p].vs[2];
s[2] += pa->Mass * pa->Pos[2];
vs[2] += pa->Mass * pa->Vel[2];
s[2] /= mass;  vs[2] /= mass;
s[2] = Nodes[no].center[2];
Nodes[no].u.d.s[2] = s[2];
Extnodes[no].vs[2] = vs[2];
```

#### `force_treeevaluate()` — 2D force kernel

Declaration changes:
```c
/* Old: */ double r2, dx, dy, dz, mass, r, fac, u, h, h_inv, h3_inv;
           double acc_x, acc_y, acc_z, pos_x, pos_y, pos_z, aold;
/* New: */ double r2, dx, dy, mass, fac, h, h2;
           double acc_x, acc_y, pos_x, pos_y, aold;
```

Remove z reads:
```c
/* Remove: */ pos_z = P[target].Pos[2];
              dz = P[no].Pos[2] - pos_z;
              dz = nop->u.d.s[2] - pos_z;
              dz = NEAREST(dz);
```

r² in 2D:
```c
/* Old: */ r2 = dx*dx + dy*dy + dz*dz;
/* New: */ r2 = dx*dx + dy*dy;
```

Opening criterion (relative): remove the innermost z check:
```c
/* Remove: */
if(fabs(nop->center[2] - pos_z) < 0.60 * nop->len) {
  no = nop->u.d.nextnode; continue;
}
```

**2D force kernel** (replaces the 3D Plummer kernel):
```c
/* Old (3D Plummer): */
if(r >= h)
  fac = mass / (r2 * r);
else {
  u = r * h_inv;
  if(u < 0.5) fac = mass * h3_inv * (10.666... + u*u*(32.0*u - 38.4));
  else fac = mass * h3_inv * (21.333... - 48.0*u + ...);
}

/* New (2D Plummer-softened): */
#ifdef UNEQUALSOFTENINGS
h2 = h * h;
#endif
fac = mass / (r2 + h2);
/* This gives: a_vec = -G * fac * r_vec = -G*m*r_vec/(r^2+h^2)
 * Unsoftened limit (r>>h): F ~ G*m/r (2D gravity)
 * Softened limit (r<<h):   F ~ G*m*r/h^2 (finite at origin)  */
```

Remove: `acc_z += dz * fac;`  
Remove from storage: `P[target].GravAccel[2] = acc_z;`  
Remove Ewald correction call (replace with `(void)ewaldcountsum;`).

#### `force_treeevaluate_potential()` — 2D potential kernel

Declaration changes: same as force_treeevaluate.

**2D potential kernel** (replaces 3D):
```c
/* Old (3D): */
if(r >= h) pot -= mass / r;
else { u=r*h_inv; ... pot += mass*h_inv*wp; }

/* New (2D): */
#ifdef UNEQUALSOFTENINGS
h2 = h * h;
#endif
pot += 0.5 * mass * log(r2 + h2);
/* Corresponds to phi = G*m/2 * ln(r^2+h^2)
 * Unsoftened limit: phi → G*m*ln(r) (2D log potential)
 * Note: sign convention matches Gadget: G multiplied at end */
```

#### Ewald functions — stubs

Replace the entire Ewald section (lines after `force_treeevaluate_potential_shortrange`) with:

```c
int force_treeevaluate_ewald_correction(int target, int mode,
    double pos_x, double pos_y, double pos_z, double aold)
{
  (void)target; (void)mode; (void)pos_x; (void)pos_y; (void)pos_z; (void)aold;
  return 0;  /* 2D Ewald not implemented; NEAREST() handles nearest image */
}

#ifdef PERIODIC
void ewald_init(void)
{
  printf("2D mode: Ewald tables not computed. Periodic force uses nearest-image only.\n");
}
void ewald_corr(double dx, double dy, double dz, double *fper)
{ (void)dx;(void)dy;(void)dz; fper[0]=fper[1]=fper[2]=0; }
double ewald_pot_corr(double dx, double dy, double dz)
{ (void)dx;(void)dy;(void)dz; return 0; }
double ewald_psi(double x[3])   { (void)x; return 0; }
void ewald_force(int i, int j, int k, double x[3], double force[3])
{ (void)i;(void)j;(void)k;(void)x; force[0]=force[1]=force[2]=0; }
#endif
```

**Important:** The `#ifdef PERIODIC ... #endif` that wraps the original Ewald code must be removed before these stubs, or they won't compile. The original code had the Ewald functions inside `#ifdef PERIODIC` — the stub includes its own `#ifdef PERIODIC` wrapper.

#### `force_update_node_len_local()` — update distance check

```c
/* Old: */ for(k=0, distmax=0; k<3; k++)
/* New: */ for(k=0, distmax=0; k<2; k++)
```

### `predict.c` — 2D drift

```c
/* Old: */ for(j=0;j<3;j++) P[i].Pos[j] += P[i].Vel[j] * dt_drift;
/* New: */ for(j=0;j<2;j++) P[i].Pos[j] += P[i].Vel[j] * dt_drift;
```

Tree node CoM drift:
```c
/* Old: */ for(j=0;j<3;j++) Nodes[...].u.d.s[j] += Extnodes[...].vs[j] * dt_drift;
/* New: */ for(j=0;j<2;j++) Nodes[...].u.d.s[j] += Extnodes[...].vs[j] * dt_drift;
```

`do_box_wrapping()`: loop `j<3` → `j<2`, remove LONG_Z handling.

### `timestep.c` — 2D acceleration magnitude

`get_timestep()`:
```c
/* Old: */ double ax, ay, az, ac, csnd;
           az = fac1 * P[p].GravAccel[2];
           ac = sqrt(ax*ax + ay*ay + az*az);
/* New: */ double ax, ay, ac;
           /* az removed */
           ac = sqrt(ax*ax + ay*ay);
```

Velocity RMS in `find_dt_displacement_constraint()`:
```c
/* Old: */ v[t] += Vel[0]*Vel[0] + Vel[1]*Vel[1] + Vel[2]*Vel[2];
/* New: */ v[t] += Vel[0]*Vel[0] + Vel[1]*Vel[1];
```

Kick loops: `j<3` → `j<2` everywhere.

MAKEGLASS displacement:
```c
/* Old: */ disp = sqrt(GravAccel[0]^2 + GravAccel[1]^2 + GravAccel[2]^2);
/* New: */ disp = sqrt(GravAccel[0]^2 + GravAccel[1]^2);
```

### `gravtree.c` — 2D

Variable declarations:
```c
/* Old: */ double ax, ay, az;
           az = P[i].GravAccel[2]; /* +GravPM[2]/All.G */
           P[i].OldAcc = sqrt(ax*ax + ay*ay + az*az);
/* New: */ double ax, ay;
           P[i].OldAcc = sqrt(ax*ax + ay*ay);
```

All `j<3` loops → `j<2`.

### `init.c` — 2D

```c
/* Velocity rescaling: */
/* Old: */ for(j=0;j<3;j++) P[i].Vel[j] *= sqrt(All.Time)*All.Time;
/* New: */ for(j=0;j<2;j++) P[i].Vel[j] *= sqrt(All.Time)*All.Time;

/* Zero accelerations: */
/* Old: */ for(j=0;j<3;j++) P[i].GravAccel[j] = 0;
/* New: */ for(j=0;j<2;j++) P[i].GravAccel[j] = 0;

/* check_omega() — 2D uses area instead of volume: */
/* Old: */ omega = mass / (BoxSize^3) / (3*H^2/(8*pi*G))
/* New: */ omega = mass / (BoxSize^2) / (3*H^2/(8*pi*G))
/* NOTE: the 3D formula is dimensionally wrong for 2D cosmology; this is
   an approximate check only. */
```

Remove `ngb_treeallocate`, `ngb_treebuild`, `setup_smoothinglengths` calls.

### `global.c` — 2D

```c
/* Kinetic energy: */
/* Old: */ 0.5*m*(vel[0]^2 + vel[1]^2 + vel[2]^2)/a2
/* New: */ 0.5*m*(vel[0]^2 + vel[1]^2)/a2

/* Angular momentum: 2D is a scalar (L_z): */
/* Old: */ AngMom[0] = m*(Pos[1]*vel[2] - Pos[2]*vel[1])  /* REMOVE */
           AngMom[1] = m*(Pos[2]*vel[0] - Pos[0]*vel[2])  /* REMOVE */
           AngMom[2] = m*(Pos[0]*vel[1] - Pos[1]*vel[0])  /* KEEP */
/* New: */ AngMom[2] = m*(Pos[0]*vel[1] - Pos[1]*vel[0])  /* only this */

/* Momentum loops: j<3 → j<2 */
/* CenterOfMass loops: j<3 → j<2 */
/* vel array: vel[3] → vel[2] */
```

Remove all SPH energy terms.

### `potential.c` — 2D

```c
/* Cosmological corrections: */
/* Old: */ for(k=0, r2=0; k<3; k++) r2 += P[i].Pos[k]*P[i].Pos[k];
/* New: */ for(k=0, r2=0; k<2; k++) r2 += P[i].Pos[k]*P[i].Pos[k];

/* Loop over GravAccel[j] multiply by G: j<3 → j<2 */
```

Self-potential removal:
```c
/* Old: */ P[i].Potential += P[i].Mass / All.SofteningTable[P[i].Type];
/* New: */ (unchanged — the formula is independent of dimension)
```

**Note:** The cosmological background correction (`-0.5*Omega0*H²*r²`) should be modified for 2D cosmology, but in practice this is left as-is for the first implementation (it adds a small correction term).

### `io.c` — 2D snapshot format

`get_bytes_per_blockelement()`:
```c
/* Old: */ case IO_POS: case IO_VEL: case IO_ACCEL: bytes = 3*sizeof(float); break;
/* New: */ case IO_POS: case IO_VEL: case IO_ACCEL: bytes = 2*sizeof(float); break;
```

`get_values_per_blockelement()`:
```c
/* Old: */ case IO_POS: case IO_VEL: case IO_ACCEL: values = 3; break;
/* New: */ case IO_POS: case IO_VEL: case IO_ACCEL: values = 2; break;
```

`fill_write_buffer()`:
```c
/* POS block: */
/* Old: */ for(k=0;k<3;k++) fp[k]=P[pindex].Pos[k]; fp+=3;
/* New: */ for(k=0;k<2;k++) fp[k]=P[pindex].Pos[k]; fp+=2;

/* VEL block: */
/* Old: */ for(k=0;k<3;k++) fp[k]=P[pindex].Vel[k]+GravAccel[k]*dt; fp+=3;
/* New: */ for(k=0;k<2;k++) fp[k]=P[pindex].Vel[k]+GravAccel[k]*dt; fp+=2;
/* Also remove: fp[k] += SphP[pindex].HydroAccel[k]*dt_hydrokick; */

/* ACCEL block: */
/* Old: */ for(k=0;k<3;k++) fp[k]=fac1*P[pindex].GravAccel[k]; fp+=3;
/* New: */ for(k=0;k<2;k++) fp[k]=fac1*P[pindex].GravAccel[k]; fp+=2;
```

### `read_ic.c` — 2D snapshot reading

`empty_read_buffer()`:
```c
/* POS: */
/* Old: */ for(n=0;n<pc;n++) for(k=0;k<3;k++) P[offset+n].Pos[k] = *fp++;
/* New: */ for(n=0;n<pc;n++) for(k=0;k<2;k++) P[offset+n].Pos[k] = *fp++;

/* VEL: */
/* Old: */ for(n=0;n<pc;n++) for(k=0;k<3;k++) P[offset+n].Vel[k] = *fp++;
/* New: */ for(n=0;n<pc;n++) for(k=0;k<2;k++) P[offset+n].Vel[k] = *fp++;
```

### `restart.c` — 2D arrays

```c
/* Old: */ byten(DomainCorner, 3*sizeof(double), modus);
           byten(DomainCenter, 3*sizeof(double), modus);
/* New: */ byten(DomainCorner, 2*sizeof(double), modus);
           byten(DomainCenter, 2*sizeof(double), modus);
```

Remove `ngb_treeallocate(MAX_NGB)` call.

### `Makefile` — 2D

```makefile
#----------------------------------------------------------------------
# Gadget-2 2D serial N-body — compile-time options
#----------------------------------------------------------------------
OPT += -DPERIODIC
OPT += -DUNEQUALSOFTENINGS
OPT += -DPEANOHILBERT
OPT += -DWALLCLOCK
OPT += -DSYNCHRONIZATION
OPT += -DPMGRID=256       # 2D TreePM: PM grid 256×256

CC = gcc
OPTIMIZE = -O2 -Wall -g
EXEC = Gadget2-2d

FFTW_INCL = -I$(HOME)/Libraries/fftw3-install/include
FFTW_LIBS = -L$(HOME)/Libraries/fftw3-install/lib -lfftw3

# SPH files removed; PM files kept and enabled via -DPMGRID:
OBJS = main.o run.o predict.o begrun.o endrun.o global.o \
       timestep.o init.o restart.o io.o \
       accel.o read_ic.o \
       system.o allocate.o \
       gravtree.o driftfac.o \
       domain.o allvars.o potential.o \
       forcetree.o peano.o gravtree_forcetest.o \
       pm_periodic.o pm_nonperiodic.o longrange.o

CFLAGS = $(OPTIONS) $(GSL_INCL) $(FFTW_INCL)
LIBS   = -lgsl -lgslcblas $(FFTW_LIBS) -lm
```

---

## Phase 4 — 2D TreePM Implementation

The pure-quadtree code is correct but slow for large N. The 3D Gadget-2 had a PM stage
for long-range forces using FFTW with MPI; that needed a complete 2D rewrite. This phase
adds the `PMGRID` option back, giving a **2D TreePM** code.

### Physics of the 2D force split

This code uses the **4πG convention** (3D Poisson equation applied in the 2D domain):

```
∇²Φ = 4πGΣ    (3D Poisson in 2D domain — matches Ray 2004 and jhidding/nbody2d)
Φ̂(k) = −4πG Σ̂(k) / k²_phys
```

The mathematically correct 2D Poisson would use `2πG`, but that gives a coupling constant
half as strong, causing the large-scale growth rate to be too slow for visible structure at
σ_8=10 in a ΛCDM box (2D linear growth is scale-dependent: D ∝ k at large scales).

The PM handles the long-range part and the tree handles the short-range part, split by a
Gaussian:

```
smth(k) = exp(−k² asmth²)

PM long-range:    F_PM   = 2G m/r × exp(−r²/4asmth²)       [from IFFT]
Tree short-range: F_tree = 2G m/r × (1 − exp(−r²/4asmth²)) [tabulated]
```

Both pieces use `2G m/r` (the 4πG-convention 2D force law), so they add to the full
force `2Gm/r`. The splitting function `1 − exp(−u²)` is simpler than the 3D `erfc`.

### `pm_periodic.c` — complete 2D rewrite

The original 3D MPI/FFTW2 code was discarded. The 2D version uses **serial FFTW3** with
real-to-complex (r2c) transforms on a 2D grid:

```c
#define PMGRID2 (PMGRID / 2 + 1)

static double       *rhogrid;   /* PMGRID×PMGRID  real density / force grid */
static fftw_complex *fftgrid;   /* PMGRID×PMGRID2 complex (density_k, Φ_k) */
static fftw_complex *fftwork;   /* PMGRID×PMGRID2 scratch (Fx_k or Fy_k)   */
```

**Initialization (`pm_init_periodic`):**
```c
All.Asmth[0] = ASMTH * All.BoxSize / PMGRID;  /* smoothing length in Mpc */
All.Rcut[0]  = RCUT  * All.Asmth[0];          /* tree cutoff radius      */
fft_forward_plan  = fftw_plan_dft_r2c_2d(PMGRID, PMGRID, rhogrid, fftgrid, FFTW_ESTIMATE);
fft_backward_plan = fftw_plan_dft_c2r_2d(PMGRID, PMGRID, fftwork, rhogrid, FFTW_ESTIMATE);
```

**Main PM force (`pmforce_periodic`):**
1. **CIC assign**: particle masses → `rhogrid` (bilinear interpolation, periodic)
2. **Forward FFT**: `rhogrid` → `fftgrid` (density in k-space)
3. **Apply Green's function** (4πG convention — 3D Poisson in 2D domain):
   ```c
   /* 4πG coupling: green = G PMGRID² smth / (π k²)
    * Uses 3D Poisson prefactor (4πG) in 2D domain for stronger structure growth.
    * Note: PMGRID² is the FFT normalization factor, NOT BoxSize² — see Bug 3 */
   green = All.G * (double)(PMGRID * PMGRID) * smth / (M_PI * k2);
   fftgrid[ip][0] *= -green;
   fftgrid[ip][1] *= -green;
   ```
4. **For each force component** d ∈ {x, y}:
   ```c
   /* F_d = -i k_d Φ̂ → complex multiply, then IFFT */
   fftwork[ip][0] =  kd * fftgrid[ip][1];    /* Re(-i kd Φ̂) = kd Im(Φ̂)  */
   fftwork[ip][1] = -kd * fftgrid[ip][0];    /* Im(-i kd Φ̂) = -kd Re(Φ̂) */
   fftw_execute(fft_backward_plan);
   cic_readout(d, readout_fac);               /* CIC interp → GravPM[d]   */
   ```
   where `readout_fac = (2π/BoxSize) / PMGRID²`.

The `force_treefree()` is called at the start of `pmforce_periodic` and
`force_treeallocate()` is called at the end, mirroring the 3D code's pattern.

### `longrange.c` — fix 2D GravPM loops

The original `long_range_force()` zeroed all 3 components of `GravPM` and applied
background force corrections with `j < 3` loops. Changed to 2 components:

```c
/* Old: */
for(i = 0; i < NumPart; i++)
  P[i].GravPM[0] = P[i].GravPM[1] = P[i].GravPM[2] = 0;
for(j = 0; j < 3; j++) P[i].GravPM[j] += fac * P[i].Pos[j];

/* New: */
for(i = 0; i < NumPart; i++)
  P[i].GravPM[0] = P[i].GravPM[1] = 0;
for(j = 0; j < 2; j++) P[i].GravPM[j] += fac * P[i].Pos[j];
```

### `force_treeevaluate_shortrange()` — 2D adaptation

The shortrange tree walker is almost identical to `force_treeevaluate()` but restricted to
the tree cutoff radius `Rcut`. 2D changes required:

**Remove all z variables:**
```c
/* Old: */ double r2, dx, dy, dz, mass, fac, h, h2;
           double acc_x, acc_y, acc_z, pos_x, pos_y, pos_z, aold;
           pos_z = P[target].Pos[2];
           dz = P[no].Pos[2] - pos_z;
           dz = NEAREST(dz);
           r2 = dx*dx + dy*dy + dz*dz;
           acc_z += dz * fac;
           P[target].GravAccel[2] = acc_z;

/* New: */ double r2, dx, dy, mass, fac, h, h2;
           double acc_x, acc_y, pos_x, pos_y, aold;
           /* no pos_z, dz, acc_z */
           r2 = dx*dx + dy*dy;
           /* acc_z line removed */
           /* GravAccel[2] line removed */
```

**2D Plummer-softened short-range kernel (4πG convention):**
```c
/* Old (3D, piecewise erfc split): */
if(r >= h)
  fac = mass / (r2 * r);       /* G m/r² — 3D */
else
  fac = ...polynomial...;
/* then multiply by shortrange_table (erfc-based) */

/* New (2D, 4πG coupling): */
h2 = h * h;
fac = 2.0 * mass / (r2 + h2);  /* 2Gm/(r²+h²) → 2Gm/r for r≫h → 4πG coupling */
fac *= shortrange_table[tabindex];   /* tabindex = (int)(0.5/asmth × NTAB/3 × r) */
```

**Opening criterion — remove z check:**
```c
/* Old: */
if(fabs(NEAREST(nop->center[0] - pos_x)) < 0.60 * nop->len)
  if(fabs(NEAREST(nop->center[1] - pos_y)) < 0.60 * nop->len)
    if(fabs(NEAREST(nop->center[2] - pos_z)) < 0.60 * nop->len)
      { no = nextnode; continue; }

/* New: */
if(fabs(NEAREST(nop->center[0] - pos_x)) < 0.60 * nop->len)
  if(fabs(NEAREST(nop->center[1] - pos_y)) < 0.60 * nop->len)
    { no = nextnode; continue; }
```

### Shortrange table — 2D formula

In `force_treeallocate()`, the shortrange suppression table is initialized differently:

```c
/* Old (3D): complementary error function */
u = 3.0 / NTAB * (i + 0.5);
shortrange_table[i] = erfc(u) + 2.0 * u / sqrt(M_PI) * exp(-u * u);

/* New (2D): Gaussian-split complementary factor */
u = 3.0 / NTAB * (i + 0.5);
shortrange_table[i] = 1.0 - exp(-u * u);
/* Rationale: PM computes F × exp(-u²); tree must compute F × (1-exp(-u²)).
 * Together they reproduce the full 2D force F = G m/r. */
```

---

## IC File Format

The 2D binary snapshot is Gadget-2 format 1 with:
- `POS` block: N × 2 floats (x, y)
- `VEL` block: N × 2 floats (vx, vy)
- `ID` block: N × int
- Optional `MASS` block

The header is **unchanged** — still 256 bytes with 6 particle types. Only type 1 (dark matter) particles should be used in 2D collisionless mode.

**Python IC reading example:**
```python
import numpy as np

def read_gadget2_2d(fname):
    with open(fname, 'rb') as f:
        # skip header block
        f.read(4); header = np.frombuffer(f.read(256), dtype='i4,f8,f8,...'); f.read(4)
        # POS block
        f.read(4)  # block size
        npart = header['npart'][0]...  # sum
        pos = np.frombuffer(f.read(npart*2*4), dtype='f4').reshape(-1, 2)
        f.read(4)
        # VEL block
        f.read(4)
        vel = np.frombuffer(f.read(npart*2*4), dtype='f4').reshape(-1, 2)
        f.read(4)
    return pos, vel
```

---

## Post-Conversion Bug Fixes

These bugs were discovered during test runs and fixed after the initial conversion.

### Bug 1 — `forcetree.c`: quadtree sibling pointer self-loop (infinite loop)

**File:** `forcetree.c`, function `force_update_node_recursive()`

**Symptom:** The simulation hung at "Start force computation..." at 100% CPU indefinitely.

**Cause:** In the octree, the sibling-finding loop was `for(jj = j+1; jj < 4; jj++)` (correct for quadtree)
but the subsequent check was still `if(jj < 8)` (left over from the octree's 8 children). When `j=3`
(the last child of a fully-populated node), the inner `for` loop starts at `jj=4` and exits immediately
without executing, but `pp` retains its value from the `j=2` iteration (which had found `suns[3]`).
Since `jj=4 < 8` is true, `nextsib = pp = suns[3]`, setting the last child's sibling pointer to itself.
The tree walk then loops forever on any node whose last child slot is occupied.

**Fix:**
```c
/* forcetree.c, force_update_node_recursive() */
/* Old: */ if(jj < 8)   /* yes, we do */
/* New: */ if(jj < 4)   /* yes, we do */
```

---

### Bug 2 — `driftfac.c`: wrong gravkick integrand for 2D force law

**File:** `driftfac.c`, function `gravkick_integ()`

**Symptom:** By z=19 (a=0.05), density contrast was ~22% (should be ~1-2% in the linear regime). Velocity
grew 10× faster than expected from linear theory between the IC time and the first snapshot.

**Cause:** In Gadget-2 the canonical momentum is p = a²ẋ_c, and dp/dt = a × F_phys. The gravkick
integrand ∫da/(H·a²) is the correct time integral for **3D gravity** where F_phys ∝ 1/r²:

    F_phys_3D = G·m/r_phys² = G·m/(a²·r_c²)  →  dp/dt = G·m/(a·r_c²)
    kick: Δp = (G·m/r_c²) × ∫dt/a = (G·m/r_c²) × ∫da/(H·a²)   ✓

For **2D gravity** the force law is F_phys ∝ 1/r, so:

    F_phys_2D = G·m/r_phys = G·m/(a·r_c)      →  dp/dt = G·m/r_c
    kick: Δp = (G·m/r_c)   × ∫dt   = (G·m/r_c)   × ∫da/(H·a)   ← different!

The 3D integrand 1/(H·a²) over-drives the 2D force by a factor of ~1/a ≈ 50 at z=49.

**Fix:**
```c
/* driftfac.c, gravkick_integ() */
/* Old: */ return 1 / (h * a * a);
/* New: */ return 1 / (h * a);   /* 2D: F∝1/r → dp/dt=F_comoving → dt_kick=∫da/(H·a) */
```

Note: the **drift** integrand `1/(h·a·a·a)` is **unchanged** — it is purely kinematic (relates p to ẋ_c)
and is the same for any force law.

---

### Bug 3 — `pm_periodic.c`: Green's function used `BoxSize²` instead of `PMGRID²`

**File:** `pm_periodic.c`, function `pmforce_periodic()`

**Symptom:** PM forces were ~6.5× too weak (for BoxSize=100, PMGRID=256:
`BoxSize²/PMGRID² = 10000/65536 ≈ 0.15`). Particles barely moved under the PM, the
tree carried all the force, and the long/short split was broken.

**Cause:** The 2D Green's function normalization was written as:

```c
green = All.G * All.BoxSize * All.BoxSize * smth / (2.0 * M_PI * k2);  /* WRONG */
```

The correct normalization factor is `PMGRID²` (the FFTW un-normalization), **not**
`BoxSize²`:

```c
green = All.G * (double)(PMGRID * PMGRID) * smth / (M_PI * k2);  /* CORRECT (4πG) */
```

**Derivation:** The discrete Poisson equation (4πG convention) in grid units:
- `Φ̂_k = −G N² M̂_k / (π k_grid²)` where N² = PMGRID² is the FFT normalization factor.
- `BoxSize` enters only in the readout factor `(2π/BoxSize)/N²` that converts grid units to physical force.
- The original bug used `BoxSize²` in place of `PMGRID²` in the numerator, giving forces
  too weak by a factor `BoxSize²/PMGRID² = 10000/65536 ≈ 0.15`.

---

### Bug 4 — `forcetree.c`: "inside the cell" check missing `NEAREST()` wrapping

**File:** `forcetree.c`, `force_treeevaluate_shortrange()` (and `force_treeevaluate()`)

**Symptom:** Periodic boundary particles in the outermost shells felt spurious forces,
producing a faint 4×4 block-like artifact in the particle distribution at early times.

**Cause:** The relative opening criterion includes a check for whether the target particle
is inside the node, to avoid underestimating the force from closely-subtended nodes:

```c
/* Old — missing NEAREST: */
if(fabs(nop->center[0] - pos_x) < 0.60 * nop->len)
  if(fabs(nop->center[1] - pos_y) < 0.60 * nop->len)
    { no = nextnode; continue; }
```

Near the periodic boundary, `center[0] − pos_x` can be close to ±BoxSize instead of
near zero, so `fabs(...)` was large and the check never triggered. Nodes that should
have been opened were treated as point masses.

**Fix:**
```c
/* New — with NEAREST: */
if(fabs(NEAREST(nop->center[0] - pos_x)) < 0.60 * nop->len)
  if(fabs(NEAREST(nop->center[1] - pos_y)) < 0.60 * nop->len)
    { no = nextnode; continue; }
```

This bug was present in both `force_treeevaluate()` (non-PM) and
`force_treeevaluate_shortrange()` (TreePM short-range walker).

---

---

### Bug 5 — Coupling constant too weak: `2πG` → `4πG`

**Files:** `pm_periodic.c` (Green's function), `forcetree.c` (all three kernel sites)

**Symptom:** Even at σ_8=10, the z=0 snapshot showed only faint diffuse filaments and
no compact halos. Density contrast was low across all scales.

**Cause:** The mathematically correct 2D Poisson equation is `∇²Φ = 2πGΣ`, giving
Green's function `−2πG/k²`. This is half the 3D cosmological coupling `(3/2)Ω_m H₀²`.
In 2D, the linear growth rate is scale-dependent (`D ∝ k` for large scales), so the
`2πG` coupling causes large-scale modes (k ~ 0.01–0.1 Mpc⁻¹) to grow far too slowly
for a visible cosmic web in a ΛCDM box by z=0.

**Fix:** Use the 3D Poisson convention (`4πG`) in the 2D domain, matching Ray (2004)
and jhidding/nbody2d. This doubles the coupling, speeding up structure growth at all
scales and producing compact halos.

```c
/* pm_periodic.c — Green's function */
/* Old: */ green = All.G * (double)(PMGRID*PMGRID) * smth / (2.0 * M_PI * k2);
/* New: */ green = All.G * (double)(PMGRID*PMGRID) * smth / (M_PI * k2);

/* forcetree.c — all three kernel sites (periodic loop, non-periodic, shortrange) */
/* Old: */ fac = mass / (r2 + h2);
/* New: */ fac = 2.0 * mass / (r2 + h2);
```

**Result:** Sharp filamentary network, clear voids, and compact halos (densest halo:
443 particles in a 0.2 Mpc cell) at z=0 with σ_8=10, ΛCDM, 100 Mpc box, 512².

---

## Known Limitations of This Conversion

1. **No 2D Ewald correction.** Periodic force uses the `NEAREST()` image approximation (nearest image only). For highly periodic simulations, this can cause force errors at scales comparable to BoxSize. Full 2D Ewald requires separate implementation.

2. **2D PM implemented.** The code uses `PMGRID=256` with a full 2D serial FFTW3 PM
   (`pm_periodic.c` rewritten from scratch). The shortrange tree cutoff is `Rcut = RCUT×Asmth`
   where `Asmth = ASMTH × BoxSize/PMGRID`. Tested for `512²` particles, 100 Mpc box.

3. **Cosmological background.** The comoving correction terms (`Omega0*H²*r`) use the 3D Friedmann equations unchanged. For a true 2D cosmological simulation these need dimensional analysis adjustment.

4. **IC reader.** The `read_ic.c` reads exactly 2 floats per particle for POS/VEL. The IC files must be prepared with 2D positions and velocities only.

5. **`check_omega()`** uses `BoxSize²` instead of `BoxSize³` for 2D mass density, but the Hubble constant formula is unchanged. This check is approximate.
