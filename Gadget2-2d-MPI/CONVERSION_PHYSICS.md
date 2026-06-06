# From 3D to 2D: How Gadget-2 Was Converted

## Why a 2D N-body Code?

Gadget-2 is a fully three-dimensional code. Converting it to 2D is useful when you want to study gravitational dynamics in a plane — for example, as a reduced model for studying the cosmic web, structure formation, or gravitational collapse in a simplified setting where the full 3D simulation would be computationally expensive or conceptually obscure.

The 2D code is not just the 3D code run on a flat distribution of particles. The **physics itself changes** when you reduce the dimensionality of space, because gravity in 2D obeys different laws than gravity in 3D.

---

## The Most Important Change: Gravity in 2D

### 3D gravity

In three spatial dimensions, gravity is familiar: the gravitational force between two point masses falls off as the inverse square of the distance.

```
F = G m₁ m₂ / r²

Force per unit mass: a = G m / r²   (directed toward the source)
```

The gravitational potential (the energy per unit test mass) is:

```
Φ = −G m / r
```

This comes from solving the 3D Poisson equation `∇²Φ = 4πGρ` for a point mass.

### 2D gravity

In two spatial dimensions, Gauss's law changes because space has one fewer dimension. Enclosing a point mass in a 2D "circle" (rather than a 3D sphere) gives a different result:

```
∮ g · dl = −2πG m    (2D Gauss's law around a circle of radius r)
g × 2πr = −2πG m
|g| = G m / r         (force per unit mass in 2D)
```

So in 2D, the gravitational force falls off as **1/r** instead of **1/r²**.  
The corresponding potential is **logarithmic**:

```
Φ = G m ln(r)
```

This comes from solving the 2D Poisson equation `∇²Φ = 2πGρ_2D` for a point mass.

| Property | 3D | 2D (mathematical) | 2D (this code) |
|---|---|---|---|
| Force law | `F ~ 1/r²` | `F ~ 1/r` | `F ~ 2/r` |
| Potential | `Φ = −G·m/r` | `Φ = G·m·ln(r)` | `Φ = G·m·ln(r)` |
| Poisson equation | `∇²Φ = 4πGρ` | `∇²Φ = 2πGΣ` | `∇²Φ = 4πGΣ` |
| Bound orbits? | Yes (closed ellipses) | No (rosettes) | No (rosettes) |
| Long-range behavior | Potential → 0 at infinity | Potential → ∞ at infinity | Potential → ∞ at infinity |

**Note on coupling constant:** The mathematically correct 2D Poisson equation uses `2πG`. This
code uses `4πG` (the 3D convention applied in 2D), matching the reference codes (Ray 2004,
jhidding/nbody2d). The `4πG` convention doubles the gravitational coupling, producing faster
structure growth and compact halos; with `2πG` the large-scale growth rate is too slow
for visible structure at σ_8=10 in a ΛCDM box.

The logarithmic potential means that in 2D, gravity has **longer range** than in 3D: two particles always feel each other's gravity no matter how far apart they are (the potential never goes to zero). This makes 2D gravity qualitatively richer.

### Plummer softening in 2D

Real simulations avoid the singularity at `r = 0` by using a gravitational softening length `h` (the Plummer softening). In 3D, this modifies the force to stay finite at small separations. In 2D, the equivalent Plummer-softened force and potential are:

```
Force per unit mass: a = G m r_hat / r    →   2D Plummer:   a = G m r_vec / (r² + h²)

Potential: Φ = G m ln(r)    →   2D Plummer:   Φ = G m / 2 × ln(r² + h²)
```

Note that for `r ≫ h` these reduce to the correct unsoftened 2D laws. For `r ≪ h` the force becomes `a ≈ G m r / h²`, which is finite and goes to zero at the origin (no more singularity).

In the code, the critical change in the tree force kernel was:

```c
/* 3D Gadget-2 (Plummer softened): */
if(r >= h)
    fac = mass / (r2 * r);        /* = m/r³ → a = G·m/r²  */
else
    fac = ...complicated polynomial...;

/* 2D (Plummer softened, 4πG convention): */
fac = 2.0 * mass / (r2 + h*h);    /* = 2m/(r²+h²) → a = 2G·m/(r²+h²) → 2G·m/r for r≫h */
```

The 2D formula is actually **simpler** than the 3D one. No piecewise function needed — the same expression `2m/(r²+h²)` works for all distances, softened and unsoftened alike. The factor of 2 comes from the 4πG convention (see note above).

---

## The Tree Structure: Octree → Quadtree

Gadget-2 organizes space using a **Barnes-Hut tree** to compute gravity efficiently. In 3D, each cubic node splits into **8 octants** (children), because 3D space divides along 3 axes into 2³ = 8 pieces. This is called an **octree**.

In 2D, each square node splits into **4 quadrants** (children), because 2D space divides along 2 axes into 2² = 4 pieces. This is called a **quadtree**.

```
                3D Octree               2D Quadtree

         ┌──────┬──────┐           ┌──────┬──────┐
         │  TLB │  TRB │           │  NW  │  NE  │
         ├──────┼──────┤           ├──────┼──────┤
         │  BLB │  BRB │           │  SW  │  SE  │
         └──────┴──────┘ × 2       └──────┴──────┘
         (front and back)

         8 children per node        4 children per node
```

In the code, this means changing `suns[8]` (the 8 children array in each tree node) to `suns[4]`, and changing the subnode indexing:

```c
/* 3D: subnode uses 3 bits (x, y, z) */
subnode = 0;
if(pos_x > center_x) subnode += 1;   /* bit 0 */
if(pos_y > center_y) subnode += 2;   /* bit 1 */
if(pos_z > center_z) subnode += 4;   /* bit 2 — REMOVED in 2D */

/* 2D: subnode uses 2 bits (x, y) */
subnode = 0;
if(pos_x > center_x) subnode += 1;   /* bit 0 */
if(pos_y > center_y) subnode += 2;   /* bit 1 */
```

The quadtree naturally maps to four quadrants: SW (0), SE (1), NW (2), NE (3).

### Node centre in 2D

In 3D, each tree node has a center-of-mass with 3 coordinates. In 2D, it has 2. This affects every place in the code where `s[3]`, `center[3]`, `vs[3]` appear — all changed to `[2]`.

---

## The Space-Filling Curve: 3D Hilbert → 2D Morton

Gadget-2 uses a **Peano-Hilbert space-filling curve** to order particles in memory. This improves cache performance by ensuring that spatially nearby particles are also nearby in memory. In 3D, the key is computed using a 3D Hilbert curve (which requires tables of 24 rotation states).

In 2D, we replaced this with a simpler **Morton (Z-order) curve**, which interleaves the bits of the x and y coordinates:

```
3D Hilbert key: complex 3D rotation tables, 3 bits per level
2D Morton key:  bit-interleaving, 2 bits per level

Example (4-bit key for x=5=0101, y=3=0011):
  x bits: 0  1  0  1
  y bits: 0  0  1  1
  interleaved: 00 01 11 01  →  Morton key = 0b00011101 = 29
```

```c
peanokey peano_hilbert_key(int x, int y, int bits)
{
  peanokey key = 0;
  for(int i = bits-1; i >= 0; i--) {
    key <<= 2;
    if(x & (1<<i)) key |= 1;   /* x bit → position 0 */
    if(y & (1<<i)) key |= 2;   /* y bit → position 1 */
  }
  return key;
}
```

The Morton curve provides the same cache locality benefits as the Hilbert curve with much simpler implementation. The total number of cells changes from `(2^18)³` to `(2^18)²`, reflecting that only 2 coordinates are used.

---

## What Stayed the Same

These physical and numerical features are **unchanged** in the 2D version:

- **Leapfrog (kick-drift-kick) time integration** — works in any number of dimensions
- **Adaptive timestepping** — based on `dt = sqrt(2η·ε/|a|)`, same formula
- **Barnes-Hut tree opening criterion** — based on node angular size, works in 2D
- **Relative opening criterion** — based on force accuracy estimate, unchanged
- **Periodic boundary conditions** — the `NEAREST()` macro wraps the `x` and `y` coordinates
- **Softening lengths** — same Plummer softening concept, different kernel
- **Comoving integration** — cosmological scale factor `a(t)` evolution unchanged
- **Snapshot output format** — Gadget binary format 1, just with 2-float vectors instead of 3-float
- **TreePM structure** — PM handles long range, tree handles short range, same split logic

---

## What Was Removed (Simplifications)

Beyond the 3D→2D change, two features were removed:

### 1. MPI (Parallelism)

The original Gadget-2 runs on multiple processors using MPI, with particles distributed across processors and forces computed in parallel. For the 2D code, **all parallelism was removed**. The code runs on a single processor. This:

- Simplifies the code substantially (removes ~40% of the complexity)
- Removes the need for a special MPI compiler
- Makes the force computation a simple serial loop over all particles
- Simplifies the domain decomposition to a trivial single-node structure

For the particle counts expected in 2D studies (typically `N ~ 10⁴ – 10⁶`), a single processor is usually sufficient.

### 2. SPH (Hydrodynamics)

Gadget-2 is also a smoothed-particle hydrodynamics (SPH) code, capable of simulating gas. The 2D version is a **pure N-body code** — only gravity, no gas. The SPH files (`density.c`, `hydra.c`, `ngb.c`) were removed from the build entirely.

---

## Summary of Changes

| Feature | Original Gadget-2 | 2D Gadget-2 |
|---|---|---|
| Dimensions | 3 | 2 |
| Force law | `a = G·m/r²` | `a = 2G·m/r` (4πG convention) |
| Softened force | `G·m/(r²+h²)^{3/2}` | `2G·m/(r²+h²)` |
| Potential | `-G·m/r` | `G·m·ln(r²+h²)` |
| Poisson equation | `∇²Φ = 4πGρ` | `∇²Φ = 4πGΣ` (3D convention in 2D) |
| Tree type | Octree (8 children) | Quadtree (4 children) |
| Space-filling curve | 3D Peano-Hilbert | 2D Morton (Z-order) |
| Particle positions | `float[3]` | `float[2]` |
| Snapshot vectors | 3 floats each | 2 floats each |
| Parallelism | MPI (N processors) | Serial (1 processor) |
| Hydrodynamics | SPH included | Removed |
| Long-range force | 3D MPI FFTW PM | 2D serial FFTW3 PM (PMGRID=256) |
| Force split | 3D `erfc` short-range | 2D `1−exp(−u²)` short-range |
| Comoving kick integral | `∫da/(H·a²)` | `∫da/(H·a²)` — unchanged (1/(H·a) was tried and proven wrong) |
| Periodic force | 3D Ewald + nearest image | TreePM (PM handles long range) |
| Coupling constant | `4πG` (3D) | `4πG` (3D Poisson in 2D domain) |

---

## What's Different About Dynamics in 2D

Because the force law changes, the dynamics in 2D are qualitatively different from 3D:

**No stable circular orbits.** In 3D, `a = G·m/r²` gives Kepler orbits. In 2D, `a = G·m/r` corresponds to a harmonic potential `Φ = G·m·ln(r)`, which gives **rosette orbits** — they don't close like Kepler ellipses.

**Stronger long-range coupling.** The `ln(r)` potential means particles at large separations still feel significant force. Structure formation in 2D is characterized by stronger filaments and sheets (from a 2D perspective) compared to 3D.

**No shell theorem.** In 3D, a spherical shell exerts no force on interior particles. In 2D, a circular shell exerts a constant inward force on interior particles (from the 2D Gauss's law). This changes the internal dynamics of halos and filaments.

**Energy considerations.** The total energy in 2D is `E = K + U`, but the virial theorem reads `2K = -U` only approximately, since the force law is different. For 2D gravity with `Φ = G·m·ln(r)`, the virial theorem gives `2K = U` (note the sign change compared to 3D).

These differences make 2D gravity a rich and different physical system, not just a projected version of 3D gravity.

---

## The 2D PM Force

The original Gadget-2 has a particle-mesh (PM) stage for computing long-range gravity
efficiently via FFT. This was adapted for 2D.

### 2D Poisson equation

The true 2D Poisson equation (from 2D Gauss's law) gives:

```
∇²Φ = 2πGΣ    (correct 2D, Σ = surface mass density)
Φ̂(k) = −2πG Σ̂(k) / k²_phys
```

However, for structure formation in a 2D simulation the coupling constant matters
enormously. The reference code (Ray 2004, astro-ph/0406009; jhidding/nbody2d) uses the
**3D Poisson convention** (`4πG`) applied in the 2D domain:

```
∇²Φ = 4πGΣ    (3D formula in 2D domain — 2× stronger coupling)
Φ̂(k) = −4πG Σ̂(k) / k²_phys
```

This code uses the `4πG` convention. The reason is practical: in 2D the linear growth
rate is scale-dependent (`D ∝ k` at large scales), so with the correct `2πG` coupling
large-scale structure (filaments, voids at 10–50 Mpc) forms too slowly and no halos
develop by z=0 at σ_8=10. Doubling the coupling to `4πG` produces a recognisable
cosmic web and compact overdensities comparable to the reference code.

### Force split

The TreePM method splits the force by a Gaussian in k-space:

```
PM (long-range):   F̂_PM(k)   = F̂(k) × exp(−k² asmth²)
Tree (short-range): F̂_tree(k) = F̂(k) × (1 − exp(−k² asmth²))
```

In r-space, the short-range filter `1 − exp(−u²)` (where `u = r/2asmth`) is tabulated
and applied to the tree force kernel at each particle–particle or particle–node
interaction. This is simpler than the 3D case, which uses the complementary error
function `erfc`.

The PM smoothing length is set by `ASMTH` and `RCUT` compile-time constants:
- `Asmth = ASMTH × BoxSize/PMGRID` (physical smoothing length)
- `Rcut = RCUT × Asmth` (tree walk cutoff radius)

For `PMGRID=256`, `BoxSize=100 Mpc`: `Asmth ≈ 0.49 Mpc`, `Rcut ≈ 2.2 Mpc`.

### Comoving kick factor for 2D gravity

Because the 2D force law is `F ∝ 1/r` rather than 3D's `F ∝ 1/r²`, the comoving
integration factor for gravitational kicks changes. In Gadget's leapfrog:

```
Δp = F_comoving × Δτ_kick

3D:  F_phys = G m / r_phys² = G m / (a² r_c²)  → F_com ∝ 1/(a r_c²) → Δτ_kick = ∫ da/(H a²)
2D:  F_phys = G m / r_phys  = G m / (a r_c)     → F_com ∝ 1/r_c      → Δτ_kick = ∫ da/(H a)
```

The kick table integrand was changed in `driftfac.c`:

```c
/* gravkick_integ() */
/* Old (3D): */ return 1 / (h * a * a);
/* New (2D): */ return 1 / (h * a);
```

The drift integrand `1/(h·a³)` is unchanged — it is purely kinematic (relates comoving
momentum to position velocity) and is the same regardless of the force law.

---

## Periodic Boundary Conditions

The `PERIODIC` compile flag is still supported. Periodic boundaries work through the `NEAREST(x)` macro, which maps each coordinate displacement to its nearest periodic image:

```c
#define NEAREST(x) (((x) > boxhalf) ? ((x)-boxsize) : \
                   (((x) < -boxhalf) ? ((x)+boxsize) : (x)))
```

The PM force handles periodic boundaries exactly via the FFT (it sums over all periodic
images by construction). The tree short-range force uses the `NEAREST()` image for each
particle–node interaction, which is an excellent approximation since the tree only walks
within `Rcut ≈ 2.2 Mpc` — well within the box half-size of 50 Mpc.

Full 2D Ewald summation (for a pure-tree code without PM) is not implemented.

---

## Initial Conditions

The IC file format is Gadget format 1 with 2-component position and velocity vectors. The standard way to generate 2D ICs follows the **Zeldovich approximation** in 2D:

1. Generate a 2D Gaussian random field with power spectrum `P(k) ∝ kⁿ`
2. Compute the 2D displacement potential `Φ_disp` via 2D FFT
3. Particle initial positions: `x_i = q_i + a_init × ∇Φ_disp(q_i)`
4. Particle initial velocities: `v_i = a_init × ∇Φ_disp(q_i)` (in comoving units)

where `q_i` is the initial Lagrangian grid position and `a_init` is the initial scale factor. The displacement gradient is the 2D gradient (x and y components only).

See the companion IC generator for implementation details.
