#!/usr/bin/env python3
"""
run_nbody2d_twin.py
-------------------
Run the nbody2d PM code with the twin LCDM initial conditions generated
by generate_twin_ic.py.

Uses the same particle positions as Gadget2-2d and momenta converted from
Gadget's IC velocities:  P_nbody2d = a_init^{3/2} * V_gadget

Force grid: 2×N = 512 (double the particle grid resolution).
Snapshot output: output_nbody2d/x.NNNNNN.npz  (positions + momenta at each snap).
"""

import numpy as np
import os
import sys
from functools import partial
from dataclasses import dataclass
from typing import Generic, TypeVar

# ── Add nbody2d to path ───────────────────────────────────────────────────
HERE   = os.path.dirname(os.path.abspath(__file__))
NBODY  = os.path.join(HERE, '..', 'nbody2d')
sys.path.insert(0, NBODY)

from nbody.cft import Box, Potential
from nbody.nbody import (State, leap_frog, Interp2D,
                          gradient_2nd_order, md_cic_2d)

# ── Cosmology (Gadget internal convention: H0=100) ────────────────────────
@dataclass
class Cosmology:
    H0:     float
    OmegaM: float
    OmegaL: float

    @property
    def G(self):
        """Cosmological coupling: G_cosmo = 3/2 * OmegaM * H0²  [(km/s)²/Mpc²]."""
        return 1.5 * self.OmegaM * self.H0**2

    def da(self, a):
        """da/dt = H(a)*a  [km/s/Mpc]."""
        return self.H0 * a * np.sqrt(
            self.OmegaL + self.OmegaM * a**-3)


# ── Load ICs ──────────────────────────────────────────────────────────────

def load_ic(ic_file):
    data   = np.load(ic_file)
    pos    = data['pos'].astype(np.float64)    # (N², 2) Mpc
    mom    = data['mom'].astype(np.float64)    # (N², 2) km/s
    a_init = float(data['a_init'])
    L_box  = float(data['L_box'])
    omega_m= float(data['omega_m'])
    omega_l= float(data['omega_l'])
    H0     = float(data['H0'])
    return pos, mom, a_init, L_box, omega_m, omega_l, H0


# ── Custom PoissonVlasov without gnuplot and with cft properly imported ──

class PoissonVlasov2:
    """PM gravity solver with LCDM cosmology.

    Reimplements nbody.PoissonVlasov with the Potential kernel imported
    properly (the original has a module-scope bug: cft only imported in __main__).
    """
    def __init__(self, box, cosmology, particle_mass):
        self.box = box
        self.cosmology = cosmology
        self.particle_mass = particle_mass
        self.delta = np.zeros(self.box.shape, dtype='f8')
        self._kernel = Potential()(self.box.K)   # precompute -1/k²

    def positionEquation(self, s):
        a  = s.time
        da = self.cosmology.da(a)
        return s.momentum / (s.time**2 * da)

    def momentumEquation(self, s):
        a  = s.time
        da = self.cosmology.da(a)
        x_grid = s.position / self.box.res
        self.delta.fill(0.0)
        md_cic_2d(self.box.shape, x_grid, self.delta)
        self.delta *= self.particle_mass
        self.delta -= 1.0
        assert abs(self.delta.mean()) < 1e-5, \
            f"density not normalised: mean={self.delta.mean():.2e}"
        delta_f = np.fft.fftn(self.delta)
        phi = np.fft.ifftn(delta_f * self._kernel).real * self.cosmology.G / a
        acc_x = Interp2D(gradient_2nd_order(phi, 0))
        acc_y = Interp2D(gradient_2nd_order(phi, 1))
        acc = np.c_[acc_x(x_grid), acc_y(x_grid)] / self.box.res
        return -acc / da


# ── Runner ────────────────────────────────────────────────────────────────

def run(ic_file, out_dir, da_step=0.005, snap_a=None, force_grid_factor=2):
    os.makedirs(out_dir, exist_ok=True)

    pos, mom, a_init, L, omega_m, omega_l, H0 = load_ic(ic_file)
    N = int(round(np.sqrt(len(pos))))
    assert N * N == len(pos), "Number of particles must be a perfect square"

    print(f"Loaded IC: {N}² = {N**2:,} particles, L={L} Mpc, a_init={a_init}")
    print(f"Cosmology: OmegaM={omega_m}, OmegaL={omega_l}, H0={H0}")

    cosmo   = Cosmology(H0=H0, OmegaM=omega_m, OmegaL=omega_l)
    force_N = N * force_grid_factor
    box_m   = Box(2, N,       L)
    box_f   = Box(2, force_N, L)

    # Particle mass: normalise CIC on force grid to unit density
    # Average particles per force cell = N²/force_N² = 1/force_grid_factor²
    particle_mass = float(force_grid_factor**2)
    print(f"Force grid: {force_N}×{force_N}  (factor {force_grid_factor}×)")
    print(f"Particle mass weight: {particle_mass}")

    system  = PoissonVlasov2(box_f, cosmo, particle_mass)
    state   = State(time=a_init, position=pos.copy(), momentum=mom.copy())

    # Verify density normalisation
    x_grid = pos / box_f.res
    test_delta = np.zeros(box_f.shape)
    md_cic_2d(box_f.shape, x_grid, test_delta)
    test_delta *= particle_mass
    test_delta -= 1.0
    print(f"Delta mean check: {test_delta.mean():.2e}  (should be ~0)")

    if snap_a is None:
        snap_a = np.concatenate([
            np.arange(0.05, 0.31, 0.05),
            np.arange(0.40, 1.01, 0.10),
        ])

    snap_a    = np.sort(np.asarray(snap_a))
    snap_idx  = 0
    a_max     = snap_a[-1]
    stepper   = partial(leap_frog, da_step, system)

    print(f"\nRunning from a={a_init} to a={a_max} with da={da_step}")
    print(f"Saving {len(snap_a)} snapshots at a = {snap_a}")
    print()

    step   = 0
    a_curr = a_init

    def save_snap(s, snap_a_val):
        fname = os.path.join(out_dir, f'snap_a{snap_a_val:.4f}.npz')
        np.savez(fname,
                 pos=s.position.astype(np.float32),
                 mom=s.momentum.astype(np.float32),
                 a=np.float32(s.time))
        print(f"  Saved snapshot a={s.time:.4f}  →  {os.path.basename(fname)}")

    while a_curr < a_max + 0.5 * da_step:
        # Save snapshot if we've reached (or passed) the next target
        if snap_idx < len(snap_a) and a_curr >= snap_a[snap_idx] - 0.5 * da_step:
            save_snap(state, snap_a[snap_idx])
            snap_idx += 1

        if a_curr >= a_max:
            break

        state  = stepper(state)
        a_curr = state.time
        step  += 1

        if step % 50 == 0:
            print(f"  step {step:5d}  a = {a_curr:.4f}")

    # Make sure we save any remaining snapshots
    while snap_idx < len(snap_a):
        save_snap(state, snap_a[snap_idx])
        snap_idx += 1

    print(f"\nDone.  {step} steps, final a = {state.time:.4f}")
    return state


# ── Entry point ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--da', type=float, default=0.005,
                        help='Fixed leapfrog timestep in scale factor (default 0.005)')
    parser.add_argument('--outdir', type=str, default=None,
                        help='Output directory (default: output_nbody2d_da{da})')
    args = parser.parse_args()

    ic_file = os.path.join(HERE, 'twin_ic_nbody2d.npz')
    if args.outdir:
        out_dir = os.path.join(HERE, args.outdir)
    else:
        da_str = f"{args.da:.5g}".replace('.', 'p')
        out_dir = os.path.join(HERE, f'output_nbody2d_da{da_str}')

    snap_a = np.concatenate([
        np.arange(0.05, 0.31, 0.05),
        np.arange(0.40, 1.01, 0.10),
    ])

    run(ic_file, out_dir, da_step=args.da, snap_a=snap_a, force_grid_factor=2)
