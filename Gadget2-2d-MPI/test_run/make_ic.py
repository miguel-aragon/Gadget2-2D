#!/usr/bin/env python3
"""
Generate a 2D Gadget IC file for Gadget2-2d-MPI.

Particle positions: 2 floats (x, y) per particle  — our modified format.
Particle velocities: 2 floats (vx, vy) per particle.

IC: 32x32 = 1024 dark matter (type 1) particles on a perturbed grid,
    periodic box [0, BoxSize], zero bulk velocities, G=1 code units.
"""

import os, struct
import numpy as np

# ── parameters ──────────────────────────────────────────────────────────────
N1D      = 32          # particles per side → N = N1D^2 = 1024
BoxSize  = 1.0
rng_seed = 42
amp      = 0.3         # perturbation amplitude (fraction of grid spacing)
# ────────────────────────────────────────────────────────────────────────────

N    = N1D * N1D
mass = 1.0 / N         # total mass = 1 in code units (G = 1 set in param file)

rng = np.random.default_rng(rng_seed)

# uniform grid + small Gaussian perturbations
dx = BoxSize / N1D
ix, iy = np.meshgrid(np.arange(N1D), np.arange(N1D), indexing='ij')
x = (ix.ravel() + 0.5) * dx + rng.normal(0, amp * dx, N)
y = (iy.ravel() + 0.5) * dx + rng.normal(0, amp * dx, N)
x = x % BoxSize
y = y % BoxSize

pos = np.column_stack([x, y]).astype(np.float32)
vel = np.zeros((N, 2), dtype=np.float32)
ids = np.arange(1, N + 1, dtype=np.int32)

# ── build 256-byte header ──────────────────────────────────────────────────
npart        = np.array([0, N, 0, 0, 0, 0], dtype=np.int32)
massarr      = np.array([0.0, mass, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
npartTotal   = np.array([0, N, 0, 0, 0, 0], dtype=np.int32)
npartTotalHW = np.array([0, 0, 0, 0, 0, 0], dtype=np.int32)

header = (
    npart.tobytes()                  +   # 24
    massarr.tobytes()                +   # 48
    struct.pack('d', 0.0)            +   # time        8
    struct.pack('d', 0.0)            +   # redshift    8
    struct.pack('i', 0)              +   # flag_sfr    4
    struct.pack('i', 0)              +   # flag_fb     4
    npartTotal.tobytes()             +   # 24
    struct.pack('i', 0)              +   # flag_cool   4
    struct.pack('i', 1)              +   # num_files   4
    struct.pack('d', BoxSize)        +   # BoxSize     8
    struct.pack('d', 0.0)            +   # Omega0      8
    struct.pack('d', 0.0)            +   # OmegaLambda 8
    struct.pack('d', 1.0)            +   # HubbleParam 8
    struct.pack('i', 0)              +   # flag_stellarage 4
    struct.pack('i', 0)              +   # flag_metals 4
    npartTotalHW.tobytes()           +   # 24
    struct.pack('i', 0)              +   # flag_entropy_instead_u 4
    b'\x00' * 60                         # fill        60
)                                        # total = 256
assert len(header) == 256, f"Header is {len(header)} bytes, expected 256"

# ── write Gadget-1 (ICFormat=1) binary blocks ──────────────────────────────
def write_block(f, data_bytes):
    n = len(data_bytes)
    f.write(struct.pack('i', n))
    f.write(data_bytes)
    f.write(struct.pack('i', n))

fname = "ic_2d.dat"
with open(fname, 'wb') as f:
    write_block(f, header)
    write_block(f, pos.tobytes())
    write_block(f, vel.tobytes())
    write_block(f, ids.tobytes())

sz = os.path.getsize(fname)
print(f"Wrote {fname}: {N} type-1 particles, BoxSize={BoxSize}, mass/particle={mass:.4e}")
print(f"  pos x: [{x.min():.4f}, {x.max():.4f}]")
print(f"  pos y: [{y.min():.4f}, {y.max():.4f}]")
print(f"  file size: {sz} bytes ({sz/1024:.1f} KB)")
