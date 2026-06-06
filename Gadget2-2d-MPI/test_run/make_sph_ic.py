#!/usr/bin/env python3
"""
Generate a 2D Gadget IC file for Gadget2-2d-MPI SPH test.

Pure gas (type 0) on a uniform grid with uniform internal energy.
Blocks: header, POS (2 floats), VEL (2 floats), ID (int32), U (1 float).
"""

import os, struct
import numpy as np

N1D     = 32          # particles per side -> N = N1D^2 = 1024
BoxSize = 1.0
u_init  = 1.0         # internal energy per unit mass
rho0    = 1.0         # desired density: rho = N*mass/BoxSize^2

N    = N1D * N1D
mass = rho0 * BoxSize**2 / N   # = 1/1024

# Regular grid (no perturbation: clean SPH normalization test)
dx = BoxSize / N1D
ix, iy = np.meshgrid(np.arange(N1D), np.arange(N1D), indexing='ij')
x = (ix.ravel() + 0.5) * dx
y = (iy.ravel() + 0.5) * dx

pos = np.column_stack([x, y]).astype(np.float32)
vel = np.zeros((N, 2), dtype=np.float32)
ids = np.arange(1, N + 1, dtype=np.int32)
u   = np.full(N, u_init, dtype=np.float32)

# Expected smoothing length h ~ sqrt(DesNumNgb * mass / (pi * rho0))
h_expect = np.sqrt(16 * mass / (np.pi * rho0))
print(f"Expected h ~ {h_expect:.4f}  (grid spacing = {dx:.4f})")
print(f"  -> h / dx ~ {h_expect/dx:.2f}  neighbors ~ {np.pi*h_expect**2*rho0/mass:.1f}")

# Build 256-byte header
npart        = np.array([N, 0, 0, 0, 0, 0], dtype=np.int32)
massarr      = np.array([mass, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
npartTotal   = np.array([N, 0, 0, 0, 0, 0], dtype=np.int32)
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
)
assert len(header) == 256, f"Header is {len(header)} bytes, expected 256"

def write_block(f, data_bytes):
    n = len(data_bytes)
    f.write(struct.pack('i', n))
    f.write(data_bytes)
    f.write(struct.pack('i', n))

fname = "ic_sph.dat"
with open(fname, 'wb') as f:
    write_block(f, header)
    write_block(f, pos.tobytes())
    write_block(f, vel.tobytes())
    write_block(f, ids.tobytes())
    write_block(f, u.tobytes())

sz = os.path.getsize(fname)
print(f"Wrote {fname}: {N} type-0 gas particles, BoxSize={BoxSize}, mass={mass:.4e}")
print(f"  u = {u_init}  (internal energy per unit mass)")
print(f"  file size: {sz} bytes ({sz/1024:.1f} KB)")
