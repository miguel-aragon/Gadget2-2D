#!/usr/bin/env python3
"""Quick reader for Gadget2-2d-MPI snapshots (2 floats per particle for pos/vel)."""
import struct
import numpy as np
import sys

fname = sys.argv[1] if len(sys.argv) > 1 else "output/snapshot_000"

def read_block(f):
    sz = struct.unpack('i', f.read(4))[0]
    data = f.read(sz)
    sz2 = struct.unpack('i', f.read(4))[0]
    assert sz == sz2, f"Block size mismatch {sz} != {sz2}"
    return data

with open(fname, 'rb') as f:
    # Header
    hdr = read_block(f)
    npart    = np.frombuffer(hdr[0:24],   dtype=np.int32)
    massarr  = np.frombuffer(hdr[24:72],  dtype=np.float64)
    time     = struct.unpack_from('d', hdr, 72)[0]
    # npartTotal[6] at offset 96 (24 bytes), flag_cool+num_files at 120+124
    BoxSize  = struct.unpack_from('d', hdr, 128)[0]

    N = npart.sum()
    print(f"Time={time:.4f}  BoxSize={BoxSize}  N={N}")
    print(f"  npart per type: {npart.tolist()}")
    print(f"  massarr:        {massarr.tolist()}")

    # Positions (2 floats per particle)
    pos_raw = read_block(f)
    expected = N * 2 * 4
    print(f"  pos block: {len(pos_raw)} bytes (expected {expected})")
    pos = np.frombuffer(pos_raw, dtype=np.float32).reshape(N, 2)
    print(f"  pos x: [{pos[:,0].min():.4f}, {pos[:,0].max():.4f}]")
    print(f"  pos y: [{pos[:,1].min():.4f}, {pos[:,1].max():.4f}]")

    # Velocities (2 floats per particle)
    vel_raw = read_block(f)
    vel = np.frombuffer(vel_raw, dtype=np.float32).reshape(N, 2)
    v2 = (vel**2).sum(axis=1)
    print(f"  |vel| rms: {np.sqrt(v2.mean()):.4f}  max: {np.sqrt(v2.max()):.4f}")
