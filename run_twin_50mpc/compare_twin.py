#!/usr/bin/env python3
"""
compare_twin.py
---------------
Compare Gadget2-2d and nbody2d outputs from the twin simulation.

For each common snapshot epoch, generates:
  1. Side-by-side density maps (log scale)
  2. Power spectrum comparison
  3. 1-point PDF of log(1+δ)

Usage:  python compare_twin.py [--snap N]
        --snap N : compare only snapshot index N (default: all)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import struct
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))

# ── Gadget IC / snapshot reader (2D format) ───────────────────────────────

def read_gadget2d(fname):
    """Read a Gadget format-1 2D snapshot.  Returns (pos, vel, ids, header)."""
    with open(fname, 'rb') as f:
        # Header block
        f.read(4)
        hdr_bytes = f.read(256)
        f.read(4)
        h = struct.unpack('6i 6d d d i i 6I i i d d d d i i 6I i 60s', hdr_bytes)
        npart  = list(h[0:6])
        masses = list(h[6:12])
        time   = h[12]
        npart_total = npart[1]   # type-1 dark matter

        # POS block
        f.read(4)
        pos = np.frombuffer(f.read(npart_total * 2 * 4), dtype=np.float32).reshape(-1, 2)
        f.read(4)

        # VEL block
        f.read(4)
        vel = np.frombuffer(f.read(npart_total * 2 * 4), dtype=np.float32).reshape(-1, 2)
        f.read(4)

        # ID block
        f.read(4)
        ids = np.frombuffer(f.read(npart_total * 4), dtype=np.int32)
        f.read(4)

    return pos, vel, ids, {'time': time, 'npart': npart_total,
                            'masses': masses}


def read_nbody2d(fname):
    """Read nbody2d snapshot .npz.  Returns (pos, mom, a)."""
    data = np.load(fname)
    return data['pos'], data['mom'], float(data['a'])


# ── Density field via CIC ─────────────────────────────────────────────────

def cic_density(pos, L, ng):
    """CIC density on an ng×ng grid.  Returns δ = ρ/ρ̄ - 1."""
    dx  = L / ng
    rho = np.zeros((ng, ng), dtype=np.float64)
    x   = pos[:, 0] / dx
    y   = pos[:, 1] / dx
    ix  = np.floor(x).astype(int)
    iy  = np.floor(y).astype(int)
    fx  = x - ix
    fy  = y - iy
    for di in (0, 1):
        for dj in (0, 1):
            wx = (1 - fx) if di == 0 else fx
            wy = (1 - fy) if dj == 0 else fy
            np.add.at(rho, ((ix + di) % ng, (iy + dj) % ng), wx * wy)
    rho /= rho.mean()
    return rho - 1.0


# ── Power spectrum (2D) ───────────────────────────────────────────────────

def power_spectrum_2d(delta, L):
    """Spherically-averaged 2D power spectrum.  Returns k [1/Mpc], P(k) [Mpc²]."""
    ng = delta.shape[0]
    dk = 2 * np.pi / L
    kx = np.fft.fftfreq(ng, d=L/ng) * 2 * np.pi
    KX, KY = np.meshgrid(kx, kx, indexing='ij')
    K = np.sqrt(KX**2 + KY**2)

    dk_bin = dk
    k_max  = np.pi * ng / L
    k_bins = np.arange(0.5 * dk_bin, k_max + dk_bin, dk_bin)
    k_c    = 0.5 * (k_bins[:-1] + k_bins[1:])

    delta_k = np.fft.fft2(delta)
    P_k     = np.abs(delta_k)**2 * (L / ng)**4   # Mpc²

    P_bin   = np.zeros(len(k_c))
    cnt     = np.zeros(len(k_c), dtype=int)
    for i, (k0, k1) in enumerate(zip(k_bins[:-1], k_bins[1:])):
        mask = (K >= k0) & (K < k1)
        if mask.sum() > 0:
            P_bin[i] = P_k[mask].mean()
            cnt[i]   = mask.sum()

    good = cnt > 0
    return k_c[good], P_bin[good]


# ── Find matching snapshots ───────────────────────────────────────────────

def find_snaps(out_gadget, out_nbody2d):
    """Return list of (snap_file_gadget, snap_file_nbody2d, a)."""
    # Gadget snaps
    g_files = sorted(f for f in os.listdir(out_gadget)
                     if f.startswith('snap_') and not f.endswith('.png'))
    g_times = {}
    for fn in g_files:
        path = os.path.join(out_gadget, fn)
        try:
            _, _, _, hdr = read_gadget2d(path)
            a = round(hdr['time'], 3)
            g_times[a] = path
        except Exception:
            pass

    # nbody2d snaps
    n_files = sorted(f for f in os.listdir(out_nbody2d) if f.endswith('.npz'))
    n_times = {}
    for fn in n_files:
        path = os.path.join(out_nbody2d, fn)
        try:
            _, _, a = read_nbody2d(path)
            a = round(a, 3)
            n_times[a] = path
        except Exception:
            pass

    # Intersect
    common = sorted(set(g_times) & set(n_times))
    print(f"  Gadget snapshots:  {len(g_times)} at a = {sorted(g_times)}")
    print(f"  nbody2d snapshots: {len(n_times)} at a = {sorted(n_times)}")
    print(f"  Matched:           {len(common)} at a = {common}")
    return [(g_times[a], n_times[a], a) for a in common]


# ── Single-snapshot comparison ────────────────────────────────────────────

def compare_snap(g_file, n_file, a, out_dir, ng=256):
    L = 50.0
    tag = f"a{a:.3f}"

    pos_g, _, _, _ = read_gadget2d(g_file)
    pos_n, _,  _   = read_nbody2d(n_file)

    dg = cic_density(pos_g, L, ng)
    dn = cic_density(pos_n, L, ng)

    # ── Density maps ─────────────────────────────────────────────────────
    vmin, vmax = 0.1, 100.0
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    fig.suptitle(f"Twin simulation  —  a = {a:.2f}  (z = {1/a-1:.2f})", fontsize=14)

    for ax, rho1p, title in [
        (axes[0], 1 + dg, f'Gadget2-2d'),
        (axes[1], 1 + dn, f'nbody2d'),
    ]:
        im = ax.imshow(np.maximum(rho1p, vmin).T, origin='lower',
                       extent=[0, L, 0, L], cmap='inferno',
                       norm=LogNorm(vmin=vmin, vmax=vmax), aspect='equal')
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('x [Mpc]')
        ax.set_ylabel('y [Mpc]')
        plt.colorbar(im, ax=ax, label='1+δ')

    # Ratio map
    ratio = (1 + dg) / np.maximum(1 + dn, 1e-3)
    im3 = axes[2].imshow(ratio.T, origin='lower', extent=[0, L, 0, L],
                          cmap='RdBu_r', vmin=0.5, vmax=2.0, aspect='equal')
    axes[2].set_title('(1+δ_G) / (1+δ_N)', fontsize=12)
    axes[2].set_xlabel('x [Mpc]')
    plt.colorbar(im3, ax=axes[2], label='Ratio')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'density_{tag}.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # ── Power spectra ─────────────────────────────────────────────────────
    kg, Pg = power_spectrum_2d(dg, L)
    kn, Pn = power_spectrum_2d(dn, L)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Power spectrum  —  a = {a:.2f}", fontsize=13)

    axes[0].loglog(kg, Pg, 'b-',  lw=2, label='Gadget2-2d')
    axes[0].loglog(kn, Pn, 'r--', lw=2, label='nbody2d')
    axes[0].set_xlabel('k [Mpc$^{-1}$]')
    axes[0].set_ylabel('P(k) [Mpc$^2$]')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Ratio
    k_interp = kg
    P_n_interp = np.interp(k_interp, kn, Pn, left=np.nan, right=np.nan)
    ratio_pk = Pg / P_n_interp
    axes[1].semilogx(k_interp, ratio_pk, 'k-', lw=2)
    axes[1].axhline(1, ls='--', color='gray')
    axes[1].set_ylim(0.0, 3.0)
    axes[1].set_xlabel('k [Mpc$^{-1}$]')
    axes[1].set_ylabel('P_Gadget / P_nbody2d')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_title('Power spectrum ratio')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'powerspectrum_{tag}.png'), dpi=150,
                bbox_inches='tight')
    plt.close()
    print(f"  a={a:.3f}: wrote density_{tag}.png, powerspectrum_{tag}.png")


# ── Summary panel ─────────────────────────────────────────────────────────

def make_summary(snaps, out_dir, ng=256):
    """Multi-epoch density grid for quick overview."""
    L   = 50.0
    n   = len(snaps)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))
    if n == 1:
        axes = axes[:, np.newaxis]

    vmin, vmax = 0.1, 100.0

    for col, (gf, nf, a) in enumerate(snaps):
        pos_g, _, _, _ = read_gadget2d(gf)
        pos_n, _,  _   = read_nbody2d(nf)
        dg = cic_density(pos_g, L, ng)
        dn = cic_density(pos_n, L, ng)

        for row, (rho1p, lbl) in enumerate([(1+dg, 'Gadget2-2d'), (1+dn, 'nbody2d')]):
            ax = axes[row, col]
            ax.imshow(np.maximum(rho1p, vmin).T, origin='lower',
                      extent=[0, L, 0, L], cmap='inferno',
                      norm=LogNorm(vmin=vmin, vmax=vmax), aspect='equal')
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(lbl, fontsize=11)
            if row == 0:
                ax.set_title(f'a = {a:.2f}', fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'summary.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Wrote summary.png")


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--snap', type=int, default=None,
                        help='Compare only this snapshot index (0-based)')
    parser.add_argument('--gadget-dir', default=None,
                        help='Gadget output directory (default: output_gadget)')
    parser.add_argument('--plots-dir', default=None,
                        help='Output plots directory (default: plots)')
    args = parser.parse_args()

    out_g  = os.path.join(HERE, args.gadget_dir) if args.gadget_dir else os.path.join(HERE, 'output_gadget')
    out_n  = os.path.join(HERE, 'output_nbody2d')
    plots  = os.path.join(HERE, args.plots_dir)  if args.plots_dir  else os.path.join(HERE, 'plots')
    os.makedirs(plots, exist_ok=True)

    print("Finding matching snapshots...")
    snaps = find_snaps(out_g, out_n)

    if not snaps:
        print("No matched snapshots found.")
        return

    if args.snap is not None:
        snaps = [snaps[args.snap]]

    print(f"\nGenerating comparison plots for {len(snaps)} snapshot(s)...")
    for gf, nf, a in snaps:
        compare_snap(gf, nf, a, plots)

    # Summary panel with a subset of snapshots
    subset_a = [0.1, 0.3, 0.5, 0.7, 1.0]
    subset   = [(gf, nf, a) for gf, nf, a in snaps if any(abs(a - sa) < 0.01 for sa in subset_a)]
    if len(subset) >= 2:
        print("\nGenerating summary panel...")
        make_summary(subset, plots)

    print("\nAll plots written to:", plots)


if __name__ == '__main__':
    main()
