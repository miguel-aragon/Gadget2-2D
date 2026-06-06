#!/usr/bin/env python3
"""
compare_timestep.py
-------------------
Three-way power spectrum comparison:
  - Gadget2-2d (adaptive step, ~913 steps)
  - nbody2d  da=0.005  (coarse, 197 steps)
  - nbody2d  da=0.0005 (fine,  1961 steps)

Plots P(k) and ratio = P_nbody2d / P_Gadget for both nbody2d runs,
at each of the 13 matched snapshots.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import struct
import os

HERE   = os.path.dirname(os.path.abspath(__file__))
L_BOX  = 50.0


# ── readers ──────────────────────────────────────────────────────────────────

def read_gadget2d_pos(fname):
    with open(fname, 'rb') as f:
        f.read(4)
        hdr = f.read(256)
        f.read(4)
        h = struct.unpack('6i 6d d d i i 6I i i d d d d i i 6I i 60s', hdr)
        npart = h[1]   # type-1 DM
        time  = h[12]
        f.read(4)
        pos = np.frombuffer(f.read(npart * 2 * 4), dtype=np.float32).reshape(-1, 2)
        f.read(4)
    return pos, time


def read_nbody2d_pos(fname):
    d = np.load(fname)
    return d['pos'], float(d['a'])


# ── field utilities ───────────────────────────────────────────────────────────

def cic_density(pos, L, ng):
    dx  = L / ng
    rho = np.zeros((ng, ng), dtype=np.float64)
    x   = pos[:, 0] / dx
    y   = pos[:, 1] / dx
    ix  = np.floor(x).astype(int)
    iy  = np.floor(y).astype(int)
    fx  = x - ix;  fy = y - iy
    for di in (0, 1):
        for dj in (0, 1):
            wx = (1 - fx) if di == 0 else fx
            wy = (1 - fy) if dj == 0 else fy
            np.add.at(rho, ((ix + di) % ng, (iy + dj) % ng), wx * wy)
    rho /= rho.mean()
    return rho - 1.0


def power_spectrum_2d(delta, L):
    ng = delta.shape[0]
    dk = 2 * np.pi / L
    kx = np.fft.fftfreq(ng, d=L/ng) * 2 * np.pi
    KX, KY = np.meshgrid(kx, kx, indexing='ij')
    K = np.sqrt(KX**2 + KY**2)
    k_bins = np.arange(0.5 * dk, np.pi * ng / L + dk, dk)
    k_c    = 0.5 * (k_bins[:-1] + k_bins[1:])
    delta_k = np.fft.fft2(delta)
    P_k     = np.abs(delta_k)**2 * (L / ng)**4
    P_bin   = np.zeros(len(k_c));  cnt = np.zeros(len(k_c), dtype=int)
    for i, (k0, k1) in enumerate(zip(k_bins[:-1], k_bins[1:])):
        m = (K >= k0) & (K < k1)
        if m.sum():
            P_bin[i] = P_k[m].mean();  cnt[i] = m.sum()
    good = cnt > 0
    return k_c[good], P_bin[good]


# ── collect files ─────────────────────────────────────────────────────────────

def collect(gadget_dir, nbody_coarse_dir, nbody_fine_dir, ng=256):
    # Gadget
    g = {}
    for fn in sorted(os.listdir(gadget_dir)):
        if fn.startswith('snap_') and not fn.endswith('.png'):
            path = os.path.join(gadget_dir, fn)
            try:
                pos, a = read_gadget2d_pos(path)
                g[round(a, 3)] = pos
            except Exception:
                pass

    # nbody2d coarse
    nc = {}
    for fn in sorted(os.listdir(nbody_coarse_dir)):
        if fn.endswith('.npz'):
            path = os.path.join(nbody_coarse_dir, fn)
            try:
                pos, a = read_nbody2d_pos(path)
                nc[round(a, 3)] = pos
            except Exception:
                pass

    # nbody2d fine
    nf_data = {}
    for fn in sorted(os.listdir(nbody_fine_dir)):
        if fn.endswith('.npz'):
            path = os.path.join(nbody_fine_dir, fn)
            try:
                pos, a = read_nbody2d_pos(path)
                nf_data[round(a, 3)] = pos
            except Exception:
                pass

    common = sorted(set(g) & set(nc) & set(nf_data))
    print(f"Gadget snaps:       {sorted(g)}")
    print(f"nbody2d coarse:     {sorted(nc)}")
    print(f"nbody2d fine:       {sorted(nf_data)}")
    print(f"Matched ({len(common)}): {common}")

    results = []
    for a in common:
        kg, Pg   = power_spectrum_2d(cic_density(g[a],       L_BOX, ng), L_BOX)
        knc, Pnc = power_spectrum_2d(cic_density(nc[a],      L_BOX, ng), L_BOX)
        knf, Pnf = power_spectrum_2d(cic_density(nf_data[a], L_BOX, ng), L_BOX)
        results.append(dict(a=a, kg=kg, Pg=Pg, knc=knc, Pnc=Pnc, knf=knf, Pnf=Pnf))
    return results


# ── plotting ──────────────────────────────────────────────────────────────────

def plot_all(results, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # Per-snap P(k) + ratio
    for r in results:
        a   = r['a']
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        fig.suptitle(f'P(k) comparison — a={a:.3f}  (z={1/a-1:.2f})', fontsize=13)

        axes[0].loglog(r['kg'],  r['Pg'],  'b-',  lw=2,   label='Gadget2-2d (adaptive)')
        axes[0].loglog(r['knc'], r['Pnc'], 'r--', lw=1.5, label=r'nbody2d $\Delta a$=0.005')
        axes[0].loglog(r['knf'], r['Pnf'], 'g-',  lw=1.5, label=r'nbody2d $\Delta a$=0.0005')
        axes[0].set_xlabel('k [Mpc$^{-1}$]')
        axes[0].set_ylabel('P(k) [Mpc²]')
        axes[0].legend(fontsize=9)
        axes[0].grid(True, alpha=0.3)

        # Ratios: nbody2d / Gadget
        Pnc_i = np.interp(r['kg'], r['knc'], r['Pnc'], left=np.nan, right=np.nan)
        Pnf_i = np.interp(r['kg'], r['knf'], r['Pnf'], left=np.nan, right=np.nan)
        axes[1].semilogx(r['kg'], Pnc_i / r['Pg'], 'r--', lw=1.5,
                         label=r'(nbody2d $\Delta a$=0.005) / Gadget')
        axes[1].semilogx(r['kg'], Pnf_i / r['Pg'], 'g-',  lw=1.5,
                         label=r'(nbody2d $\Delta a$=0.0005) / Gadget')
        axes[1].axhline(1, ls=':', color='k', lw=1)
        axes[1].set_xlabel('k [Mpc$^{-1}$]')
        axes[1].set_ylabel('P_nbody2d / P_Gadget')
        axes[1].legend(fontsize=9)
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylim(0, 30)

        plt.tight_layout()
        tag = f'a{a:.3f}'
        plt.savefig(os.path.join(out_dir, f'ts_compare_{tag}.png'), dpi=150,
                    bbox_inches='tight')
        plt.close()
        print(f"  a={a:.3f}: wrote ts_compare_{tag}.png")

    # Summary: ratio at k~0.5 Mpc^-1 vs a
    a_arr     = [r['a']  for r in results]
    ratio_c   = []
    ratio_f   = []
    k_target  = 0.5   # Mpc^-1
    for r in results:
        Pnc_i = np.interp(k_target, r['knc'], r['Pnc'])
        Pnf_i = np.interp(k_target, r['knf'], r['Pnf'])
        Pg_i  = np.interp(k_target, r['kg'],  r['Pg'])
        ratio_c.append(Pnc_i / Pg_i)
        ratio_f.append(Pnf_i / Pg_i)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(a_arr, ratio_c, 'r-o', ms=5, label=r'$\Delta a$=0.005 (coarse)')
    ax.semilogy(a_arr, ratio_f, 'g-o', ms=5, label=r'$\Delta a$=0.0005 (fine)')
    ax.axhline(1, ls=':', color='k')
    ax.set_xlabel('scale factor a')
    ax.set_ylabel(f'P_nbody2d / P_Gadget  at  k={k_target} Mpc⁻¹')
    ax.set_title('Timestep convergence test')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'ts_ratio_vs_a.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  Wrote ts_ratio_vs_a.png")

    # Print table
    print("\n  a      ratio_coarse   ratio_fine   converged?")
    print("  " + "-"*50)
    for a, rc, rf in zip(a_arr, ratio_c, ratio_f):
        conv = abs(rc - rf) / max(abs(rc - 1), 0.01) < 0.2
        print(f"  {a:.3f}  {rc:12.3f}   {rf:10.3f}   {'yes' if conv else 'NO'}")


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    gadget_dir       = os.path.join(HERE, 'output_gadget')
    nbody_coarse_dir = os.path.join(HERE, 'output_nbody2d')
    nbody_fine_dir   = os.path.join(HERE, 'output_nbody2d_fine')
    out_dir          = os.path.join(HERE, 'plots_timestep')

    results = collect(gadget_dir, nbody_coarse_dir, nbody_fine_dir)
    plot_all(results, out_dir)
    print(f"\nAll plots in {out_dir}")
