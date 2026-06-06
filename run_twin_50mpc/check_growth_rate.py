#!/usr/bin/env python3
"""
check_growth_rate.py
--------------------
Compare the large-scale (linear) power growth in Gadget2-2d and nbody2d
against the theoretical D(a)² prediction.

Uses the IC positions as P(k, a_init) reference, then measures P(k) at
each snapshot.  At large scales (small k), we expect P(k,a)/P(k,a_init) = (D(a)/D(a_init))².
A discrepancy would reveal a force-normalization difference between codes.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import struct, os, sys
from scipy.integrate import quad

HERE = os.path.dirname(os.path.abspath(__file__))

OMEGA_M = 0.3111
OMEGA_L = 0.6889
H0      = 100.0
L_BOX   = 50.0
A_INIT  = 0.02


# ── Linear growth factor ──────────────────────────────────────────────────────

def H_func(a):
    return H0 * np.sqrt(OMEGA_M/a**3 + OMEGA_L)

def growth_factor(a):
    Ha = H_func(a)
    integrand = lambda b: (H0 / (H_func(b) * b))**3
    val, _ = quad(integrand, 1e-4, a)
    return Ha/H0 * val

# Precompute growth factors
D_init = growth_factor(A_INIT)
print(f"D(a_init={A_INIT}) = {D_init:.5f}")


# ── Readers ───────────────────────────────────────────────────────────────────

def read_gadget2d_pos(fname):
    with open(fname, 'rb') as f:
        f.read(4); hdr = f.read(256); f.read(4)
        h = struct.unpack('6i 6d d d i i 6I i i d d d d i i 6I i 60s', hdr)
        n = h[1]; a = h[12]
        f.read(4)
        pos = np.frombuffer(f.read(n*2*4), dtype=np.float32).reshape(-1, 2)
        f.read(4)
    return pos, a


def read_nbody2d_pos(fname):
    d = np.load(fname)
    return d['pos'], float(d['a'])


def read_gadget_ic_pos(fname):
    """Read positions from a Gadget format-1 IC file (same as snapshot)."""
    return read_gadget2d_pos(fname)


# ── CIC + P(k) ───────────────────────────────────────────────────────────────

def cic_density(pos, L, ng):
    dx  = L / ng
    rho = np.zeros((ng, ng), dtype=np.float64)
    x   = pos[:,0]/dx;  y = pos[:,1]/dx
    ix  = np.floor(x).astype(int);  iy = np.floor(y).astype(int)
    fx  = x - ix;  fy = y - iy
    for di in (0, 1):
        for dj in (0, 1):
            wx = (1-fx) if di==0 else fx
            wy = (1-fy) if dj==0 else fy
            np.add.at(rho, ((ix+di)%ng, (iy+dj)%ng), wx*wy)
    rho /= rho.mean()
    return rho - 1.0


def power_spectrum_2d(delta, L):
    ng = delta.shape[0]
    dk = 2*np.pi/L
    kx = np.fft.fftfreq(ng, d=L/ng)*2*np.pi
    KX, KY = np.meshgrid(kx, kx, indexing='ij')
    K = np.sqrt(KX**2 + KY**2)
    k_bins = np.arange(0.5*dk, np.pi*ng/L + dk, dk)
    k_c    = 0.5*(k_bins[:-1] + k_bins[1:])
    P_k    = np.abs(np.fft.fft2(delta))**2 * (L/ng)**4
    P_bin  = np.zeros(len(k_c));  cnt = np.zeros(len(k_c), dtype=int)
    for i,(k0,k1) in enumerate(zip(k_bins[:-1], k_bins[1:])):
        m = (K>=k0)&(K<k1)
        if m.sum(): P_bin[i]=P_k[m].mean(); cnt[i]=m.sum()
    good = cnt>0
    return k_c[good], P_bin[good]


# ── Main analysis ─────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gadget-dir', default='output_gadget')
    parser.add_argument('--plots-dir',  default='plots_growth')
    args = parser.parse_args()

    pdir = os.path.join(HERE, args.plots_dir)
    os.makedirs(pdir, exist_ok=True)

    # IC P(k) reference
    ic_file = os.path.join(HERE, 'twin_ic_gadget.dat')
    pos_ic, a_ic = read_gadget_ic_pos(ic_file)
    k_ic, P_ic   = power_spectrum_2d(cic_density(pos_ic, L_BOX, 256), L_BOX)
    print(f"IC: a={a_ic:.4f}, N={len(pos_ic)}, P_ic computed at {len(k_ic)} k bins")

    # Gadget snapshots
    g_dir = os.path.join(HERE, args.gadget_dir)
    g_snaps = {}
    for fn in sorted(os.listdir(g_dir)):
        if fn.startswith('snap_') and not fn.endswith('.png'):
            try:
                pos, a = read_gadget2d_pos(os.path.join(g_dir, fn))
                a_key = round(a, 3)
                g_snaps[a_key] = pos
            except Exception:
                pass

    # nbody2d snapshots (fine timestep)
    n_dir = os.path.join(HERE, 'output_nbody2d_fine')
    n_snaps = {}
    for fn in sorted(os.listdir(n_dir)):
        if fn.endswith('.npz'):
            try:
                pos, a = read_nbody2d_pos(os.path.join(n_dir, fn))
                a_key = round(a, 3)
                n_snaps[a_key] = pos
            except Exception:
                pass

    common = sorted(set(g_snaps) & set(n_snaps))
    print(f"\nMatched epochs: {common}")

    # For each epoch: compute P(k) and ratio to IC
    # Also compute theoretical D(a)²/D(a_init)² ratio
    results = []
    for a in common:
        D_a = growth_factor(a)
        D_ratio_sq = (D_a / D_init)**2

        kg, Pg = power_spectrum_2d(cic_density(g_snaps[a], L_BOX, 256), L_BOX)
        kn, Pn = power_spectrum_2d(cic_density(n_snaps[a], L_BOX, 256), L_BOX)

        # Ratio P(k,a)/P(k,a_init) on the IC grid
        Pg_ratio = np.interp(k_ic, kg, Pg) / P_ic
        Pn_ratio = np.interp(k_ic, kn, Pn) / P_ic

        results.append(dict(a=a, D_ratio_sq=D_ratio_sq,
                            k=k_ic, Pg_r=Pg_ratio, Pn_r=Pn_ratio))

        # Print large-scale (k < 0.2) average ratio
        mask = k_ic < 0.2
        if mask.sum() > 0:
            g_mean = Pg_ratio[mask].mean()
            n_mean = Pn_ratio[mask].mean()
            print(f"  a={a:.3f}: D²={D_ratio_sq:.3f}  Gadget={g_mean:.3f}  nbody2d={n_mean:.3f}  "
                  f"G/theory={g_mean/D_ratio_sq:.3f}  N/theory={n_mean/D_ratio_sq:.3f}")

    # Plot: P(k)/P_IC vs k for a subset of epochs
    epochs_plot = [0.05, 0.10, 0.30, 1.00]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('P(k,a) / P(k, a_init) vs k  —  linear growth check', fontsize=13)

    colors = plt.cm.plasma(np.linspace(0, 0.9, len(epochs_plot)))

    for r, c in zip([r for r in results if any(abs(r['a']-ep)<0.01 for ep in epochs_plot)], colors):
        a = r['a']
        k = r['k']
        axes[0].loglog(k, r['Pg_r'], '-',  color=c, lw=2,   label=f'a={a:.2f}')
        axes[0].loglog(k, r['Pn_r'], '--', color=c, lw=1.5)
        axes[0].axhline(r['D_ratio_sq'], ls=':', color=c, alpha=0.5)

        axes[1].semilogx(k, r['Pg_r'] / r['D_ratio_sq'], '-',  color=c, lw=2,
                         label=f'Gadget a={a:.2f}')
        axes[1].semilogx(k, r['Pn_r'] / r['D_ratio_sq'], '--', color=c, lw=1.5,
                         label=f'nbody2d a={a:.2f}')

    axes[0].set_xlabel('k [Mpc$^{-1}$]')
    axes[0].set_ylabel('P(k,a) / P(k,a_init)')
    axes[0].set_title('Solid=Gadget, Dashed=nbody2d, Dotted=D(a)²')
    axes[0].legend(fontsize=7)
    axes[0].grid(True, alpha=0.3)

    axes[1].axhline(1, ls='--', color='k', lw=1)
    axes[1].set_xlabel('k [Mpc$^{-1}$]')
    axes[1].set_ylabel('[P(k,a)/P(k,a_init)] / D(a)²')
    axes[1].set_title('Growth relative to linear theory (1 = perfect)')
    axes[1].legend(fontsize=6, ncol=2)
    axes[1].set_ylim(0, 10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    outf = os.path.join(pdir, 'growth_rate_check.png')
    plt.savefig(outf, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved {outf}")

    # Summary: growth factor comparison at k~0.1 Mpc^-1 (large scale)
    k_ref = 0.1
    print(f"\n  Growth at k~{k_ref} Mpc^-1:")
    print(f"  {'a':6s}  {'D²':8s}  {'Gadget':8s}  {'nbody2d':8s}  {'G/th':6s}  {'N/th':6s}")
    for r in results:
        D2 = r['D_ratio_sq']
        Pg_k = np.interp(k_ref, r['k'], r['Pg_r'])
        Pn_k = np.interp(k_ref, r['k'], r['Pn_r'])
        print(f"  {r['a']:.3f}  {D2:8.2f}  {Pg_k:8.2f}  {Pn_k:8.2f}  {Pg_k/D2:6.3f}  {Pn_k/D2:6.3f}")


if __name__ == '__main__':
    main()
