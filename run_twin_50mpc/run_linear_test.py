#!/usr/bin/env python3
"""
run_linear_test.py
------------------
Linear-regime test: generate ICs with sigma8=0.001 (tiny amplitude),
run both nbody2d and Gadget2-2d, compare P(k) ratio vs a.

If the force normalizations match and the equations of motion are equivalent,
P_nbody2d / P_Gadget = 1 at all times.  Any systematic offset reveals
a force normalization difference.

Gadget: runs from ICs in output_linear/ic_linear.dat via param_linear.txt
nbody2d: runs from output_linear/ic_nbody2d_linear.npz

Usage:
    python run_linear_test.py --gen       # generate ICs only
    python run_linear_test.py --nbody     # run nbody2d
    python run_linear_test.py --compare   # plot P(k) comparison
    python run_linear_test.py             # all three steps
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import struct
import os
import sys
import subprocess
import argparse

HERE   = os.path.dirname(os.path.abspath(__file__))
NBODY  = os.path.join(HERE, '..', 'nbody2d')
sys.path.insert(0, NBODY)

from nbody.cft import Box, Potential
from nbody.nbody import State, leap_frog, Interp2D, gradient_2nd_order, md_cic_2d

# ── cosmology ─────────────────────────────────────────────────────────────────

OMEGA_M   = 0.3111
OMEGA_L   = 0.6889
h_hub     = 0.6766
H0_INT    = 100.0        # internal H0 [km/s/Mpc]
NSIDE     = 256
L_BOX     = 50.0
SIGMA8    = 0.001        # tiny amplitude → linear regime
A_INIT    = 0.02
SEED      = 42

OUT_DIR   = os.path.join(HERE, 'output_linear')
GADGET    = os.path.join(HERE, '..', 'Gadget2-2d', 'Gadget2-2d')

SNAP_A = np.array([0.02, 0.05, 0.10, 0.20, 0.50, 1.00])


# ── Eisenstein–Hu transfer function (no wiggles) ─────────────────────────────

def growth_factor_integrand(a, Om, Ol):
    return (a * (Om / a**3 + Ol))**(-1.5)


def growth_factor(a, Om=OMEGA_M, Ol=OMEGA_L):
    from scipy.integrate import quad
    num, _ = quad(growth_factor_integrand, 0, a, args=(Om, Ol))
    H_a    = np.sqrt(Om / a**3 + Ol)
    return H_a * num


def Hubble(a, Om=OMEGA_M, Ol=OMEGA_L):
    return H0_INT * np.sqrt(Om * a**-3 + Ol)


def growth_rate(a, Om=OMEGA_M, Ol=OMEGA_L):
    Da   = growth_factor(a, Om, Ol)
    dDda = (growth_factor(a * 1.001, Om, Ol) - Da) / (0.001 * a)
    Ha   = Hubble(a, Om, Ol)
    return a * Ha * dDda / (Da * H0_INT)


def transfer_EH(k):
    """Eisenstein & Hu 1998 no-wiggles transfer function."""
    h      = h_hub
    Tcmb   = 2.7255 / 2.7
    omm    = OMEGA_M * h**2
    omb    = 0.02230
    Gamma  = OMEGA_M * h * np.exp(-omb * (1 + np.sqrt(2*h)/OMEGA_M))
    q      = k * Tcmb**2 / Gamma
    L0     = np.log(2 * np.e + 1.8 * q)
    C0     = 14.2 + 731.0 / (1 + 62.5 * q)
    return L0 / (L0 + C0 * q**2)


def power_spectrum_primordial(k):
    ns     = 0.9665
    k_piv  = 0.05
    As     = 2.105e-9
    return As * (k / k_piv)**ns


def power_spectrum_linear(k):
    T  = transfer_EH(k)
    Pk = power_spectrum_primordial(k) * k * T**2
    return Pk


# ── IC generation ─────────────────────────────────────────────────────────────

def generate_ics():
    os.makedirs(OUT_DIR, exist_ok=True)
    N     = NSIDE
    a     = A_INIT
    rng   = np.random.default_rng(SEED)

    D_init = growth_factor(a)
    H_init = Hubble(a)
    f_init = growth_rate(a)

    # wavenumbers
    kx = np.fft.fftfreq(N, d=L_BOX/N) * 2*np.pi
    KX, KY = np.meshgrid(kx, kx, indexing='ij')
    K  = np.sqrt(KX**2 + KY**2)

    # power spectrum amplitude normalised to SIGMA8
    Pk_raw   = np.where(K > 0, power_spectrum_linear(np.where(K>0, K, 1)), 0)
    # top-hat filter for sigma8 normalisation (approximate)
    R8  = 8.0 / h_hub
    W8  = np.where(K*R8 > 0, 3*(np.sin(K*R8) - K*R8*np.cos(K*R8)) / (K*R8)**3, 1)
    sig2_raw = np.sum(Pk_raw * W8**2) * (2*np.pi/L_BOX)**2 / (2*np.pi)**2
    amp = (SIGMA8 / np.sqrt(sig2_raw))**2

    # random phases
    white   = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    delta_k = white * np.sqrt(np.where(K>0, Pk_raw * amp, 0) * N**4 / L_BOX**2)
    delta_k[0, 0] = 0.0

    # Zeldovich displacement
    K2_safe = np.where(K > 0, K**2, 1.0)
    phi_k   = -delta_k / K2_safe
    phi_k[0, 0] = 0.0

    psi_x = np.fft.ifftn(-1j * KX * phi_k).real * D_init
    psi_y = np.fft.ifftn(-1j * KY * phi_k).real * D_init

    # grid
    gx = np.linspace(0, L_BOX, N, endpoint=False) + L_BOX / N / 2
    GX, GY = np.meshgrid(gx, gx, indexing='ij')
    pos_x = (GX + psi_x) % L_BOX
    pos_y = (GY + psi_y) % L_BOX

    vel_x = np.sqrt(a) * H_init * f_init * psi_x / D_init * D_init   # = sqrt(a)*H*f*D*Psi0
    vel_y = np.sqrt(a) * H_init * f_init * psi_y / D_init * D_init

    # Actually: vel = sqrt(a)*H*f*D*Psi0 = sqrt(a)*H*f*psi  (psi already includes D)
    vel_x = np.sqrt(a) * H_init * f_init * psi_x
    vel_y = np.sqrt(a) * H_init * f_init * psi_y

    print(f"sigma8_actual ≈ {np.std(np.fft.ifftn(delta_k).real):.4f}")
    print(f"rms disp: {np.std(psi_x):.4f} Mpc  ({np.std(psi_x)/(L_BOX/N):.4e} × cellsize)")
    print(f"rms vel:  {np.std(vel_x):.4f} km/s")

    pos = np.stack([pos_x.ravel(), pos_y.ravel()], axis=1).astype(np.float32)
    vel = np.stack([vel_x.ravel(), vel_y.ravel()], axis=1).astype(np.float32)
    ids = np.arange(1, N*N+1, dtype=np.int32)

    # nbody2d momentum
    mom_x = a**1.5 * vel_x
    mom_y = a**1.5 * vel_y
    mom   = np.stack([mom_x.ravel(), mom_y.ravel()], axis=1).astype(np.float32)

    # ── Gadget format-1 IC ────────────────────────────────────────────────
    npart   = np.array([0, N*N, 0, 0, 0, 0], dtype=np.int32)
    masstab = np.zeros(6)
    masstab[1] = OMEGA_M * (3*H0_INT**2 / (8*np.pi*4.302e-3)) * L_BOX**2 / (N*N) * 1e-10
    # crude mass; exact value from init.c check
    # ρ_crit = 3H²/(8πG), in h²M☉/Mpc³: ρ_crit ~ 2.775e11 h² M☉/Mpc³
    rho_crit_h2 = 2.775e11  # M_sun/Mpc³/h² for H0=100
    masstab[1]  = OMEGA_M * rho_crit_h2 * h_hub**2 * L_BOX**2 / (N*N) * 1e-10  # 10^10 M_sun

    boxsize = np.array([L_BOX, L_BOX, 0.0])

    hdr = struct.pack('6i 6d d d i i 6I i i d d d d i i 6I i 60s',
        *npart, *masstab,
        A_INIT,        # time
        0.0,           # redshift
        0,             # flag_sfr
        0,             # flag_feedback
        *[N*N,0,0,0,0,0],  # npartTotal
        0,             # flag_cooling
        1,             # num_files
        L_BOX,         # BoxSize
        OMEGA_M,       # Omega0
        OMEGA_L,       # OmegaLambda
        H0_INT,        # HubbleParam
        0,             # flag_stellarage
        0,             # flag_metals
        *[0,0,0,0,0,0],# npartTotalHighWord
        0,             # flag_entropy
        b' '*60,       # fill
    )
    assert len(hdr) == 256

    ic_file = os.path.join(OUT_DIR, 'ic_linear.dat')
    with open(ic_file, 'wb') as f:
        def write_block(data_bytes):
            n = len(data_bytes)
            f.write(struct.pack('i', n))
            f.write(data_bytes)
            f.write(struct.pack('i', n))

        write_block(hdr)
        write_block(pos.tobytes())
        write_block(vel.tobytes())
        write_block(ids.tobytes())

    print(f"Gadget IC written: {ic_file}")

    # ── nbody2d IC ───────────────────────────────────────────────────────
    npz_file = os.path.join(OUT_DIR, 'ic_nbody2d_linear.npz')
    np.savez(npz_file,
             pos=pos, mom=mom,
             a_init=np.float32(A_INIT), L_box=np.float32(L_BOX),
             omega_m=np.float32(OMEGA_M), omega_l=np.float32(OMEGA_L),
             H0=np.float32(H0_INT))
    print(f"nbody2d IC written: {npz_file}")

    # ── Gadget parameter file ─────────────────────────────────────────────
    soft = L_BOX / (40 * NSIDE)
    snap_list = os.path.join(OUT_DIR, 'snap_list.txt')
    with open(snap_list, 'w') as f:
        for sa in SNAP_A[SNAP_A > A_INIT]:
            f.write(f"{sa:.4f}\n")

    param = os.path.join(OUT_DIR, 'param_linear.txt')
    with open(param, 'w') as f:
        f.write(f"""\
InitCondFile       {OUT_DIR}/ic_linear.dat
OutputDir          {OUT_DIR}/snap_gadget
EnergyFile         energy.txt
InfoFile           info.txt
TimingsFile        timings.txt
CpuFile            cpu.txt
RestartFile        restart

CPU_TimeBetRestartFile   3600.0
TimeBetStatistics        0.1
LevelDomainDecomp        3

TimeBegin           {A_INIT}
TimeMax             {SNAP_A[-1]:.4f}
Omega0              {OMEGA_M}
OmegaLambda         {OMEGA_L}
OmegaBaryon         0.0
HubbleParam         {H0_INT}
BoxSize             {L_BOX}

OutputListOn        1
OutputListFilename  {snap_list}

TimeBetSnapshot     0.1
TimeOfFirstSnapshot 0.0

CpuTimeBetRestartFile   3600.0

ErrTolIntAccuracy    0.025
MaxRMSDisplacementFac 0.25
CourantFac           0.15
MaxSizeTimestep      0.05
MinSizeTimestep      0.0

ErrTolTheta          0.5
TypeOfOpeningCriterion 1
ErrTolForceAcc       0.005

TreeDomainUpdateFrequency 0.1

PartAllocFactor      1.6
TreeAllocFactor      0.8
BufferSize           100

UnitLength_in_cm          3.085678e24
UnitMass_in_g             1.989e43
UnitVelocity_in_cm_per_s  1e5

GravityConstantInternal   0
MinGasHsmlFractional      0.25
SofteningGas              0
SofteningHalo             {soft:.6f}
SofteningDisk             0
SofteningBulge            0
SofteningStars            0
SofteningBndry            0
SofteningGasMaxPhys       0
SofteningHaloMaxPhys      {soft:.6f}
SofteningDiskMaxPhys      0
SofteningBulgeMaxPhys     0
SofteningStarsMaxPhys     0
SofteningBndryMaxPhys     0
MaxNumNgbDeviation    2
DesNumNgb             64
ArtBulkViscConst      0.8
InitGasTemp           100
MinGasTemp            0
""")
    print(f"Gadget param written: {param}")
    os.makedirs(os.path.join(OUT_DIR, 'snap_gadget'), exist_ok=True)
    return pos, mom, A_INIT


# ── nbody2d cosmology + solver ────────────────────────────────────────────────

from dataclasses import dataclass

@dataclass
class Cosmology:
    H0: float
    OmegaM: float
    OmegaL: float

    @property
    def G(self):
        return 1.5 * self.OmegaM * self.H0**2

    def da(self, a):
        return self.H0 * a * np.sqrt(self.OmegaL + self.OmegaM * a**-3)


class PoissonVlasov2:
    def __init__(self, box, cosmology, particle_mass):
        self.box = box
        self.cosmology = cosmology
        self.particle_mass = particle_mass
        self.delta = np.zeros(self.box.shape, dtype='f8')
        self._kernel = Potential()(self.box.K)

    def positionEquation(self, s):
        a  = s.time;  da = self.cosmology.da(a)
        return s.momentum / (s.time**2 * da)

    def momentumEquation(self, s):
        a  = s.time;  da = self.cosmology.da(a)
        x_grid = s.position / self.box.res
        self.delta.fill(0.0)
        md_cic_2d(self.box.shape, x_grid, self.delta)
        self.delta *= self.particle_mass;  self.delta -= 1.0
        delta_f = np.fft.fftn(self.delta)
        phi = np.fft.ifftn(delta_f * self._kernel).real * self.cosmology.G / a
        acc_x = Interp2D(gradient_2nd_order(phi, 0))
        acc_y = Interp2D(gradient_2nd_order(phi, 1))
        acc = np.c_[acc_x(x_grid), acc_y(x_grid)] / self.box.res
        return -acc / da


def run_nbody2d():
    from functools import partial
    ic_file = os.path.join(OUT_DIR, 'ic_nbody2d_linear.npz')
    out_dir = os.path.join(OUT_DIR, 'snap_nbody2d')
    os.makedirs(out_dir, exist_ok=True)

    data   = np.load(ic_file)
    pos    = data['pos'].astype(np.float64)
    mom    = data['mom'].astype(np.float64)
    a_init = float(data['a_init'])
    L      = float(data['L_box'])
    N      = int(round(np.sqrt(len(pos))))

    cosmo = Cosmology(H0=H0_INT, OmegaM=OMEGA_M, OmegaL=OMEGA_L)
    force_N = N * 2
    box_f   = Box(2, force_N, L)
    pm      = float(force_N**2) / float(N**2)   # = 4
    system  = PoissonVlasov2(box_f, cosmo, pm)
    state   = State(time=a_init, position=pos.copy(), momentum=mom.copy())

    da_step  = 0.0005
    snap_a   = SNAP_A[SNAP_A > a_init]
    stepper  = partial(leap_frog, da_step, system)

    snap_idx = 0;  a_curr = a_init

    def save(s, sa):
        fname = os.path.join(out_dir, f'snap_a{sa:.4f}.npz')
        np.savez(fname, pos=s.position.astype(np.float32),
                 mom=s.momentum.astype(np.float32), a=np.float32(s.time))
        print(f"  nbody2d saved a={s.time:.4f}")

    step = 0
    while a_curr < snap_a[-1] + 0.5 * da_step:
        if snap_idx < len(snap_a) and a_curr >= snap_a[snap_idx] - 0.5 * da_step:
            save(state, snap_a[snap_idx]);  snap_idx += 1
        if a_curr >= snap_a[-1]:
            break
        state = stepper(state);  a_curr = state.time;  step += 1
    while snap_idx < len(snap_a):
        save(state, snap_a[snap_idx]);  snap_idx += 1
    print(f"Done. {step} steps, a={state.time:.4f}")


# ── comparison ────────────────────────────────────────────────────────────────

def cic_density(pos, L, ng=256):
    dx = L / ng
    rho = np.zeros((ng, ng))
    x = pos[:,0]/dx;  y = pos[:,1]/dx
    ix = np.floor(x).astype(int);  iy = np.floor(y).astype(int)
    fx = x - ix;  fy = y - iy
    for di in (0,1):
        for dj in (0,1):
            wx = (1-fx) if di==0 else fx
            wy = (1-fy) if dj==0 else fy
            np.add.at(rho, ((ix+di)%ng, (iy+dj)%ng), wx*wy)
    rho /= rho.mean()
    return rho - 1.0


def power_spectrum_2d(delta, L):
    ng = delta.shape[0]
    dk = 2*np.pi/L
    kx = np.fft.fftfreq(ng, d=L/ng) * 2*np.pi
    KX, KY = np.meshgrid(kx, kx, indexing='ij')
    K = np.sqrt(KX**2 + KY**2)
    k_bins = np.arange(0.5*dk, np.pi*ng/L + dk, dk)
    k_c    = 0.5*(k_bins[:-1] + k_bins[1:])
    P_k    = np.abs(np.fft.fft2(delta))**2 * (L/ng)**4
    P_bin  = np.zeros(len(k_c));  cnt = np.zeros(len(k_c), dtype=int)
    for i,(k0,k1) in enumerate(zip(k_bins[:-1], k_bins[1:])):
        m = (K>=k0)&(K<k1)
        if m.sum(): P_bin[i]=P_k[m].mean(); cnt[i]=m.sum()
    g = cnt > 0
    return k_c[g], P_bin[g]


def read_gadget2d_pos(fname):
    with open(fname, 'rb') as f:
        f.read(4); hdr = f.read(256); f.read(4)
        h = struct.unpack('6i 6d d d i i 6I i i d d d d i i 6I i 60s', hdr)
        n = h[1]; a = h[12]
        f.read(4)
        pos = np.frombuffer(f.read(n*2*4), dtype=np.float32).reshape(-1,2)
        f.read(4)
    return pos, a


def compare():
    gdir = os.path.join(OUT_DIR, 'snap_gadget')
    ndir = os.path.join(OUT_DIR, 'snap_nbody2d')
    pdir = os.path.join(OUT_DIR, 'plots')
    os.makedirs(pdir, exist_ok=True)

    # Collect Gadget snaps
    g = {}
    for fn in sorted(os.listdir(gdir)):
        if fn.startswith('snap_') and not fn.endswith('.png'):
            try:
                pos, a = read_gadget2d_pos(os.path.join(gdir, fn))
                g[round(a, 3)] = pos
            except Exception: pass

    # Collect nbody2d snaps
    nb = {}
    for fn in sorted(os.listdir(ndir)):
        if fn.endswith('.npz'):
            try:
                d = np.load(os.path.join(ndir, fn))
                nb[round(float(d['a']), 3)] = d['pos']
            except Exception: pass

    common = sorted(set(g) & set(nb))
    print(f"Common epochs: {common}")

    # Linear theory P(k) ∝ D(a)² * P_init
    D0 = growth_factor(common[0])

    ratios_mid_k = []
    a_list       = []

    fig, axes = plt.subplots(1, 2, figsize=(13,5))
    fig.suptitle('Linear test (σ8=0.001): P(k) ratio nbody2d / Gadget2-2d', fontsize=13)

    colors = plt.cm.viridis(np.linspace(0, 1, len(common)))

    for i, a in enumerate(common):
        kg, Pg   = power_spectrum_2d(cic_density(g[a],  L_BOX), L_BOX)
        kn, Pn   = power_spectrum_2d(cic_density(nb[a], L_BOX), L_BOX)

        axes[0].loglog(kg, Pg, '-',  color=colors[i], lw=1.5, label=f'Gadget a={a:.2f}')
        axes[0].loglog(kn, Pn, '--', color=colors[i], lw=1)

        Pn_i = np.interp(kg, kn, Pn)
        ratio = Pn_i / Pg
        axes[1].semilogx(kg, ratio, color=colors[i], lw=1.5, label=f'a={a:.2f}')

        # ratio at k~0.3 Mpc^-1
        k_mid = 0.3
        r_mid = np.interp(k_mid, kg, ratio)
        ratios_mid_k.append(r_mid)
        a_list.append(a)
        print(f"  a={a:.3f}  ratio at k={k_mid}: {r_mid:.4f}")

    axes[0].set_xlabel('k [Mpc$^{-1}$]')
    axes[0].set_ylabel('P(k) [Mpc²]')
    axes[0].set_title('P(k): solid=Gadget, dashed=nbody2d')
    axes[0].grid(True, alpha=0.3)

    axes[1].axhline(1, ls='--', color='k')
    axes[1].set_xlabel('k [Mpc$^{-1}$]')
    axes[1].set_ylabel('P_nbody2d / P_Gadget')
    axes[1].set_ylim(0, 3)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    outf = os.path.join(pdir, 'linear_test_pk.png')
    plt.savefig(outf, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {outf}")

    # Print ratio vs a at mid-k
    print("\n  a      P_n/P_g  (k~0.3 Mpc^-1)")
    for a, r in zip(a_list, ratios_mid_k):
        print(f"  {a:.3f}  {r:.4f}")


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen',     action='store_true')
    parser.add_argument('--nbody',   action='store_true')
    parser.add_argument('--gadget',  action='store_true')
    parser.add_argument('--compare', action='store_true')
    args = parser.parse_args()

    do_all = not (args.gen or args.nbody or args.gadget or args.compare)

    if args.gen or do_all:
        print("=== Generating linear ICs ===")
        generate_ics()

    if args.nbody or do_all:
        print("\n=== Running nbody2d ===")
        run_nbody2d()

    if args.compare or do_all:
        print("\n=== Comparing ===")
        compare()
