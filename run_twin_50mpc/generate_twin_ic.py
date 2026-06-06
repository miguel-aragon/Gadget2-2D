#!/usr/bin/env python3
"""
generate_twin_ic.py
-------------------
Generate twin initial conditions for Gadget2-2d and nbody2d.

Both codes start from IDENTICAL particle positions and consistent
initial momenta derived from the same LCDM Zeldovich displacement field.

Setup: 50 Mpc box, 256² particles, Planck 2018 cosmology, z_init=49 (a=0.02).

Outputs
-------
  twin_ic_gadget.dat   - Gadget format-1 IC file (for Gadget2-2d)
  twin_ic.param        - Gadget parameter file
  output_times.txt     - snapshot scale factors
  twin_ic_nbody2d.npz  - numpy IC for nbody2d:
                           pos  (N², 2) float32  [Mpc]
                           mom  (N², 2) float32  [km/s, nbody2d momentum convention]

Momentum convention
-------------------
Gadget IC velocity:  V_g = sqrt(a) H(a) f(a) D(a) Psi0  [km/s]
nbody2d momentum:    P   = a² v_c = a² H(a) f(a) D(a) Psi0  [km/s in code units]

At high z (a=0.02, f≈1):  P = a^{3/2} * V_g
Both codes use H0=100 km/s/Mpc internally.
"""

import numpy as np
import struct
import os
from scipy.integrate import quad

# ── Cosmological parameters (Planck 2018) ─────────────────────────────────
OMEGA_M = 0.3111
OMEGA_L = 0.6889
OMEGA_B = 0.0490
H0_INT  = 100.0       # km/s/Mpc  — Gadget's fixed internal H0
SIGMA8  = 10.0        # boosted for 2D structure formation
NS      = 0.9665
h_hub   = 0.6766      # cosmological h (only for EH transfer function)

# ── Simulation parameters ─────────────────────────────────────────────────
NSIDE   = 256
L_BOX   = 50.0        # Mpc
A_INIT  = 0.02        # z ≈ 49
A_FINAL = 1.00
SEED    = 42

# ── Gadget unit system ────────────────────────────────────────────────────
UNIT_LENGTH   = 3.085678e24   # cm  (1 Mpc)
UNIT_MASS     = 1.989e43      # g   (1e10 M_sun)
UNIT_VELOCITY = 1.0e5         # cm/s (1 km/s)


# ── Cosmological functions ────────────────────────────────────────────────

def hubble(a):
    """H(a) using Gadget's internal H0=100 km/s/Mpc."""
    return H0_INT * np.sqrt(OMEGA_M / a**3 + OMEGA_L)


def growth_factor(a_eval, n_steps=2000):
    """D(a) from Peebles integral, normalised D(1)=1."""
    a_arr = np.linspace(1e-4, max(float(a_eval), 1.0), n_steps)
    integrand = 1.0 / (a_arr * hubble(a_arr))**3
    D_arr = hubble(a_arr) * np.cumsum(integrand) * (a_arr[1] - a_arr[0])
    D_arr /= np.interp(1.0, a_arr, D_arr)
    return float(np.interp(float(a_eval), a_arr, D_arr))


def growth_rate(a):
    """f(a) = d ln D / d ln a ≈ OmegaM(a)^0.55 (Linder 2005)."""
    omega_m_a = OMEGA_M / (OMEGA_M + OMEGA_L * a**3)
    return float(omega_m_a**0.55)


# ── Transfer function (Eisenstein & Hu 1998, no-wiggles) ─────────────────

def transfer_eh_nowiggle(k_Mpc):
    k     = k_Mpc * h_hub
    Omh2  = OMEGA_M * h_hub**2
    Obh2  = OMEGA_B * h_hub**2
    T_cmb = 2.7255 / 2.7
    s     = 44.5 * np.log(9.83 / Omh2) / np.sqrt(1 + 10 * Obh2**0.75)
    aG    = np.exp(-OMEGA_B * (1 + np.sqrt(2 * h_hub) / OMEGA_M))
    Geff  = OMEGA_M * h_hub * (aG + (1 - aG) / (1 + (0.43 * k * s)**4))
    q     = np.maximum(k * T_cmb**2 / Geff, 1e-10)
    L0    = np.log(2 * np.e + 1.8 * q)
    C0    = 14.2 + 731.0 / (1 + 62.5 * q)
    return L0 / (L0 + C0 * q**2)


def power_shape(k_Mpc):
    """P_shape(k) = k^ns * T²(k), unnormalised."""
    T = transfer_eh_nowiggle(k_Mpc)
    return k_Mpc**NS * T**2


def sigma8_integral(A_amp):
    R8 = 8.0 / h_hub
    def integrand(k):
        x = k * R8
        W = 3 * (np.sin(x) - x * np.cos(x)) / x**3
        return k**2 * A_amp * power_shape(k) * W**2 / (2 * np.pi**2)
    s2, _ = quad(integrand, 1e-4 / R8, 1e4 / R8, limit=200)
    return np.sqrt(s2)


def find_amplitude(target=SIGMA8):
    A = 1.0
    for _ in range(60):
        s8 = sigma8_integral(A)
        A  = A * (target / s8)**2
    print(f"  σ_8 amplitude: A = {A:.6e}  (σ_8 = {sigma8_integral(A):.4f})")
    return A


# ── Zeldovich displacement field ──────────────────────────────────────────

def zeldovich_lcdm(N, L, A_amp, a_init, seed=42):
    """Return (psi_x, psi_y) in Mpc — the displacement field at D(a_init)."""
    rng = np.random.default_rng(seed)
    dx  = L / N

    kx      = np.fft.fftfreq(N, d=dx) * 2 * np.pi
    KX, KY  = np.meshgrid(kx, kx, indexing='ij')
    K2      = KX**2 + KY**2
    K_safe  = np.sqrt(np.where(K2 == 0, 1.0, K2))
    K2_safe = np.where(K2 == 0, 1.0, K2)

    D_init = growth_factor(a_init)
    Pk     = A_amp * D_init**2 * power_shape(K_safe)
    Pk[0, 0] = 0.0

    noise   = rng.standard_normal((N, N))
    noise_k = np.fft.fft2(noise)
    delta_k = np.sqrt(Pk) * noise_k
    delta_k[0, 0] = 0.0
    if N % 2 == 0:
        delta_k[N // 2, :] = 0.0
        delta_k[:, N // 2] = 0.0

    phi_k   = -delta_k / K2_safe;  phi_k[0, 0] = 0.0
    psi_x_k = -1j * KX * phi_k
    psi_y_k = -1j * KY * phi_k

    psi_x = np.fft.ifft2(psi_x_k).real * dx
    psi_y = np.fft.ifft2(psi_y_k).real * dx

    rms = np.sqrt(np.mean(psi_x**2 + psi_y**2))
    print(f"  rms displacement = {rms:.4f} Mpc = {rms/dx:.3f} × (L/N)")
    return psi_x, psi_y, D_init


# ── IC file writers ───────────────────────────────────────────────────────

def write_block(f, data_bytes):
    sz = len(data_bytes)
    f.write(struct.pack('i', sz))
    f.write(data_bytes)
    f.write(struct.pack('i', sz))


def write_gadget_ic(fname, pos, vel, ids, m_part, time, boxsize):
    N = pos.shape[0]
    npart = [0, N, 0, 0, 0, 0]
    mass  = [0.0, float(m_part), 0.0, 0.0, 0.0, 0.0]
    z = 1.0 / time - 1.0
    hdr = struct.pack(
        '6i 6d d d i i 6I i i d d d d i i 6I i 60s',
        *npart, *mass, time, z, 0, 0, *npart,
        0, 1, boxsize, OMEGA_M, OMEGA_L, h_hub,
        0, 0, *([0]*6), 0, b'\x00'*60)
    assert len(hdr) == 256
    with open(fname, 'wb') as f:
        write_block(f, hdr)
        write_block(f, pos.astype(np.float32).tobytes())
        write_block(f, vel.astype(np.float32).tobytes())
        write_block(f, ids.astype(np.int32).tobytes())
    print(f"  Gadget IC: {fname}  ({os.path.getsize(fname)/1024**2:.1f} MB)")


def write_param(param_file, ic_file, out_dir, boxsize, a_init, outlist_file):
    eps = 0.025 * boxsize / NSIDE
    content = f"""\
%--- Gadget-2D  LCDM  {boxsize} Mpc  {NSIDE}^2  (twin run) ---

InitCondFile              {os.path.abspath(ic_file)}
OutputDir                 {out_dir}
SnapshotFileBase          snap
EnergyFile                energy.txt
InfoFile                  info.txt
TimingsFile               timings.txt
CpuFile                   cpu.txt
RestartFile               restart

ICFormat                  1
SnapFormat                1

%--- Cosmology
ComovingIntegrationOn     1
Omega0                    {OMEGA_M}
OmegaBaryon               {OMEGA_B}
OmegaLambda               {OMEGA_L}
HubbleParam               {h_hub:.6f}
BoxSize                   {boxsize}

%--- Time integration
TimeBegin                 {a_init}
TimeMax                   {A_FINAL}
TimeBetSnapshot           1.1
TimeOfFirstSnapshot       0.04
OutputListOn              1
OutputListFilename        {os.path.abspath(outlist_file)}
TimeBetStatistics         0.05

CpuTimeBetRestartFile     3600
TimeLimitCPU              86400

%--- Force accuracy
ErrTolTheta               0.5
TypeOfOpeningCriterion    1
ErrTolForceAcc            0.002
TreeDomainUpdateFrequency 0.05

%--- Timestep
TypeOfTimestepCriterion   0
ErrTolIntAccuracy         0.025
MaxSizeTimestep           0.05
MinSizeTimestep           0.0
MaxRMSDisplacementFac     0.2

%--- Memory
PartAllocFactor           1.5
TreeAllocFactor           0.8
BufferSize                64

%--- Output
NumFilesPerSnapshot       1
NumFilesWrittenInParallel 1

%--- Gravity
GravityConstantInternal   0

UnitLength_in_cm          {UNIT_LENGTH:.6e}
UnitMass_in_g             {UNIT_MASS:.6e}
UnitVelocity_in_cm_per_s  {UNIT_VELOCITY:.6e}

%--- Softening (~{eps:.4f} Mpc = L/(40N))
SofteningGas              0.0
SofteningHalo             {eps:.6f}
SofteningDisk             0.0
SofteningBulge            0.0
SofteningStars            0.0
SofteningBndry            0.0
SofteningGasMaxPhys       0.0
SofteningHaloMaxPhys      {eps:.6f}
SofteningDiskMaxPhys      0.0
SofteningBulgeMaxPhys     0.0
SofteningStarsMaxPhys     0.0
SofteningBndryMaxPhys     0.0

%--- SPH (unused)
DesNumNgb                 33
MaxNumNgbDeviation        2
ArtBulkViscConst          0.8
CourantFac                0.15
InitGasTemp               0.0
MinGasTemp                0.0
MinGasHsmlFractional      0.1
PeriodicBoundariesOn      1
ResubmitOn                0
ResubmitCommand           none
"""
    with open(param_file, 'w') as f:
        f.write(content)
    print(f"  Param file: {param_file}  (softening = {eps:.4f} Mpc)")


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    here   = os.path.dirname(os.path.abspath(__file__))
    ic_g   = os.path.join(here, 'twin_ic_gadget.dat')
    ic_n   = os.path.join(here, 'twin_ic_nbody2d.npz')
    param  = os.path.join(here, 'twin_ic.param')
    outdir = os.path.join(here, 'output_gadget')
    outlist= os.path.join(here, 'output_times.txt')

    print("=" * 60)
    print(f"Twin ICs  —  {L_BOX} Mpc  ×  {NSIDE}² = {NSIDE**2:,} particles")
    print(f"Cosmology:  Ω_m={OMEGA_M}  Ω_Λ={OMEGA_L}  h={h_hub}")
    print(f"σ_8={SIGMA8}  n_s={NS}   a_init={A_INIT}  (z={1/A_INIT-1:.0f})")
    print("=" * 60)

    # Power spectrum amplitude
    print("\nFinding σ_8 normalisation...")
    A_amp  = find_amplitude(SIGMA8)
    D_init = growth_factor(A_INIT)
    f_init = growth_rate(A_INIT)
    H_init = hubble(A_INIT)
    print(f"  D(a_init) = {D_init:.5f}")
    print(f"  f(a_init) = {f_init:.5f}")
    print(f"  H(a_init) = {H_init:.2f} km/s/Mpc")

    # Displacement field
    print("\nGenerating Zeldovich displacement field...")
    psi_x, psi_y, D_init2 = zeldovich_lcdm(NSIDE, L_BOX, A_amp, A_INIT, seed=SEED)

    # Lagrangian grid
    dx   = L_BOX / NSIDE
    x_1d = (np.arange(NSIDE) + 0.5) * dx
    qx, qy = np.meshgrid(x_1d, x_1d, indexing='ij')

    # Positions (same for both codes)
    pos_x = (qx + psi_x) % L_BOX
    pos_y = (qy + psi_y) % L_BOX
    pos   = np.stack([pos_x, pos_y], axis=-1).reshape(-1, 2).astype(np.float32)
    ids   = np.arange(1, NSIDE**2 + 1, dtype=np.int32)

    # ── Gadget IC velocities ──────────────────────────────────────────────
    # V_ic = sqrt(a)*H(a)*f(a) * psi  (psi already includes D(a_init))
    vfac  = np.sqrt(A_INIT) * H_init * f_init
    vel_x = vfac * psi_x / D_init  # Psi0 = psi/D_init, then times vel factor
    vel_y = vfac * psi_y / D_init
    # Equivalently: vel = sqrt(a)*H(a)*f(a)*D(a)*Psi0 = vfac*psi_x (since psi_x = D*Psi0)
    vel_x = vfac * psi_x   # km/s
    vel_y = vfac * psi_y
    vel   = np.stack([vel_x, vel_y], axis=-1).reshape(-1, 2).astype(np.float32)

    print(f"  Gadget vel factor: sqrt(a)*H*f = {vfac:.4f} km/s/Mpc")
    print(f"  rms Gadget vel    = {np.sqrt(np.mean(vel**2)):.2f} km/s")

    # Particle mass for Gadget2-2d (from 2D check_omega)
    G_int    = 6.672e-8 * UNIT_MASS / (UNIT_LENGTH * UNIT_VELOCITY**2)
    rho_crit = 3 * H0_INT**2 / (8 * np.pi * G_int)
    M_total  = OMEGA_M * rho_crit * L_BOX**2
    m_part   = M_total / NSIDE**2
    print(f"  Particle mass     = {m_part:.6f}  1e10 Msun")
    print(f"  Ω check           = {(M_total/L_BOX**2)/rho_crit:.6f}  (target {OMEGA_M})")

    # ── nbody2d momenta ───────────────────────────────────────────────────
    # P_nbody2d = a_init^{3/2} * V_gadget
    # This follows from P = a² * v_c = a² * H*f*D*Psi0
    # and V_gadget = sqrt(a)*H*f*D*Psi0 → P = a^{3/2} * V_gadget
    mom_fac = A_INIT**1.5
    mom_x   = mom_fac * vel_x   # km/s  (nbody2d internal units)
    mom_y   = mom_fac * vel_y
    mom     = np.stack([mom_x, mom_y], axis=-1).reshape(-1, 2).astype(np.float32)
    print(f"\n  nbody2d momentum factor: a^1.5 = {mom_fac:.6f}")
    print(f"  rms nbody2d momentum  = {np.sqrt(np.mean(mom**2)):.4f} km/s")

    # ── Snapshot times ────────────────────────────────────────────────────
    snap_a = np.concatenate([
        np.arange(0.05, 0.301, 0.05),   # a = 0.05, 0.10, ..., 0.30
        np.arange(0.40, 1.001, 0.10),   # a = 0.40, 0.50, ..., 1.00
    ])
    with open(outlist, 'w') as f:
        for a in snap_a:
            f.write(f"{a:.4f}\n")
    print(f"\n  {len(snap_a)} snapshots: a = {', '.join(f'{a:.2f}' for a in snap_a)}")

    # ── Write files ───────────────────────────────────────────────────────
    print("\nWriting files...")
    write_gadget_ic(ic_g, pos, vel, ids, m_part, A_INIT, L_BOX)
    write_param(param, ic_g, outdir, L_BOX, A_INIT, outlist)

    np.savez(ic_n, pos=pos, mom=mom, a_init=np.float32(A_INIT),
             L_box=np.float32(L_BOX), omega_m=np.float32(OMEGA_M),
             omega_l=np.float32(OMEGA_L), H0=np.float32(H0_INT))
    print(f"  nbody2d IC: {ic_n}")

    print("\n" + "=" * 60)
    print("Done.")
    print(f"\nRun Gadget2-2d:")
    print(f"  cd {here}")
    print(f"  ../Gadget2-2d/Gadget2-2d {param}")
    print(f"\nRun nbody2d:")
    print(f"  cd {here}")
    print(f"  python run_nbody2d_twin.py")
    print("=" * 60)


if __name__ == '__main__':
    main()
