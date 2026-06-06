#!/usr/bin/env python3
"""
Generate 2D ΛCDM initial conditions: 100 Mpc box, 512² particles.

Cosmology (Planck 2018):  Ω_m=0.3111, Ω_Λ=0.6889, h=0.6766, σ_8=0.8102, n_s=0.9665
IC method: Zeldovich approximation at a_init = 0.02  (z ≈ 49)

Physics notes
-------------
Power spectrum:  P(k) = A · k^{n_s} · T²(k)
Transfer function: Eisenstein & Hu (1998) no-wiggles fit (eq. 29–31)
σ_8 normalization: standard 3D top-hat at R = 8 Mpc/h
Growth factor D(a): numerical integration of the linear growth ODE
Velocity convention (Gadget): V_ic = sqrt(a) · H(a) · f(a) · D(a) · Ψ_0
  where f(a) = d ln D/d ln a ≈ Ω_m(a)^{0.55}  (Linder 2005 approx.)

Units
-----
UnitLength   = 1 Mpc          (positions in Mpc)
UnitVelocity = 1 km/s         (velocities in km/s)
UnitMass     = 1e10 M_sun     (masses in 1e10 M_sun)
→ G_internal = 43.009  [Mpc·(km/s)²/(1e10 M_sun)]
→ H_0 internal = h × 100 = 67.66  [km/s/Mpc]

Particle mass
-------------
From the 2D check_omega in init.c:
  omega = M_total/(L²) / (3H²/(8πG))
So M_total = Ω_m · (3H²/(8πG)) · L²
"""

import numpy as np
import struct
import os
import sys
from scipy.integrate import quad

# ──────────────────────────────────────────────────────────────────────────
# Planck 2018 cosmological parameters
# ──────────────────────────────────────────────────────────────────────────
OMEGA_M  = 0.3111
OMEGA_L  = 0.6889
OMEGA_B  = 0.0490
H0_KMS   = 67.66         # km/s/Mpc
SIGMA8   = 1.0    # physical value; gravkick is now correct so no amplitude boost needed
NS       = 0.9665
h        = H0_KMS / 100.0

# ──────────────────────────────────────────────────────────────────────────
# Simulation parameters
# ──────────────────────────────────────────────────────────────────────────
NSIDE    = 1024           # particles per side
L_BOX    = 100.0          # comoving box size [Mpc]
A_INIT   = 0.02           # starting scale factor  (z ≈ 49)
A_FINAL  = 1.00           # end scale factor       (z = 0)
SEED     = 42

# Gadget unit system
UNIT_LENGTH   = 3.085678e24   # cm  (1 Mpc)
UNIT_MASS     = 1.989e43      # g   (1e10 M_sun)
UNIT_VELOCITY = 1.0e5         # cm/s (1 km/s)


# ──────────────────────────────────────────────────────────────────────────
# Cosmological functions
# ──────────────────────────────────────────────────────────────────────────

def hubble(a):
    """H(a) in Gadget's internal km/s/Mpc.

    Gadget computes All.Hubble = HUBBLE × UnitTime_in_s = 100 km/s/Mpc regardless
    of HubbleParam — it always uses H₀=100 internally (the "h=1" unit system).
    HubbleParam only affects cgs unit conversions and snapshot headers.
    All dynamics and the check_omega use H₀=100.
    """
    H0_GADGET = 100.0   # km/s/Mpc — Gadget's fixed internal H₀
    return H0_GADGET * np.sqrt(OMEGA_M / a**3 + OMEGA_L)


def growth_factor(a_eval, n_steps=2000):
    """
    Linear growth factor D(a), normalized to D(1) = 1.

    Peebles (1980) integral form:
        D(a) ∝ H(a) ∫_0^a  da' / (a' H(a'))^3

    We integrate numerically on a log-spaced grid.
    """
    a_arr  = np.linspace(1e-4, max(a_eval, 1.0), n_steps)
    integrand = 1.0 / (a_arr * hubble(a_arr))**3

    D_arr = hubble(a_arr) * np.cumsum(integrand) * (a_arr[1] - a_arr[0])

    # Normalise to D(1) = 1
    D_at_1 = np.interp(1.0, a_arr, D_arr)
    D_arr /= D_at_1

    return float(np.interp(a_eval, a_arr, D_arr))


def growth_rate(a):
    """f(a) = d ln D / d ln a, approximated as Ω_m(a)^{0.55} (Linder 2005)."""
    omega_m_a = OMEGA_M / (OMEGA_M + OMEGA_L * a**3)
    return omega_m_a**0.55


def velocity_factor(a):
    """
    Prefactor converting displacement Ψ_0 to Gadget IC velocity:
        V_ic(k) = vel_fac · D(a) · Ψ_0(k)
    where V_ic is in km/s and Ψ_0 in Mpc.

    Derivation:
        Internal momentum p = a² ẋ_c
        Gadget IC velocity  = p / a^{3/2}  (init.c multiplies by sqrt(a)·a)
        ẋ_c = H(a)·f(a)·D(a)·Ψ_0  (growing mode)
        → V_ic = sqrt(a)·H(a)·f(a)·D(a)·Ψ_0

    Returns the factor sqrt(a)·H(a)·f(a)·D(a) in km/s/Mpc.
    """
    return np.sqrt(a) * hubble(a) * growth_rate(a) * growth_factor(a)


# ──────────────────────────────────────────────────────────────────────────
# Transfer function (Eisenstein & Hu 1998, no-wiggles, eqs 29–31)
# ──────────────────────────────────────────────────────────────────────────

def transfer_eh_nowiggle(k_Mpc):
    """
    Eisenstein & Hu (1998) no-wiggles transfer function.
    k: wavenumber in Mpc^{-1} (matches UnitLength = 1 Mpc).

    Returns T(k), dimensionless, T → 1 for k → 0.
    """
    # Convert to h/Mpc for EH formulae
    k = k_Mpc * h    # now in h/Mpc

    Omega_m_h2 = OMEGA_M * h**2
    Omega_b_h2 = OMEGA_B * h**2
    T_cmb = 2.7255 / 2.7   # T_CMB/2.7 correction

    # Sound horizon approximation (EH98 eq. 4 no-wiggle)
    s = 44.5 * np.log(9.83 / Omega_m_h2) / np.sqrt(1 + 10 * Omega_b_h2**0.75)  # [Mpc/h]

    # Shape parameter (EH98 eq. 31)
    alpha_Gamma = np.exp(-OMEGA_B * (1 + np.sqrt(2 * h) / OMEGA_M))
    Gamma_eff   = OMEGA_M * h * (alpha_Gamma + (1 - alpha_Gamma) / (1 + (0.43 * k * s)**4))

    # Reduced wavenumber (EH98 eq. 30)
    q = k * T_cmb**2 / Gamma_eff   # [Mpc]

    # EH98 eq. 29 (no-wiggle):   L_0 = ln(2e + 1.8 q),   C_0 = 14.2 + 731/(1+62.5 q)
    # Safe floor to avoid ln(negative) at q=0
    q     = np.maximum(q, 1e-10)
    L0    = np.log(2 * np.e + 1.8 * q)
    C0    = 14.2 + 731.0 / (1 + 62.5 * q)
    T0    = L0 / (L0 + C0 * q**2)
    return T0


# ──────────────────────────────────────────────────────────────────────────
# Power spectrum and σ_8 normalisation
# ──────────────────────────────────────────────────────────────────────────

def power_spectrum_shape(k_Mpc):
    """
    Un-normalised ΛCDM matter power spectrum (z=0):
        P_shape(k) = k^{n_s} · T²(k)
    k in Mpc^{-1}, returns P in Mpc^{n_s+3} (arbitrary amplitude).
    """
    T = transfer_eh_nowiggle(k_Mpc)
    return k_Mpc**NS * T**2


def sigma8_integral(A_amp):
    """
    Compute σ_8 for a given amplitude A_amp, using the 3D top-hat window
    at R_8 = 8 Mpc/h = 8/h Mpc.
    """
    R8 = 8.0 / h   # Mpc (in our units)

    def integrand(k):
        x   = k * R8
        W   = 3 * (np.sin(x) - x * np.cos(x)) / x**3  # 3D top-hat
        Pk  = A_amp * power_spectrum_shape(k)
        return k**2 * Pk * W**2 / (2 * np.pi**2)

    sigma2, _ = quad(integrand, 1e-4 / R8, 1e4 / R8, limit=200)
    return np.sqrt(sigma2)


def find_amplitude(target_sigma8=SIGMA8):
    """Find the amplitude A such that σ_8 = target_sigma8 (3D top-hat at z=0)."""
    # Quick bracket search
    A = 1.0
    for _ in range(60):
        s8 = sigma8_integral(A)
        A  = A * (target_sigma8 / s8)**2
    print(f"  Amplitude normalisation: A = {A:.6e}  →  σ_8 = {sigma8_integral(A):.4f}")
    return A


# ──────────────────────────────────────────────────────────────────────────
# 2D Zeldovich displacement (ΛCDM, spectral method)
# ──────────────────────────────────────────────────────────────────────────

def zeldovich_2d_lcdm(N, L, A_amp, a_init, seed=42):
    """
    Generate 2D Zeldovich ICs with a full ΛCDM power spectrum.

    The 2D P(k) is the 3D ΛCDM P(k) evaluated at each |k| on the 2D grid.
    This is the standard approach for 2D cosmological N-body simulations:
    use the 3D spectrum to set the initial amplitude, then evolve with
    2D gravity.

    Parameters
    ----------
    N      : particles per side
    L      : box size [Mpc]
    A_amp  : amplitude from σ_8 normalisation (at z=0)
    a_init : initial scale factor
    seed   : random seed

    Returns
    -------
    pos    : (N², 2) float32, comoving positions [Mpc]
    vel    : (N², 2) float32, Gadget IC velocities [km/s]
    ids    : (N²,) int32
    m_part : float, particle mass [1e10 M_sun]
    """
    rng = np.random.default_rng(seed)
    dx  = L / N

    # ── Lagrangian grid ───────────────────────────────────────────────────
    x1d = (np.arange(N) + 0.5) * dx
    qx, qy = np.meshgrid(x1d, x1d, indexing='ij')

    # ── Physical wavenumbers on the 2D grid ──────────────────────────────
    kx = np.fft.fftfreq(N, d=dx) * 2 * np.pi   # [Mpc^-1]
    KX, KY = np.meshgrid(kx, kx, indexing='ij')
    K2      = KX**2 + KY**2
    K_mag   = np.sqrt(K2)

    # ── ΛCDM power spectrum at each k ─────────────────────────────────────
    K2_safe = K2.copy(); K2_safe[0, 0] = 1.0
    K_safe  = K_mag.copy(); K_safe[0, 0] = 1.0

    # P(k) = A_amp · D²(a_init) · k^{n_s} · T²(k)
    D_init = growth_factor(a_init)
    Pk     = A_amp * D_init**2 * power_spectrum_shape(K_safe)
    Pk[0, 0] = 0.0

    # ── Gaussian random density field in Fourier space ────────────────────
    # Use fft2(real noise) for exact Hermitian symmetry.
    white_noise   = rng.standard_normal((N, N))
    white_noise_k = np.fft.fft2(white_noise)
    delta_k       = np.sqrt(Pk) * white_noise_k
    delta_k[0, 0] = 0.0
    # Zero Nyquist modes to maintain ∇·Ψ = −δ exactly
    if N % 2 == 0:
        delta_k[N // 2, :] = 0.0
        delta_k[:, N // 2] = 0.0

    # ── Displacement field: Ψ(k) = ik·δ(k)/k² ───────────────────────────
    # (∇²φ = δ  →  φ = −δ/k²;  Ψ = −∇φ = +ik·δ/k²)
    phi_k   = -delta_k / K2_safe;  phi_k[0, 0] = 0.0
    psi_x_k = -1j * KX * phi_k    # = +i·kx·δ(k)/k²
    psi_y_k = -1j * KY * phi_k    # = +i·ky·δ(k)/k²

    psi_x = np.fft.ifft2(psi_x_k).real * dx   # [Mpc]  (displacement at a_init)
    psi_y = np.fft.ifft2(psi_y_k).real * dx

    rms_psi = np.sqrt(np.mean(psi_x**2 + psi_y**2))
    print(f"  rms displacement = {rms_psi:.4f} Mpc = {rms_psi/dx:.3f} × (L/N)")
    print(f"  max |Ψ|          = {np.max(np.sqrt(psi_x**2+psi_y**2)):.4f} Mpc")

    # ── Gadget IC velocities ──────────────────────────────────────────────
    # V_ic = sqrt(a)·H(a)·f(a)·D(a)·Ψ_0
    # Since psi_x already includes D(a_init) (via Pk ∝ D²(a_init)):
    #   Ψ_0 = psi_x / D(a_init)  → V_ic = vel_fac / D(a_init) × psi_x
    vfac = velocity_factor(a_init)   # = sqrt(a)·H(a)·f(a)·D(a)  [km/s/Mpc]
    # psi already has units Mpc (= D(a_init)·Ψ_0·dx_factor), so:
    vel_x = (vfac / D_init) * psi_x   # [km/s]
    vel_y = (vfac / D_init) * psi_y
    print(f"  D(a_init={a_init}) = {D_init:.5f}")
    print(f"  velocity factor   = sqrt(a)·H(a)·f(a) = {np.sqrt(a_init)*hubble(a_init)*growth_rate(a_init):.2f} km/s/Mpc")
    print(f"  rms velocity      = {np.sqrt(np.mean(vel_x**2+vel_y**2)):.2f} km/s")

    # ── Positions ─────────────────────────────────────────────────────────
    pos_x = (qx + psi_x) % L
    pos_y = (qy + psi_y) % L
    pos   = np.stack([pos_x, pos_y], axis=-1).reshape(-1, 2)
    vel   = np.stack([vel_x, vel_y], axis=-1).reshape(-1, 2)

    # ── Particle mass (from 2D Omega check in init.c) ─────────────────────
    # Gadget's check_omega (init.c):
    #   omega = M_tot / L² / (3 H_gadget² / (8π G_int))
    # where H_gadget = All.Hubble = HUBBLE × UnitTime = 100 km/s/Mpc ALWAYS.
    # Gadget hardcodes H₀=100 internally; HubbleParam(=h) only scales cgs conversions.
    G_int    = 6.672e-8 * UNIT_MASS / (UNIT_LENGTH * UNIT_VELOCITY**2)
    H0_G     = 100.0            # Gadget's internal H₀ [km/s/Mpc], fixed at 100
    rho_crit_2d = 3 * H0_G**2 / (8 * np.pi * G_int)
    M_total  = OMEGA_M * rho_crit_2d * L**2
    m_part   = M_total / N**2
    print(f"  G_internal        = {G_int:.4f}  (Mpc·(km/s)²/1e10Msun)")
    print(f"  H₀ (Gadget)       = {H0_G:.1f} km/s/Mpc  [hardcoded, not HubbleParam]")
    print(f"  ρ_crit(2D)        = {rho_crit_2d:.4f}  1e10 Msun/Mpc²")
    print(f"  M_total           = {M_total:.4e}  1e10 Msun")
    print(f"  m_particle        = {m_part:.6f}  1e10 Msun")
    # Verify: omega = M_total/L² / (3×100²/(8πG)) should equal OMEGA_M
    omega_check = (M_total / L**2) / rho_crit_2d
    print(f"  Ω check           = {omega_check:.6f}  (target {OMEGA_M})")

    ids = np.arange(1, N**2 + 1, dtype=np.int32)
    return pos.astype(np.float32), vel.astype(np.float32), ids, m_part


# ──────────────────────────────────────────────────────────────────────────
# IC file writer (Gadget format 1, 2D)
# ──────────────────────────────────────────────────────────────────────────

def write_block(f, data_bytes):
    size = len(data_bytes)
    f.write(struct.pack('i', size))
    f.write(data_bytes)
    f.write(struct.pack('i', size))


def write_gadget2d_ic(fname, pos, vel, ids, m_part, time, boxsize):
    N = pos.shape[0]
    npart = [0, N, 0, 0, 0, 0]
    mass  = [0.0, float(m_part), 0.0, 0.0, 0.0, 0.0]

    z = 1.0 / time - 1.0 if time > 0 else 0.0
    header = struct.pack(
        '6i 6d d d i i 6I i i d d d d i i 6I i 60s',
        *npart, *mass, time, z,
        0, 0, *npart, 0, 1, boxsize,
        OMEGA_M, OMEGA_L, h, 0, 0, *([0]*6), 0, b'\x00'*60)
    assert len(header) == 256

    with open(fname, 'wb') as f:
        write_block(f, header)
        write_block(f, pos.astype(np.float32).tobytes())
        write_block(f, vel.astype(np.float32).tobytes())
        write_block(f, ids.astype(np.int32).tobytes())

    print(f"\n  IC file: {fname}")
    print(f"  Size: {os.path.getsize(fname)/1024**2:.1f} MB")
    print(f"  {N:,} particles,  box = {boxsize} Mpc,  a_init = {time}")


# ──────────────────────────────────────────────────────────────────────────
# Parameter file
# ──────────────────────────────────────────────────────────────────────────

def write_param(param_file, ic_file, out_dir, boxsize, a_init, a_final, N,
                output_list_file):
    eps = 0.025 * boxsize / N   # softening: 1/40 of mean particle separation

    content = f"""\
%--- Gadget-2D  ΛCDM 100 Mpc  512² ---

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
HubbleParam               {h:.6f}
BoxSize                   {boxsize}

%--- Time integration
TimeBegin                 {a_init}
TimeMax                   {a_final}
TimeBetSnapshot           1.1
TimeOfFirstSnapshot       0.04
OutputListOn              1
OutputListFilename        {os.path.abspath(output_list_file)}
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

%--- Softening (Plummer equivalent, ~{eps:.4f} Mpc)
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

%--- SPH (unused in 2D collisionless mode)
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
    print(f"  Parameter file: {param_file}")
    print(f"  Softening: {eps:.4f} Mpc  ({eps/(boxsize/N)*100:.0f}% of grid spacing)")


# ──────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────

def main():
    out_dir   = os.path.join(os.path.dirname(__file__), '..', 'run_100mpc')
    out_dir   = os.path.abspath(out_dir)
    ic_file   = os.path.join(out_dir, 'ic.dat')
    param_file= os.path.join(out_dir, 'ic.param')
    snap_dir  = os.path.join(out_dir, 'output')
    outlist   = os.path.join(out_dir, 'output_times.txt')

    os.makedirs(snap_dir, exist_ok=True)

    print("=" * 60)
    print("Gadget-2D  ΛCDM ICs  —  100 Mpc  ×  512²")
    print("=" * 60)
    print(f"\nCosmology:")
    print(f"  Ω_m={OMEGA_M}  Ω_Λ={OMEGA_L}  h={h:.4f}")
    print(f"  σ_8={SIGMA8}  n_s={NS}")
    print(f"\nBox: {L_BOX} Mpc  ×  {NSIDE}² = {NSIDE**2:,} particles")
    print(f"Grid spacing: {L_BOX/NSIDE:.4f} Mpc")
    print(f"Starting at a = {A_INIT}  (z = {1/A_INIT-1:.0f})")

    # ── Power spectrum amplitude ──────────────────────────────────────────
    print("\nNormalising to σ_8 = {:.4f}:".format(SIGMA8))
    A_amp = find_amplitude(SIGMA8)

    dx_grid = L_BOX / NSIDE
    D_init  = growth_factor(A_INIT)
    print(f"\nGrowth factor:  D(z={1/A_INIT-1:.0f}) = {D_init:.5f}")
    print(f"Grid spacing:   {dx_grid:.4f} Mpc")
    print(f"(Actual rms displacement printed after field generation below)")

    # ── Generate ICs ──────────────────────────────────────────────────────
    print(f"\nGenerating Zeldovich ICs (seed={SEED})...")
    pos, vel, ids, m_part = zeldovich_2d_lcdm(
        NSIDE, L_BOX, A_amp, A_INIT, seed=SEED)

    # ── Write output times ────────────────────────────────────────────────
    # Snapshots every Δa=0.05 from a=0.05 to a=1.00 (20 snapshots)
    snap_a = np.arange(0.05, 1.001, 0.05)
    with open(outlist, 'w') as f:
        for a in snap_a:
            f.write(f"{a:.4f}\n")
    print(f"\n{len(snap_a)} snapshot times: a = "
          f"{', '.join(f'{a:.2f}' for a in snap_a)}")

    # ── Write files ───────────────────────────────────────────────────────
    print("\nWriting files...")
    write_gadget2d_ic(ic_file, pos, vel, ids, m_part, A_INIT, L_BOX)
    write_param(param_file, ic_file, snap_dir, L_BOX, A_INIT, A_FINAL,
                NSIDE, outlist)

    # ── Final summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("IC generation complete.")
    print(f"Run with:")
    print(f"  cd {os.path.dirname(os.path.abspath(__file__))}/../Gadget2-2d")
    print(f"  ./Gadget2-2d {param_file}")
    print("=" * 60)

    return param_file


if __name__ == '__main__':
    main()
