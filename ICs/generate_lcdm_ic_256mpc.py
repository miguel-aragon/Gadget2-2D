#!/usr/bin/env python3
"""
Generate 2D ΛCDM initial conditions: 256 Mpc box, 4096² particles, σ₈=10.

Cosmology (Planck 2018):  Ω_m=0.3111, Ω_Λ=0.6889, h=0.6766, n_s=0.9665
IC method: Zeldovich approximation at a_init = 0.02  (z ≈ 49)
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
H0_KMS   = 67.66
SIGMA8   = 10.0
NS       = 0.9665
h        = H0_KMS / 100.0

# ──────────────────────────────────────────────────────────────────────────
# Simulation parameters
# ──────────────────────────────────────────────────────────────────────────
NSIDE    = 4096
L_BOX    = 256.0
A_INIT   = 0.02
A_FINAL  = 1.00
SEED     = 42

# Gadget unit system
UNIT_LENGTH   = 3.085678e24
UNIT_MASS     = 1.989e43
UNIT_VELOCITY = 1.0e5


# ──────────────────────────────────────────────────────────────────────────
# Cosmological functions
# ──────────────────────────────────────────────────────────────────────────

def hubble(a):
    H0_GADGET = 100.0
    return H0_GADGET * np.sqrt(OMEGA_M / a**3 + OMEGA_L)


def growth_factor(a_eval, n_steps=2000):
    a_arr  = np.linspace(1e-4, max(a_eval, 1.0), n_steps)
    integrand = 1.0 / (a_arr * hubble(a_arr))**3
    D_arr = hubble(a_arr) * np.cumsum(integrand) * (a_arr[1] - a_arr[0])
    D_at_1 = np.interp(1.0, a_arr, D_arr)
    D_arr /= D_at_1
    return float(np.interp(a_eval, a_arr, D_arr))


def growth_rate(a):
    omega_m_a = OMEGA_M / (OMEGA_M + OMEGA_L * a**3)
    return omega_m_a**0.55


def velocity_factor(a):
    return np.sqrt(a) * hubble(a) * growth_rate(a) * growth_factor(a)


# ──────────────────────────────────────────────────────────────────────────
# Transfer function (Eisenstein & Hu 1998, no-wiggles)
# ──────────────────────────────────────────────────────────────────────────

def transfer_eh_nowiggle(k_Mpc):
    k = k_Mpc * h
    Omega_m_h2 = OMEGA_M * h**2
    Omega_b_h2 = OMEGA_B * h**2
    T_cmb = 2.7255 / 2.7
    s = 44.5 * np.log(9.83 / Omega_m_h2) / np.sqrt(1 + 10 * Omega_b_h2**0.75)
    alpha_Gamma = np.exp(-OMEGA_B * (1 + np.sqrt(2 * h) / OMEGA_M))
    Gamma_eff   = OMEGA_M * h * (alpha_Gamma + (1 - alpha_Gamma) / (1 + (0.43 * k * s)**4))
    q = k * T_cmb**2 / Gamma_eff
    q   = np.maximum(q, 1e-10)
    L0  = np.log(2 * np.e + 1.8 * q)
    C0  = 14.2 + 731.0 / (1 + 62.5 * q)
    return L0 / (L0 + C0 * q**2)


def power_spectrum_shape(k_Mpc):
    T = transfer_eh_nowiggle(k_Mpc)
    return k_Mpc**NS * T**2


def sigma8_integral(A_amp):
    R8 = 8.0 / h
    def integrand(k):
        x  = k * R8
        W  = 3 * (np.sin(x) - x * np.cos(x)) / x**3
        Pk = A_amp * power_spectrum_shape(k)
        return k**2 * Pk * W**2 / (2 * np.pi**2)
    sigma2, _ = quad(integrand, 1e-4 / R8, 1e4 / R8, limit=200)
    return np.sqrt(sigma2)


def find_amplitude(target_sigma8=SIGMA8):
    A = 1.0
    for _ in range(60):
        s8 = sigma8_integral(A)
        A  = A * (target_sigma8 / s8)**2
    print(f"  Amplitude normalisation: A = {A:.6e}  →  σ_8 = {sigma8_integral(A):.4f}")
    return A


# ──────────────────────────────────────────────────────────────────────────
# 2D Zeldovich displacement
# ──────────────────────────────────────────────────────────────────────────

def zeldovich_2d_lcdm(N, L, A_amp, a_init, seed=42):
    rng = np.random.default_rng(seed)
    dx  = L / N

    x1d = (np.arange(N) + 0.5) * dx
    qx, qy = np.meshgrid(x1d, x1d, indexing='ij')

    kx = np.fft.fftfreq(N, d=dx) * 2 * np.pi
    KX, KY = np.meshgrid(kx, kx, indexing='ij')
    K2      = KX**2 + KY**2
    K_mag   = np.sqrt(K2)

    K2_safe = K2.copy(); K2_safe[0, 0] = 1.0
    K_safe  = K_mag.copy(); K_safe[0, 0] = 1.0

    D_init = growth_factor(a_init)
    Pk     = A_amp * D_init**2 * power_spectrum_shape(K_safe)
    Pk[0, 0] = 0.0

    white_noise   = rng.standard_normal((N, N))
    white_noise_k = np.fft.fft2(white_noise)
    delta_k       = np.sqrt(Pk) * white_noise_k
    delta_k[0, 0] = 0.0
    if N % 2 == 0:
        delta_k[N // 2, :] = 0.0
        delta_k[:, N // 2] = 0.0

    phi_k   = -delta_k / K2_safe;  phi_k[0, 0] = 0.0
    psi_x_k = -1j * KX * phi_k
    psi_y_k = -1j * KY * phi_k

    psi_x = np.fft.ifft2(psi_x_k).real * dx
    psi_y = np.fft.ifft2(psi_y_k).real * dx

    rms_psi = np.sqrt(np.mean(psi_x**2 + psi_y**2))
    print(f"  rms displacement = {rms_psi:.4f} Mpc = {rms_psi/dx:.3f} × (L/N)")
    print(f"  max |Ψ|          = {np.max(np.sqrt(psi_x**2+psi_y**2)):.4f} Mpc")

    vfac = velocity_factor(a_init)
    vel_x = (vfac / D_init) * psi_x
    vel_y = (vfac / D_init) * psi_y
    print(f"  D(a_init={a_init}) = {D_init:.5f}")
    print(f"  velocity factor   = sqrt(a)·H(a)·f(a) = {np.sqrt(a_init)*hubble(a_init)*growth_rate(a_init):.2f} km/s/Mpc")
    print(f"  rms velocity      = {np.sqrt(np.mean(vel_x**2+vel_y**2)):.2f} km/s")

    pos_x = (qx + psi_x) % L
    pos_y = (qy + psi_y) % L
    pos   = np.stack([pos_x, pos_y], axis=-1).reshape(-1, 2)
    vel   = np.stack([vel_x, vel_y], axis=-1).reshape(-1, 2)

    G_int    = 6.672e-8 * UNIT_MASS / (UNIT_LENGTH * UNIT_VELOCITY**2)
    H0_G     = 100.0
    rho_crit_2d = 3 * H0_G**2 / (8 * np.pi * G_int)
    M_total  = OMEGA_M * rho_crit_2d * L**2
    m_part   = M_total / N**2
    print(f"  G_internal        = {G_int:.4f}  (Mpc·(km/s)²/1e10Msun)")
    print(f"  ρ_crit(2D)        = {rho_crit_2d:.4f}  1e10 Msun/Mpc²")
    print(f"  M_total           = {M_total:.4e}  1e10 Msun")
    print(f"  m_particle        = {m_part:.6f}  1e10 Msun")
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
# Main
# ──────────────────────────────────────────────────────────────────────────

def main():
    out_dir   = os.path.join(os.path.dirname(__file__), '..', 'run_256mpc')
    out_dir   = os.path.abspath(out_dir)
    ic_file   = os.path.join(out_dir, 'ic.dat')

    print("=" * 60)
    print(f"Gadget-2D  ΛCDM ICs  —  {L_BOX} Mpc  ×  {NSIDE}²")
    print("=" * 60)
    print(f"\nCosmology:")
    print(f"  Ω_m={OMEGA_M}  Ω_Λ={OMEGA_L}  h={h:.4f}")
    print(f"  σ_8={SIGMA8}  n_s={NS}")
    print(f"\nBox: {L_BOX} Mpc  ×  {NSIDE}² = {NSIDE**2:,} particles")
    print(f"Grid spacing: {L_BOX/NSIDE:.4f} Mpc")
    print(f"Starting at a = {A_INIT}  (z = {1/A_INIT-1:.0f})")

    print(f"\nNormalising to σ_8 = {SIGMA8:.4f}:")
    A_amp = find_amplitude(SIGMA8)

    print(f"\nGenerating Zeldovich ICs (seed={SEED})...")
    pos, vel, ids, m_part = zeldovich_2d_lcdm(NSIDE, L_BOX, A_amp, A_INIT, seed=SEED)

    print("\nWriting IC file...")
    write_gadget2d_ic(ic_file, pos, vel, ids, m_part, A_INIT, L_BOX)

    print("\n" + "=" * 60)
    print("IC generation complete.")
    print(f"IC file: {ic_file}")
    print("=" * 60)


if __name__ == '__main__':
    main()
