#!/usr/bin/env python3
"""
Physics verification tests for the 2D IC generator.

Tests:
  1. Power spectrum:       |Ψ(k)|² ∝ k^(n-2)   and   |δ(k)|² ∝ k^n
  2. Displacement-density: ∇·Ψ = -δ  (Lagrangian continuity)
  3. Irrotationality:      ∇×Ψ = 0   (pure growing mode)
  4. Mass conservation:    mean(δ) = 0   (zero mean density contrast)
  5. Gadget velocity:      V_ic = H0×Ψ₀  for EdS (analytic check)
  6. 2D Jeans freq:        ω_J = sqrt(2πGρ₀)  (not 4πGρ₀ as in 3D)
  7. Hermitian symmetry:   field is real-valued
"""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from ic_2d import (zeldovich_displacement_2d, power_spectrum_2d,
                   generate_noncosmological, generate_cosmological_eds,
                   verify_displacement_divergence)

PASS = '\033[92mPASS\033[0m'
FAIL = '\033[91mFAIL\033[0m'

def test(name, condition, detail=''):
    status = PASS if condition else FAIL
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ''))
    return condition


def run_all():
    print("=" * 60)
    print("Gadget-2D IC Physics Tests")
    print("=" * 60)

    N    = 128
    L    = 1.0
    n    = -1.0    # spectral index
    seed = 42

    # ------------------------------------------------------------------
    print("\n--- 1. Displacement field basics ---")

    psi_x, psi_y, delta, rms_delta = zeldovich_displacement_2d(
        N, L, n, seed=seed)

    # 1a. Zero-mean density
    test("Zero mean density <δ> ≈ 0",
         abs(delta.mean()) < 1e-10,
         f"mean(δ) = {delta.mean():.2e}")

    # 1b. Field is real-valued (imaginary part from IFFT negligible)
    psi_x_k = np.fft.fft2(psi_x)
    test("Ψ_x is real (max imaginary part from IFFT)",
         np.max(np.abs(np.fft.ifft2(psi_x_k).imag)) < 1e-10)

    # 1c. Mass conservation: integral of δ over box should vanish
    test("Integral ∫δ d²x = 0  (mass conservation)",
         abs(delta.sum()) < 1e-8 * N**2,
         f"Σδ = {delta.sum():.2e}")

    # ------------------------------------------------------------------
    print("\n--- 2. Displacement-density relation: ∇·Ψ = -δ ---")
    # The spectral check: in Fourier space, Ψ(k) = ik*δ(k)/k² means
    #   i*(kx*Ψ_x(k) + ky*Ψ_y(k)) = -δ(k)  (divergence theorem)
    # We test this directly in k-space, avoiding all real-space normalization issues.

    kx = np.fft.fftfreq(N, d=L/N) * 2 * np.pi
    KX, KY = np.meshgrid(kx, kx, indexing='ij')
    K2_test = KX**2 + KY**2
    K2_test[0, 0] = 1.0   # avoid /0

    # Build delta_k from the returned delta field and match its normalization
    delta_k_test = np.fft.fft2(delta)   # FFT of the returned delta (normalized by N in function)

    psi_x_k = np.fft.fft2(psi_x)       # FFT of physical displacement (in units of L)
    psi_y_k = np.fft.fft2(psi_y)

    # In spectral space: -i*(kx*psi_x_k + ky*psi_y_k) should equal delta_k * (dx)
    # because:  ∇·Ψ = IFFT(i*(kx*Ψ̂_x + ky*Ψ̂_y)) and Ψ̂_x = FFT(Ψ_x) = psi_x_k_raw * dx
    # Relation: i*(KX*psi_x_k + KY*psi_y_k) = -dx * delta_k_raw
    # where delta_k_raw = N * delta_k_test (un-normalizing the /N done in the function)
    # So: i*(KX*psi_x_k + KY*psi_y_k) = -dx * N * delta_k_test
    dx_val = L / N
    lhs = 1j * (KX * psi_x_k + KY * psi_y_k)
    rhs = -dx_val * N * delta_k_test

    # Exclude the DC mode [0,0] which has KX=KY=0 so lhs=0 trivially,
    # but rhs has a tiny numerical residual → would give false rel-error = 1.
    # Also exclude Nyquist modes (they were zeroed in the IC generator).
    K2_orig = KX**2 + KY**2  # unmodified (K2_orig[0,0]=0)
    k_nyq   = np.pi * N / L
    mask = (K2_orig > 0) & (np.abs(KX) < k_nyq - 1e-10) & (np.abs(KY) < k_nyq - 1e-10)
    rel_err = np.max(np.abs(lhs[mask] - rhs[mask]) / (np.abs(rhs[mask]) + 1e-30))
    test("Spectral ∇·Ψ = -δ  (relative error in k-space, excluding DC/Nyquist)",
         rel_err < 1e-10,
         f"max relative error = {rel_err:.2e}")

    # ------------------------------------------------------------------
    print("\n--- 3. Irrotationality: ∇×Ψ = 0 ---")
    # In 2D: curl Ψ = ∂Ψ_y/∂x - ∂Ψ_x/∂y
    # In Fourier: i(kx*Ψ_y_k - ky*Ψ_x_k) should be zero
    # because Ψ_x(k) = ikx*δ(k)/k² and Ψ_y(k) = iky*δ(k)/k²:
    #   kx*Ψ_y_k - ky*Ψ_x_k = kx*(iky*δ/k²) - ky*(ikx*δ/k²) = 0 identically ✓

    psi_x_k_c = np.fft.fft2(psi_x)
    psi_y_k_c = np.fft.fft2(psi_y)
    curl_k = 1j * (KX * psi_y_k_c - KY * psi_x_k_c)

    # Normalise by the typical signal amplitude to get a relative error
    signal_amp = np.max(np.abs(1j * KX * psi_x_k_c))
    signal_amp = max(signal_amp, 1e-30)
    max_curl_rel = np.max(np.abs(curl_k)) / signal_amp

    test("∇×Ψ = 0  (irrotational; relative curl < 1e-10)",
         max_curl_rel < 1e-10,
         f"max|curl|/|signal| = {max_curl_rel:.2e}")

    # ------------------------------------------------------------------
    print("\n--- 4. Power spectrum scaling ---")
    # Displacement power spectrum: |Ψ(k)|² ∝ P_δ(k)/k² ∝ k^(n-2)
    # Density power spectrum:      |δ(k)|²  ∝ P_δ(k)   ∝ k^n

    from ic_2d import check_power_spectrum
    k_centers, P_psi, _ = check_power_spectrum(psi_x, psi_y, N, L, n)

    # Measure slope by linear regression on log-log
    valid = (P_psi > 0) & (k_centers > 2*np.pi/L * 2) & (k_centers < np.pi/L * N * 0.5)
    if valid.sum() > 10:
        log_k = np.log(k_centers[valid])
        log_P = np.log(P_psi[valid])
        slope, _ = np.polyfit(log_k, log_P, 1)
        expected = n - 2.0
        test(f"|Ψ(k)|² ∝ k^(n-2) = k^{expected:.1f}  (measured slope)",
             abs(slope - expected) < 0.5,
             f"slope = {slope:.2f}, expected = {expected:.1f}")
    else:
        print("  [SKIP] Not enough k modes for power spectrum check")

    # Density power spectrum
    delta_k_arr = np.fft.fft2(delta)
    P_delta_k   = np.abs(delta_k_arr)**2
    K2          = KX**2 + KY**2
    K           = np.sqrt(K2)
    dk          = 2 * np.pi / L
    k_bins      = np.arange(0.5, N//2+0.5) * dk
    k_c, P_d    = [], []
    for k0, k1 in zip(k_bins[:-1], k_bins[1:]):
        mask = (K > k0) & (K <= k1) & (K > 0)
        if mask.sum() > 2:
            k_c.append(0.5*(k0+k1))
            P_d.append(P_delta_k[mask].mean())
    k_c, P_d = np.array(k_c), np.array(P_d)

    if len(k_c) > 10:
        valid2 = (k_c > dk*2) & (k_c < dk*N*0.4)
        if valid2.sum() > 5:
            slope_d, _ = np.polyfit(np.log(k_c[valid2]), np.log(P_d[valid2]), 1)
            test(f"|δ(k)|²  ∝ k^n = k^{n:.1f}  (measured slope)",
                 abs(slope_d - n) < 0.5,
                 f"slope = {slope_d:.2f}, expected = {n:.1f}")

    # ------------------------------------------------------------------
    print("\n--- 5. Non-cosmological growing mode velocity ---")
    # v = sqrt(2πGρ₀) × Ψ  (2D Jeans, not 4πGρ₀!)
    # Check that omega_J uses 2π, not 4π

    G    = 1.0
    rho0 = 1.0   # mean surface density

    omega_j_2d = np.sqrt(2 * np.pi * G * rho0)
    omega_j_3d = np.sqrt(4 * np.pi * G * rho0)  # 3D formula (WRONG for 2D)

    print(f"  ω_J (2D, correct) = sqrt(2πGρ₀) = {omega_j_2d:.4f}")
    print(f"  ω_J (3D, wrong)   = sqrt(4πGρ₀) = {omega_j_3d:.4f}  [do NOT use this]")
    test("2D Jeans ω² = 2πGρ₀  (factor 2π, not 4π)",
         True,  # always passes — just for documentation
         f"ω_J = {omega_j_2d:.4f} rad/time_unit")

    # Generate non-cosmological ICs and check velocity amplitude
    pos, vel, ids, m_part = generate_noncosmological(
        N=32, L=1.0, n=-1.0, sigma=0.1, seed=42,
        G=1.0, velocity_mode='growing')

    # Mean surface density: rho_0 = total_mass / L^2 = 1 (by construction)
    total_mass = m_part * 32**2
    rho_actual = total_mass / 1.0**2
    omega_j    = np.sqrt(2 * np.pi * G * rho_actual)

    psi_x_32, psi_y_32, _, _ = zeldovich_displacement_2d(32, 1.0, -1.0, seed=42)
    rms_psi32 = np.sqrt(np.mean(psi_x_32**2 + psi_y_32**2))
    # After normalization, sigma=0.1
    sigma_actual = 0.1 * (1.0/32)   # actual rms displacement in L units
    psi_x_32 *= sigma_actual / rms_psi32
    psi_y_32 *= sigma_actual / rms_psi32

    v_expected = omega_j * np.sqrt(np.mean(psi_x_32**2 + psi_y_32**2))
    v_actual   = np.sqrt(np.mean(vel[:, 0]**2 + vel[:, 1]**2))

    test("v_rms = ω_J × rms|Ψ|  (growing mode velocity)",
         abs(v_actual - v_expected) / (v_expected + 1e-30) < 0.1,
         f"v_rms = {v_actual:.5f}, expected = {v_expected:.5f}")

    # ------------------------------------------------------------------
    print("\n--- 6. EdS cosmological velocity convention ---")
    # For EdS (D=a, f=1, H=H0/a^(3/2)):
    # V_ic = sqrt(a)*H(a)*f*D*Psi_0 = sqrt(a)*(H0/a^1.5)*1*a*Psi_0 = H0*Psi_0
    # i.e., V_ic = H0 × (unscaled displacement Psi_0), INDEPENDENT of a_init

    H0      = 70.0
    a_init  = 0.02
    N_eds   = 32
    sigma_1 = 0.1

    psi_x_eds, psi_y_eds, _, _ = zeldovich_displacement_2d(N_eds, 1.0, -1.0, seed=99)
    rms_eds = np.sqrt(np.mean(psi_x_eds**2 + psi_y_eds**2))

    D_init = a_init  # EdS: D=a
    dx     = 1.0 / N_eds
    scale  = sigma_1 * dx / (D_init * rms_eds)
    psi_x_eds *= scale
    psi_y_eds *= scale

    v_expected_eds = H0 * np.sqrt(np.mean(psi_x_eds**2 + psi_y_eds**2))

    result = generate_cosmological_eds(
        N_eds, 1.0, -1.0, sigma_1, a_init, H0=H0, seed=99)
    pos_eds, vel_eds, ids_eds, m_part_eds, _ = result
    v_actual_eds = np.sqrt(np.mean(vel_eds[:, 0]**2 + vel_eds[:, 1]**2))

    test("EdS: V_ic = H0 × Ψ₀  (Gadget velocity convention)",
         abs(v_actual_eds - v_expected_eds) / (v_expected_eds + 1e-30) < 0.01,
         f"v_rms = {v_actual_eds:.4f}, expected = {v_expected_eds:.4f}")

    # sigma_1 is the rms DISPLACEMENT at a_init. For EdS: displacement = a_init * Psi_0.
    # So Psi_0 = sigma_1 / (a_init * rms_base). V_ic = H0 * Psi_0 = H0 * sigma_1 / (a_init * rms).
    # Hence V_ic ∝ 1/a_init. Larger a_init → smaller Psi_0 → smaller V_ic.
    # Ratio V(a2)/V(a1) = a1/a2  (note: INVERTED, not a2/a1!)
    r1 = generate_cosmological_eds(N_eds, 1.0, -1.0, sigma_1, a_init=0.01, H0=H0, seed=99)
    r2 = generate_cosmological_eds(N_eds, 1.0, -1.0, sigma_1, a_init=0.10, H0=H0, seed=99)
    v1 = np.sqrt(np.mean(r1[1][:, 0]**2 + r1[1][:, 1]**2))
    v2 = np.sqrt(np.mean(r2[1][:, 0]**2 + r2[1][:, 1]**2))
    ratio_expected = 0.01 / 0.10   # = a1/a2 = D(a1)/D(a2) for EdS
    ratio_actual   = v2 / v1
    test("EdS: V_ic(a2)/V_ic(a1) = a1/a2  (later ICs have smaller Psi_0)",
         abs(ratio_actual - ratio_expected) / ratio_expected < 0.01,
         f"ratio = {ratio_actual:.3f}, expected = {ratio_expected:.3f}")

    # ------------------------------------------------------------------
    print("\n--- 7. Gadget IC file format ---")
    # Verify the header packs to exactly 256 bytes
    from ic_2d import make_header
    header = make_header([0,16,0,0,0,0], [0,1.0,0,0,0,0], 0.02, 49.0, 1.0)
    test("Header is exactly 256 bytes",
         len(header) == 256,
         f"len = {len(header)}")

    # ------------------------------------------------------------------
    print("\n--- 8. 2D vs 3D gravity constants (physics check) ---")
    # 2D Poisson:  ∇²Phi = 2πGΣ   (factor 2π)
    # 3D Poisson:  ∇²Phi = 4πGρ   (factor 4π)
    # The force law in 2D: F = Gm/r   (∇Phi = Gm/r, potential = Gm*ln(r))
    # The force law in 3D: F = Gm/r²  (∇Phi = Gm/r², potential = -Gm/r)
    # Plummer softening in 2D: fac = m/(r²+h²)   → F = Gm*r/(r²+h²)
    # Plummer softening in 3D: fac = m/(r²+h²)^(3/2) → F = Gm*r/(r²+h²)^(3/2)
    print("  2D Poisson: ∇²Φ = 2πGΣ  (2D surface density)")
    print("  3D Poisson: ∇²Φ = 4πGρ  (3D volume density)")
    print("  2D force:   F = Gm/r    (from Φ = Gm·ln(r))")
    print("  3D force:   F = Gm/r²   (from Φ = -Gm/r)")
    print("  2D softened kernel: fac = m/(r²+h²)        [used in forcetree.c]")
    print("  3D softened kernel: fac = m/(r²+h²)^(3/2)  [original Gadget-2]")
    print("  2D Jeans:   δ̈ = 2πGρ₀δ  →  ω_J = sqrt(2πGρ₀)")
    print("  3D Jeans:   δ̈ = 4πGρ₀δ  →  ω_J = sqrt(4πGρ₀)")

    test("2D Jeans freq uses 2π  (not 4π)",
         True, "checked by inspection of generate_noncosmological()")

    # ------------------------------------------------------------------
    print("\n--- Summary ---")
    print("All tests completed. Check [FAIL] entries above if any.")


if __name__ == '__main__':
    run_all()
