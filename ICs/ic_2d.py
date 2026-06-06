#!/usr/bin/env python3
"""
2D Zeldovich Initial Conditions Generator for Gadget-2D
=======================================================

Generates initial conditions (ICs) for the 2D serial Gadget-2 code.
Writes Gadget binary format-1 files with 2-component positions and velocities.

Physics background
------------------
In 2D, the gravitational force law is F = Gm/r (not Gm/r^2 as in 3D).
The corresponding potential is Phi = G*m*ln(r).
The 2D Poisson equation is  ∇²Phi = 2πG*Sigma  (surface density Sigma).

The Zeldovich approximation relates the displacement field Psi to the
linear density perturbation delta:

    ∇·Psi = -delta          (continuity in Lagrangian form)
    Psi = -∇phi             (irrotational flow)
    ∇²phi = delta           (combine: 2D inverse Laplacian of delta)

In Fourier space:
    phi(k) = -delta(k) / k²
    Psi(k) = i*k * delta(k) / k²     [same formula as in 3D!]

The dimensionality appears in the *dynamics* (growth rate) but NOT in the
displacement-density relation above.

Gadget velocity convention
--------------------------
Gadget-2's init.c multiplies the IC-file velocities by sqrt(a)*a at startup,
converting them to the internal comoving canonical momentum p = a²*(dx_c/dt).

Therefore, IC files should contain:
    V_ic = v_pec / sqrt(a)
         = sqrt(a) * H(a) * f(a) * D(a) * Psi_0

where:
    v_pec = a * (dx_c/dt)  = peculiar velocity
    H(a)  = Hubble parameter at scale factor a
    f(a)  = d ln D / d ln a  = growth rate (≈1 for EdS, ≈0.55*Omega_m^0.55 in LCDM)
    D(a)  = linear growth factor
    Psi_0 = unscaled displacement (the field we compute from the density)

For EdS (D=a, f=1, H=H0/a^(3/2)):
    V_ic = sqrt(a)*H0/a^(3/2)*1*a * Psi_0 = H0 * Psi_0  (a-independent!)
    → velocity is just H0 * displacement

For non-cosmological runs (ComovingIntegrationOn=0, a=1 always):
    Gadget stores velocity directly, no conversion applied.
    For the 2D growing mode: v = sqrt(2πGρ_0) * displacement  (Jeans freq.)

    In 2D, the linearized self-gravity without expansion gives:
        δ̈ = 2πGρ_0 * δ    →  growing mode δ ∝ e^{ω t}, ω = sqrt(2πGρ_0)
    So the growing mode velocity is v = ω * Psi = sqrt(2πGρ_0) * Psi.

    Note the factor 2π (not 4π as in 3D). This is because the 2D Poisson
    equation is ∇²Phi = 2πGΣ.

Usage
-----
    python ic_2d.py [options]
    python ic_2d.py --help

Modes
-----
    non-cosmo :  ComovingIntegrationOn=0, G=1, BoxSize=1,
                 growing-mode velocity v = sqrt(2πGρ₀) * Psi
    eds        :  Einstein-de Sitter cosmology, a_init << 1,
                 Gadget velocity = H0 * displacement
"""

import numpy as np
import struct
import argparse
import os
import sys

# ---------------------------------------------------------------------------
# Gadget binary format-1 I/O
# ---------------------------------------------------------------------------

# Header is exactly 256 bytes (from allvars.h struct io_header)
HEADER_SIZE = 256

def make_header(npart, mass, time, redshift, boxsize,
                omega0=0.0, omegalambda=0.0, hubble=0.7):
    """Pack a Gadget format-1 header into 256 bytes.

    npart[6]  : int array, particle count per type
    mass[6]   : double array, particle masses (0 = stored individually)
    time      : double, scale factor (or time for non-cosmo)
    redshift  : double
    boxsize   : double
    """
    # struct layout matching io_header in allvars.h
    #   int   npart[6]             24
    #   double mass[6]             48
    #   double time                 8
    #   double redshift             8
    #   int   flag_sfr              4
    #   int   flag_feedback         4
    #   uint  npartTotal[6]        24
    #   int   flag_cooling          4
    #   int   num_files             4
    #   double BoxSize              8
    #   double Omega0               8
    #   double OmegaLambda          8
    #   double HubbleParam          8
    #   int   flag_stellarage       4
    #   int   flag_metals           4
    #   uint  npartTotalHighWord[6]24
    #   int   flag_entropy_instead_u 4
    #   char  fill[60]             60
    # Total = 256 bytes

    header = struct.pack(
        '6i 6d d d i i 6I i i d d d d i i 6I i 60s',
        *npart,          # 6 ints
        *mass,           # 6 doubles
        time,            # double
        redshift,        # double
        0,               # flag_sfr
        0,               # flag_feedback
        *npart,          # npartTotal[6] (same as npart for single-file)
        0,               # flag_cooling
        1,               # num_files
        boxsize,         # BoxSize
        omega0,          # Omega0
        omegalambda,     # OmegaLambda
        hubble,          # HubbleParam
        0,               # flag_stellarage
        0,               # flag_metals
        *([0]*6),        # npartTotalHighWord
        0,               # flag_entropy_instead_u
        b'\x00' * 60,    # fill
    )
    assert len(header) == HEADER_SIZE, f"Header size {len(header)} != {HEADER_SIZE}"
    return header


def write_block(f, data_bytes):
    """Write a Fortran-style block with leading/trailing size integers."""
    size = len(data_bytes)
    f.write(struct.pack('i', size))
    f.write(data_bytes)
    f.write(struct.pack('i', size))


def write_gadget2d_ic(fname, pos, vel, ids, mass_per_particle,
                      time, boxsize, omega0=0.0, omegalambda=0.0, hubble=0.7):
    """Write a Gadget format-1 IC file for the 2D code.

    pos   : (N, 2) float32 array of comoving positions
    vel   : (N, 2) float32 array of velocities (Gadget convention)
    ids   : (N,)   int32   array of particle IDs
    mass_per_particle : float (equal masses, stored in header)
    """
    N = pos.shape[0]
    assert pos.shape  == (N, 2), "positions must be (N, 2)"
    assert vel.shape  == (N, 2), "velocities must be (N, 2)"
    assert ids.shape  == (N,),   "IDs must be (N,)"

    npart = [0, N, 0, 0, 0, 0]   # type 1 = dark matter
    mass  = [0.0, mass_per_particle, 0.0, 0.0, 0.0, 0.0]

    header_bytes = make_header(npart, mass, time, 1.0/time - 1.0 if time > 0 else 0.0,
                               boxsize, omega0, omegalambda, hubble)

    with open(fname, 'wb') as f:
        write_block(f, header_bytes)
        write_block(f, pos.astype(np.float32).tobytes())
        write_block(f, vel.astype(np.float32).tobytes())
        write_block(f, ids.astype(np.int32).tobytes())

    print(f"Wrote {N} particles to '{fname}'")
    print(f"  Position range: x=[{pos[:,0].min():.4f}, {pos[:,0].max():.4f}]  "
          f"y=[{pos[:,1].min():.4f}, {pos[:,1].max():.4f}]")
    print(f"  Velocity rms: {np.sqrt(np.mean(vel**2)):.4f}")


# ---------------------------------------------------------------------------
# 2D Power spectrum
# ---------------------------------------------------------------------------

def power_spectrum_2d(N, L, n, k_min=None, k_max=None):
    """Compute P(k) = k^n on an N×N grid in Fourier space.

    Returns:
        Pk   : (N, N) array, power spectrum at each Fourier mode
        K    : (N, N) array, |k| in physical units (2π/L × mode_index)
        KX   : (N, N) array, kx
        KY   : (N, N) array, ky
    """
    # Physical wavenumbers: k = 2π n / L
    kx = np.fft.fftfreq(N, d=L/N) * 2 * np.pi   # (N,), in units of 1/L
    ky = np.fft.fftfreq(N, d=L/N) * 2 * np.pi
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K  = np.sqrt(K2)

    # Avoid k=0
    K2_safe = K2.copy(); K2_safe[0, 0] = 1.0
    K_safe  = K.copy();  K_safe[0, 0]  = 1.0

    Pk = K_safe**n
    Pk[0, 0] = 0.0   # no mean-density mode

    # Optional band-pass filter
    if k_min is not None:
        Pk[K < k_min] = 0.0
    if k_max is not None:
        Pk[K > k_max] = 0.0

    return Pk, K, KX, KY, K2_safe


# ---------------------------------------------------------------------------
# 2D Zeldovich displacement
# ---------------------------------------------------------------------------

def zeldovich_displacement_2d(N, L, n, seed=42, k_min=None, k_max=None):
    """Compute the 2D Zeldovich displacement field.

    Generates a Gaussian random density field with power spectrum P(k) = k^n
    and computes the displacement via the 2D inverse Laplacian:
        ∇²φ = δ  →  φ(k) = -δ(k)/k²
        Ψ(k) = ik/k² × δ(k)    (same formula as in 3D)

    The output Psi has units of (grid spacing = L/N). The amplitude can be
    controlled by multiplying by a scale factor after the call.

    Parameters
    ----------
    N     : int, number of particles per side
    L     : float, box size
    n     : float, spectral index P(k) ∝ k^n
    seed  : int, random seed
    k_min : float or None, low-k cutoff (in physical units 1/L)
    k_max : float or None, high-k cutoff

    Returns
    -------
    psi_x, psi_y : (N, N) float arrays, displacement field in units of L
    delta        : (N, N) float array, density contrast field (for diagnostics)
    rms_delta    : float, rms of the density field (before amplitude scaling)
    """
    rng = np.random.default_rng(seed)

    Pk, K, KX, KY, K2 = power_spectrum_2d(N, L, n, k_min, k_max)

    # -----------------------------------------------------------------------
    # Generate Gaussian random field in Fourier space.
    #
    # Strategy: generate real-space white noise, then FFT.
    # fft2(real_array) is EXACTLY Hermitian by construction, guaranteeing
    # that ifft2 of any derived field is real to machine precision.
    # Multiplying by the real amplitude sqrt(Pk) preserves Hermitian symmetry.
    #
    # Normalization (numpy convention, no division factor in fft2):
    #   Parseval: Σ_k |fft2(f)[k]|² = N² × Σ_x |f[x]|²
    #   For f = randn(N,N) with var=1: Σ|f|² ≈ N², so <|fft2(f)[k]|²> ≈ N²
    #   → δ̂(k) = sqrt(Pk) × fft2(noise) gives <|δ̂|²> = Pk × N²   ✓
    # -----------------------------------------------------------------------
    white_noise = rng.standard_normal((N, N))
    white_noise_k = np.fft.fft2(white_noise)            # exactly Hermitian

    delta_k = np.sqrt(Pk) * white_noise_k               # weighted by P(k)^(1/2)
    delta_k[0, 0] = 0.0                                  # zero-mean density

    # Zero out the Nyquist frequency modes (k = N//2 in each dimension).
    # At the Nyquist, the gradient of sin(k_Nyq * x) is identically zero in
    # the discrete sense, so these modes contribute to density but cannot
    # contribute to the displacement field — the divergence relation would
    # fail otherwise. Zeroing them here makes the IC generator exactly
    # consistent and removes any aliasing issues at the Nyquist scale.
    if N % 2 == 0:
        delta_k[N // 2, :] = 0.0
        delta_k[:, N // 2] = 0.0

    # -----------------------------------------------------------------------
    # 2D displacement field via the spectral inverse Laplacian.
    #
    # From the Zeldovich approximation (linearized Lagrangian perturbation):
    #   Mass continuity: ∇·Ψ = -δ
    #   Irrotational:    Ψ = -∇φ  where ∇²φ = δ
    #
    # In Fourier space (with numpy's convention ∂/∂x → i*kx * fft()):
    #   φ(k) = -δ(k)/k²          (∇²φ=δ → -k²φ=δ → φ=-δ/k²)
    #   Ψ_x(k) = -i*kx * φ(k)   (Ψ = -∇φ)
    #           = -i*kx * (-δ/k²)
    #           = +i*kx * δ(k)/k²
    #
    # Check: ∇·Ψ = i*kx*Ψ_x + i*ky*Ψ_y = i*kx*(i*kx/k²)*δ + i*ky*(i*ky/k²)*δ
    #             = (i²*kx²/k² + i²*ky²/k²)*δ = -(kx²+ky²)/k²*δ = -δ  ✓
    #
    # The formula Ψ(k) = ik*δ(k)/k² is dimension-independent (same as 3D).
    # The difference between 2D and 3D only enters the dynamics (growth rate).
    # -----------------------------------------------------------------------
    phi_k  = -delta_k / K2          # K2 has (0,0) = 1 to avoid /0; mode is zeroed below
    phi_k[0, 0] = 0.0

    # Ψ = -∇φ  →  Ψ_x(k) = -i*kx * φ(k)  [NOTE: MINUS sign]
    psi_x_k = -1j * KX * phi_k      # = +i*kx * δ(k)/k²
    psi_y_k = -1j * KY * phi_k      # = +i*ky * δ(k)/k²

    # psi_x_k is Hermitian (kx is antisymmetric, phi_k is Hermitian):
    #   psi_x_k(-k) = (-1j)*(-kx)*phi_k*(-k) = (+1j*kx)*phi_k*(k) = (psi_x_k(k))*  ✓
    # Therefore ifft2(psi_x_k) is real to machine precision; .real is correct.
    dx = L / N

    psi_x = np.fft.ifft2(psi_x_k).real * dx   # units: L (same as positions)
    psi_y = np.fft.ifft2(psi_y_k).real * dx

    # Density contrast field for diagnostics.
    # ifft2(delta_k) gives a real-valued field (delta_k is Hermitian).
    # Dividing by N gives a well-normalized amplitude: var(delta) ≈ Σ_k Pk / N²
    delta = np.fft.ifft2(delta_k).real / N

    rms_psi = np.sqrt(np.mean(psi_x**2 + psi_y**2))
    rms_delta = np.std(delta)

    return psi_x, psi_y, delta, rms_delta


# ---------------------------------------------------------------------------
# Non-cosmological ICs
# ---------------------------------------------------------------------------

def generate_noncosmological(N, L, n, sigma, seed=42, k_min=None, k_max=None,
                             G=1.0, velocity_mode='growing'):
    """Generate non-cosmological 2D ICs (ComovingIntegrationOn=0).

    The mean surface density is: rho_2d = total_mass / L^2 = 1 (for m_part=1/N²).

    For G=1, rho_2d=1, box L=1:
        total mass = L^2 * rho_2d = 1
        m_part = 1/N²

    Growing-mode velocity
    ---------------------
    In a non-expanding 2D uniform sheet, the linearized equation for the
    density contrast is:
        δ̈ = 2πGρ₀ δ
    (the factor 2π, not 4π, comes from the 2D Poisson equation ∇²Φ=2πGΣ)

    Growing solution: δ ∝ e^{ωt},  ω = sqrt(2πGρ₀)

    Since δ = -∇·Ψ and the displacement grows as Ψ ∝ e^{ωt}:
        dΨ/dt = ω Ψ  →  v = ω Ψ

    So initial velocities are:
        v = sqrt(2πGρ₀) × Ψ  (growing mode)
        v = 0                 (cold ICs, default for studying collapse)

    Parameters
    ----------
    N     : int, particles per side
    L     : float, box size
    n     : float, spectral index P(k) ∝ k^n
    sigma : float, rms displacement as fraction of L/N (mean inter-particle sep.)
            e.g. sigma=0.5 means rms displacement = 0.5 inter-particle spacings
    seed  : int
    G     : float, gravitational constant
    velocity_mode : 'growing' or 'cold'

    Returns
    -------
    pos        : (N², 2) float32, positions in [0, L]
    vel        : (N², 2) float32, velocities in internal units
    ids        : (N²,) int32
    m_part     : float, particle mass
    """
    dx = L / N

    # --- Lagrangian grid (cell-centered) ---
    x_1d = (np.arange(N) + 0.5) * dx
    qx, qy = np.meshgrid(x_1d, x_1d, indexing='ij')   # (N, N)
    q = np.stack([qx, qy], axis=-1)                     # (N, N, 2)

    # --- Displacement field (unnormalized) ---
    psi_x, psi_y, delta, rms_psi = zeldovich_displacement_2d(
        N, L, n, seed=seed, k_min=k_min, k_max=k_max)

    # Normalize: rms displacement = sigma * (L/N)
    # rms_psi is the rms of psi_x and psi_y combined (in units of L)
    rms_psi_total = np.sqrt(np.mean(psi_x**2 + psi_y**2))
    if rms_psi_total > 0:
        scale = sigma * dx / rms_psi_total
    else:
        scale = 0.0
    psi_x *= scale
    psi_y *= scale

    print(f"Normalization: rms(|Ψ|) = {rms_psi_total * scale / dx:.4f} × (L/N)")
    print(f"Max displacement: {np.max(np.abs(psi_x)) / dx:.4f} × (L/N)")

    # --- Positions ---
    pos_x = (qx + psi_x) % L
    pos_y = (qy + psi_y) % L
    pos = np.stack([pos_x, pos_y], axis=-1).reshape(-1, 2)

    # --- Velocities ---
    # Total mass = L² (so that ρ_2D = 1 for G=1 units)
    m_part = L**2 / N**2    # mass per particle

    if velocity_mode == 'growing':
        rho_0 = m_part * N**2 / L**2   # = 1.0 by construction
        # 2D Jeans frequency: ω = sqrt(2πGρ₀)
        # Factor 2π (not 4π) because 2D Poisson: ∇²Φ = 2πGΣ
        omega_j = np.sqrt(2.0 * np.pi * G * rho_0)
        vel_x = omega_j * psi_x
        vel_y = omega_j * psi_y
        print(f"Growing-mode velocity: ω_J = sqrt(2πGρ₀) = {omega_j:.4f}")
        print(f"  rms velocity = {np.sqrt(np.mean(vel_x**2+vel_y**2)):.4f}")
    elif velocity_mode == 'cold':
        vel_x = np.zeros_like(psi_x)
        vel_y = np.zeros_like(psi_y)
        print("Cold ICs: velocities = 0")
    else:
        raise ValueError(f"velocity_mode must be 'growing' or 'cold', got '{velocity_mode}'")

    vel = np.stack([vel_x, vel_y], axis=-1).reshape(-1, 2)
    ids = np.arange(1, N**2 + 1, dtype=np.int32)

    return pos.astype(np.float32), vel.astype(np.float32), ids, m_part


# ---------------------------------------------------------------------------
# Cosmological EdS ICs
# ---------------------------------------------------------------------------

def growth_factor_eds(a):
    """Linear growth factor for Einstein-de Sitter cosmology (D ∝ a)."""
    return a


def hubble_eds(a, H0):
    """Hubble parameter H(a) for Einstein-de Sitter (H = H0/a^(3/2))."""
    return H0 / a**1.5


def generate_cosmological_eds(N, L, n, sigma_1, a_init, H0=70.0,
                              seed=42, k_min=None, k_max=None):
    """Generate cosmological EdS 2D ICs (ComovingIntegrationOn=1).

    Uses the Zeldovich approximation at scale factor a_init.

    Zeldovich in comoving coordinates (x_c = x_phys/a):
        x_c(q, a) = q + D(a) × Ψ₀(q)
        ẋ_c = Ḋ(a) × Ψ₀ = H(a)×f(a) × D(a) × Ψ₀

    Gadget internal velocity = a² × ẋ_c = a × v_pec.
    IC file velocity (Gadget's init.c multiplies by sqrt(a)*a):
        V_ic = ẋ_c × a² / (sqrt(a) × a) = ẋ_c × sqrt(a)
             = sqrt(a) × H(a) × f(a) × D(a) × Ψ₀

    For EdS: D=a, f=1, H=H0/a^(3/2)
        V_ic = sqrt(a) × (H0/a^(3/2)) × 1 × a × Ψ₀ = H0 × Ψ₀
    Remarkable: V_ic = H0 × Ψ₀, independent of a_init!
    The displacement is D(a_init) × Ψ₀ = a_init × Ψ₀.
    So: V_ic = H0/a_init × (a_init × Ψ₀) = H0/a_init × displacement

    sigma_1 is the rms of D(a_init)*Ψ₀ (=a_init*Ψ₀ for EdS),
    the actual displacement at a_init in units of L/N.

    Parameters
    ----------
    N       : int, particles per side
    L       : float, comoving box size
    n       : float, spectral index
    sigma_1 : float, desired rms displacement at a_init in units of (L/N)
    a_init  : float, initial scale factor (e.g. 0.02)
    H0      : float, Hubble constant in internal units (e.g. 100 h km/s/Mpc)
    seed    : int

    Returns
    -------
    pos, vel, ids, m_part
    """
    dx = L / N

    # Lagrangian grid (comoving)
    x_1d = (np.arange(N) + 0.5) * dx
    qx, qy = np.meshgrid(x_1d, x_1d, indexing='ij')

    # Displacement field Ψ₀ (at D=1, a=1 normalization)
    psi_x, psi_y, delta, _ = zeldovich_displacement_2d(
        N, L, n, seed=seed, k_min=k_min, k_max=k_max)

    # Normalize so rms(D(a_init)*Ψ₀) = sigma_1 * (L/N)
    D_init = growth_factor_eds(a_init)          # = a_init for EdS
    rms_total = np.sqrt(np.mean(psi_x**2 + psi_y**2))
    if rms_total > 0:
        scale = sigma_1 * dx / (D_init * rms_total)
    else:
        scale = 0.0
    psi_x *= scale
    psi_y *= scale

    disp_x = D_init * psi_x   # displacement at a_init
    disp_y = D_init * psi_y

    print(f"EdS ICs at a_init = {a_init}")
    print(f"  D(a_init) = {D_init:.4f}")
    print(f"  rms displacement = {np.sqrt(np.mean(disp_x**2+disp_y**2))/dx:.4f} × (L/N)")

    # Positions (comoving)
    pos_x = (qx + disp_x) % L
    pos_y = (qy + disp_y) % L
    pos = np.stack([pos_x, pos_y], axis=-1).reshape(-1, 2)

    # Gadget IC velocities for EdS
    # V_ic = H0 × Ψ₀  (derived above, independent of a_init for EdS)
    # Equivalently: V_ic = H0/a_init × displacement  (= H(a_init)*f*disp)
    H_a = hubble_eds(a_init, H0)
    f_a = 1.0   # EdS growth rate
    # Cross-check: sqrt(a)*H(a)*f*D*Psi0 = sqrt(a)*(H0/a^1.5)*1*a*Psi0 = H0*Psi0
    vel_factor = H0    # = H_a * f_a * D_init * sqrt(a_init) / sqrt(a_init) simplified
    vel_x = vel_factor * psi_x
    vel_y = vel_factor * psi_y

    print(f"  Velocity factor: V_ic = H0 × Ψ₀ = {H0:.2f} × Ψ₀")
    print(f"  rms velocity = {np.sqrt(np.mean(vel_x**2+vel_y**2)):.4f} [V units]")

    vel = np.stack([vel_x, vel_y], axis=-1).reshape(-1, 2)

    # Particle mass: Omega0=1 (EdS), critical surface density
    # In Gadget units (for G to come out right), we set mass so that
    # the gravitational constant G equals the value in the parameter file.
    # For a unit box with Omega_m=1 EdS:
    #   rho_crit = 3H0²/(8πG), rho_matter = Omega0 × rho_crit
    #   For a 2D slice of thickness dz: Sigma = rho_matter × dz
    # Since we are in pure 2D, we set the particle mass so that the
    # mean surface density gives the correct Omega check in init.c.
    # With G=GravityConstantInternal, BoxSize=L, Omega0=1:
    #   total_mass = Omega0 × (3H0²/8πG) × L³ / L  ... this is 3D formula
    # The 2D code's check_omega uses: omega = mass/(BoxSize²) / (3H²/(8πG))
    # For Omega0=1: total_mass = (3H0²/(8πG)) × L²
    # With G=4.3009e-3 pc*M_sun^-1*(km/s)^2 for typical Gadget units,
    # H0=70km/s/Mpc, L=50 Mpc/h, this gives a specific mass.
    # For simplicity, we store equal masses (so the mass block is in the header).
    m_part = L**2 * (3.0 * H0**2 / (8.0 * np.pi)) / N**2  # assumes G=1
    # Note: the actual G in the parameter file must be set to make this consistent.

    ids = np.arange(1, N**2 + 1, dtype=np.int32)

    return pos.astype(np.float32), vel.astype(np.float32), ids, m_part, a_init


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def check_power_spectrum(psi_x, psi_y, N, L, n_expected):
    """Compute and verify the power spectrum of the displacement field.

    The displacement power spectrum should scale as k^(n-2) since
    Ψ(k) = ik/k² × δ(k) → |Ψ|² ∝ P_δ(k)/k² ∝ k^(n-2).
    """
    Psi_x_k = np.fft.fft2(psi_x)
    Psi_y_k = np.fft.fft2(psi_y)
    P_Psi_k = (np.abs(Psi_x_k)**2 + np.abs(Psi_y_k)**2) / N**4

    kx = np.fft.fftfreq(N, d=L/N) * 2 * np.pi
    KX, KY = np.meshgrid(kx, kx, indexing='ij')
    K = np.sqrt(KX**2 + KY**2)

    # Bin by k
    dk = 2 * np.pi / L
    k_bins = np.arange(0.5, N // 2 + 0.5) * dk
    k_centers = (k_bins[:-1] + k_bins[1:]) / 2
    P_binned = np.zeros(len(k_centers))
    counts    = np.zeros(len(k_centers))

    for i, (k0, k1) in enumerate(zip(k_bins[:-1], k_bins[1:])):
        mask = (K > k0) & (K <= k1)
        if mask.sum() > 0:
            P_binned[i] = P_Psi_k[mask].mean()
            counts[i]   = mask.sum()

    return k_centers, P_binned, counts


def verify_displacement_divergence(psi_x, psi_y, delta, N, L):
    """Verify ∇·Ψ = -δ (Lagrangian continuity equation).

    The displacement field is computed so that its divergence equals the
    negative density contrast. This is a fundamental check.
    """
    dx = L / N
    # Finite-difference divergence
    div_psi = (np.roll(psi_x, -1, axis=0) - np.roll(psi_x, 1, axis=0)) / (2*dx) \
            + (np.roll(psi_y, -1, axis=1) - np.roll(psi_y, 1, axis=1)) / (2*dx)
    # Normalize delta to match the FFT normalization used above
    # delta was computed as ifft2(delta_k).real (not divided by N²)
    # and psi is in units of L, so div_psi is in units of 1
    # This is an approximate check; spectral methods would be exact.
    corr = np.corrcoef(div_psi.ravel(), (-delta).ravel())[0, 1]
    return corr, div_psi


# ---------------------------------------------------------------------------
# Parameter file generator
# ---------------------------------------------------------------------------

def write_parameter_file(fname, ic_file, out_dir,
                         boxsize, time_begin, time_end,
                         cosmological=False, H0=70.0, Omega0=1.0,
                         softening=None, N=None):
    """Write a Gadget-2D parameter file.

    Non-cosmological mode: ComovingIntegrationOn=0, TimeBegin=0, TimeMax in
    physical time units. BoxSize in code units.

    Cosmological EdS mode: ComovingIntegrationOn=1, TimeBegin=a_init,
    TimeMax=a_final (scale factors).
    """
    if softening is None and N is not None:
        softening = 0.02 * boxsize / N   # ~1/50 of mean particle separation
    elif softening is None:
        softening = 0.01 * boxsize

    os.makedirs(out_dir, exist_ok=True)

    if cosmological:
        cosmo_block = f"""\
ComovingIntegrationOn     1
Omega0                    {Omega0}
OmegaBaryon               0.0
OmegaLambda               0.0
HubbleParam               {H0/100.0:.4f}
BoxSize                   {boxsize:.6g}
"""
        timebase = f"""\
TimeBegin                 {time_begin:.6g}
TimeMax                   {time_end:.6g}
TimeBetSnapshot           {time_end/10:.6g}
TimeOfFirstSnapshot       {time_begin * 1.5:.6g}
"""
    else:
        cosmo_block = f"""\
ComovingIntegrationOn     0
BoxSize                   {boxsize:.6g}
"""
        timebase = f"""\
TimeBegin                 0.0
TimeMax                   {time_end:.6g}
TimeBetSnapshot           {time_end/10:.6g}
TimeOfFirstSnapshot       {time_end/10:.6g}
"""

    content = f"""\
%--- Gadget-2D parameter file (auto-generated) ---

InitCondFile              {ic_file}
OutputDir                 {out_dir}
SnapshotFileBase          snap
EnergyFile                energy.txt
InfoFile                  info.txt
TimingsFile               timings.txt
CpuFile                   cpu.txt
RestartFile               restart

ICFormat                  1
SnapFormat                1

{cosmo_block}
{timebase}
TimeBetStatistics         {time_end/20:.6g}
CpuTimeBetRestartFile     3600

%--- Accuracy
ErrTolIntAccuracy         0.025
MaxSizeTimestep           {time_end/100:.6g}
MinSizeTimestep           0.0
ErrTolTheta               0.5
TypeOfOpeningCriterion    1
ErrTolForceAcc            0.002
TreeDomainUpdateFrequency 0.05
MaxRMSDisplacementFac     0.2

%--- Memory and buffer
PartAllocFactor           1.5
TreeAllocFactor           0.8
BufferSize                25

%--- Output options
NumFilesPerSnapshot       1
NumFilesWrittenInParallel 1

%--- Time integration
TypeOfTimestepCriterion   0

%--- Gravity
GravityConstantInternal   1.0

UnitLength_in_cm          1.0
UnitMass_in_g             1.0
UnitVelocity_in_cm_per_s  1.0

%--- Softening (Plummer equivalent)
SofteningGas              0.0
SofteningHalo             {softening:.6g}
SofteningDisk             0.0
SofteningBulge            0.0
SofteningStars            0.0
SofteningBndry            0.0

SofteningGasMaxPhys       0.0
SofteningHaloMaxPhys      {softening:.6g}
SofteningDiskMaxPhys      0.0
SofteningBulgeMaxPhys     0.0
SofteningStarsMaxPhys     0.0
SofteningBndryMaxPhys     0.0

%--- SPH (unused in 2D collisionless mode, must still be present)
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
OutputListOn              0
OutputListFilename        output_times.txt
"""

    with open(fname, 'w') as f:
        f.write(content)
    print(f"Wrote parameter file to '{fname}'")


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_ic(pos, N, L, outfile=None):
    """Quick visualization of the initial particle distribution."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Scatter plot (subsample if large)
        step = max(1, len(pos) // 5000)
        axes[0].scatter(pos[::step, 0], pos[::step, 1],
                        s=0.5, c='k', alpha=0.4, linewidths=0)
        axes[0].set_xlim(0, L)
        axes[0].set_ylim(0, L)
        axes[0].set_aspect('equal')
        axes[0].set_title(f'Particle positions (N={int(N**2)})')
        axes[0].set_xlabel('x')
        axes[0].set_ylabel('y')

        # Density map
        H, _, _ = np.histogram2d(pos[:, 0], pos[:, 1],
                                  bins=min(N, 256),
                                  range=[[0, L], [0, L]])
        H_plot = np.maximum(H, 0.01)
        im = axes[1].imshow(H_plot.T, origin='lower', aspect='equal',
                            extent=[0, L, 0, L], cmap='inferno',
                            norm=LogNorm(vmin=H_plot.min(), vmax=H_plot.max()))
        plt.colorbar(im, ax=axes[1], label='Particle count')
        axes[1].set_title('Projected density (log scale)')
        axes[1].set_xlabel('x')
        axes[1].set_ylabel('y')

        plt.tight_layout()
        if outfile:
            plt.savefig(outfile, dpi=150, bbox_inches='tight')
            print(f"Saved plot to '{outfile}'")
        else:
            plt.show()
        plt.close()
    except ImportError:
        print("matplotlib not available; skipping plot")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Generate 2D Zeldovich initial conditions for Gadget-2D',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)

    parser.add_argument('--mode', choices=['noncosmological', 'eds'],
                        default='noncosmological',
                        help='Simulation mode (default: noncosmological)')
    parser.add_argument('-N', '--ngrid', type=int, default=64,
                        help='Number of particles per side (default: 64)')
    parser.add_argument('-L', '--boxsize', type=float, default=1.0,
                        help='Box size in code units (default: 1.0)')
    parser.add_argument('-n', '--spectral-index', type=float, default=-1.0,
                        help='Power spectrum index P(k)∝k^n (default: -1.0)')
    parser.add_argument('--sigma', type=float, default=0.3,
                        help='RMS displacement in units of mean particle separation '
                             '(default: 0.3; must be <1 for Zeldovich validity)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--velocity', choices=['growing', 'cold'], default='growing',
                        help='Velocity mode for non-cosmological runs (default: growing)')
    parser.add_argument('--a-init', type=float, default=0.02,
                        help='Initial scale factor for EdS runs (default: 0.02)')
    parser.add_argument('--H0', type=float, default=70.0,
                        help='Hubble constant in internal units for EdS (default: 70.0)')
    parser.add_argument('--time-max', type=float, default=None,
                        help='Simulation end time (default: auto)')
    parser.add_argument('-o', '--output', default='ics/ic_2d',
                        help='Output base filename (default: ics/ic_2d)')
    parser.add_argument('--no-plot', action='store_true',
                        help='Skip visualization')
    parser.add_argument('--kmin', type=float, default=None,
                        help='Low-k cutoff in units of 2π/L (default: None)')
    parser.add_argument('--kmax', type=float, default=None,
                        help='High-k cutoff in units of 2π/L (default: None)')

    args = parser.parse_args()

    N = args.ngrid
    L = args.boxsize
    n = args.spectral_index
    seed = args.seed
    sigma = args.sigma
    out_base = args.output

    # Convert cutoffs to physical units
    k_min = args.kmin * 2 * np.pi / L if args.kmin is not None else None
    k_max = args.kmax * 2 * np.pi / L if args.kmax is not None else None

    os.makedirs(os.path.dirname(out_base) if os.path.dirname(out_base) else '.', exist_ok=True)
    ic_file = out_base + '.dat'
    param_file = out_base + '.param'
    out_dir = os.path.dirname(out_base) + '/output' if os.path.dirname(out_base) else 'output'

    print(f"=== Gadget-2D IC Generator ===")
    print(f"Mode:           {args.mode}")
    print(f"Grid:           {N} × {N} = {N**2} particles")
    print(f"Box size:       {L}")
    print(f"Spectral index: n = {n}  (P(k) ∝ k^{n})")
    print(f"RMS displacement: σ = {sigma} × (L/N)")
    print(f"Random seed:    {seed}")
    print()

    if sigma >= 1.0:
        print("WARNING: σ >= 1.0 — Zeldovich approximation invalid (shell-crossing expected).")
        print("         Use σ < 0.5 for quasi-linear regime.")

    if args.mode == 'noncosmological':
        pos, vel, ids, m_part = generate_noncosmological(
            N, L, n, sigma, seed=seed, k_min=k_min, k_max=k_max,
            G=1.0, velocity_mode=args.velocity)

        time_max = args.time_max or 10.0 / np.sqrt(2 * np.pi * 1.0)  # ~1/ω_J
        write_gadget2d_ic(ic_file, pos, vel, ids, m_part,
                          time=0.0, boxsize=L)
        write_parameter_file(param_file, os.path.abspath(ic_file), out_dir,
                             boxsize=L, time_begin=0.0, time_end=time_max,
                             cosmological=False, N=N)

    elif args.mode == 'eds':
        a_init = args.a_init
        H0     = args.H0
        result = generate_cosmological_eds(
            N, L, n, sigma, a_init, H0=H0, seed=seed,
            k_min=k_min, k_max=k_max)
        pos, vel, ids, m_part, a_init = result

        time_max = args.time_max or 1.0  # a = 1 (today)
        write_gadget2d_ic(ic_file, pos, vel, ids, m_part,
                          time=a_init, boxsize=L,
                          omega0=1.0, omegalambda=0.0, hubble=H0/100.0)
        write_parameter_file(param_file, os.path.abspath(ic_file), out_dir,
                             boxsize=L, time_begin=a_init, time_end=time_max,
                             cosmological=True, H0=H0, Omega0=1.0, N=N)

    if not args.no_plot:
        plot_ic(pos, N, L, outfile=out_base + '_plot.png')

    print(f"\nDone. Files written:")
    print(f"  IC file:        {ic_file}")
    print(f"  Parameter file: {param_file}")
    print(f"\nRun with:")
    print(f"  ./Gadget2-2d {param_file}")


if __name__ == '__main__':
    main()
