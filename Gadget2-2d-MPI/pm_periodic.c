/*! \file pm_periodic.c
 *  \brief 2D periodic PM force — serial FFTW r2c/c2r, density gathered via MPI_Allreduce.
 *
 *  Physics: 2D Poisson equation  nabla^2 Phi = 4*pi*G*Sigma  (4piG convention)
 *    Green's function:  Phi_hat(k) = -G N^2 smth / (pi k^2_grid) * rho_hat_k
 *    Force:  F_d = (2pi/L)/N^2 * IFFT(-i k_d Phi_hat)
 *
 *  MPI strategy (per PM step):
 *    1. Each rank CIC-assigns its local particles -> partial fft_buf (full N x N).
 *    2. MPI_Allreduce(SUM) -> global density on every rank (in-place, padded array).
 *    3. Each rank: serial 2D r2c FFT -> k-space in fft_buf_c.
 *    4. Apply Green's function; save potential in phi_grid.
 *    5. For each force dimension {x, y}:
 *         a. gradient = -i k_d * phi_grid  -> fft_buf_c
 *         b. serial 2D c2r IFFT -> real force in fft_buf
 *         c. CIC readout for local particles -> P[i].GravPM[d].
 *
 *  No FFTW-MPI needed: each rank computes the full N^2 force grid.
 *  The only MPI is the Allreduce for the density (step 2).
 */

#ifdef PMGRID
#ifdef PERIODIC

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>
#include <fftw3.h>

#include "allvars.h"
#include "proto.h"

#define PMGRID2    (PMGRID / 2 + 1)
#define PMGRID_PAD (2 * PMGRID2)          /* row stride for in-place r2c */

/* In-place FFT buffer: PMGRID rows x PMGRID_PAD doubles.
 * As real (density / force): fft_buf[ix * PMGRID_PAD + iy], iy = 0..PMGRID-1.
 * As complex (k-space):      fft_buf_c[kx * PMGRID2 + ky], ky = 0..PMGRID2-1.   */
static double       *fft_buf;
static fftw_complex *fft_buf_c;   /* alias: fft_buf_c = (fftw_complex*)fft_buf  */

/* Saved potential k-grid between x/y force passes */
static fftw_complex *phi_grid;    /* PMGRID * PMGRID2 complex elements          */

static fftw_plan fft_forward_plan;   /* r2c forward  */
static fftw_plan fft_backward_plan;  /* c2r backward */


/* -----------------------------------------------------------------------
 * Initialise FFTW plans and allocate buffers.
 */
void pm_init_periodic(void)
{
  All.Asmth[0] = ASMTH * All.BoxSize / PMGRID;
  All.Rcut[0]  = RCUT  * All.Asmth[0];

  if(ThisTask == 0)
    {
      printf("2D PM (serial FFTW): PMGRID=%d  Asmth=%.4g  Rcut=%.4g\n",
             PMGRID, All.Asmth[0], All.Rcut[0]);
      fflush(stdout);
    }

  /* In-place r2c buffer: PMGRID rows, each PMGRID_PAD doubles wide */
  fft_buf   = (double *)       fftw_malloc(sizeof(double) * PMGRID * PMGRID_PAD);
  fft_buf_c = (fftw_complex *) fft_buf;

  /* Separate potential k-grid */
  phi_grid  = (fftw_complex *) fftw_malloc(sizeof(fftw_complex) * PMGRID * PMGRID2);

  if(!fft_buf || !phi_grid)
    {
      if(ThisTask == 0) printf("pm_init_periodic: out of memory\n");
      endrun(8801);
    }

  /* Serial in-place r2c / c2r plans */
  fft_forward_plan  = fftw_plan_dft_r2c_2d(PMGRID, PMGRID,
                                             fft_buf, fft_buf_c,
                                             FFTW_ESTIMATE);
  fft_backward_plan = fftw_plan_dft_c2r_2d(PMGRID, PMGRID,
                                             fft_buf_c, fft_buf,
                                             FFTW_ESTIMATE);
}

/* Stubs kept for compatibility with callers in longrange.c */
void pm_init_periodic_allocate(int dimprod) { (void)dimprod; }
void pm_init_periodic_free(void)            { }


/* -----------------------------------------------------------------------
 * CIC density assignment into the padded fft_buf.
 * Uses PMGRID_PAD stride (required for in-place r2c).
 */
static void cic_assign(void)
{
  int i, ix0, iy0, ix1, iy1;
  double px, py, wx, wy, m;
  double to_grid = PMGRID / All.BoxSize;

  memset(fft_buf, 0, sizeof(double) * PMGRID * PMGRID_PAD);

  for(i = 0; i < NumPart; i++)
    {
      px = P[i].Pos[0] * to_grid;
      py = P[i].Pos[1] * to_grid;

      ix0 = (int)px;  wx = px - ix0;
      iy0 = (int)py;  wy = py - iy0;

      ix0 = ((ix0 % PMGRID) + PMGRID) % PMGRID;
      iy0 = ((iy0 % PMGRID) + PMGRID) % PMGRID;
      ix1 = (ix0 + 1) % PMGRID;
      iy1 = (iy0 + 1) % PMGRID;

      m = P[i].Mass;
      fft_buf[ix0 * PMGRID_PAD + iy0] += m * (1 - wx) * (1 - wy);
      fft_buf[ix1 * PMGRID_PAD + iy0] += m *      wx  * (1 - wy);
      fft_buf[ix0 * PMGRID_PAD + iy1] += m * (1 - wx) *      wy;
      fft_buf[ix1 * PMGRID_PAD + iy1] += m *      wx  *      wy;
    }
}


/* -----------------------------------------------------------------------
 * CIC force readout from fft_buf (after c2r, PMGRID_PAD stride) into GravPM[dim].
 */
static void cic_readout(int dim, double factor)
{
  int i, ix0, iy0, ix1, iy1;
  double px, py, dx, dy, acc;
  double to_grid = PMGRID / All.BoxSize;

  for(i = 0; i < NumPart; i++)
    {
      px = P[i].Pos[0] * to_grid;
      py = P[i].Pos[1] * to_grid;

      ix0 = (int)px;  dx = px - ix0;
      iy0 = (int)py;  dy = py - iy0;

      ix0 = ((ix0 % PMGRID) + PMGRID) % PMGRID;
      iy0 = ((iy0 % PMGRID) + PMGRID) % PMGRID;
      ix1 = (ix0 + 1) % PMGRID;
      iy1 = (iy0 + 1) % PMGRID;

      acc  = fft_buf[ix0 * PMGRID_PAD + iy0] * (1 - dx) * (1 - dy);
      acc += fft_buf[ix1 * PMGRID_PAD + iy0] *      dx  * (1 - dy);
      acc += fft_buf[ix0 * PMGRID_PAD + iy1] * (1 - dx) *      dy;
      acc += fft_buf[ix1 * PMGRID_PAD + iy1] *      dx  *      dy;

      P[i].GravPM[dim] = acc * factor;
    }
}


/* -----------------------------------------------------------------------
 * Main 2D periodic PM force computation.
 * Each MPI rank computes the full force grid independently using serial FFTW.
 */
void pmforce_periodic(void)
{
  int kx, ky, ip;
  double kxg, k2, smth, green, asmth2;
  double phi_re, phi_im;
  double k_to_phys = 2.0 * M_PI / All.BoxSize;
  double readout_fac = k_to_phys / ((double)PMGRID * (double)PMGRID);

  if(ThisTask == 0)
    {
      printf("2D PM force (serial FFTW, PMGRID=%d)...\n", PMGRID);
      fflush(stdout);
    }

  force_treefree();

  asmth2  = k_to_phys * All.Asmth[0];
  asmth2 *= asmth2;

  /* Step 1: CIC density from local particles (padded r2c layout) */
  cic_assign();

  /* Step 2: Allreduce to assemble global density on all ranks.
   * The padding columns are 0 on all ranks, so summing them is safe. */
  MPI_Allreduce(MPI_IN_PLACE, fft_buf, PMGRID * PMGRID_PAD, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

  /* Step 3: Forward r2c FFT -> density in k-space (fft_buf_c) */
  fftw_execute(fft_forward_plan);

  /* Step 4: Green's function; save potential in phi_grid */
  for(kx = 0; kx < PMGRID; kx++)
    {
      kxg = (kx <= PMGRID / 2) ? (double)kx : (double)(kx - PMGRID);

      for(ky = 0; ky < PMGRID2; ky++)
        {
          ip = kx * PMGRID2 + ky;
          k2 = kxg * kxg + (double)ky * ky;

          if(k2 == 0.0)
            {
              fft_buf_c[ip][0] = fft_buf_c[ip][1] = 0.0;
              phi_grid[ip][0]  = phi_grid[ip][1]  = 0.0;
              continue;
            }

          smth = exp(-k2 * asmth2);

          /* CIC deconvolution (assignment + readout = squared) */
          double fx = 1.0, fy = 1.0;
          if(kxg != 0.0) { double t = M_PI * kxg / PMGRID; fx = sin(t) / t; }
          if(ky  != 0)   { double t = M_PI * ky  / PMGRID; fy = sin(t) / t; }
          double ff = 1.0 / (fx * fy);
          smth *= ff * ff * ff * ff;

          /* 2D Green's function: G(k) = G N^2 smth / (pi k^2) */
          green = All.G * (double)(PMGRID * PMGRID) * smth / (M_PI * k2);

          phi_grid[ip][0] = -green * fft_buf_c[ip][0];
          phi_grid[ip][1] = -green * fft_buf_c[ip][1];
        }
    }

  /* Step 5a: x-force  Fx = -i kx * phi */
  for(kx = 0; kx < PMGRID; kx++)
    {
      kxg = (kx <= PMGRID / 2) ? (double)kx : (double)(kx - PMGRID);
      for(ky = 0; ky < PMGRID2; ky++)
        {
          ip = kx * PMGRID2 + ky;
          phi_re = phi_grid[ip][0];
          phi_im = phi_grid[ip][1];
          fft_buf_c[ip][0] =  kxg * phi_im;   /* Re(-i kxg phi) */
          fft_buf_c[ip][1] = -kxg * phi_re;   /* Im(-i kxg phi) */
        }
    }
  fftw_execute(fft_backward_plan);
  cic_readout(0, readout_fac);

  /* Step 5b: y-force  Fy = -i ky * phi */
  for(kx = 0; kx < PMGRID; kx++)
    for(ky = 0; ky < PMGRID2; ky++)
      {
        ip = kx * PMGRID2 + ky;
        phi_re = phi_grid[ip][0];
        phi_im = phi_grid[ip][1];
        fft_buf_c[ip][0] =  (double)ky * phi_im;   /* Re(-i ky phi) */
        fft_buf_c[ip][1] = -(double)ky * phi_re;   /* Im(-i ky phi) */
      }
  fftw_execute(fft_backward_plan);
  cic_readout(1, readout_fac);

  /* Finish */
  force_treeallocate((int)(All.TreeAllocFactor * All.MaxPart) + NTopnodes, All.MaxPart);
  All.NumForcesSinceLastDomainDecomp =
    1 + All.TotNumPart * All.TreeDomainUpdateFrequency;

  if(ThisTask == 0)
    {
      printf("2D PM done.\n");
      fflush(stdout);
    }
}


void pmpotential_periodic(void) { }

#endif  /* PERIODIC */
#endif  /* PMGRID   */
