/*! \file peano.c
 *  \brief 2D Morton Z-order curve key and particle sorting.
 *
 *  Replaces the 3D Peano-Hilbert curve from Gadget-2.07 with a 2D Morton
 *  (Z-order) key formed by bit-interleaving the x and y integer coordinates.
 *  The sorting logic (gas-first, then collisionless) is preserved unchanged.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>

#include "allvars.h"
#include "proto.h"


static struct peano_hilbert_data
{
  peanokey key;
  int index;
}
 *mp;

static int *Id;


/*! Compute a 2D Morton (Z-order) key by bit-interleaving x and y.
 *  x and y are integers in [0, 2^bits - 1].
 *  Result has 2*bits significant bits: even bits are from x, odd bits from y.
 */
peanokey peano_hilbert_key(int x, int y, int bits)
{
  int i;
  peanokey key = 0;

  for(i = bits - 1; i >= 0; i--)
    {
      key <<= 2;
      if(x & (1 << i)) key |= 1;
      if(y & (1 << i)) key |= 2;
    }
  return key;
}


/*! Comparison kernel for sorting Morton keys. */
int compare_key(const void *a, const void *b)
{
  if(((struct peano_hilbert_data *) a)->key < ((struct peano_hilbert_data *) b)->key)
    return -1;
  if(((struct peano_hilbert_data *) a)->key > ((struct peano_hilbert_data *) b)->key)
    return +1;
  return 0;
}


/*! Sort all particles by their Morton key while keeping gas particles (type 0)
 *  in positions [0, N_gas) and collisionless particles in [N_gas, NumPart).
 */
void peano_hilbert_order(void)
{
  int i;

  if(ThisTask == 0)
    printf("begin Morton Z-order sort...\n");

  if(N_gas)
    {
      mp = malloc(sizeof(struct peano_hilbert_data) * N_gas);
      Id = malloc(sizeof(int) * N_gas);

      for(i = 0; i < N_gas; i++)
	{
	  mp[i].index = i;
	  mp[i].key = Key[i];
	}

      qsort(mp, N_gas, sizeof(struct peano_hilbert_data), compare_key);

      for(i = 0; i < N_gas; i++)
	Id[mp[i].index] = i;

      reorder_gas();

      free(Id);
      free(mp);
    }

  if(NumPart - N_gas > 0)
    {
      mp = malloc(sizeof(struct peano_hilbert_data) * (NumPart - N_gas));
      mp -= N_gas;

      Id = malloc(sizeof(int) * (NumPart - N_gas));
      Id -= N_gas;

      for(i = N_gas; i < NumPart; i++)
	{
	  mp[i].index = i;
	  mp[i].key = Key[i];
	}

      qsort(mp + N_gas, NumPart - N_gas, sizeof(struct peano_hilbert_data), compare_key);

      for(i = N_gas; i < NumPart; i++)
	Id[mp[i].index] = i;

      reorder_particles();

      Id += N_gas;
      free(Id);
      mp += N_gas;
      free(mp);
    }

  if(ThisTask == 0)
    printf("Morton Z-order sort done.\n");
}


/*! In-place rearrangement of gas particles (P and SphP) into sorted order. */
void reorder_gas(void)
{
  int i;
  struct particle_data Psave, Psource;
  struct sph_particle_data SphPsave, SphPsource;
  int idsource, idsave, dest;

  for(i = 0; i < N_gas; i++)
    {
      if(Id[i] != i)
	{
	  Psource = P[i];
	  SphPsource = SphP[i];
	  idsource = Id[i];
	  dest = Id[i];

	  do
	    {
	      Psave = P[dest];
	      SphPsave = SphP[dest];
	      idsave = Id[dest];

	      P[dest] = Psource;
	      SphP[dest] = SphPsource;
	      Id[dest] = idsource;

	      if(dest == i)
		break;

	      Psource = Psave;
	      SphPsource = SphPsave;
	      idsource = idsave;
	      dest = idsource;
	    }
	  while(1);
	}
    }
}


/*! In-place rearrangement of collisionless particles into sorted order. */
void reorder_particles(void)
{
  int i;
  struct particle_data Psave, Psource;
  int idsource, idsave, dest;

  for(i = N_gas; i < NumPart; i++)
    {
      if(Id[i] != i)
	{
	  Psource = P[i];
	  idsource = Id[i];
	  dest = Id[i];

	  do
	    {
	      Psave = P[dest];
	      idsave = Id[dest];

	      P[dest] = Psource;
	      Id[dest] = idsource;

	      if(dest == i)
		break;

	      Psource = Psave;
	      idsource = idsave;
	      dest = idsource;
	    }
	  while(1);
	}
    }
}
