/// \file tdvp.h
/// \brief TDVP time integration algorithm for MPS, based on a Lanczos iteration for the local time evolution steps.

#pragma once

#include "mps.h"
#include "mpo.h"


int tdvp_singlesite(const struct mpo* hamiltonian, const void* dt, const int num_steps, const int numiter_lanczos, struct mps* psi);


//________________________________________________________________________________________________________________________
///
/// \brief Options for running the two-site TDVP algorithm.
///
struct tdvp_twosite_options
{
	int numiter_lanczos;  //!< number of Lanczos iterations for each site-local time evolution step
	double tol_split;     //!< tolerance for splitting a temporarily merged MPS tensor pair
	ct_long max_vdim;     //!< maximum virtual bond dimension
};

void tdvp_twosite_default_options(struct tdvp_twosite_options* options);


int tdvp_twosite(const struct mpo* hamiltonian, const void* dt, const int num_steps, const struct tdvp_twosite_options* options, struct mps* psi);
