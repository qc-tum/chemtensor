/// \file tdvp.h
/// \brief TDVP time integration algorithm for MPS, based on a Lanczos iteration for the local time evolution steps.

#pragma once

#include "mps.h"
#include "mpo.h"


int tdvp_singlesite(const struct mpo* hamiltonian, const void* dt, const int num_steps, const int numiter_lanczos, struct mps* psi);
