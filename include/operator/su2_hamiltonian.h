/// \file su2_hamiltonian.h
/// \brief Construction of common SU(2) symmetric quantum Hamiltonians.

#pragma once

#include "su2_mpo.h"


void construct_heisenberg_1d_su2_mpo(CT_GPU_CTX_PARAM(ctx) const int nsites, const double J, struct su2_mpo* mpo);

void construct_fermi_hubbard_1d_su2_mpo(CT_GPU_CTX_PARAM(ctx) const int nsites, const double t, const double u, const double mu, struct su2_mpo* mpo);
