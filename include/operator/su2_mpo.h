/// \file su2_mpo.h
/// \brief SU(2) symmetric matrix product operator (MPO) data structure and functions.

#pragma once

#include "su2_tensor.h"


//________________________________________________________________________________________________________________________
///
/// \brief SU(2) symmetric matrix product operator (MPO) data structure.
///
struct su2_mpo
{
	struct su2_tensor* a;  //!< tensors associated with sites, with logical axis ordering "left virtual", "physical output", "physical input", "right virtual"; array of length 'nsites'
	int nsites;            //!< number of sites
};


//________________________________________________________________________________________________________________________
//

// allocation and construction

void allocate_su2_mpo(CT_GPU_CTX_PARAM(ctx)
	const enum numeric_type dtype, const int nsites,
	const struct su2_irreducible_list* site_irreps, const ct_long* site_dim_degen,
	const struct su2_irreducible_list* bond_irreps, const ct_long** bond_dim_degen,
	struct su2_mpo* mpo);

void delete_su2_mpo(struct su2_mpo* mpo);

void construct_random_su2_mpo(CT_GPU_CTX_PARAM(ctx)
	const enum numeric_type dtype, const int nsites,
	const struct su2_irreducible_list* site_irreps, const ct_long* site_dim_degen,
	const qnumber max_bond_irrep, const ct_long max_bond_dim_degen,
	struct rng_state* rng_state, struct su2_mpo* mpo);

bool su2_mpo_is_consistent(const struct su2_mpo* mpo);


//________________________________________________________________________________________________________________________
//

// splitting and merging

void su2_mpo_contract_tensor_pair(const struct su2_tensor* a0, const struct su2_tensor* a1, struct su2_tensor* a);

void su2_mpo_merge_tensor_pair(const struct su2_tensor* a0, const struct su2_tensor* a1, struct su2_tensor* a);


//________________________________________________________________________________________________________________________
//

// conversion to a single tensor (intended for testing)

void su2_mpo_to_tensor(const struct su2_mpo* mpo, struct su2_tensor* mat);
