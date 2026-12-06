/// \file mps.h
/// \brief Matrix product state (MPS) data structure.

#pragma once

#include "block_sparse_tensor.h"
#include "bond_ops.h"


//________________________________________________________________________________________________________________________
///
/// \brief Matrix product state (MPS) data structure.
///
struct mps
{
	struct block_sparse_tensor* a;  //!< tensors associated with sites, with dimensions \f$D_i \times d \times D_{i+1}\f$; array of length 'nsites'
	qnumber* qsite;                 //!< physical quantum numbers at each site
	ct_long d;                      //!< local physical dimension of each site
	enum abelian_symmetry symm;     //!< abelian symmetry
	int nsites;                     //!< number of sites
};


//________________________________________________________________________________________________________________________
//

// allocation and construction

void allocate_empty_mps(const int nsites, const ct_long d, const enum abelian_symmetry symm, const qnumber* qsite, struct mps* mps);

void allocate_mps(CT_GPU_CTX_PARAM(ctx) const enum numeric_type dtype, const int nsites, const ct_long d, const enum abelian_symmetry symm, const qnumber* qsite, const ct_long* dim_bonds, const qnumber** qbonds, struct mps* mps);

void delete_mps(struct mps* mps);

void copy_mps(const struct mps* src, struct mps* dst);

void construct_random_mps(CT_GPU_CTX_PARAM(ctx) const enum numeric_type dtype, const int nsites, const ct_long d, const enum abelian_symmetry symm, const qnumber* qsite, const qnumber qnum_sector, const ct_long max_vdim, struct rng_state* rng_state, struct mps* mps);

bool mps_is_consistent(const struct mps* mps);

bool mps_allclose(const struct mps* chi, const struct mps* psi, const double tol);


//________________________________________________________________________________________________________________________
///
/// \brief Dimension of i-th virtual bond of a matrix product state, starting with the leftmost (dummy) bond.
///
static inline ct_long mps_bond_dim(const struct mps* mps, const int i)
{
	return (i < mps->nsites ? mps->a[i].dim_logical[0] : mps->a[mps->nsites - 1].dim_logical[2]);
}


//________________________________________________________________________________________________________________________
//

// numeric type casting

void mps_cast_dtype(struct mps* mps, const enum numeric_type target_dtype);


//________________________________________________________________________________________________________________________
//

// inner product and norm

void mps_vdot(const struct mps* chi, const struct mps* psi, void* ret);

double mps_norm(const struct mps* psi);


//________________________________________________________________________________________________________________________
//

// logical addition

void mps_add(const struct mps* chi, const struct mps* psi, struct mps* ret);


//________________________________________________________________________________________________________________________
//

// orthonormalization and canonical forms

/// \brief MPS orthonormalization mode.
enum mps_orthonormalization_mode
{
	MPS_ORTHONORMAL_LEFT  = 0,  //!< left-orthonormal
	MPS_ORTHONORMAL_RIGHT = 1,  //!< right-orthonormal
};

void mps_tensor_split_qr(struct block_sparse_tensor* a, struct block_sparse_tensor* r);

void mps_tensor_split_rq(struct block_sparse_tensor* a, struct block_sparse_tensor* r);

void mps_local_orthonormalize_qr(struct block_sparse_tensor* a, struct block_sparse_tensor* a_next);

void mps_local_orthonormalize_rq(struct block_sparse_tensor* a, struct block_sparse_tensor* a_prev);

double mps_orthonormalize_qr(struct mps* mps, const enum mps_orthonormalization_mode mode);


int mps_local_orthonormalize_left_svd(const double tol, const ct_long max_vdim, const bool renormalize,
	struct block_sparse_tensor* a, struct block_sparse_tensor* a_next, struct trunc_info* info);

int mps_local_orthonormalize_right_svd(const double tol, const ct_long max_vdim, const bool renormalize,
	struct block_sparse_tensor* a, struct block_sparse_tensor* a_prev, struct trunc_info* info);

int mps_compress(const double tol, const ct_long max_vdim, const enum mps_orthonormalization_mode mode,
	struct mps* mps, double* norm, double* trunc_scale, struct trunc_info* info);

int mps_compress_rescale(const double tol, const ct_long max_vdim, const enum mps_orthonormalization_mode mode,
	struct mps* mps, double* trunc_scale, struct trunc_info* info);


//________________________________________________________________________________________________________________________
//

// splitting and merging

int mps_split_tensor_svd(const struct block_sparse_tensor* a, const ct_long d[2], const qnumber* new_qsite[2],
	const double tol, const ct_long max_vdim, const bool renormalize, const enum singular_value_distr svd_distr,
	struct block_sparse_tensor* a0, struct block_sparse_tensor* a1, struct trunc_info* info);


void mps_merge_tensor_pair(const struct block_sparse_tensor* a0, const struct block_sparse_tensor* a1, struct block_sparse_tensor* a);


//________________________________________________________________________________________________________________________
//

// conversion to a statevector (intended for testing)

void mps_to_statevector(const struct mps* mps, struct block_sparse_tensor* vec);


//________________________________________________________________________________________________________________________
//

// storage in HDF5 file format

int save_mps(const char* filename, const struct mps* mps);

int load_mps(CT_GPU_CTX_PARAM(ctx) const char* filename, struct mps* mps);
