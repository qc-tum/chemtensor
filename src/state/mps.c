/// \file mps.c
/// \brief Matrix product state (MPS) data structure.

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <complex.h>
#include <stdio.h>
#include "mps.h"
#include "aligned_memory.h"
#include "hdf5_util.h"
#include "logging.h"


//________________________________________________________________________________________________________________________
///
/// \brief Allocate an "empty" matrix product state, without the actual tensors.
///
void allocate_empty_mps(const int nsites, const ct_long d, const enum abelian_symmetry symm, const qnumber* qsite, struct mps* mps)
{
	assert(nsites >= 1);
	assert(d >= 1);
	mps->nsites = nsites;
	mps->d = d;

	mps->symm = symm;

	mps->qsite = ct_malloc(d * sizeof(qnumber));
	memcpy(mps->qsite, qsite, d * sizeof(qnumber));

	mps->a = ct_calloc(nsites, sizeof(struct block_sparse_tensor));
}


//________________________________________________________________________________________________________________________
///
/// \brief Allocate memory for a matrix product state. 'dim_bonds' and 'qbonds' must be arrays of length 'nsites + 1'.
///
void allocate_mps(CT_GPU_CTX_PARAM(ctx) const enum numeric_type dtype, const int nsites, const ct_long d, const enum abelian_symmetry symm, const qnumber* qsite, const ct_long* dim_bonds, const qnumber** qbonds, struct mps* mps)
{
	allocate_empty_mps(nsites, d, symm, qsite, mps);

	for (int i = 0; i < nsites; i++)
	{
		const ct_long dim[3] = { dim_bonds[i], d, dim_bonds[i + 1] };
		const enum tensor_axis_direction axis_dir[3] = { TENSOR_AXIS_OUT, TENSOR_AXIS_OUT, TENSOR_AXIS_IN };
		const qnumber* qnums[3] = { qbonds[i], qsite, qbonds[i + 1] };
		allocate_block_sparse_tensor(CT_GPU_CTX_ARG(ctx) dtype, 3, dim, symm, axis_dir, qnums, &mps->a[i]);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Delete a matrix product state (free memory).
///
void delete_mps(struct mps* mps)
{
	for (int i = 0; i < mps->nsites; i++)
	{
		delete_block_sparse_tensor(&mps->a[i]);
	}
	ct_free(mps->a);
	mps->a = NULL;
	mps->nsites = 0;

	ct_free(mps->qsite);
	mps->qsite = NULL;
	mps->d = 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Copy a matrix product state and its block sparse tensors.
///
void copy_mps(const struct mps* restrict src, struct mps* restrict dst)
{
	dst->nsites = src->nsites;
	
	dst->d = src->d;
	dst->symm = src->symm;
	dst->qsite = ct_malloc(src->d * sizeof(qnumber));
	memcpy(dst->qsite, src->qsite, src->d * sizeof(qnumber));

	dst->a = ct_malloc(src->nsites * sizeof(struct block_sparse_tensor));
	for (int i = 0; i < src->nsites; i++) {
		copy_block_sparse_tensor(&src->a[i], &dst->a[i]);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Construct a matrix product state with random normal tensor entries, given an overall quantum number sector and maximum virtual bond dimension.
///
void construct_random_mps(CT_GPU_CTX_PARAM(ctx) const enum numeric_type dtype, const int nsites, const ct_long d, const enum abelian_symmetry symm, const qnumber* qsite, const qnumber qnum_sector, const ct_long max_vdim, struct rng_state* rng_state, struct mps* mps)
{
	assert(nsites >= 1);
	assert(d >= 1);

	// virtual bond quantum numbers
	ct_long* dim_bonds = ct_malloc((nsites + 1) * sizeof(ct_long));
	qnumber** qbonds   = ct_malloc((nsites + 1) * sizeof(qnumber*));
	// dummy left virtual bond; set quantum number to zero
	dim_bonds[0] = 1;
	qbonds[0] = ct_malloc(sizeof(qnumber));
	qbonds[0][0] = 0;
	// dummy right virtual bond; set quantum number to overall quantum number sector
	dim_bonds[nsites] = 1;
	qbonds[nsites] = ct_malloc(sizeof(qnumber));
	qbonds[nsites][0] = qnum_sector;
	// virtual bond quantum numbers on left half
	for (int l = 1; l < (nsites + 1) / 2; l++)
	{
		// enumerate all combinations of left bond quantum numbers and local physical quantum numbers
		const ct_long dim_full = dim_bonds[l - 1] * d;
		qnumber* qnums_full = ct_malloc(dim_full * sizeof(qnumber));
		qnumber_outer_sum(symm, 1, qbonds[l - 1], dim_bonds[l - 1], 1, qsite, d, qnums_full);
		dim_bonds[l] = lmin(dim_full, max_vdim);
		qbonds[l] = ct_malloc(dim_bonds[l] * sizeof(qnumber));
		if (dim_full <= max_vdim) {
			memcpy(qbonds[l], qnums_full, dim_bonds[l] * sizeof(qnumber));
		}
		else {
			// randomly select quantum numbers
			uint64_t* idx = ct_malloc(max_vdim * sizeof(uint64_t));
			rand_choice(dim_full, max_vdim, rng_state, idx);
			for (ct_long i = 0; i < max_vdim; i++) {
				qbonds[l][i] = qnums_full[idx[i]];
			}
			ct_free(idx);
		}
		ct_free(qnums_full);
	}
	// virtual bond quantum numbers on right half
	for (int l = nsites - 1; l >= (nsites + 1) / 2; l--)
	{
		// enumerate all combinations of right bond quantum numbers and local physical quantum numbers
		const ct_long dim_full = dim_bonds[l + 1] * d;
		qnumber* qnums_full = ct_malloc(dim_full * sizeof(qnumber));
		qnumber_outer_sum(symm, 1, qbonds[l + 1], dim_bonds[l + 1], -1, qsite, d, qnums_full);
		dim_bonds[l] = lmin(dim_full, max_vdim);
		qbonds[l] = ct_malloc(dim_bonds[l] * sizeof(qnumber));
		if (dim_full <= max_vdim) {
			memcpy(qbonds[l], qnums_full, dim_bonds[l] * sizeof(qnumber));
		}
		else {
			// randomly select quantum numbers
			uint64_t* idx = ct_malloc(max_vdim * sizeof(uint64_t));
			rand_choice(dim_full, max_vdim, rng_state, idx);
			for (ct_long i = 0; i < max_vdim; i++) {
				qbonds[l][i] = qnums_full[idx[i]];
			}
			ct_free(idx);
		}
		ct_free(qnums_full);
	}

	allocate_mps(CT_GPU_CTX_ARG(ctx) dtype, nsites, d, symm, qsite, dim_bonds, (const qnumber**)qbonds, mps);

	for (int l = 0; l < nsites + 1; l++) {
		ct_free(qbonds[l]);
	}
	ct_free(qbonds);
	ct_free(dim_bonds);

	// fill MPS tensor entries with pseudo-random numbers, scaled by 1 / sqrt("number of entries")
	for (int l = 0; l < nsites; l++)
	{
		// logical number of entries in MPS tensor
		const ct_long nelem = integer_product(mps->a[l].dim_logical, mps->a[l].ndim);
		ct_numeric alpha;
		assert(mps->a[l].dtype == dtype);
		numeric_from_double(1.0 / sqrt(nelem), dtype, alpha);
		block_sparse_tensor_fill_random_normal(alpha, numeric_zero(dtype), rng_state, &mps->a[l]);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Internal consistency check of the MPS data structure.
///
bool mps_is_consistent(const struct mps* mps)
{
	if (mps->nsites <= 0) {
		return false;
	}
	if (mps->d <= 0) {
		return false;
	}

	// symmetry descriptions must match
	for (int i = 0; i < mps->nsites; i++)
	{
		if (mps->symm != mps->a[i].symm) {
			return false;
		}
	}

	// individual tensors must be internally consistent
	for (int i = 0; i < mps->nsites; i++)
	{
		if (!block_sparse_tensor_is_consistent(&mps->a[i])) {
			return false;
		}
	}

	// quantum numbers for physical legs of individual tensors must agree with 'qsite'
	for (int i = 0; i < mps->nsites; i++)
	{
		if (mps->a[i].ndim != 3) {
			return false;
		}
		if (mps->a[i].dim_logical[1] != mps->d) {
			return false;
		}
		if (!qnumber_all_equal(mps->d, mps->a[i].axis_qnums_logical[1], mps->qsite)) {
			return false;
		}
	}

	// virtual bond quantum numbers must match
	for (int i = 0; i < mps->nsites - 1; i++)
	{
		if (mps->a[i].dim_logical[2] != mps->a[i + 1].dim_logical[0]) {
			return false;
		}
		if (!qnumber_all_equal(mps->a[i].dim_logical[2], mps->a[i].axis_qnums_logical[2], mps->a[i + 1].axis_qnums_logical[0])) {
			return false;
		}
	}

	// axis directions
	for (int i = 0; i < mps->nsites; i++)
	{
		if (mps->a[i].axis_dir[0] != TENSOR_AXIS_OUT ||
		    mps->a[i].axis_dir[1] != TENSOR_AXIS_OUT ||
		    mps->a[i].axis_dir[2] != TENSOR_AXIS_IN) {
			return false;
		}
	}

	return true;
}


//________________________________________________________________________________________________________________________
///
/// \brief Test whether two matrix product states agree in terms of sites, quantum numbers and entries within tolerance 'tol'.
///
bool mps_allclose(const struct mps* chi, const struct mps* psi, const double tol)
{
	if (chi->nsites != psi->nsites) {
		return false;
	}

	if (chi->d != psi->d) {
		return false;
	}

	if (chi->symm != psi->symm) {
		return false;
	}

	if (!qnumber_all_equal(chi->d, chi->qsite, psi->qsite)) {
		return false;
	}

	for (int i = 0; i < chi->nsites; i++) {
		if (!block_sparse_tensor_allclose(&chi->a[i], &psi->a[i], tol)) {
			return false;
		}
	}

	return true;
}


//________________________________________________________________________________________________________________________
///
/// \brief Type-cast the MPS tensor entries.
///
void mps_cast_dtype(struct mps* mps, const enum numeric_type target_dtype)
{
	for (int i = 0; i < mps->nsites; i++)
	{
		block_sparse_tensor_cast_dtype(&mps->a[i], target_dtype);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Contraction step from right to left of two MPS tensors,
/// for example to compute the inner product of two matrix product states.
///
/// To-be contracted tensor network:
///
///        ╭───────╮         ╭─────────╮
///        │       │         │         │
///     ─>─0   b*  2─>─   ─>─1         │
///        │       │         │         │
///        ╰───1───╯         │         │
///            │             │         │
///            ^             │    r    2─<─
///            │             │         │
///        ╭───1───╮         │         │
///        │       │         │         │
///     ─<─0   a   2─<─   ─<─0         │
///        │       │         │         │
///        ╰───────╯         ╰─────────╯
///
static void mps_contraction_step_right(const struct block_sparse_tensor* restrict a, const struct block_sparse_tensor* restrict b,
	const struct block_sparse_tensor* restrict r, struct block_sparse_tensor* restrict r_next)
{
	assert(a->ndim == 3);
	assert(b->ndim == 3);
	assert(r->ndim == 3);

	// multiply with 'a' tensor
	struct block_sparse_tensor s;
	block_sparse_tensor_dot(a, TENSOR_AXIS_RANGE_TRAILING, r, TENSOR_AXIS_RANGE_LEADING, 1, &s);

	// multiply with conjugated 'b' tensor
	struct block_sparse_tensor bc;
	copy_block_sparse_tensor(b, &bc);  // TODO: fuse conjugation with dot product
	conjugate_block_sparse_tensor(&bc);
	block_sparse_tensor_reverse_axis_directions(&bc);
	// temporarily make trailing dimension in 's' the leading dimension
	const int perm0[4] = { 3, 0, 1, 2 };
	struct block_sparse_tensor t;
	block_sparse_tensor_transpose(perm0, &s, &t);
	delete_block_sparse_tensor(&s);
	block_sparse_tensor_dot(&t, TENSOR_AXIS_RANGE_TRAILING, &bc, TENSOR_AXIS_RANGE_TRAILING, 2, &s);
	delete_block_sparse_tensor(&t);
	delete_block_sparse_tensor(&bc);
	// restore original trailing dimension
	const int perm1[3] = { 1, 2, 0 };
	block_sparse_tensor_transpose(perm1, &s, r_next);
	delete_block_sparse_tensor(&s);
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the dot (scalar) product `<chi | psi>` of two MPS, complex conjugating `chi`.
///
void mps_vdot(const struct mps* chi, const struct mps* psi, void* ret)
{
	assert(psi->nsites == chi->nsites);
	assert(psi->nsites >= 1);
	// symmetries must agree
	assert(psi->symm == chi->symm);
	// for now requiring dummy leading and trailing virtual bond dimensions
	assert(chi->a[              0].dim_logical[0] == 1);
	assert(psi->a[              0].dim_logical[0] == 1);
	assert(chi->a[chi->nsites - 1].dim_logical[2] == 1);
	assert(psi->a[psi->nsites - 1].dim_logical[2] == 1);

	const enum numeric_type dtype = psi->a[0].dtype;

	// initialize 'r'
	struct block_sparse_tensor r;
	{
		const ct_long dim[4] = { 1, 1, 1, 1 };
		const enum tensor_axis_direction axis_dir[4] = { TENSOR_AXIS_OUT, TENSOR_AXIS_IN, TENSOR_AXIS_IN, TENSOR_AXIS_OUT };
		const qnumber* qnums[4] = {
			psi->a[psi->nsites - 1].axis_qnums_logical[2],
			chi->a[chi->nsites - 1].axis_qnums_logical[2],
			psi->a[psi->nsites - 1].axis_qnums_logical[2],
			chi->a[chi->nsites - 1].axis_qnums_logical[2], };
		struct block_sparse_tensor t;
		allocate_block_sparse_tensor(CT_GPU_CTX_ARG(psi->a[0].ctx) dtype, 4, dim, psi->symm, axis_dir, qnums, &t);
		assert(t.nelem == 1);
		assert(t.nblocks == 1);
		block_sparse_tensor_copy_from_host(numeric_one(dtype), &t);
		block_sparse_tensor_flatten_axes(&t, 2, TENSOR_AXIS_IN, &r);
		delete_block_sparse_tensor(&t);
	}

	for (int i = psi->nsites - 1; i >= 0; i--)
	{
		struct block_sparse_tensor r_next;
		mps_contraction_step_right(&psi->a[i], &chi->a[i], &r, &r_next);
		delete_block_sparse_tensor(&r);
		r = r_next;  // copy internal data pointers
	}

	// flatten left virtual bonds
	{
		struct block_sparse_tensor r_flat;
		block_sparse_tensor_flatten_axes(&r, 0, TENSOR_AXIS_OUT, &r_flat);
		delete_block_sparse_tensor(&r);
		r = r_flat;  // copy internal data pointers
	}

	// 'r' should now be a 1 x 1 tensor
	assert(r.ndim == 2);
	assert(r.dim_logical[0] == 1 && r.dim_logical[1] == 1);
	assert(r.nelem == 1);
	assert(r.nblocks == 1);
	block_sparse_tensor_copy_to_host(&r, ret);
	delete_block_sparse_tensor(&r);
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the Euclidean norm of the MPS.
///
/// Result is returned as double also for single-precision tensor entries.
///
double mps_norm(const struct mps* psi)
{
	if (psi->nsites == 0) {
		return 0;
	}

	switch (psi->a[0].dtype)
	{
		case CT_SINGLE_REAL:
		{
			float nrm2;
			mps_vdot(psi, psi, &nrm2);
			assert(nrm2 >= 0);
			return sqrt(nrm2);
		}
		case CT_DOUBLE_REAL:
		{
			double nrm2;
			mps_vdot(psi, psi, &nrm2);
			assert(nrm2 >= 0);
			return sqrt(nrm2);
		}
		case CT_SINGLE_COMPLEX:
		{
			scomplex vdot;
			mps_vdot(psi, psi, &vdot);
			float nrm2 = crealf(vdot);
			assert(nrm2 >= 0);
			return sqrt(nrm2);
		}
		case CT_DOUBLE_COMPLEX:
		{
			dcomplex vdot;
			mps_vdot(psi, psi, &vdot);
			double nrm2 = creal(vdot);
			assert(nrm2 >= 0);
			return sqrt(nrm2);
		}
		default:
		{
			// unknown data type
			assert(false);
			return 0;
		}
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the logical addition of two MPS `chi` and `psi` (summing their virtual bond dimensions).
///
void mps_add(const struct mps* chi, const struct mps* psi, struct mps* ret)
{
	// number of lattice sites must agree
	assert(chi->nsites == psi->nsites);
	// number of lattice sites must be larger than 0
	assert(chi->nsites > 0);

	const int nsites = chi->nsites;

	// symmetries must agree
	assert(chi->symm == psi->symm);

	// physical quantum numbers must agree
	assert(chi->d == psi->d);
	assert(qnumber_all_equal(chi->d, chi->qsite, psi->qsite));

	// leading and trailing (dummy) bond quantum numbers must agree
	assert(chi->a[0].dim_logical[0] ==
	       psi->a[0].dim_logical[0]);
	assert(qnumber_all_equal(
			chi->a[0].dim_logical[0],
			chi->a[0].axis_qnums_logical[0],
			psi->a[0].axis_qnums_logical[0]));
	assert(chi->a[nsites - 1].dim_logical[2] ==
	       psi->a[nsites - 1].dim_logical[2]);
	assert(qnumber_all_equal(
			chi->a[nsites - 1].dim_logical[2],
			chi->a[nsites - 1].axis_qnums_logical[2],
			psi->a[nsites - 1].axis_qnums_logical[2]));

	// initialize return MPS
	allocate_empty_mps(nsites, chi->d, chi->symm, chi->qsite, ret);

	if (nsites == 1)
	{
		// copy sparse tensor into resulting tensor
		copy_block_sparse_tensor(&chi->a[0], &ret->a[0]);

		// add individual dense tensors
		const ct_long max_nblocks = integer_product(ret->a[0].dim_sorted, ret->a[0].ndim);
		for (ct_long k = 0; k < max_nblocks; k++)
		{
			struct dense_tensor* a = psi->a[0].block_table[k];
			struct dense_tensor* b = ret->a[0].block_table[k];
			if (a != NULL) {
				assert(b != NULL);
				dense_tensor_scalar_multiply_add(numeric_one(a->dtype), a, b);
			}
		}
	}
	else  // nsites > 1
	{
		// left-most tensor
		{
			const int i_ax[1] = { 2 };
			struct block_sparse_tensor tlist[2] = {
				chi->a[0],
				psi->a[0],
			};
			block_sparse_tensor_block_diag(tlist, 2, i_ax, 1, &ret->a[0]);
		}

		// intermediate tensors
		for (int i = 1; i < nsites - 1; i++) {
			const int i_ax[2] = { 0, 2 };
			struct block_sparse_tensor tlist[2] = {
				chi->a[i],
				psi->a[i],
			};
			block_sparse_tensor_block_diag(tlist, 2, i_ax, 2, &ret->a[i]);
		}

		// right-most tensor
		{
			const int i_ax[1] = { 0 };
			struct block_sparse_tensor tlist[2] = {
				chi->a[nsites - 1],
				psi->a[nsites - 1],
			};
			block_sparse_tensor_block_diag(tlist, 2, i_ax, 1, &ret->a[nsites - 1]);
		}
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Left-orthonormalize the MPS tensor 'a' via a QR decomposition, `a = q r`;
/// 'a' is replaced by 'q', and memory will be allocated for the 'r' matrix.
///
void mps_tensor_split_qr(struct block_sparse_tensor* restrict a, struct block_sparse_tensor* restrict r)
{
	assert(a->ndim == 3);

	// save original logical dimensions and quantum numbers for later splitting
	const ct_long dim_logical_left[2] = { a->dim_logical[0], a->dim_logical[1] };
	qnumber* qnums_logical_left[2];
	for (int i = 0; i < 2; i++)
	{
		qnums_logical_left[i] = ct_malloc(dim_logical_left[i] * sizeof(qnumber));
		memcpy(qnums_logical_left[i], a->axis_qnums_logical[i], dim_logical_left[i] * sizeof(qnumber));
	}
	assert(a->axis_dir[0] == TENSOR_AXIS_OUT && a->axis_dir[1] == TENSOR_AXIS_OUT);
	const enum tensor_axis_direction axis_dir_left[2] = { TENSOR_AXIS_OUT, TENSOR_AXIS_OUT };

	// combine left virtual bond and physical axis
	struct block_sparse_tensor a_mat;
	block_sparse_tensor_flatten_axes(a, 0, TENSOR_AXIS_OUT, &a_mat);
	delete_block_sparse_tensor(a);

	// perform QR decomposition
	struct block_sparse_tensor q;
	block_sparse_tensor_qr(&a_mat, QR_REDUCED, &q, r);
	delete_block_sparse_tensor(&a_mat);

	// replace 'a' by reshaped 'q' matrix
	block_sparse_tensor_split_axis(&q, 0, dim_logical_left, axis_dir_left, (const qnumber**)qnums_logical_left, a);
	delete_block_sparse_tensor(&q);
	for (int i = 0; i < 2; i++)
	{
		ct_free(qnums_logical_left[i]);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Left-orthonormalize a local MPS site tensor by QR decomposition, and update tensor at next site.
///
void mps_local_orthonormalize_qr(struct block_sparse_tensor* restrict a, struct block_sparse_tensor* restrict a_next)
{
	assert(a->ndim == 3);
	assert(a_next->ndim == 3);

	// perform QR decomposition and replace 'a' by 'q'
	struct block_sparse_tensor r;
	mps_tensor_split_qr(a, &r);

	// update 'a_next' tensor: multiply with 'r' from left
	struct block_sparse_tensor a_next_update;
	block_sparse_tensor_dot(&r, TENSOR_AXIS_RANGE_TRAILING, a_next, TENSOR_AXIS_RANGE_LEADING, 1, &a_next_update);
	delete_block_sparse_tensor(a_next);
	*a_next = a_next_update;  // copy internal data pointers
	delete_block_sparse_tensor(&r);
}


//________________________________________________________________________________________________________________________
///
/// \brief Right-orthonormalize the MPS tensor 'a' via an RQ decomposition, `a = r q`;
/// 'a' is replaced by 'q', and memory will be allocated for the 'r' matrix.
///
void mps_tensor_split_rq(struct block_sparse_tensor* restrict a, struct block_sparse_tensor* restrict r)
{
	assert(a->ndim == 3);

	// save original logical dimensions and quantum numbers for later splitting
	const ct_long dim_logical_right[2] = { a->dim_logical[1], a->dim_logical[2] };
	qnumber* qnums_logical_right[2];
	for (int i = 0; i < 2; i++)
	{
		qnums_logical_right[i] = ct_malloc(dim_logical_right[i] * sizeof(qnumber));
		memcpy(qnums_logical_right[i], a->axis_qnums_logical[1 + i], dim_logical_right[i] * sizeof(qnumber));
	}
	assert(a->axis_dir[1] == TENSOR_AXIS_OUT && a->axis_dir[2] == TENSOR_AXIS_IN);
	const enum tensor_axis_direction axis_dir_right[2] = { TENSOR_AXIS_OUT, TENSOR_AXIS_IN };

	// combine physical and right virtual bond axis
	struct block_sparse_tensor a_mat;
	block_sparse_tensor_flatten_axes(a, 1, TENSOR_AXIS_IN, &a_mat);
	delete_block_sparse_tensor(a);

	// perform RQ decomposition
	struct block_sparse_tensor q;
	block_sparse_tensor_rq(&a_mat, QR_REDUCED, r, &q);
	delete_block_sparse_tensor(&a_mat);

	// replace 'a' by reshaped 'q' matrix
	block_sparse_tensor_split_axis(&q, 1, dim_logical_right, axis_dir_right, (const qnumber**)qnums_logical_right, a);
	delete_block_sparse_tensor(&q);
	for (int i = 0; i < 2; i++)
	{
		ct_free(qnums_logical_right[i]);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Right-orthonormalize a local MPS site tensor by RQ decomposition, and update tensor at previous site.
///
void mps_local_orthonormalize_rq(struct block_sparse_tensor* restrict a, struct block_sparse_tensor* restrict a_prev)
{
	assert(a->ndim == 3);
	assert(a_prev->ndim == 3);

	// perform RQ decomposition and replace 'a' by 'q'
	struct block_sparse_tensor r;
	mps_tensor_split_rq(a, &r);

	// update 'a_prev' tensor: multiply with 'r' from right
	struct block_sparse_tensor a_prev_update;
	block_sparse_tensor_dot(a_prev, TENSOR_AXIS_RANGE_TRAILING, &r, TENSOR_AXIS_RANGE_LEADING, 1, &a_prev_update);
	delete_block_sparse_tensor(a_prev);
	*a_prev = a_prev_update;  // copy internal data pointers
	delete_block_sparse_tensor(&r);
}


//________________________________________________________________________________________________________________________
///
/// \brief Left- or right-orthonormalize the MPS using QR decompositions, and return the normalization factor.
///
/// Assuming that rightmost (dummy) virtual bond dimension is 1.
///
double mps_orthonormalize_qr(struct mps* mps, const enum mps_orthonormalization_mode mode)
{
	assert(mps->nsites > 0);

	if (mode == MPS_ORTHONORMAL_LEFT)
	{
		for (int i = 0; i < mps->nsites - 1; i++)
		{
			mps_local_orthonormalize_qr(&mps->a[i], &mps->a[i + 1]);
		}

		// last tensor
		const int i = mps->nsites - 1;
		assert(mps->a[i].dim_logical[2] == 1);

		// create a dummy "tail" tensor
		const ct_long dim_tail[3] = { mps->a[i].dim_logical[2], 1, mps->a[i].dim_logical[2] };
		const enum tensor_axis_direction axis_dir_tail[3] = { TENSOR_AXIS_OUT, TENSOR_AXIS_OUT, TENSOR_AXIS_IN };
		qnumber qsite_tail[1] = { 0 };
		const qnumber* qnums_tail[3] = { mps->a[i].axis_qnums_logical[2], qsite_tail, mps->a[i].axis_qnums_logical[2] };
		struct block_sparse_tensor a_tail;
		allocate_block_sparse_tensor(CT_GPU_CTX_ARG(mps->a[i].ctx) mps->a[i].dtype, 3, dim_tail, mps->a[i].symm, axis_dir_tail, qnums_tail, &a_tail);
		assert(a_tail.dim_sorted[0] == 1 && a_tail.dim_sorted[1] == 1 && a_tail.dim_sorted[2] == 1);
		// set single entry to 1
		assert(a_tail.nelem == 1);
		assert(a_tail.nblocks == 1);
		block_sparse_tensor_copy_from_host(numeric_one(a_tail.dtype), &a_tail);

		// orthonormalize last MPS tensor
		mps_local_orthonormalize_qr(&mps->a[i], &a_tail);

		// retrieve normalization factor (real-valued since diagonal of 'r' matrix is real)
		double norm = 0;
		// 'a_tail' can be logically zero in case quantum numbers do not match
		if (a_tail.nelem > 0)
		{
			assert(a_tail.nelem == 1);
			switch (a_tail.dtype)
			{
				case CT_SINGLE_REAL:
				{
					float entry;
					block_sparse_tensor_copy_to_host(&a_tail, &entry);
					norm = entry;
					break;
				}
				case CT_DOUBLE_REAL:
				{
					double entry;
					block_sparse_tensor_copy_to_host(&a_tail, &entry);
					norm = entry;
					break;
				}
				case CT_SINGLE_COMPLEX:
				{
					scomplex entry;
					block_sparse_tensor_copy_to_host(&a_tail, &entry);
					norm = crealf(entry);
					break;
				}
				case CT_DOUBLE_COMPLEX:
				{
					dcomplex entry;
					block_sparse_tensor_copy_to_host(&a_tail, &entry);
					norm = creal(entry);
					break;
				}
				default:
				{
					// unknown data type
					assert(false);
				}
			}

			if (norm < 0)
			{
				// flip sign such that normalization factor is always non-negative
				rscale_block_sparse_tensor(numeric_neg_one(numeric_real_type(mps->a[i].dtype)), &mps->a[i]);
				norm = -norm;
			}
		}

		delete_block_sparse_tensor(&a_tail);

		return norm;
	}
	else
	{
		assert(mode == MPS_ORTHONORMAL_RIGHT);

		for (int i = mps->nsites - 1; i > 0; i--)
		{
			mps_local_orthonormalize_rq(&mps->a[i], &mps->a[i - 1]);
		}

		// first tensor
		assert(mps->a[0].dim_logical[0] == 1);

		// create a dummy "head" tensor
		const ct_long dim_head[3] = { mps->a[0].dim_logical[0], 1, mps->a[0].dim_logical[0] };
		const enum tensor_axis_direction axis_dir_head[3] = { TENSOR_AXIS_OUT, TENSOR_AXIS_OUT, TENSOR_AXIS_IN };
		qnumber qsite_head[1] = { 0 };
		const qnumber* qnums_head[3] = { mps->a[0].axis_qnums_logical[0], qsite_head, mps->a[0].axis_qnums_logical[0] };
		struct block_sparse_tensor a_head;
		allocate_block_sparse_tensor(CT_GPU_CTX_ARG(mps->a[0].ctx) mps->a[0].dtype, 3, dim_head, mps->a[0].symm, axis_dir_head, qnums_head, &a_head);
		assert(a_head.dim_sorted[0] == 1 && a_head.dim_sorted[1] == 1 && a_head.dim_sorted[2] == 1);
		// set single entry to 1
		assert(a_head.nelem == 1);
		assert(a_head.nblocks == 1);
		block_sparse_tensor_copy_from_host(numeric_one(a_head.dtype), &a_head);

		// orthonormalize first MPS tensor
		mps_local_orthonormalize_rq(&mps->a[0], &a_head);

		// retrieve normalization factor (real-valued since diagonal of 'r' matrix is real)
		double norm = 0;
		// 'a_head' can be logically zero in case quantum numbers do not match
		if (a_head.nelem > 0)
		{
			assert(a_head.nelem == 1);
			switch (a_head.dtype)
			{
				case CT_SINGLE_REAL:
				{
					float entry;
					block_sparse_tensor_copy_to_host(&a_head, &entry);
					norm = entry;
					break;
				}
				case CT_DOUBLE_REAL:
				{
					double entry;
					block_sparse_tensor_copy_to_host(&a_head, &entry);
					norm = entry;
					break;
				}
				case CT_SINGLE_COMPLEX:
				{
					scomplex entry;
					block_sparse_tensor_copy_to_host(&a_head, &entry);
					norm = crealf(entry);
					break;
				}
				case CT_DOUBLE_COMPLEX:
				{
					dcomplex entry;
					block_sparse_tensor_copy_to_host(&a_head, &entry);
					norm = creal(entry);
					break;
				}
				default:
				{
					// unknown data type
					assert(false);
				}
			}
			if (norm < 0)
			{
				// flip sign such that normalization factor is always non-negative
				rscale_block_sparse_tensor(numeric_neg_one(numeric_real_type(mps->a[0].dtype)), &mps->a[0]);
				norm = -norm;
			}
		}

		delete_block_sparse_tensor(&a_head);

		return norm;
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Left-orthonormalize a local MPS site tensor by a SVD with truncation, and update tensor at next site.
///
int mps_local_orthonormalize_left_svd(const double tol, const ct_long max_vdim, const bool renormalize, struct block_sparse_tensor* restrict a, struct block_sparse_tensor* restrict a_next, struct trunc_info* info)
{
	assert(a->ndim == 3);
	assert(a_next->ndim == 3);

	// save original logical dimensions and quantum numbers for later splitting
	const ct_long dim_logical_left[2] = { a->dim_logical[0], a->dim_logical[1] };
	qnumber* qnums_logical_left[2];
	for (int i = 0; i < 2; i++)
	{
		qnums_logical_left[i] = ct_malloc(dim_logical_left[i] * sizeof(qnumber));
		memcpy(qnums_logical_left[i], a->axis_qnums_logical[i], dim_logical_left[i] * sizeof(qnumber));
	}
	assert(a->axis_dir[0] == TENSOR_AXIS_OUT && a->axis_dir[1] == TENSOR_AXIS_OUT);
	const enum tensor_axis_direction axis_dir_left[2] = { TENSOR_AXIS_OUT, TENSOR_AXIS_OUT };

	// combine left virtual bond and physical axis
	struct block_sparse_tensor a_mat;
	block_sparse_tensor_flatten_axes(a, 0, TENSOR_AXIS_OUT, &a_mat);
	delete_block_sparse_tensor(a);

	// perform truncated SVD
	struct block_sparse_tensor m0, m1;
	int ret = split_block_sparse_matrix_svd(&a_mat, tol, true, max_vdim, renormalize, SVD_DISTR_RIGHT, &m0, &m1, info);
	delete_block_sparse_tensor(&a_mat);
	if (ret < 0) {
		return ret;
	}

	// replace 'a' by reshaped 'm0' matrix
	block_sparse_tensor_split_axis(&m0, 0, dim_logical_left, axis_dir_left, (const qnumber**)qnums_logical_left, a);
	delete_block_sparse_tensor(&m0);
	for (int i = 0; i < 2; i++) {
		ct_free(qnums_logical_left[i]);
	}

	// update 'a_next' tensor: multiply with 'm1' from left
	struct block_sparse_tensor a_next_update;
	block_sparse_tensor_dot(&m1, TENSOR_AXIS_RANGE_TRAILING, a_next, TENSOR_AXIS_RANGE_LEADING, 1, &a_next_update);
	delete_block_sparse_tensor(a_next);
	*a_next = a_next_update;  // copy internal data pointers
	delete_block_sparse_tensor(&m1);

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Right-orthonormalize a local MPS site tensor by a SVD with truncation, and update tensor at previous site.
///
int mps_local_orthonormalize_right_svd(const double tol, const ct_long max_vdim, const bool renormalize, struct block_sparse_tensor* restrict a, struct block_sparse_tensor* restrict a_prev, struct trunc_info* info)
{
	assert(a->ndim == 3);
	assert(a_prev->ndim == 3);

	// save original logical dimensions and quantum numbers for later splitting
	const ct_long dim_logical_right[2] = { a->dim_logical[1], a->dim_logical[2] };
	qnumber* qnums_logical_right[2];
	for (int i = 0; i < 2; i++)
	{
		qnums_logical_right[i] = ct_malloc(dim_logical_right[i] * sizeof(qnumber));
		memcpy(qnums_logical_right[i], a->axis_qnums_logical[1 + i], dim_logical_right[i] * sizeof(qnumber));
	}
	assert(a->axis_dir[1] == TENSOR_AXIS_OUT && a->axis_dir[2] == TENSOR_AXIS_IN);
	const enum tensor_axis_direction axis_dir_right[2] = { TENSOR_AXIS_OUT, TENSOR_AXIS_IN };

	// combine physical and right virtual bond axis
	struct block_sparse_tensor a_mat;
	block_sparse_tensor_flatten_axes(a, 1, TENSOR_AXIS_IN, &a_mat);
	delete_block_sparse_tensor(a);

	// perform truncated SVD
	struct block_sparse_tensor m0, m1;
	int ret = split_block_sparse_matrix_svd(&a_mat, tol, true, max_vdim, renormalize, SVD_DISTR_LEFT, &m0, &m1, info);
	delete_block_sparse_tensor(&a_mat);
	if (ret < 0) {
		return ret;
	}

	// replace 'a' by reshaped 'm1' matrix
	block_sparse_tensor_split_axis(&m1, 1, dim_logical_right, axis_dir_right, (const qnumber**)qnums_logical_right, a);
	delete_block_sparse_tensor(&m1);
	for (int i = 0; i < 2; i++) {
		ct_free(qnums_logical_right[i]);
	}

	// update 'a_prev' tensor: multiply with 'm0' from right
	struct block_sparse_tensor a_prev_update;
	block_sparse_tensor_dot(a_prev, TENSOR_AXIS_RANGE_TRAILING, &m0, TENSOR_AXIS_RANGE_LEADING, 1, &a_prev_update);
	delete_block_sparse_tensor(a_prev);
	*a_prev = a_prev_update;  // copy internal data pointers
	delete_block_sparse_tensor(&m0);

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compress and orthonormalize an MPS by site-local SVDs and singular value truncations.
///
/// Returns original norm and scaling factor due to compression.
///
int mps_compress(const double tol, const ct_long max_vdim, const enum mps_orthonormalization_mode mode,
	struct mps* mps, double* restrict norm, double* restrict trunc_scale, struct trunc_info* info)
{
	const bool renormalize = false;

	if (mode == MPS_ORTHONORMAL_LEFT)
	{
		// transform to right-canonical form first
		(*norm) = mps_orthonormalize_qr(mps, MPS_ORTHONORMAL_RIGHT);

		for (int i = 0; i < mps->nsites - 1; i++)
		{
			int ret = mps_local_orthonormalize_left_svd(tol, max_vdim, renormalize, &mps->a[i], &mps->a[i + 1], &info[i]);
			if (ret < 0) {
				return ret;
			}
		}

		// last tensor
		const int i = mps->nsites - 1;
		assert(mps->a[i].dim_logical[2] == 1);

		// create a dummy "tail" tensor
		const ct_long dim_tail[3] = { mps->a[i].dim_logical[2], 1, mps->a[i].dim_logical[2] };
		const enum tensor_axis_direction axis_dir_tail[3] = { TENSOR_AXIS_OUT, TENSOR_AXIS_OUT, TENSOR_AXIS_IN };
		qnumber qsite_tail[1] = { 0 };
		const qnumber* qnums_tail[3] = { mps->a[i].axis_qnums_logical[2], qsite_tail, mps->a[i].axis_qnums_logical[2] };
		struct block_sparse_tensor a_tail;
		allocate_block_sparse_tensor(CT_GPU_CTX_ARG(mps->a[i].ctx) mps->a[i].dtype, 3, dim_tail, mps->a[i].symm, axis_dir_tail, qnums_tail, &a_tail);
		assert(a_tail.dim_sorted[0] == 1 && a_tail.dim_sorted[1] == 1 && a_tail.dim_sorted[2] == 1);
		// set single entry to 1
		assert(a_tail.nelem == 1);
		assert(a_tail.nblocks == 1);
		block_sparse_tensor_copy_from_host(numeric_one(a_tail.dtype), &a_tail);

		// orthonormalize last MPS tensor
		int ret = mps_local_orthonormalize_left_svd(tol, max_vdim, renormalize, &mps->a[i], &a_tail, &info[i]);
		if (ret < 0) {
			return ret;
		}
		assert(a_tail.dtype == mps->a[i].dtype);
		assert(a_tail.dim_logical[0] == 1 && a_tail.dim_logical[1] == 1 && a_tail.dim_logical[2] == 1);
		// quantum numbers for 'a_tail' should match due to preceeding QR orthonormalization
		assert(a_tail.nelem == 1);
		assert(a_tail.nblocks == 1);
		switch (a_tail.dtype)
		{
			case CT_SINGLE_REAL:
			{
				float d;
				block_sparse_tensor_copy_to_host(&a_tail, &d);
				// absorb potential phase factor into MPS tensor
				if (d < 0) {
					scale_block_sparse_tensor(numeric_neg_one(CT_SINGLE_REAL), &mps->a[i]);
				}
				(*trunc_scale) = fabsf(d);
				break;
			}
			case CT_DOUBLE_REAL:
			{
				double d;
				block_sparse_tensor_copy_to_host(&a_tail, &d);
				// absorb potential phase factor into MPS tensor
				if (d < 0) {
					scale_block_sparse_tensor(numeric_neg_one(CT_DOUBLE_REAL), &mps->a[i]);
				}
				(*trunc_scale) = fabs(d);
				break;
			}
			case CT_SINGLE_COMPLEX:
			{
				scomplex d;
				block_sparse_tensor_copy_to_host(&a_tail, &d);
				// absorb potential phase factor into MPS tensor
				float abs_d = cabsf(d);
				if (abs_d != 0) {
					scomplex phase = d / abs_d;
					scale_block_sparse_tensor(&phase, &mps->a[i]);
				}
				(*trunc_scale) = abs_d;
				break;
			}
			case CT_DOUBLE_COMPLEX:
			{
				dcomplex d;
				block_sparse_tensor_copy_to_host(&a_tail, &d);
				// absorb potential phase factor into MPS tensor
				double abs_d = cabs(d);
				if (abs_d != 0) {
					dcomplex phase = d / abs_d;
					scale_block_sparse_tensor(&phase, &mps->a[i]);
				}
				(*trunc_scale) = abs_d;
				break;
			}
			default:
			{
				// unknown data type
				assert(false);
			}
		}

		delete_block_sparse_tensor(&a_tail);
	}
	else
	{
		assert(mode == MPS_ORTHONORMAL_RIGHT);

		// transform to left-canonical form first
		(*norm) = mps_orthonormalize_qr(mps, MPS_ORTHONORMAL_LEFT);

		for (int i = mps->nsites - 1; i > 0; i--)
		{
			int ret = mps_local_orthonormalize_right_svd(tol, max_vdim, renormalize, &mps->a[i], &mps->a[i - 1], &info[i]);
			if (ret < 0) {
				return ret;
			}
		}

		// first tensor
		assert(mps->a[0].dim_logical[0] == 1);

		// create a dummy "head" tensor
		const ct_long dim_head[3] = { mps->a[0].dim_logical[0], 1, mps->a[0].dim_logical[0] };
		const enum tensor_axis_direction axis_dir_head[3] = { TENSOR_AXIS_OUT, TENSOR_AXIS_OUT, TENSOR_AXIS_IN };
		qnumber qsite_head[1] = { 0 };
		const qnumber* qnums_head[3] = { mps->a[0].axis_qnums_logical[0], qsite_head, mps->a[0].axis_qnums_logical[0] };
		struct block_sparse_tensor a_head;
		allocate_block_sparse_tensor(CT_GPU_CTX_ARG(mps->a[0].ctx) mps->a[0].dtype, 3, dim_head, mps->a[0].symm, axis_dir_head, qnums_head, &a_head);
		assert(a_head.dim_sorted[0] == 1 && a_head.dim_sorted[1] == 1 && a_head.dim_sorted[2] == 1);
		// set single entry to 1
		assert(a_head.nelem == 1);
		assert(a_head.nblocks == 1);
		block_sparse_tensor_copy_from_host(numeric_one(a_head.dtype), &a_head);

		// orthonormalize first MPS tensor
		int ret = mps_local_orthonormalize_right_svd(tol, max_vdim, renormalize, &mps->a[0], &a_head, &info[0]);
		if (ret < 0) {
			return ret;
		}
		assert(a_head.dtype == mps->a[0].dtype);
		assert(a_head.dim_logical[0] == 1 && a_head.dim_logical[1] == 1 && a_head.dim_logical[2] == 1);
		// quantum numbers for 'a_head' should match due to preceeding QR orthonormalization
		assert(a_head.nelem == 1);
		assert(a_head.nblocks == 1);
		switch (a_head.dtype)
		{
			case CT_SINGLE_REAL:
			{
				float d;
				block_sparse_tensor_copy_to_host(&a_head, &d);
				// absorb potential phase factor into MPS tensor
				if (d < 0) {
					scale_block_sparse_tensor(numeric_neg_one(CT_SINGLE_REAL), &mps->a[0]);
				}
				(*trunc_scale) = fabsf(d);
				break;
			}
			case CT_DOUBLE_REAL:
			{
				double d;
				block_sparse_tensor_copy_to_host(&a_head, &d);
				// absorb potential phase factor into MPS tensor
				if (d < 0) {
					scale_block_sparse_tensor(numeric_neg_one(CT_DOUBLE_REAL), &mps->a[0]);
				}
				(*trunc_scale) = fabs(d);
				break;
			}
			case CT_SINGLE_COMPLEX:
			{
				scomplex d;
				block_sparse_tensor_copy_to_host(&a_head, &d);
				// absorb potential phase factor into MPS tensor
				float abs_d = cabsf(d);
				if (abs_d != 0) {
					scomplex phase = d / abs_d;
					scale_block_sparse_tensor(&phase, &mps->a[0]);
				}
				(*trunc_scale) = abs_d;
				break;
			}
			case CT_DOUBLE_COMPLEX:
			{
				dcomplex d;
				block_sparse_tensor_copy_to_host(&a_head, &d);
				// absorb potential phase factor into MPS tensor
				double abs_d = cabs(d);
				if (abs_d != 0) {
					dcomplex phase = d / abs_d;
					scale_block_sparse_tensor(&phase, &mps->a[0]);
				}
				(*trunc_scale) = abs_d;
				break;
			}
			default:
			{
				// unknown data type
				assert(false);
			}
		}

		delete_block_sparse_tensor(&a_head);
	}

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compress an MPS and rescale it by its original norm.
///
/// The rescaling is applied to the first tensor for right orthonormalization and to the last tensor for left orthonormalization.
///
int mps_compress_rescale(const double tol, const ct_long max_vdim, const enum mps_orthonormalization_mode mode,
	struct mps* mps, double* trunc_scale, struct trunc_info* info)
{
	double norm;
	int ret = mps_compress(tol, max_vdim, mode, mps, &norm, trunc_scale, info);
	if (ret < 0) {
		return ret;
	}

	// rescale by original normalization factor
	if (mode == MPS_ORTHONORMAL_LEFT)
	{
		const int i = mps->nsites - 1;

		if (numeric_real_type(mps->a[i].dtype) == CT_DOUBLE_REAL)
		{
			rscale_block_sparse_tensor(&norm, &mps->a[i]);
		}
		else
		{
			assert(numeric_real_type(mps->a[i].dtype) == CT_SINGLE_REAL);
			const float normf = (float)norm;
			rscale_block_sparse_tensor(&normf, &mps->a[i]);
		}
	}
	else
	{
		if (numeric_real_type(mps->a[0].dtype) == CT_DOUBLE_REAL)
		{
			rscale_block_sparse_tensor(&norm, &mps->a[0]);
		}
		else
		{
			assert(numeric_real_type(mps->a[0].dtype) == CT_SINGLE_REAL);
			const float normf = (float)norm;
			rscale_block_sparse_tensor(&normf, &mps->a[0]);
		}
	}

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Split an MPS tensor with dimension `b0 x d0*d1 x b2` into two MPS tensors
/// with dimensions `b0 x d0 x b1` and `b1 x d1 x b2`, respectively, using SVD.
///
int mps_split_tensor_svd(const struct block_sparse_tensor* restrict a, const ct_long d[2], const qnumber* new_qsite[2],
	const double tol, const ct_long max_vdim, const bool renormalize, const enum singular_value_distr svd_distr,
	struct block_sparse_tensor* restrict a0, struct block_sparse_tensor* restrict a1, struct trunc_info* info)
{
	assert(a->ndim == 3);
	// physical dimension of MPS tensor must be equal to product of new dimensions
	assert(d[0] * d[1] == a->dim_logical[1]);

	// reshape to tensor with two physical legs
	struct block_sparse_tensor a_twosite;
	assert(a->axis_dir[1] == TENSOR_AXIS_OUT);
	const enum tensor_axis_direction axis_dir[2] = { TENSOR_AXIS_OUT, TENSOR_AXIS_OUT };
	block_sparse_tensor_split_axis(a, 1, d, axis_dir, new_qsite, &a_twosite);
	// reshape to a matrix
	struct block_sparse_tensor tmp;
	block_sparse_tensor_flatten_axes(&a_twosite, 0, TENSOR_AXIS_OUT, &tmp);
	assert(tmp.ndim == 3);
	struct block_sparse_tensor a_mat;
	block_sparse_tensor_flatten_axes(&tmp, 1, TENSOR_AXIS_IN, &a_mat);
	delete_block_sparse_tensor(&tmp);

	// split by truncated SVD
	struct block_sparse_tensor m0, m1;
	int ret = split_block_sparse_matrix_svd(&a_mat, tol, true, max_vdim, renormalize, svd_distr, &m0, &m1, info);
	delete_block_sparse_tensor(&a_mat);
	if (ret < 0) {
		return ret;
	}

	// restore original virtual bonds and physical axes
	assert(a_twosite.ndim == 4);
	block_sparse_tensor_split_axis(&m0, 0, a_twosite.dim_logical,     a_twosite.axis_dir,     (const qnumber**) a_twosite.axis_qnums_logical,      a0);
	block_sparse_tensor_split_axis(&m1, 1, a_twosite.dim_logical + 2, a_twosite.axis_dir + 2, (const qnumber**)(a_twosite.axis_qnums_logical + 2), a1);

	delete_block_sparse_tensor(&m1);
	delete_block_sparse_tensor(&m0);

	delete_block_sparse_tensor(&a_twosite);

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Merge two neighboring MPS tensors.
///
void mps_merge_tensor_pair(const struct block_sparse_tensor* restrict a0, const struct block_sparse_tensor* restrict a1, struct block_sparse_tensor* restrict a)
{
	assert(a0->ndim == 3);
	assert(a1->ndim == 3);

	// combine a0 and a1 by contracting the shared bond
	struct block_sparse_tensor a0_a1_dot;
	block_sparse_tensor_dot(a0, TENSOR_AXIS_RANGE_TRAILING, a1, TENSOR_AXIS_RANGE_LEADING, 1, &a0_a1_dot);

	// combine original physical dimensions of a0 and a1 into one dimension
	block_sparse_tensor_flatten_axes(&a0_a1_dot, 1, TENSOR_AXIS_OUT, a);
	delete_block_sparse_tensor(&a0_a1_dot);
}


//________________________________________________________________________________________________________________________
///
/// \brief Merge all tensors of an MPS to obtain the vector representation on the full Hilbert space.
/// The (dummy) virtual bonds are retained in the output tensor.
///
void mps_to_statevector(const struct mps* mps, struct block_sparse_tensor* vec)
{
	assert(mps->nsites > 0);

	if (mps->nsites == 1)
	{
		copy_block_sparse_tensor(&mps->a[0], vec);
	}
	else if (mps->nsites == 2)
	{
		mps_merge_tensor_pair(&mps->a[0], &mps->a[1], vec);
	}
	else
	{
		struct block_sparse_tensor t[2];
		mps_merge_tensor_pair(&mps->a[0], &mps->a[1], &t[0]);
		for (int i = 2; i < mps->nsites; i++)
		{
			mps_merge_tensor_pair(&t[i % 2], &mps->a[i], i < mps->nsites - 1 ? &t[(i + 1) % 2] : vec);
			delete_block_sparse_tensor(&t[i % 2]);
		}
	}

	assert(vec->ndim == 3);
}


//________________________________________________________________________________________________________________________
///
/// \brief Save an MPS in an HDF5 file.
/// \note Uses an HDF5 compound type for single and double complex numbers.
/// \returns 0 on success, a negative integer otherwise
///
int save_mps(const char* filename, const struct mps* mps)
{
	hid_t file = H5Fcreate(filename, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
	if (file < 0)
	{
		logerror("'H5Fcreate' failed for '%s'\n", filename);
		return -1;
	}

	// create global attributes describing:
	// - number of sites
	// - symmetry
	// - quantum numbers at each physical site
	// - virtual bond quantum numbers
	if (write_hdf5_scalar_attribute(file, "nsites", H5T_STD_I32LE, H5T_NATIVE_INT, &mps->nsites) < 0)
	{
		logerror("writing 'nsites' attribute data to HDF5 file '%s' failed\n", filename);
		H5Fclose(file);
		return -1;
	}
	if (write_hdf5_scalar_attribute(file, "symm", H5T_STD_I32LE, H5T_NATIVE_INT, &mps->symm) < 0)
	{
		logerror("writing 'symm' attribute data to HDF5 file '%s' failed\n", filename);
		H5Fclose(file);
		return -1;
	}
	if (write_hdf5_vector_attribute(file, "qsite", H5T_STD_I32LE, H5T_NATIVE_INT, mps->d, mps->qsite) < 0)
	{
		logerror("writing 'qsite' attribute data to HDF5 file '%s' failed\n", filename);
		H5Fclose(file);
		return -1;
	}
	for (int i = 0; i < mps->nsites + 1; i++)
	{
		char varname[128];
		sprintf(varname, "qbond_%i", i);
		const qnumber* qbond = (i < mps->nsites ? mps->a[i].axis_qnums_logical[0] : mps->a[mps->nsites - 1].axis_qnums_logical[2]);
		if (write_hdf5_vector_attribute(file, varname, H5T_STD_I32LE, H5T_NATIVE_INT, mps_bond_dim(mps, i), qbond) < 0)
		{
			logerror("writing '%s' attribute data to HDF5 file '%s' failed\n", varname, filename);
			H5Fclose(file);
			return -1;
		}
	}

	// create datasets tensor_{i} containing the (dense) MPS tensor for site 'i'
	for (int i = 0; i < mps->nsites; i++)
	{
		char varname[128];
		sprintf(varname, "tensor_%i", i);

		const struct block_sparse_tensor* bst = &mps->a[i];

		struct dense_tensor dt;
		block_sparse_to_dense_tensor(bst, &dt);

		// write dense tensor data to file
		hid_t dtype_store = numeric_to_hdf5_dtype(bst->dtype, true);
		hid_t dtype_input = numeric_to_hdf5_dtype(bst->dtype, false);
		// copy entry-by-entry to ensure correct conversion from 'ct_long' to 'hsize_t'
		hsize_t* dims = ct_malloc(dt.ndim * sizeof(hsize_t));
		for (int j = 0; j < dt.ndim; j++) {
			dims[j] = dt.dim[j];
		}
		#ifndef CT_ENABLE_GPU
		herr_t status = write_hdf5_dataset(file, varname, dt.ndim, dims, dtype_store, dtype_input, dt.data);
		#else
		// download tensor entries to host memory
		void* host_data = ct_malloc(dense_tensor_num_elements(&dt) * sizeof_numeric_type(dt.dtype));
		dense_tensor_copy_to_host(&dt, host_data);
		herr_t status = write_hdf5_dataset(file, varname, dt.ndim, dims, dtype_store, dtype_input, host_data);
		ct_free(host_data);
		#endif
		ct_free(dims);
		delete_dense_tensor(&dt);
		if (status < 0)
		{
			logerror("writing '%s' tensor data to HDF5 file '%s' failed\n", varname, filename);
			H5Fclose(file);
			return -1;
		}
		// only compound types must be closed
		if (is_complex_numeric_type(bst->dtype))
		{
			H5Tclose(dtype_input);
			H5Tclose(dtype_store);
		}
	}

	if (H5Fclose(file) < 0)
	{
		logerror("'H5Fclose' failed for '%s'\n", filename);
		return -1;
	}

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Load an MPS from an HDF5 file.
/// \note Uses an HDF5 compound type for single and double complex numbers.
/// \returns 0 on success, a negative integer otherwise
///
int load_mps(CT_GPU_CTX_PARAM(ctx) const char* filename, struct mps* mps)
{
	hid_t file = H5Fopen(filename, H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0)
	{
		logerror("'H5Fopen' failed for '%s'\n", filename);
		return -1;
	}

	// read global attributes describing the MPS
	int nsites;
	if (read_hdf5_attribute(file, "nsites", H5T_NATIVE_INT, &nsites) < 0)
	{
		logerror("reading 'nsites' attribute data from HDF5 file '%s' failed\n", filename);
		H5Fclose(file);
		return -1;
	}
	if (nsites <= 0)
	{
		logerror("'nsites' attribute must be positive, read %i in HDF5 file '%s'\n", nsites, filename);
		H5Fclose(file);
		return -1;
	}
	enum abelian_symmetry symm;
	if (read_hdf5_attribute(file, "symm", H5T_NATIVE_INT, &symm) < 0)
	{
		logerror("reading 'symm' attribute data from HDF5 file '%s' failed\n", filename);
		H5Fclose(file);
		return -1;
	}
	// local physical dimension of each site
	ct_long d;
	{
		hsize_t dim[1];
		if (get_hdf5_attribute_dims(file, "qsite", dim) < 0)
		{
			logerror("getting dimensions of 'qsite' attribute in HDF5 file '%s' failed\n", filename);
			H5Fclose(file);
			return -1;
		}
		d = dim[0];
	}
	if (d <= 0)
	{
		logerror("local physical dimension 'd' must be positive, obtained %li in HDF5 file '%s'\n", d, filename);
		H5Fclose(file);
		return -1;
	}
	qnumber* qsite = ct_malloc(d * sizeof(qnumber));
	if (read_hdf5_attribute(file, "qsite", H5T_NATIVE_INT, qsite) < 0)
	{
		logerror("reading 'qsite' attribute data from HDF5 file '%s' failed\n", filename);
		H5Fclose(file);
		return -1;
	}

	// virtual bond quantum numbers
	ct_long* dim_bonds = ct_malloc((nsites + 1) * sizeof(ct_long));
	qnumber** qbonds   = ct_malloc((nsites + 1) * sizeof(qnumber*));
	for (int i = 0; i < nsites + 1; i++)
	{
		char varname[128];
		sprintf(varname, "qbond_%i", i);

		hsize_t dim[1];
		if (get_hdf5_attribute_dims(file, varname, dim) < 0)
		{
			logerror("obtaining dimensions of attribute '%s' from HDF5 file '%s' failed\n", varname, filename);
			H5Fclose(file);
			return -1;
		}
		dim_bonds[i] = dim[0];

		qbonds[i] = ct_malloc(dim_bonds[i] * sizeof(qnumber));

		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qbonds[i]) < 0)
		{
			logerror("reading '%s' attribute data to HDF5 file '%s' failed\n", varname, filename);
			H5Fclose(file);
			return -1;
		}
	}

	// tensor data type
	enum numeric_type dtype;
	{
		const char* varname = "tensor_0";

		hid_t dset = H5Dopen(file, varname, H5P_DEFAULT);
		if (dset < 0)
		{
			logerror("'H5Dopen' failed for '%s' in HDF5 file '%s'\n", varname, filename);
			H5Fclose(file);
			return -1;
		}

		hid_t hdf5_dtype = H5Dget_type(dset);
		if (hdf5_dtype < 0)
		{
			logerror("'H5Dget_type' failed for '%s' in HDF5 file '%s'\n", varname, filename);
			H5Fclose(file);
			return -1;
		}

		dtype = hdf5_to_numeric_dtype(hdf5_dtype);
		if (dtype < 0)
		{
			logerror("could not determine numeric data type of '%s' in HDF5 file '%s'\n", varname, filename);
			H5Fclose(file);
			return -1;
		}

		H5Dclose(dset);
	}

	allocate_mps(CT_GPU_CTX_ARG(ctx) dtype, nsites, d, symm, qsite, dim_bonds, (const qnumber**)qbonds, mps);

	for (int i = 0; i < nsites + 1; i++) {
		ct_free(qbonds[i]);
	}
	ct_free(qbonds);
	ct_free(dim_bonds);
	ct_free(qsite);

	// HDF5 data type as stored in memory
	hid_t hdf5_dtype = numeric_to_hdf5_dtype(dtype, false);

	// read MPS tensors from file
	for (int i = 0; i < nsites; i++)
	{
		struct dense_tensor dt;
		allocate_zero_dense_tensor(CT_GPU_CTX_ARG(ctx) mps->a[i].dtype, mps->a[i].ndim, mps->a[i].dim_logical, &dt);
		char varname[128];
		sprintf(varname, "tensor_%i", i);
		#ifndef CT_ENABLE_GPU
		herr_t status = read_hdf5_dataset(file, varname, hdf5_dtype, dt.data);
		#else
		// read tensor entries into host memory and upload them
		void* host_data = ct_malloc(dense_tensor_num_elements(&dt) * sizeof_numeric_type(dt.dtype));
		herr_t status = read_hdf5_dataset(file, varname, hdf5_dtype, host_data);
		if (status >= 0) {
			dense_tensor_copy_from_host(host_data, &dt);
		}
		ct_free(host_data);
		#endif
		if (status < 0)
		{
			logerror("could read entries of %i-th tensor from HDF5 file '%s'\n", i, filename);
			H5Fclose(file);
			return -1;
		}

		dense_to_block_sparse_tensor_entries(&dt, &mps->a[i]);

		delete_dense_tensor(&dt);
	}

	// only compound types must be closed
	if (is_complex_numeric_type(dtype)) {
		H5Tclose(hdf5_dtype);
	}

	if (H5Fclose(file) < 0)
	{
		logerror("'H5Fclose' failed for '%s'\n", filename);
		return -1;
	}

	return 0;
}
