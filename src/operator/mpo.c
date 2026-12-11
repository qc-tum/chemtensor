/// \file mpo.c
/// \brief Matrix product operator (MPO) data structure and functions.

#include <math.h>
#include "mpo.h"
#include "aligned_memory.h"
#include "logging.h"


//________________________________________________________________________________________________________________________
///
/// \brief Delete a matrix product operator assembly (free memory).
///
void delete_mpo_assembly(struct mpo_assembly* assembly)
{
	delete_mpo_graph(&assembly->graph);
	for (int i = 0; i < assembly->num_local_ops; i++) {
		delete_dense_tensor(&assembly->opmap[i]);
	}
	ct_free(assembly->opmap);
	ct_free(assembly->coeffmap);
	ct_free(assembly->qsite);

	assembly->opmap    = NULL;
	assembly->coeffmap = NULL;
	assembly->qsite    = NULL;
}


//________________________________________________________________________________________________________________________
///
/// \brief Type-cast the local operators and coefficients of the matrix product operator assembly.
///
void mpo_assembly_cast_dtype(struct mpo_assembly* assembly, const enum numeric_type target_dtype)
{
	if (target_dtype == assembly->dtype) {
		return;
	}

	// local operator map
	for (int i = 0; i < assembly->num_local_ops; i++)
	{
		struct dense_tensor new_op;
		dense_tensor_cast_dtype(&assembly->opmap[i], target_dtype, &new_op);
		delete_dense_tensor(&assembly->opmap[i]);
		assembly->opmap[i] = new_op;  // copy internal data pointers
	}

	// coefficient map
	void* new_coeffmap = ct_malloc(assembly->num_coeffs * sizeof_numeric_type(target_dtype));
	memcast_dtype(new_coeffmap, target_dtype, assembly->coeffmap, assembly->dtype, assembly->num_coeffs);
	ct_free(assembly->coeffmap);
	assembly->coeffmap = new_coeffmap;

	assembly->dtype = target_dtype;
}


//________________________________________________________________________________________________________________________
///
/// \brief Allocate memory for a matrix product operator. 'dim_bonds' and 'qbonds' must be arrays of length 'nsites + 1'.
///
void allocate_mpo(CT_GPU_CTX_PARAM(ctx) const enum numeric_type dtype, const int nsites, const ct_long d, const enum abelian_symmetry symm, const qnumber* qsite, const ct_long* dim_bonds, const qnumber** qbonds, struct mpo* mpo)
{
	assert(nsites >= 1);
	assert(d >= 1);
	mpo->nsites = nsites;
	mpo->d = d;
	mpo->symm = symm;

	mpo->qsite = ct_malloc(d * sizeof(qnumber));
	memcpy(mpo->qsite, qsite, d * sizeof(qnumber));

	mpo->a = ct_calloc(nsites, sizeof(struct block_sparse_tensor));

	for (int i = 0; i < nsites; i++)
	{
		const ct_long dim[4] = { dim_bonds[i], d, d, dim_bonds[i + 1] };
		const enum tensor_axis_direction axis_dir[4] = { TENSOR_AXIS_OUT, TENSOR_AXIS_OUT, TENSOR_AXIS_IN, TENSOR_AXIS_IN };
		const qnumber* qnums[4] = { qbonds[i], qsite, qsite, qbonds[i + 1] };
		allocate_block_sparse_tensor(CT_GPU_CTX_ARG(ctx) dtype, 4, dim, symm, axis_dir, qnums, &mpo->a[i]);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Add the entries of the local operator 'op_data' ('d x d' matrix) to the array 'al_data', starting at 'offset'
/// and advancing by 'stride' for each entry. Both arrays reside in host memory.
///
static void mpo_add_local_operator_entries(const enum numeric_type dtype, const ct_long d, const void* restrict op_data, const ct_long stride, ct_long offset, void* restrict al_data)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			float* al = al_data;
			const float* op = op_data;
			for (ct_long j = 0; j < d*d; j++, offset += stride)
			{
				al[offset] += op[j];
			}
			break;
		}
		case CT_DOUBLE_REAL:
		{
			double* al = al_data;
			const double* op = op_data;
			for (ct_long j = 0; j < d*d; j++, offset += stride)
			{
				al[offset] += op[j];
			}
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			scomplex* al = al_data;
			const scomplex* op = op_data;
			for (ct_long j = 0; j < d*d; j++, offset += stride)
			{
				al[offset] += op[j];
			}
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			dcomplex* al = al_data;
			const dcomplex* op = op_data;
			for (ct_long j = 0; j < d*d; j++, offset += stride)
			{
				al[offset] += op[j];
			}
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Construct an MPO from an MPO assembly.
///
void mpo_from_assembly(const struct mpo_assembly* assembly, struct mpo* mpo)
{
	assert(assembly->graph.nsites >= 1);
	assert(assembly->d >= 1);
	const ct_long d = assembly->d;
	mpo->nsites = assembly->graph.nsites;
	mpo->d = assembly->d;
	mpo->symm = assembly->symm;

	assert(coefficient_map_is_valid(assembly->dtype, assembly->coeffmap));

	mpo->qsite = ct_malloc(d * sizeof(qnumber));
	memcpy(mpo->qsite, assembly->qsite, d * sizeof(qnumber));

	mpo->a = ct_calloc(assembly->graph.nsites, sizeof(struct block_sparse_tensor));

	// construct the local operators on the host (avoiding a transfer from GPU memory for each edge if GPU support is enabled)
	struct local_op_map_host opmap_host;
	create_local_op_map_host(assembly->opmap, assembly->num_local_ops, &opmap_host);
	void* op_data = ct_malloc(d * d * sizeof_numeric_type(assembly->dtype));

	for (int l = 0; l < assembly->graph.nsites; l++)
	{
		// accumulate entries in a dense tensor first
		const ct_long dim_a_loc[4] = { assembly->graph.num_verts[l], d, d, assembly->graph.num_verts[l + 1] };
		struct dense_tensor a_loc;
		allocate_zero_dense_tensor(CT_GPU_CTX_ARG(assembly->opmap[0].ctx) assembly->dtype, 4, dim_a_loc, &a_loc);
		#ifndef CT_ENABLE_GPU
		// accumulate entries directly in the dense tensor
		void* al_host = a_loc.data;
		#else
		// accumulate entries in host memory and upload them once afterwards
		void* al_host = ct_calloc(dense_tensor_num_elements(&a_loc), sizeof_numeric_type(a_loc.dtype));
		#endif

		for (int i = 0; i < assembly->graph.num_edges[l]; i++)
		{
			const struct mpo_graph_edge* edge = &assembly->graph.edges[l][i];
			const ct_long d_op = construct_local_operator_host(edge->opics, edge->nopics, &opmap_host, assembly->coeffmap, op_data);
			// suppress unused variable warning
			#ifdef NDEBUG
			(void)d_op;
			#endif
			assert(d_op == d);
			assert(0 <= edge->vids[0] && edge->vids[0] < assembly->graph.num_verts[l]);
			assert(0 <= edge->vids[1] && edge->vids[1] < assembly->graph.num_verts[l + 1]);

			// add entries of the local operator to 'a_loc' (supporting multiple edges between same pair of nodes)
			const ct_long index_start[4] = { edge->vids[0], 0, 0, edge->vids[1] };
			const ct_long offset = tensor_index_to_offset(a_loc.ndim, a_loc.dim, index_start);
			mpo_add_local_operator_entries(a_loc.dtype, d, op_data, a_loc.dim[3], offset, al_host);
		}

		#ifdef CT_ENABLE_GPU
		if (dense_tensor_copy_from_host(al_host, &a_loc) < 0) {
			logerror("copying MPO tensor entries to GPU memory in 'mpo_from_assembly' failed\n");
		}
		ct_free(al_host);
		#endif

		// note: entries not adhering to the quantum number sparsity pattern are ignored
		qnumber* qbonds[2];
		for (int i = 0; i < 2; i++)
		{
			qbonds[i] = ct_malloc(assembly->graph.num_verts[l + i] * sizeof(qnumber));
			for (int j = 0; j < assembly->graph.num_verts[l + i]; j++)
			{
				qbonds[i][j] = assembly->graph.verts[l + i][j].qnum;
			}
		}
		const enum tensor_axis_direction axis_dir[4] = { TENSOR_AXIS_OUT, TENSOR_AXIS_OUT, TENSOR_AXIS_IN, TENSOR_AXIS_IN };
		const qnumber* qnums[4] = { qbonds[0], assembly->qsite, assembly->qsite, qbonds[1] };
		dense_to_block_sparse_tensor(&a_loc, assembly->symm, axis_dir, qnums, &mpo->a[l]);
		for (int i = 0; i < 2; i++)
		{
			ct_free(qbonds[i]);
		}

		#ifndef NDEBUG
		if (!dense_block_sparse_tensor_allclose(&a_loc, &mpo->a[l], 0.)) {
			logprint("Warning: ignoring non-zero tensor entries due to the quantum number sparsity pattern in 'mpo_from_assembly', site %i\n", l);
		}
		#endif

		delete_dense_tensor(&a_loc);
	}

	ct_free(op_data);
	delete_local_op_map_host(&opmap_host);
}


//________________________________________________________________________________________________________________________
///
/// \brief Delete a matrix product operator (free memory).
///
void delete_mpo(struct mpo* mpo)
{
	for (int i = 0; i < mpo->nsites; i++)
	{
		delete_block_sparse_tensor(&mpo->a[i]);
	}
	ct_free(mpo->a);
	mpo->a = NULL;
	mpo->nsites = 0;

	ct_free(mpo->qsite);
	mpo->qsite = NULL;
	mpo->d = 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Construct a matrix product operator with random normal tensor entries, given left and right (dummy) virtual bond quantum numbers and a maximum virtual bond dimension.
///
void construct_random_mpo(CT_GPU_CTX_PARAM(ctx) const enum numeric_type dtype, const int nsites, const ct_long d, const enum abelian_symmetry symm, const qnumber* qsite, const qnumber qbond_left, const qnumber qbond_right, const ct_long max_vdim, struct rng_state* rng_state, struct mpo* mpo)
{
	assert(nsites >= 1);
	assert(d >= 1);

	// quantum number differences between physical output and input axes, according to the axis directions (out, out, in, in) of an MPO tensor
	const ct_long d2 = d * d;
	qnumber* qsite_paired = ct_malloc(d2 * sizeof(qnumber));
	qnumber_outer_sum(symm, 1, qsite, d, -1, qsite, d, qsite_paired);

	// virtual bond quantum numbers
	ct_long* dim_bonds = ct_malloc((nsites + 1) * sizeof(ct_long));
	qnumber** qbonds   = ct_malloc((nsites + 1) * sizeof(qnumber*));
	// dummy left virtual bond
	dim_bonds[0] = 1;
	qbonds[0] = ct_malloc(sizeof(qnumber));
	qbonds[0][0] = qbond_left;
	// dummy right virtual bond
	dim_bonds[nsites] = 1;
	qbonds[nsites] = ct_malloc(sizeof(qnumber));
	qbonds[nsites][0] = qbond_right;
	// virtual bond quantum numbers on left half
	for (int l = 1; l < (nsites + 1) / 2; l++)
	{
		// enumerate all combinations of left bond quantum numbers and local physical quantum number differences
		const ct_long dim_full = dim_bonds[l - 1] * d2;
		qnumber* qnums_full = ct_malloc(dim_full * sizeof(qnumber));
		qnumber_outer_sum(symm, 1, qbonds[l - 1], dim_bonds[l - 1], 1, qsite_paired, d2, qnums_full);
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
		// enumerate all combinations of right bond quantum numbers and local physical quantum number differences
		const ct_long dim_full = dim_bonds[l + 1] * d2;
		qnumber* qnums_full = ct_malloc(dim_full * sizeof(qnumber));
		qnumber_outer_sum(symm, 1, qbonds[l + 1], dim_bonds[l + 1], -1, qsite_paired, d2, qnums_full);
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

	ct_free(qsite_paired);

	allocate_mpo(CT_GPU_CTX_ARG(ctx) dtype, nsites, d, symm, qsite, dim_bonds, (const qnumber**)qbonds, mpo);

	for (int l = 0; l < nsites + 1; l++) {
		ct_free(qbonds[l]);
	}
	ct_free(qbonds);
	ct_free(dim_bonds);

	// fill MPO tensor entries with pseudo-random numbers, scaled by 1 / sqrt("number of entries")
	for (int l = 0; l < nsites; l++)
	{
		// logical number of entries in MPO tensor
		const ct_long nelem = integer_product(mpo->a[l].dim_logical, mpo->a[l].ndim);
		ct_numeric alpha;
		assert(mpo->a[l].dtype == dtype);
		numeric_from_double(1.0 / sqrt(nelem), dtype, alpha);
		block_sparse_tensor_fill_random_normal(alpha, numeric_zero(dtype), rng_state, &mpo->a[l]);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Internal consistency check of the MPO data structure.
///
bool mpo_is_consistent(const struct mpo* mpo)
{
	if (mpo->nsites <= 0) {
		return false;
	}
	if (mpo->d <= 0) {
		return false;
	}

	// symmetry descriptions must match
	for (int i = 0; i < mpo->nsites; i++)
	{
		if (mpo->symm != mpo->a[i].symm) {
			return false;
		}
	}

	// individual tensors must be internally consistent
	for (int i = 0; i < mpo->nsites; i++)
	{
		if (!block_sparse_tensor_is_consistent(&mpo->a[i])) {
			return false;
		}
	}

	// quantum numbers for physical legs of individual tensors must agree with 'qsite'
	for (int i = 0; i < mpo->nsites; i++)
	{
		if (mpo->a[i].ndim != 4) {
			return false;
		}
		if (mpo->a[i].dim_logical[1] != mpo->d || mpo->a[i].dim_logical[2] != mpo->d) {
			return false;
		}
		if (!qnumber_all_equal(mpo->d, mpo->a[i].axis_qnums_logical[1], mpo->qsite) ||
		    !qnumber_all_equal(mpo->d, mpo->a[i].axis_qnums_logical[2], mpo->qsite)) {
			return false;
		}
	}

	// virtual bond quantum numbers must match
	for (int i = 0; i < mpo->nsites - 1; i++)
	{
		if (mpo->a[i].dim_logical[3] != mpo->a[i + 1].dim_logical[0]) {
			return false;
		}
		if (!qnumber_all_equal(mpo->a[i].dim_logical[3], mpo->a[i].axis_qnums_logical[3], mpo->a[i + 1].axis_qnums_logical[0])) {
			return false;
		}
	}

	// axis directions
	for (int i = 0; i < mpo->nsites; i++)
	{
		if (mpo->a[i].axis_dir[0] != TENSOR_AXIS_OUT ||
		    mpo->a[i].axis_dir[1] != TENSOR_AXIS_OUT ||
		    mpo->a[i].axis_dir[2] != TENSOR_AXIS_IN  ||
		    mpo->a[i].axis_dir[3] != TENSOR_AXIS_IN) {
			return false;
		}
	}

	return true;
}


//________________________________________________________________________________________________________________________
///
/// \brief Type-cast the MPO tensor entries.
///
void mpo_cast_dtype(struct mpo* mpo, const enum numeric_type target_dtype)
{
	for (int i = 0; i < mpo->nsites; i++)
	{
		block_sparse_tensor_cast_dtype(&mpo->a[i], target_dtype);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Merge two neighboring MPO tensors.
///
void mpo_merge_tensor_pair(const struct block_sparse_tensor* restrict a0, const struct block_sparse_tensor* restrict a1, struct block_sparse_tensor* restrict a)
{
	assert(a0->ndim == 4);
	assert(a1->ndim == 4);

	// combine a0 and a1 by contracting the shared bond
	struct block_sparse_tensor a0_a1_dot;
	block_sparse_tensor_dot(a0, TENSOR_AXIS_RANGE_TRAILING, a1, TENSOR_AXIS_RANGE_LEADING, 1, &a0_a1_dot);
	assert(a0_a1_dot.ndim == 6);

	// group physical input and output dimensions
	const int perm[6] = { 0, 1, 3, 2, 4, 5 };
	struct block_sparse_tensor a0_a1_dot_perm;
	block_sparse_tensor_transpose(perm, &a0_a1_dot, &a0_a1_dot_perm);
	delete_block_sparse_tensor(&a0_a1_dot);

	// combine original physical dimensions of a0 and a1 into one dimension
	struct block_sparse_tensor tmp;
	block_sparse_tensor_flatten_axes(&a0_a1_dot_perm, 1, TENSOR_AXIS_OUT, &tmp);
	delete_block_sparse_tensor(&a0_a1_dot_perm);
	block_sparse_tensor_flatten_axes(&tmp, 2, TENSOR_AXIS_IN, a);
	delete_block_sparse_tensor(&tmp);

	assert(a->ndim == 4);
}


//________________________________________________________________________________________________________________________
///
/// \brief Merge all tensors of an MPO to obtain the matrix representation on the full Hilbert space.
/// The (dummy) virtual bonds are retained in the output tensor.
///
void mpo_to_matrix(const struct mpo* mpo, struct block_sparse_tensor* mat)
{
	assert(mpo->nsites > 0);

	if (mpo->nsites == 1)
	{
		copy_block_sparse_tensor(&mpo->a[0], mat);
	}
	else if (mpo->nsites == 2)
	{
		mpo_merge_tensor_pair(&mpo->a[0], &mpo->a[1], mat);
	}
	else
	{
		struct block_sparse_tensor t[2];
		mpo_merge_tensor_pair(&mpo->a[0], &mpo->a[1], &t[0]);
		for (int i = 2; i < mpo->nsites; i++)
		{
			mpo_merge_tensor_pair(&t[i % 2], &mpo->a[i], i < mpo->nsites - 1 ? &t[(i + 1) % 2] : mat);
			delete_block_sparse_tensor(&t[i % 2]);
		}
	}

	assert(mat->ndim == 4);
}
