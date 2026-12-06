#include <math.h>
#include "block_sparse_tensor.h"
#include "aligned_memory.h"
#include "hdf5_util.h"
#include "hdf5_tensor_util.h"


#define ARRLEN(a) (sizeof(a) / sizeof(a[0]))


char* test_block_sparse_tensor_copy()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_copy.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_copy failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int ndim = 4;
	const ct_long dims[4] = { 5, 13, 4, 7 };

	// read dense tensor from disk
	struct dense_tensor t_dns;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 4, dims, &t_dns);
	if (read_hdf5_dense_tensor_data(file, "t", &t_dns) < 0) {
		return "reading tensor entries from disk failed";
	}

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	enum tensor_axis_direction* axis_dir = ct_malloc(ndim * sizeof(enum tensor_axis_direction));
	if (read_hdf5_attribute(file, "axis_dir", H5T_NATIVE_INT, axis_dir) < 0) {
		return "reading axis directions from disk failed";
	}

	qnumber** qnums = ct_malloc(ndim * sizeof(qnumber*));
	for (int i = 0; i < ndim; i++)
	{
		qnums[i] = ct_malloc(dims[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qnums%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qnums[i]) < 0) {
			return "reading quantum numbers from disk failed";
		}
	}

	// convert dense to block-sparse tensor
	struct block_sparse_tensor t;
	dense_to_block_sparse_tensor(&t_dns, symm, axis_dir, (const qnumber**)qnums, &t);
	if (!block_sparse_tensor_is_consistent(&t)) {
		return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
	}

	// copy the block-sparse tensor
	struct block_sparse_tensor t2;
	copy_block_sparse_tensor(&t, &t2);
	if (!block_sparse_tensor_is_consistent(&t2)) {
		return "internal consistency check of the copied block-sparse tensor failed";
	}

	// compare
	if (!block_sparse_tensor_allclose(&t2, &t, 0.)) {
		return "copy of a block-sparse tensor does not match reference";
	}

	// clean up
	for (int i = 0; i < ndim; i++)
	{
		ct_free(qnums[i]);
	}
	ct_free(qnums);
	ct_free(axis_dir);
	delete_block_sparse_tensor(&t2);
	delete_block_sparse_tensor(&t);
	delete_dense_tensor(&t_dns);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_get_block()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_get_block.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_get_block failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int ndim = 5;
	const ct_long dims[5] = { 7, 4, 11, 5, 7 };

	// read dense tensor from disk
	struct dense_tensor t_dns;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, ndim, dims, &t_dns);
	if (read_hdf5_dense_tensor_data(file, "t", &t_dns) < 0) {
		return "reading tensor entries from disk failed";
	}

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	enum tensor_axis_direction* axis_dir = ct_malloc(ndim * sizeof(enum tensor_axis_direction));
	if (read_hdf5_attribute(file, "axis_dir", H5T_NATIVE_INT, axis_dir) < 0) {
		return "reading axis directions from disk failed";
	}

	qnumber** qnums = ct_malloc(ndim * sizeof(qnumber*));
	for (int i = 0; i < ndim; i++)
	{
		qnums[i] = ct_malloc(dims[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qnums%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qnums[i]) < 0) {
			return "reading quantum numbers from disk failed";
		}
	}

	// convert dense to block-sparse tensor
	struct block_sparse_tensor t;
	dense_to_block_sparse_tensor(&t_dns, symm, axis_dir, (const qnumber**)qnums, &t);
	if (!block_sparse_tensor_is_consistent(&t)) {
		return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
	}

	const ct_long max_nblocks = integer_product(t.dim_sorted, t.ndim);
	ct_long* index_block = ct_calloc(t.ndim, sizeof(ct_long));
	for (ct_long k = 0; k < max_nblocks; k++, next_tensor_index(t.ndim, t.dim_sorted, index_block))
	{
		// probe whether quantum numbers in 't' sum to zero
		qnumber qsum = 0;
		for (int i = 0; i < t.ndim; i++)
		{
			qsum += t.axis_dir[i] * t.axis_qnums_sorted[i][index_block[i]];
		}
		if (qsum != 0) {
			continue;
		}

		struct dense_tensor* b_ref = t.block_table[k];
		assert(b_ref != NULL);
		assert(b_ref->ndim == t.ndim);

		qnumber* qnums_block = ct_malloc(ndim * sizeof(qnumber*));
		for (int i = 0; i < ndim; i++)
		{
			qnums_block[i] = t.axis_qnums_sorted[i][index_block[i]];
		}

		struct dense_tensor* b = block_sparse_tensor_get_block(&t, qnums_block);
		// compare pointers
		if (b != b_ref) {
			return "retrieved tensor block based on quantum numbers does not match reference";
		}

		ct_free(qnums_block);
	}
	ct_free(index_block);

	// clean up
	for (int i = 0; i < ndim; i++)
	{
		ct_free(qnums[i]);
	}
	ct_free(qnums);
	ct_free(axis_dir);
	delete_block_sparse_tensor(&t);
	delete_dense_tensor(&t_dns);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_cyclic_partial_trace()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_cyclic_partial_trace.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_cyclic_partial_trace failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int ndim = 7;
	const int ndim_trace = 2;
	const ct_long dims[7] = { 7, 4, 3, 2, 5, 7, 4 };

	// read dense tensor from disk
	struct dense_tensor t_dns;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, ndim, dims, &t_dns);
	if (read_hdf5_dense_tensor_data(file, "t", &t_dns) < 0) {
		return "reading tensor entries from disk failed";
	}

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	enum tensor_axis_direction* axis_dir = ct_malloc(ndim * sizeof(enum tensor_axis_direction));
	if (read_hdf5_attribute(file, "axis_dir", H5T_NATIVE_INT, axis_dir) < 0) {
		return "reading axis directions from disk failed";
	}

	qnumber** qnums = ct_malloc(ndim * sizeof(qnumber*));
	for (int i = 0; i < ndim; i++)
	{
		qnums[i] = ct_malloc(dims[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qnums%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qnums[i]) < 0) {
			return "reading quantum numbers from disk failed";
		}
	}

	// convert dense to block-sparse tensor
	struct block_sparse_tensor t;
	dense_to_block_sparse_tensor(&t_dns, symm, axis_dir, (const qnumber**)qnums, &t);
	if (!block_sparse_tensor_is_consistent(&t)) {
		return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
	}

	// compute cyclic partial trace
	struct block_sparse_tensor t_tr;
	block_sparse_tensor_cyclic_partial_trace(&t, ndim_trace, &t_tr);
	if (!block_sparse_tensor_is_consistent(&t_tr)) {
		return "internal consistency check of the block-sparse tensor after the cyclic partial trace failed";
	}

	// read reference dense tensor from disk
	struct dense_tensor t_tr_ref_dns;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, ndim - 2*ndim_trace, dims + ndim_trace, &t_tr_ref_dns);
	if (read_hdf5_dense_tensor_data(file, "t_tr", &t_tr_ref_dns) < 0) {
		return "reading tensor entries from disk failed";
	}

	// convert dense to block-sparse tensor
	struct block_sparse_tensor t_tr_ref;
	dense_to_block_sparse_tensor(&t_tr_ref_dns, symm, axis_dir + ndim_trace, (const qnumber**)(qnums + ndim_trace), &t_tr_ref);

	// compare
	if (!block_sparse_tensor_allclose(&t_tr, &t_tr_ref, 5e-6)) {
		return "cyclic partial trace tensor does not match reference";
	}

	// clean up
	for (int i = 0; i < ndim; i++)
	{
		ct_free(qnums[i]);
	}
	ct_free(qnums);
	ct_free(axis_dir);
	delete_block_sparse_tensor(&t_tr_ref);
	delete_block_sparse_tensor(&t_tr);
	delete_block_sparse_tensor(&t);
	delete_dense_tensor(&t_tr_ref_dns);
	delete_dense_tensor(&t_dns);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_norm2()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_norm2.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_norm2 failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int ndim = 4;
	const ct_long dims[4] = { 4, 6, 13, 5 };

	// read dense tensor from disk
	struct dense_tensor t_dns;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, ndim, dims, &t_dns);
	if (read_hdf5_dense_tensor_data(file, "t", &t_dns) < 0) {
		return "reading tensor entries from disk failed";
	}

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	enum tensor_axis_direction* axis_dir = ct_malloc(ndim * sizeof(enum tensor_axis_direction));
	if (read_hdf5_attribute(file, "axis_dir", H5T_NATIVE_INT, axis_dir) < 0) {
		return "reading axis directions from disk failed";
	}

	qnumber** qnums = ct_malloc(ndim * sizeof(qnumber*));
	for (int i = 0; i < ndim; i++)
	{
		qnums[i] = ct_malloc(dims[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qnums%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qnums[i]) < 0) {
			return "reading quantum numbers from disk failed";
		}
	}

	// convert dense to block-sparse tensor
	struct block_sparse_tensor t;
	dense_to_block_sparse_tensor(&t_dns, symm, axis_dir, (const qnumber**)qnums, &t);
	if (!block_sparse_tensor_is_consistent(&t)) {
		return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
	}

	double nrm = block_sparse_tensor_norm2(&t);

	double nrm_ref;
	if (read_hdf5_dataset(file, "nrm", H5T_NATIVE_DOUBLE, &nrm_ref) < 0) {
		return "reading tensor norm from disk failed";
	}

	// compare
	if (fabs(nrm - nrm_ref) / nrm_ref > 1e-13) {
		return "block-sparse tensor norm does not match reference";
	}

	// clean up
	for (int i = 0; i < ndim; i++)
	{
		ct_free(qnums[i]);
	}
	ct_free(qnums);
	ct_free(axis_dir);
	delete_block_sparse_tensor(&t);
	delete_dense_tensor(&t_dns);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_invert_axis_quantum_numbers()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_invert_axis_quantum_numbers.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_invert_axis_quantum_numbers failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int ndim = 4;
	const ct_long dim[4] = { 13, 8, 11, 10 };

	enum tensor_axis_direction* axis_dir = ct_malloc(ndim * sizeof(enum tensor_axis_direction));
	if (read_hdf5_attribute(file, "axis_dir", H5T_NATIVE_INT, axis_dir) < 0) {
		return "reading axis directions from disk failed";
	}

	qnumber** qnums_base = ct_malloc(ndim * sizeof(qnumber*));
	for (int i = 0; i < ndim; i++)
	{
		qnums_base[i] = ct_malloc(dim[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qnums%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qnums_base[i]) < 0) {
			return "reading quantum numbers from disk failed";
		}
	}

	// symmetries
	enum abelian_symmetry symm[] = { ABELIAN_SYMMETRY_NONE, ABELIAN_SYMMETRY_Z2, ABELIAN_SYMMETRY_U1 };
	for (int is = 0; is < (int)ARRLEN(symm); is++)
	{
		qnumber** qnums = ct_malloc(ndim * sizeof(qnumber*));
		for (int i = 0; i < ndim; i++)
		{
			qnums[i] = ct_malloc(dim[i] * sizeof(qnumber));
			for (ct_long j = 0; j < dim[i]; j++) {
				qnums[i][j] = abelian_qnumber_addition_functions[symm[is]](0, 1, qnums_base[i][j]);
			}
		}

		// read dense tensor from disk
		struct dense_tensor t_dns;
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, 4, dim, &t_dns);
		char varname[1024];
		sprintf(varname, "t%i", is);
		if (read_hdf5_dense_tensor_data(file, varname, &t_dns) < 0) {
			return "reading tensor entries from disk failed";
		}

		// convert dense to block-sparse tensor
		struct block_sparse_tensor t;
		dense_to_block_sparse_tensor(&t_dns, symm[is], axis_dir, (const qnumber**)qnums, &t);
		if (!block_sparse_tensor_is_consistent(&t)) {
			return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
		}

		struct block_sparse_tensor t_orig;
		copy_block_sparse_tensor(&t, &t_orig);

		for (int i_ax = 0; i_ax < t.ndim; i_ax++)
		{
			block_sparse_tensor_invert_axis_quantum_numbers(&t, i_ax);
			if (!block_sparse_tensor_is_consistent(&t)) {
				return "internal consistency check of the block-sparse tensor after inverting axis quantum numbers failed";
			}

			// dense tensor form must remain unchanged
			if (!dense_block_sparse_tensor_allclose(&t_dns, &t, 0.)) {
				return "block-sparse tensor after inverting axis quantum numbers does not match original dense tensor";
			}

			// invert again
			block_sparse_tensor_invert_axis_quantum_numbers(&t, i_ax);
			if (!block_sparse_tensor_is_consistent(&t)) {
				return "internal consistency check of the block-sparse tensor after inverting axis quantum numbers twice failed";
			}

			if (!block_sparse_tensor_allclose(&t, &t_orig, 0.)) {
				return "block-sparse tensor after inverting axis quantum numbers twice is not equal to original tensor";
			}
		}

		for (int i = 0; i < ndim; i++) {
			ct_free(qnums[i]);
		}
		ct_free(qnums);
		delete_block_sparse_tensor(&t_orig);
		delete_block_sparse_tensor(&t);
		delete_dense_tensor(&t_dns);
	}

	// clean up
	for (int i = 0; i < ndim; i++) {
		ct_free(qnums_base[i]);
	}
	ct_free(qnums_base);
	ct_free(axis_dir);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_transpose()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_transpose.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_transpose failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int ndim = 4;
	const ct_long dim[4] = { 5, 4, 11, 7 };

	// read dense tensors from disk
	struct dense_tensor t_dns;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_REAL, 4, dim, &t_dns);
	if (read_hdf5_dense_tensor_data(file, "t", &t_dns) < 0) {
		return "reading tensor entries from disk failed";
	}
	struct dense_tensor t_tp_ref;
	const ct_long dim_ref[4] = { 4, 7, 11, 5 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_REAL, 4, dim_ref, &t_tp_ref);
	if (read_hdf5_dense_tensor_data(file, "t_tp", &t_tp_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	enum tensor_axis_direction* axis_dir = ct_malloc(ndim * sizeof(enum tensor_axis_direction));
	if (read_hdf5_attribute(file, "axis_dir", H5T_NATIVE_INT, axis_dir) < 0) {
		return "reading axis directions from disk failed";
	}

	qnumber** qnums = ct_malloc(ndim * sizeof(qnumber*));
	for (int i = 0; i < ndim; i++)
	{
		qnums[i] = ct_malloc(dim[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qnums%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qnums[i]) < 0) {
			return "reading quantum numbers from disk failed";
		}
	}

	// convert dense to block-sparse tensor
	struct block_sparse_tensor t;
	dense_to_block_sparse_tensor(&t_dns, symm, axis_dir, (const qnumber**)qnums, &t);
	if (!block_sparse_tensor_is_consistent(&t)) {
		return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
	}

	// transpose the block-sparse tensor
	const int perm[4] = { 1, 3, 2, 0 };
	struct block_sparse_tensor t_tp;
	block_sparse_tensor_transpose(perm, &t, &t_tp);
	if (!block_sparse_tensor_is_consistent(&t_tp)) {
		return "internal consistency check of the transposed block-sparse tensor failed";
	}

	// compare
	if (!dense_block_sparse_tensor_allclose(&t_tp_ref, &t_tp, 0.)) {
		return "transposed block-sparse tensor does not match reference";
	}

	// clean up
	for (int i = 0; i < ndim; i++)
	{
		ct_free(qnums[i]);
	}
	ct_free(qnums);
	ct_free(axis_dir);
	delete_block_sparse_tensor(&t_tp);
	delete_block_sparse_tensor(&t);
	delete_dense_tensor(&t_tp_ref);
	delete_dense_tensor(&t_dns);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_conjugate_transpose()
{
	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	struct rng_state rng_state;
	seed_rng_state(25, &rng_state);

	// dimensions, axis directions and quantum numbers, yielding blocks of various sizes
	const ct_long dim[4] = { 7, 5, 6, 9 };
	const enum tensor_axis_direction axis_dir[4] = { TENSOR_AXIS_OUT, TENSOR_AXIS_OUT, TENSOR_AXIS_IN, TENSOR_AXIS_IN };
	const qnumber qnums0[7] = { 0, 1, -1, 1, 2, 0, 1 };
	const qnumber qnums1[5] = { 1, 0, 0, -1, 2 };
	const qnumber qnums2[6] = { 0, 1, 1, -1, 2, 3 };
	const qnumber qnums3[9] = { 1, 0, 2, -1, 1, 0, 0, 3, -2 };
	const qnumber* qnums[4] = { qnums0, qnums1, qnums2, qnums3 };

	const int perms[3][4] = {
		{ 2, 0, 3, 1 },
		{ 3, 2, 1, 0 },
		{ 0, 1, 2, 3 },
	};

	// data types
	for (int idtype = 0; idtype < CT_NUM_NUMERIC_TYPES; idtype++)
	{
		// construct a random block-sparse tensor 't'
		struct block_sparse_tensor t;
		allocate_block_sparse_tensor(CT_GPU_CTX_ARG(ctx) idtype, 4, dim, ABELIAN_SYMMETRY_U1, axis_dir, qnums, &t);
		if (!block_sparse_tensor_is_consistent(&t)) {
			return "internal consistency check of the allocated block-sparse tensor failed";
		}
		block_sparse_tensor_fill_random_normal(numeric_one(t.dtype), numeric_zero(t.dtype), &rng_state, &t);

		for (int p = 0; p < (int)ARRLEN(perms); p++)
		{
			// fused conjugate transposition
			struct block_sparse_tensor r;
			block_sparse_tensor_conjugate_transpose(perms[p], &t, &r);
			if (!block_sparse_tensor_is_consistent(&r)) {
				return "internal consistency check of the conjugate-transposed block-sparse tensor failed";
			}

			// reference calculation: transposition followed by conjugation
			struct block_sparse_tensor r_ref;
			block_sparse_tensor_transpose(perms[p], &t, &r_ref);
			conjugate_block_sparse_tensor(&r_ref);

			// compare
			if (!block_sparse_tensor_allclose(&r, &r_ref, 0.)) {
				return "conjugate transposed block-sparse tensor does not match reference";
			}

			delete_block_sparse_tensor(&r_ref);
			delete_block_sparse_tensor(&r);
		}

		delete_block_sparse_tensor(&t);

		// special case: tensor of degree zero
		struct block_sparse_tensor s;
		allocate_block_sparse_tensor(CT_GPU_CTX_ARG(ctx) idtype, 0, NULL, ABELIAN_SYMMETRY_U1, NULL, NULL, &s);
		if (!block_sparse_tensor_is_consistent(&s)) {
			return "internal consistency check of the allocated degree-0 block-sparse tensor failed";
		}
		block_sparse_tensor_fill_random_normal(numeric_one(s.dtype), numeric_zero(s.dtype), &rng_state, &s);

		struct block_sparse_tensor r;
		block_sparse_tensor_conjugate_transpose(NULL, &s, &r);
		if (!block_sparse_tensor_is_consistent(&r)) {
			return "internal consistency check of the conjugate-transposed degree-0 block-sparse tensor failed";
		}

		struct block_sparse_tensor r_ref;
		block_sparse_tensor_transpose(NULL, &s, &r_ref);
		conjugate_block_sparse_tensor(&r_ref);

		if (!block_sparse_tensor_allclose(&r, &r_ref, 0.)) {
			return "conjugate transposed block-sparse tensor of degree zero does not match reference";
		}

		delete_block_sparse_tensor(&r_ref);
		delete_block_sparse_tensor(&r);
		delete_block_sparse_tensor(&s);
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	return 0;
}


char* test_block_sparse_tensor_dummy_transpose()
{
	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	struct rng_state rng_state;
	seed_rng_state(26, &rng_state);

	// create a random block-sparse tensor

	// dimensions, axis directions and quantum numbers
	const ct_long dim[7] = { 7, 1, 8, 5, 1, 6, 1 };
	const enum tensor_axis_direction axis_dir[7] = {
		TENSOR_AXIS_IN,
		TENSOR_AXIS_OUT,
		TENSOR_AXIS_OUT,
		TENSOR_AXIS_IN,
		TENSOR_AXIS_OUT,
		TENSOR_AXIS_IN,
		TENSOR_AXIS_IN,
	};
	const qnumber qnums0[7] = {  0, -1,  2,  1,  1,  0, -1 };
	const qnumber qnums1[1] = {  1 };
	const qnumber qnums2[8] = { -2,  1,  0, -1,  0,  0,  1,  2 };
	const qnumber qnums3[5] = { -1, -3,  2,  0,  1 };
	const qnumber qnums4[1] = {  0 };
	const qnumber qnums5[6] = {  2,  1, -1,  0,  0,  1 };
	const qnumber qnums6[1] = { -2 };
	const qnumber* qnums[7] = { qnums0, qnums1, qnums2, qnums3, qnums4, qnums5, qnums6 };

	struct block_sparse_tensor t;
	allocate_block_sparse_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, ARRLEN(dim), dim, ABELIAN_SYMMETRY_U1, axis_dir, qnums, &t);
	if (!block_sparse_tensor_is_consistent(&t)) {
		return "internal consistency check of the allocated block-sparse tensor failed";
	}
	block_sparse_tensor_fill_random_normal(numeric_one(t.dtype), numeric_zero(t.dtype), &rng_state, &t);

	assert(block_sparse_tensor_norm2(&t) > 0);

	// only reorder axes with dimension 1
	const int perm[7] = { 4, 0, 2, 6, 3, 1, 5 };

	// reference calculation
	struct block_sparse_tensor t_tp_ref;
	block_sparse_tensor_transpose(perm, &t, &t_tp_ref);

	// in-place transposition
	block_sparse_tensor_dummy_transpose(perm, &t);
	if (!block_sparse_tensor_is_consistent(&t)) {
		return "internal consistency check of the block-sparse tensor after the dummy transposition failed";
	}

	// compare
	if (!block_sparse_tensor_allclose(&t, &t_tp_ref, 0.)) {
		return "in-place dummy transposition of a block-sparse tensor does not match reference";
	}

	delete_block_sparse_tensor(&t_tp_ref);
	delete_block_sparse_tensor(&t);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	return 0;
}


char* test_block_sparse_tensor_reshape()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_reshape.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_reshape failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int ndim = 5;
	const ct_long dim[5] = { 5, 7, 4, 11, 3 };

	// read dense tensor from disk
	struct dense_tensor t_dns;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 5, dim, &t_dns);
	if (read_hdf5_dense_tensor_data(file, "t", &t_dns) < 0) {
		return "reading tensor entries from disk failed";
	}

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	enum tensor_axis_direction* axis_dir = ct_malloc(ndim * sizeof(enum tensor_axis_direction));
	if (read_hdf5_attribute(file, "axis_dir", H5T_NATIVE_INT, axis_dir) < 0) {
		return "reading axis directions from disk failed";
	}

	qnumber** qnums = ct_malloc(ndim * sizeof(qnumber*));
	for (int i = 0; i < ndim; i++)
	{
		qnums[i] = ct_malloc(dim[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qnums%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qnums[i]) < 0) {
			return "reading quantum numbers from disk failed";
		}
	}

	// convert dense to block-sparse tensor
	struct block_sparse_tensor t;
	dense_to_block_sparse_tensor(&t_dns, symm, axis_dir, (const qnumber**)qnums, &t);
	if (!block_sparse_tensor_is_consistent(&t)) {
		return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
	}

	// flatten axes
	const int i_ax = 1;
	const enum tensor_axis_direction new_axis_dir = TENSOR_AXIS_OUT;
	struct block_sparse_tensor t_flat;
	block_sparse_tensor_flatten_axes(&t, i_ax, new_axis_dir, &t_flat);
	if (!block_sparse_tensor_is_consistent(&t_flat)) {
		return "internal consistency check of the block-sparse tensor with flattened axes failed";
	}

	// reshape original dense tensor, as reference
	const ct_long dim_reshape[4] = { 5, 7 * 4, 11, 3 };
	reshape_dense_tensor(ndim - 1, dim_reshape, &t_dns);

	// compare
	if (!dense_block_sparse_tensor_allclose(&t_dns, &t_flat, 0.)) {
		return "flattened block-sparse tensor does not match reference";
	}

	// split axis again
	struct block_sparse_tensor s;
	block_sparse_tensor_split_axis(&t_flat, i_ax, t.dim_logical + i_ax, t.axis_dir + i_ax, (const qnumber**)(t.axis_qnums_logical + i_ax), &s);
	if (!block_sparse_tensor_is_consistent(&s)) {
		return "internal consistency check of the block-sparse tensor with split axis failed";
	}

	// compare
	if (!block_sparse_tensor_allclose(&s, &t, 0.)) {
		return "block-sparse tensor after axes flattening and splitting does not agree with original tensor";
	}

	// restore shape of original dense tensor, as reference
	reshape_dense_tensor(ndim, dim, &t_dns);

	// compare
	if (!dense_block_sparse_tensor_allclose(&t_dns, &s, 0.)) {
		return "block-sparse tensor with split axes does not match reference";
	}

	// clean up
	delete_block_sparse_tensor(&s);
	delete_block_sparse_tensor(&t_flat);
	delete_block_sparse_tensor(&t);
	for (int i = 0; i < ndim; i++)
	{
		ct_free(qnums[i]);
	}
	ct_free(qnums);
	ct_free(axis_dir);
	delete_dense_tensor(&t_dns);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_matricize_axis()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_matricize_axis.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_matricize_axis failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int ndim = 4;
	const ct_long dim[4] = { 7, 6, 4, 11 };

	// read dense tensor from disk
	struct dense_tensor t_dns;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, ndim, dim, &t_dns);
	if (read_hdf5_dense_tensor_data(file, "t", &t_dns) < 0) {
		return "reading tensor entries from disk failed";
	}

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_Z2;

	enum tensor_axis_direction* axis_dir = ct_malloc(ndim * sizeof(enum tensor_axis_direction));
	if (read_hdf5_attribute(file, "axis_dir", H5T_NATIVE_INT, axis_dir) < 0) {
		return "reading axis directions from disk failed";
	}

	qnumber** qnums = ct_malloc(ndim * sizeof(qnumber*));
	for (int i = 0; i < ndim; i++)
	{
		qnums[i] = ct_malloc(dim[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qnums%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qnums[i]) < 0) {
			return "reading quantum numbers from disk failed";
		}
	}

	// convert dense to block-sparse tensor
	struct block_sparse_tensor t;
	dense_to_block_sparse_tensor(&t_dns, symm, axis_dir, (const qnumber**)qnums, &t);
	if (!block_sparse_tensor_is_consistent(&t)) {
		return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
	}

	// isolated axis index
	for (int i_ax_tns = 0; i_ax_tns < ndim; i_ax_tns++)
	{
		// whether the isolated axis becomes the leading or trailing axis in the matrix
		for (int i_ax_mat = 0; i_ax_mat < 2; i_ax_mat++)
		{
			// flattened axes direction
			for (int d = 0; d < 2; d++)
			{
				// matricize the tensor
				struct block_sparse_tensor mat;
				struct block_sparse_tensor_axis_matricization_info info;
				block_sparse_tensor_matricize_axis(&t, i_ax_tns,
					i_ax_mat, d == 0 ? TENSOR_AXIS_OUT : TENSOR_AXIS_IN,
					&mat, &info);
				if (!block_sparse_tensor_is_consistent(&mat)) {
					return "internal consistency check of the matricized block-sparse tensor failed";
				}

				// read reference matrix from disk
				struct dense_tensor mat_ref;
				ct_long dim_mat_ref[2] = { dim[i_ax_tns], 1 };
				for (int i = 0; i < ndim; i++) {
					if (i != i_ax_tns) {
						dim_mat_ref[1] *= dim[i];
					}
				}
				allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, 2, dim_mat_ref, &mat_ref);
				// read values from disk
				char varname[1024];
				sprintf(varname, "mat%i", i_ax_tns);
				if (read_hdf5_dense_tensor_data(file, varname, &mat_ref) < 0) {
					return "reading tensor entries from disk failed";
				}
				if (i_ax_mat == 1) {
					struct dense_tensor tmp;
					const int perm[2] = { 1, 0 };
					dense_tensor_transpose(perm, &mat_ref, &tmp);
					delete_dense_tensor(&mat_ref);
					mat_ref = tmp;  // copy internal data pointers
				}

				// compare with reference
				if (!dense_block_sparse_tensor_allclose(&mat_ref, &mat, 0.)) {
					return "matricization of block-sparse tensor does not match reference";
				}

				// undo matricization
				struct block_sparse_tensor t2;
				block_sparse_tensor_dematricize_axis(&mat, &info, &t2);
				if (!block_sparse_tensor_is_consistent(&t2)) {
					return "internal consistency check of the dematricized block-sparse tensor failed";
				}

				// compare with original tensor
				if (!block_sparse_tensor_allclose(&t, &t2, 0.)) {
					return "block-sparse tensor after matricization and dematricization does not agree with original tensor";
				}

				delete_block_sparse_tensor(&t2);
				delete_block_sparse_tensor_axis_matricization_info(&info);
				delete_dense_tensor(&mat_ref);
				delete_block_sparse_tensor(&mat);
			}
		}
	}

	// clean up
	delete_block_sparse_tensor(&t);
	for (int i = 0; i < ndim; i++) {
		ct_free(qnums[i]);
	}
	ct_free(qnums);
	ct_free(axis_dir);
	delete_dense_tensor(&t_dns);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_slice()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_slice.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_slice failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int ndim = 4;
	const ct_long dim[4] = { 6, 7, 11, 13 };

	// read dense tensor from disk
	struct dense_tensor t_dns;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, 4, dim, &t_dns);
	if (read_hdf5_dense_tensor_data(file, "t", &t_dns) < 0) {
		return "reading tensor entries from disk failed";
	}

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	enum tensor_axis_direction* axis_dir = ct_malloc(ndim * sizeof(enum tensor_axis_direction));
	if (read_hdf5_attribute(file, "axis_dir", H5T_NATIVE_INT, axis_dir) < 0) {
		return "reading axis directions from disk failed";
	}

	qnumber** qnums = ct_malloc(ndim * sizeof(qnumber*));
	for (int i = 0; i < ndim; i++)
	{
		qnums[i] = ct_malloc(dim[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qnums%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qnums[i]) < 0) {
			return "reading quantum numbers from disk failed";
		}
	}

	// convert dense to block-sparse tensor
	struct block_sparse_tensor t;
	dense_to_block_sparse_tensor(&t_dns, symm, axis_dir, (const qnumber**)qnums, &t);
	if (!block_sparse_tensor_is_consistent(&t)) {
		return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
	}

	// slicing indices
	const ct_long nind = 17;
	ct_long *ind = ct_malloc(nind * sizeof(ct_long));
	if (read_hdf5_attribute(file, "ind", H5T_NATIVE_LONG, ind) < 0) {
		return "reading slice indices from disk failed";
	}

	// perform slicing
	struct block_sparse_tensor s;
	block_sparse_tensor_slice(&t, 2, ind, nind, &s);
	if (!block_sparse_tensor_is_consistent(&s)) {
		return "internal consistency check of the sliced block-sparse tensor failed";
	}

	// read reference tensor from disk
	struct dense_tensor s_ref;
	const ct_long dim_s_ref[4] = { 6, 7, nind, 13 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, 4, dim_s_ref, &s_ref);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "s", &s_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	// compare with reference
	if (!dense_block_sparse_tensor_allclose(&s_ref, &s, 0.)) {
		return "block-sparse tensor after axis slicing does not match reference";
	}

	// clean up
	delete_dense_tensor(&s_ref);
	delete_block_sparse_tensor(&s);
	ct_free(ind);
	delete_block_sparse_tensor(&t);
	for (int i = 0; i < ndim; i++)
	{
		ct_free(qnums[i]);
	}
	ct_free(qnums);
	ct_free(axis_dir);
	delete_dense_tensor(&t_dns);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_multiply_pointwise_vector()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_multiply_pointwise_vector.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_multiply_pointwise_vector failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int ndim = 4;
	const ct_long dim[4] = { 4, 7, 3, 11 };

	// read dense tensor from disk
	struct dense_tensor s_dns;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, ndim, dim, &s_dns);
	if (read_hdf5_dense_tensor_data(file, "s", &s_dns) < 0) {
		return "reading tensor entries from disk failed";
	}

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	enum tensor_axis_direction* axis_dir = ct_malloc(ndim * sizeof(enum tensor_axis_direction));
	if (read_hdf5_attribute(file, "axis_dir", H5T_NATIVE_INT, axis_dir) < 0) {
		return "reading axis directions from disk failed";
	}

	qnumber** qnums = ct_malloc(ndim * sizeof(qnumber*));
	for (int i = 0; i < ndim; i++)
	{
		qnums[i] = ct_malloc(dim[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qnums%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qnums[i]) < 0) {
			return "reading quantum numbers from disk failed";
		}
	}

	// convert dense to block-sparse tensor
	struct block_sparse_tensor s;
	dense_to_block_sparse_tensor(&s_dns, symm, axis_dir, (const qnumber**)qnums, &s);
	if (!block_sparse_tensor_is_consistent(&s)) {
		return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
	}

	for (int i = 0; i < 2; i++)
	{
		// load vector from disk
		struct dense_tensor t;
		const ct_long tdim[1] = { i == 0 ? dim[0] : dim[ndim - 1] };
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, 1, tdim, &t);
		// read values from disk
		char varname[1024];
		sprintf(varname, "t%i", i);
		if (read_hdf5_dense_tensor_data(file, varname, &t) < 0) {
			return "reading tensor entries from disk failed";
		}

		// multiply tensors pointwise
		struct block_sparse_tensor s_mult_t;
		block_sparse_tensor_multiply_pointwise_vector(&s, &t, i == 0 ? TENSOR_AXIS_RANGE_LEADING : TENSOR_AXIS_RANGE_TRAILING, &s_mult_t);
		if (!block_sparse_tensor_is_consistent(&s_mult_t)) {
			return "internal consistency check of the block-sparse tensor after pointwise multiplication by a vector failed";
		}

		// reference tensors for checking
		struct dense_tensor s_mult_t_ref;
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, ndim, dim, &s_mult_t_ref);
		// read values from disk
		sprintf(varname, "s_mult_t%i", i);
		if (read_hdf5_dense_tensor_data(file, varname, &s_mult_t_ref) < 0) {
			return "reading tensor entries from disk failed";
		}

		// compare
		if (!dense_block_sparse_tensor_allclose(&s_mult_t_ref, &s_mult_t, 1e-13)) {
			return "pointwise product of tensors does not match reference";
		}

		delete_dense_tensor(&s_mult_t_ref);
		delete_block_sparse_tensor(&s_mult_t);
		delete_dense_tensor(&t);
	}

	delete_block_sparse_tensor(&s);
	for (int i = 0; i < ndim; i++)
	{
		ct_free(qnums[i]);
	}
	ct_free(qnums);
	ct_free(axis_dir);
	delete_dense_tensor(&s_dns);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_multiply_axes()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_multiply_axes.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_multiply_axes failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	struct block_sparse_tensor s;
	{
		// read dense tensor from disk
		struct dense_tensor s_dns;
		const ct_long s_dim[6] = { 7, 4, 2, 11, 1, 5 };
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 6, s_dim, &s_dns);
		if (read_hdf5_dense_tensor_data(file, "s", &s_dns) < 0) {
			return "reading tensor entries from disk failed";
		}

		enum tensor_axis_direction* s_axis_dir = ct_malloc(s_dns.ndim * sizeof(enum tensor_axis_direction));
		if (read_hdf5_attribute(file, "s_axis_dir", H5T_NATIVE_INT, s_axis_dir) < 0) {
			return "reading axis directions from disk failed";
		}

		qnumber** s_qnums = ct_malloc(s_dns.ndim * sizeof(qnumber*));
		for (int i = 0; i < s_dns.ndim; i++)
		{
			s_qnums[i] = ct_malloc(s_dns.dim[i] * sizeof(qnumber));
			char varname[1024];
			sprintf(varname, "s_qnums%i", i);
			if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, s_qnums[i]) < 0) {
				return "reading quantum numbers from disk failed";
			}
		}

		// convert dense to block-sparse tensor
		dense_to_block_sparse_tensor(&s_dns, symm, s_axis_dir, (const qnumber**)s_qnums, &s);
		if (!block_sparse_tensor_is_consistent(&s)) {
			return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
		}

		for (int i = 0; i < s_dns.ndim; i++) {
			ct_free(s_qnums[i]);
		}
		ct_free(s_qnums);
		ct_free(s_axis_dir);
		delete_dense_tensor(&s_dns);
	}

	struct block_sparse_tensor t[2];
	for (int i = 0; i < 2; i++)
	{
		char varname[1024];

		struct dense_tensor t_dns;
		const ct_long t_dim[2][5] = { { 2, 11, 1, 6, 9 }, { 8, 3, 2, 11, 1 } };
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 5, t_dim[i], &t_dns);
		sprintf(varname, "t%i", i);
		if (read_hdf5_dense_tensor_data(file, varname, &t_dns) < 0) {
			return "reading tensor entries from disk failed";
		}

		enum tensor_axis_direction* t_axis_dir = ct_malloc(t_dns.ndim * sizeof(enum tensor_axis_direction));
		sprintf(varname, "t%i_axis_dir", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, t_axis_dir) < 0) {
			return "reading axis directions from disk failed";
		}

		qnumber** t_qnums = ct_malloc(t_dns.ndim * sizeof(qnumber*));
		for (int j = 0; j < t_dns.ndim; j++)
		{
			t_qnums[j] = ct_malloc(t_dns.dim[j] * sizeof(qnumber));
			sprintf(varname, "t%i_qnums%i", i, j);
			if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, t_qnums[j]) < 0) {
				return "reading quantum numbers from disk failed";
			}
		}

		// convert dense to block-sparse tensor
		dense_to_block_sparse_tensor(&t_dns, symm, t_axis_dir, (const qnumber**)t_qnums, &t[i]);
		if (!block_sparse_tensor_is_consistent(&t[i])) {
			return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
		}

		for (int j = 0; j < t_dns.ndim; j++) {
			ct_free(t_qnums[j]);
		}
		ct_free(t_qnums);
		ct_free(t_axis_dir);
		delete_dense_tensor(&t_dns);
	}

	const int i_ax_start = 2;
	const int ndim_mult  = 3;

	for (int i = 0; i < 2; i++)
	{
		struct block_sparse_tensor r;
		block_sparse_tensor_multiply_axes(&s, i_ax_start, &t[i], i == 0 ? TENSOR_AXIS_RANGE_LEADING : TENSOR_AXIS_RANGE_TRAILING, ndim_mult, &r);
		if (!block_sparse_tensor_is_consistent(&r)) {
			return "internal consistency check of the block-sparse tensor resulting from multiplying axes failed";
		}

		// reference tensor
		struct dense_tensor r_ref;
		const ct_long r_ref_dim[2][5] = { { 7, 4, 6, 9, 5 }, { 7, 4, 8, 3, 5 } };
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 5, r_ref_dim[i], &r_ref);
		char varname[1024];
		sprintf(varname, "r%i", i);
		if (read_hdf5_dense_tensor_data(file, varname, &r_ref) < 0) {
			return "reading tensor entries from disk failed";
		}

		// compare
		if (!dense_block_sparse_tensor_allclose(&r_ref, &r, 1e-13)) {
			return "multiplication along axes for block-sparse tensors does not match reference";
		}

		delete_dense_tensor(&r_ref);
		delete_block_sparse_tensor(&r);
	}

	// clean up
	delete_block_sparse_tensor(&t[1]);
	delete_block_sparse_tensor(&t[0]);
	delete_block_sparse_tensor(&s);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_concatenate()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_concatenate.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_concatenate failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int num_tensors = 5;

	struct block_sparse_tensor tlist[5];
	const ct_long dims[5][4] = {
		{ 13, 17, 11, 7 },
		{ 13,  4, 11, 7 },
		{ 13, 12, 11, 7 },
		{ 13,  3, 11, 7 },
		{ 13, 19, 11, 7 },
	};
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;
	enum tensor_axis_direction axis_dir[4];
	if (read_hdf5_attribute(file, "axis_dir", H5T_NATIVE_INT, axis_dir) < 0) {
		return "reading axis directions from disk failed";
	}
	for (int j = 0; j < num_tensors; j++)
	{
		// read dense tensor from disk
		struct dense_tensor t_dns;
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, 4, dims[j], &t_dns);
		char varname[1024];
		sprintf(varname, "t%i", j);
		if (read_hdf5_dense_tensor_data(file, varname, &t_dns) < 0) {
			return "reading tensor entries from disk failed";
		}

		qnumber** t_qnums = ct_malloc(t_dns.ndim * sizeof(qnumber*));
		for (int i = 0; i < t_dns.ndim; i++)
		{
			t_qnums[i] = ct_malloc(t_dns.dim[i] * sizeof(qnumber));
			sprintf(varname, "t%i_qnums%i", j, i);
			if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, t_qnums[i]) < 0) {
				return "reading quantum numbers from disk failed";
			}
		}

		// convert dense to block-sparse tensor
		dense_to_block_sparse_tensor(&t_dns, symm, axis_dir, (const qnumber**)t_qnums, &tlist[j]);
		if (!block_sparse_tensor_is_consistent(&tlist[j])) {
			return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
		}

		for (int i = 0; i < t_dns.ndim; i++) {
			ct_free(t_qnums[i]);
		}
		ct_free(t_qnums);
		delete_dense_tensor(&t_dns);
	}

	struct block_sparse_tensor r;
	const int i_ax = 1;
	block_sparse_tensor_concatenate(tlist, num_tensors, i_ax, &r);
	if (!block_sparse_tensor_is_consistent(&r)) {
		return "internal consistency check of the concatenated block-sparse tensor failed";
	}

	// load reference values from disk
	struct dense_tensor r_ref;
	const ct_long refdim[4] = { 13, 55, 11, 7 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, 4, refdim, &r_ref);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "r", &r_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	// compare
	if (!dense_block_sparse_tensor_allclose(&r_ref, &r, 0.)) {
		return "concatenated block-sparse tensor does not match reference";
	}

	delete_dense_tensor(&r_ref);
	delete_block_sparse_tensor(&r);
	for (int j = 0; j < num_tensors; j++) {
		delete_block_sparse_tensor(&tlist[j]);
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_block_diag()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_block_diag.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_block_diag failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int num_tensors = 6;

	struct block_sparse_tensor tlist[6];
	const ct_long dims[6][5] = {
		{ 4,  2,  5,  7,  1 },
		{ 4, 11,  5,  4,  3 },
		{ 4,  3,  5, 10,  5 },
		{ 4,  1,  5,  3,  8 },
		{ 4,  4,  5,  1,  4 },
		{ 4,  5,  5,  2,  7 },
	};
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;
	enum tensor_axis_direction axis_dir[5];
	if (read_hdf5_attribute(file, "axis_dir", H5T_NATIVE_INT, axis_dir) < 0) {
		return "reading axis directions from disk failed";
	}
	for (int j = 0; j < num_tensors; j++)
	{
		// read dense tensor from disk
		struct dense_tensor t_dns;
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, 5, dims[j], &t_dns);
		char varname[1024];
		sprintf(varname, "t%i", j);
		if (read_hdf5_dense_tensor_data(file, varname, &t_dns) < 0) {
			return "reading tensor entries from disk failed";
		}

		qnumber** t_qnums = ct_malloc(t_dns.ndim * sizeof(qnumber*));
		for (int i = 0; i < t_dns.ndim; i++)
		{
			t_qnums[i] = ct_malloc(t_dns.dim[i] * sizeof(qnumber));
			sprintf(varname, "t%i_qnums%i", j, i);
			if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, t_qnums[i]) < 0) {
				return "reading quantum numbers from disk failed";
			}
		}

		// convert dense to block-sparse tensor
		dense_to_block_sparse_tensor(&t_dns, symm, axis_dir, (const qnumber**)t_qnums, &tlist[j]);
		if (!block_sparse_tensor_is_consistent(&tlist[j])) {
			return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
		}

		for (int i = 0; i < t_dns.ndim; i++) {
			ct_free(t_qnums[i]);
		}
		ct_free(t_qnums);
		delete_dense_tensor(&t_dns);
	}

	struct block_sparse_tensor r;
	const int i_ax[3] = { 1, 3, 4 };
	block_sparse_tensor_block_diag(tlist, num_tensors, i_ax, 3, &r);
	if (!block_sparse_tensor_is_consistent(&r)) {
		return "internal consistency check of the block-diagonal block-sparse tensor failed";
	}

	// load reference values from disk
	struct dense_tensor r_ref;
	const ct_long refdim[5] = { 4, 26, 5, 27, 28 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, 5, refdim, &r_ref);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "r", &r_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	// compare
	if (!dense_block_sparse_tensor_allclose(&r_ref, &r, 0.)) {
		return "concatenated block-sparse tensor does not match reference";
	}

	delete_dense_tensor(&r_ref);
	delete_block_sparse_tensor(&r);
	for (int j = 0; j < num_tensors; j++) {
		delete_block_sparse_tensor(&tlist[j]);
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_dot()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_dot.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_dot failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int ndim = 8;       // overall number of involved dimensions
	const int ndim_mult = 3;  // number of to-be contracted dimensions
	const ct_long dims[8] = { 4, 11, 5, 7, 6, 13, 3, 5 };

	// read dense tensors from disk
	struct dense_tensor s_dns;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 5, dims, &s_dns);
	if (read_hdf5_dense_tensor_data(file, "s", &s_dns) < 0) {
		return "reading tensor entries from disk failed";
	}
	struct dense_tensor t_dns;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 6, dims + 2, &t_dns);
	if (read_hdf5_dense_tensor_data(file, "t", &t_dns) < 0) {
		return "reading tensor entries from disk failed";
	}
	struct dense_tensor r_ref;
	const ct_long rdim_ref[5] = { 4, 11, 13, 3, 5 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 5, rdim_ref, &r_ref);
	if (read_hdf5_dense_tensor_data(file, "r", &r_ref) < 0) {
		return "reading tensor entries from disk failed";
	}
	assert(s_dns.ndim + t_dns.ndim - ndim_mult == ndim);

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	enum tensor_axis_direction* axis_dir = ct_malloc(ndim * sizeof(enum tensor_axis_direction));
	if (read_hdf5_attribute(file, "axis_dir", H5T_NATIVE_INT, axis_dir) < 0) {
		return "reading axis directions from disk failed";
	}

	qnumber** qnums = ct_malloc(ndim * sizeof(qnumber*));
	for (int i = 0; i < ndim; i++)
	{
		qnums[i] = ct_malloc(dims[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qnums%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qnums[i]) < 0) {
			return "reading quantum numbers from disk failed";
		}
	}

	// convert dense to block-sparse tensors
	struct block_sparse_tensor s;
	dense_to_block_sparse_tensor(&s_dns, symm, axis_dir, (const qnumber**)qnums, &s);
	if (!block_sparse_tensor_is_consistent(&s)) {
		return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
	}
	// the axis directions of the to-be contracted axes are reversed for the 't' tensor
	enum tensor_axis_direction* axis_dir_t = ct_malloc(t_dns.ndim * sizeof(enum tensor_axis_direction));
	for (int i = 0; i < t_dns.ndim; i++) {
		axis_dir_t[i] = (i < ndim_mult ? -1 : 1) * axis_dir[s_dns.ndim - ndim_mult + i];
	}
	struct block_sparse_tensor t;
	dense_to_block_sparse_tensor(&t_dns, symm, axis_dir_t, (const qnumber**)(qnums + (s_dns.ndim - ndim_mult)), &t);
	if (!block_sparse_tensor_is_consistent(&t)) {
		return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
	}
	ct_free(axis_dir_t);

	for (enum tensor_axis_range axrange_s = 0; axrange_s < TENSOR_AXIS_RANGE_NUM; axrange_s++)
	{
		struct block_sparse_tensor sp;
		if (axrange_s == TENSOR_AXIS_RANGE_TRAILING) {
			copy_block_sparse_tensor(&s, &sp);
		}
		else {
			const int perm[5] = { 2, 3, 4, 0, 1 };
			block_sparse_tensor_transpose(perm, &s, &sp);
		}

		for (enum tensor_axis_range axrange_t = 0; axrange_t < TENSOR_AXIS_RANGE_NUM; axrange_t++)
		{
			struct block_sparse_tensor tp;
			if (axrange_t == TENSOR_AXIS_RANGE_LEADING) {
				copy_block_sparse_tensor(&t, &tp);
			}
			else {
				const int perm[6] = { 3, 4, 5, 0, 1, 2 };
				block_sparse_tensor_transpose(perm, &t, &tp);
			}

			// block-sparse tensor multiplication
			struct block_sparse_tensor r;
			block_sparse_tensor_dot(&sp, axrange_s, &tp, axrange_t, ndim_mult, &r);
			if (!block_sparse_tensor_is_consistent(&r)) {
				return "internal consistency check of the block-sparse tensor resulting from the tensor dot product failed";
			}

			// compare
			if (!dense_block_sparse_tensor_allclose(&r_ref, &r, 1e-13)) {
				return "dot product of block-sparse tensors does not match reference";
			}

			delete_block_sparse_tensor(&r);

			delete_block_sparse_tensor(&tp);
		}

		delete_block_sparse_tensor(&sp);
	}

	// clean up
	delete_block_sparse_tensor(&s);
	delete_block_sparse_tensor(&t);
	for (int i = 0; i < ndim; i++)
	{
		ct_free(qnums[i]);
	}
	ct_free(qnums);
	ct_free(axis_dir);
	delete_dense_tensor(&r_ref);
	delete_dense_tensor(&s_dns);
	delete_dense_tensor(&t_dns);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_qr()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_qr.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_qr failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// generic version and dummy special case
	for (int c = 0; c < 2; c++)
	{
		// read dense tensor from disk
		struct dense_tensor a_dns;
		const ct_long dim[2] = { 173, 105 };
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 2, dim, &a_dns);
		char varname[1024];
		sprintf(varname, "a%i", c);
		if (read_hdf5_dense_tensor_data(file, varname, &a_dns) < 0) {
			return "reading tensor entries from disk failed";
		}

		// symmetry
		const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

		enum tensor_axis_direction axis_dir[2];
		sprintf(varname, "axis_dir%i", c);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, axis_dir) < 0) {
			return "reading axis directions from disk failed";
		}

		qnumber* qnums[2];
		for (int i = 0; i < 2; i++)
		{
			qnums[i] = ct_malloc(dim[i] * sizeof(qnumber));
			char varname[1024];
			sprintf(varname, "qnums%i%i", c, i);
			if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qnums[i]) < 0) {
				return "reading quantum numbers from disk failed";
			}
		}

		// convert dense to block-sparse tensor
		struct block_sparse_tensor a;
		dense_to_block_sparse_tensor(&a_dns, symm, axis_dir, (const qnumber**)qnums, &a);
		if (!block_sparse_tensor_is_consistent(&a)) {
			return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
		}

		// decomposition modes
		for (int mode = 0; mode < QR_NUM_MODES; mode++)
		{
			// perform QR decomposition
			struct block_sparse_tensor q, r;
			block_sparse_tensor_qr(&a, mode, &q, &r);
			if (!block_sparse_tensor_is_consistent(&q) || !block_sparse_tensor_is_consistent(&r)) {
				return "internal consistency check of the block-sparse QR decomposition factors failed";
			}

			// matrix product 'q r' must be equal to 'a'
			struct block_sparse_tensor qr;
			block_sparse_tensor_dot(&q, TENSOR_AXIS_RANGE_TRAILING, &r, TENSOR_AXIS_RANGE_LEADING, 1, &qr);
			if (!block_sparse_tensor_allclose(&qr, &a, 1e-13)) {
				return "matrix product Q R is not equal to original A matrix";
			}
			delete_block_sparse_tensor(&qr);

			// 'q' must be an isometry
			if (!block_sparse_tensor_is_isometry(&q, 1e-13, false)) {
				return "Q matrix is not an isometry";
			}

			// 'r' only upper triangular after sorting second axis by quantum numbers

			delete_block_sparse_tensor(&r);
			delete_block_sparse_tensor(&q);
		}

		// clean up
		delete_block_sparse_tensor(&a);
		for (int i = 0; i < 2; i++) {
			ct_free(qnums[i]);
		}
		delete_dense_tensor(&a_dns);
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_rq()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_rq.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_rq failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// generic version and dummy special case
	for (int c = 0; c < 2; c++)
	{
		// read dense tensor from disk
		struct dense_tensor a_dns;
		const ct_long dim[2] = { 163, 115 };
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 2, dim, &a_dns);
		char varname[1024];
		sprintf(varname, "a%i", c);
		if (read_hdf5_dense_tensor_data(file, varname, &a_dns) < 0) {
			return "reading tensor entries from disk failed";
		}

		// symmetry
		const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

		enum tensor_axis_direction axis_dir[2];
		sprintf(varname, "axis_dir%i", c);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, axis_dir) < 0) {
			return "reading axis directions from disk failed";
		}

		qnumber* qnums[2];
		for (int i = 0; i < 2; i++)
		{
			qnums[i] = ct_malloc(dim[i] * sizeof(qnumber));
			char varname[1024];
			sprintf(varname, "qnums%i%i", c, i);
			if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qnums[i]) < 0) {
				return "reading quantum numbers from disk failed";
			}
		}

		// convert dense to block-sparse tensor
		struct block_sparse_tensor a;
		dense_to_block_sparse_tensor(&a_dns, symm, axis_dir, (const qnumber**)qnums, &a);
		if (!block_sparse_tensor_is_consistent(&a)) {
			return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
		}

		// decomposition modes
		for (int mode = 0; mode < QR_NUM_MODES; mode++)
		{
			// perform RQ decomposition
			struct block_sparse_tensor r, q;
			block_sparse_tensor_rq(&a, mode, &r, &q);
			if (!block_sparse_tensor_is_consistent(&r) || !block_sparse_tensor_is_consistent(&q)) {
				return "internal consistency check of the block-sparse RQ decomposition factors failed";
			}

			// matrix product 'r q' must be equal to 'a'
			struct block_sparse_tensor rq;
			block_sparse_tensor_dot(&r, TENSOR_AXIS_RANGE_TRAILING, &q, TENSOR_AXIS_RANGE_LEADING, 1, &rq);
			if (!block_sparse_tensor_allclose(&rq, &a, 1e-13)) {
				return "matrix product R Q is not equal to original A matrix";
			}
			delete_block_sparse_tensor(&rq);

			// 'q' must be an isometry
			if (!block_sparse_tensor_is_isometry(&q, 1e-13, true)) {
				return "Q matrix is not an isometry";
			}

			// 'r' only upper triangular after sorting first axis by quantum numbers

			delete_block_sparse_tensor(&r);
			delete_block_sparse_tensor(&q);
		}

		// clean up
		delete_block_sparse_tensor(&a);
		for (int i = 0; i < 2; i++) {
			ct_free(qnums[i]);
		}
		delete_dense_tensor(&a_dns);
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_svd()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_svd.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_svd failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// generic version and dummy special case
	for (int c = 0; c < 2; c++)
	{
		// read dense tensor from disk
		struct dense_tensor a_dns;
		const ct_long dim[2] = { 167, 98 };
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 2, dim, &a_dns);
		char varname[1024];
		sprintf(varname, "a%i", c);
		if (read_hdf5_dense_tensor_data(file, varname, &a_dns) < 0) {
			return "reading tensor entries from disk failed";
		}

		// symmetry
		const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

		enum tensor_axis_direction axis_dir[2];
		sprintf(varname, "axis_dir%i", c);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, axis_dir) < 0) {
			return "reading axis directions from disk failed";
		}

		qnumber* qnums[2];
		for (int i = 0; i < 2; i++)
		{
			qnums[i] = ct_malloc(dim[i] * sizeof(qnumber));
			char varname[1024];
			sprintf(varname, "qnums%i%i", c, i);
			if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qnums[i]) < 0) {
				return "reading quantum numbers from disk failed";
			}
		}

		// convert dense to block-sparse tensor
		struct block_sparse_tensor a;
		dense_to_block_sparse_tensor(&a_dns, symm, axis_dir, (const qnumber**)qnums, &a);
		if (!block_sparse_tensor_is_consistent(&a)) {
			return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
		}

		// perform SVD
		struct block_sparse_tensor u, vh;
		struct dense_tensor s;
		block_sparse_tensor_svd(&a, &u, &s, &vh);
		if (!block_sparse_tensor_is_consistent(&u) || !block_sparse_tensor_is_consistent(&vh)) {
			return "internal consistency check of the block-sparse SVD factors failed";
		}

		if (s.dtype != CT_DOUBLE_REAL) {
			return "expecting double data type for singular values";
		}

		// matrix product 'u s vh' must be equal to 'a'
		struct block_sparse_tensor us;
		block_sparse_tensor_multiply_pointwise_vector(&u, &s, TENSOR_AXIS_RANGE_TRAILING, &us);
		struct block_sparse_tensor usvh;
		block_sparse_tensor_dot(&us, TENSOR_AXIS_RANGE_TRAILING, &vh, TENSOR_AXIS_RANGE_LEADING, 1, &usvh);
		delete_block_sparse_tensor(&us);
		if (!block_sparse_tensor_allclose(&usvh, &a, 1e-13)) {
			return "matrix product U S V^dag is not equal to original A matrix";
		}
		delete_block_sparse_tensor(&usvh);

		// 'u' must be an isometry
		if (!block_sparse_tensor_is_isometry(&u, 1e-13, false)) {
			return "U matrix is not an isometry";
		}

		if (c == 0)
		{
			// 'vh' must be an isometry
			if (!block_sparse_tensor_is_isometry(&vh, 1e-13, true)) {
				return "V matrix is not an isometry";
			}
		}
		else
		{
			// 'v' can only be the zero matrix for c == 1 due to quantum number incompatibility
			if (block_sparse_tensor_norm2(&vh) != 0) {
				return "V matrix must be zero for incompatible quantum numbers";
			}
		}

		// clean up
		delete_block_sparse_tensor(&vh);
		delete_dense_tensor(&s);
		delete_block_sparse_tensor(&u);
		delete_block_sparse_tensor(&a);
		for (int i = 0; i < 2; i++) {
			ct_free(qnums[i]);
		}
		delete_dense_tensor(&a_dns);
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_augment_identity_blocks()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_augment_identity_blocks.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_augment_identity_blocks failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int ndim = 2;
	const ct_long dims[2] = { 37, 21 };

	// read dense tensor from disk
	struct dense_tensor t_dns;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_REAL, ndim, dims, &t_dns);
	if (read_hdf5_dense_tensor_data(file, "t", &t_dns) < 0) {
		return "reading tensor entries from disk failed";
	}

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	enum tensor_axis_direction* axis_dir = ct_malloc(ndim * sizeof(enum tensor_axis_direction));
	if (read_hdf5_attribute(file, "axis_dir", H5T_NATIVE_INT, axis_dir) < 0) {
		return "reading axis directions from disk failed";
	}

	qnumber** qnums = ct_malloc(ndim * sizeof(qnumber*));
	for (int i = 0; i < ndim; i++)
	{
		qnums[i] = ct_malloc(dims[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qnums%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qnums[i]) < 0) {
			return "reading quantum numbers from disk failed";
		}
	}

	// convert dense to block-sparse tensor
	struct block_sparse_tensor t;
	dense_to_block_sparse_tensor(&t_dns, symm, axis_dir, (const qnumber**)qnums, &t);
	if (!block_sparse_tensor_is_consistent(&t)) {
		return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
	}

	for (int i = 0; i < ndim; i++)
	{
		struct block_sparse_tensor t_ext;
		block_sparse_tensor_augment_identity_blocks(&t, i == 0 ? false : true, &t_ext);
		if (!block_sparse_tensor_is_consistent(&t_ext)) {
			return "internal consistency check of the block-sparse tensor augmented by identity blocks failed";
		}

		// reference tensor
		struct dense_tensor t_ext_ref;
		{
			// read dense tensor from disk
			char varname[1024];
			sprintf(varname, "t_ext%i", i);
			hsize_t dim_file[2];
			if (get_hdf5_dataset_dims(file, varname, dim_file) < 0) {
				return "obtaining dimensions of reference tensor failed";
			}
			const ct_long dim_ref[2] = { dim_file[0], dim_file[1] };
			allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_REAL, ndim, dim_ref, &t_ext_ref);
			if (read_hdf5_dense_tensor_data(file, varname, &t_ext_ref) < 0) {
				return "reading tensor entries from disk failed";
			}
		}

		// compare
		if (!dense_block_sparse_tensor_allclose(&t_ext_ref, &t_ext, 0.)) {
			return "block-sparse tensor with augmented identity blocks does not match reference";
		}

		delete_dense_tensor(&t_ext_ref);
		delete_block_sparse_tensor(&t_ext);
	}

	// clean up
	for (int i = 0; i < ndim; i++)
	{
		ct_free(qnums[i]);
	}
	ct_free(qnums);
	ct_free(axis_dir);
	delete_block_sparse_tensor(&t);
	delete_dense_tensor(&t_dns);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_block_sparse_tensor_get_entry()
{
	hid_t file = H5Fopen("../test/tensor/data/test_block_sparse_tensor_get_entry.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_block_sparse_tensor_get_entry failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int ndim = 4;
	const ct_long dims[4] = { 7, 6, 13, 4 };

	// read dense tensor from disk
	struct dense_tensor t_dns;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, 4, dims, &t_dns);
	if (read_hdf5_dense_tensor_data(file, "t", &t_dns) < 0) {
		return "reading tensor entries from disk failed";
	}

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	enum tensor_axis_direction* axis_dir = ct_malloc(ndim * sizeof(enum tensor_axis_direction));
	if (read_hdf5_attribute(file, "axis_dir", H5T_NATIVE_INT, axis_dir) < 0) {
		return "reading axis directions from disk failed";
	}

	qnumber** qnums = ct_malloc(ndim * sizeof(qnumber*));
	for (int i = 0; i < ndim; i++)
	{
		qnums[i] = ct_malloc(dims[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qnums%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qnums[i]) < 0) {
			return "reading quantum numbers from disk failed";
		}
	}

	// convert dense to block-sparse tensor
	struct block_sparse_tensor t;
	dense_to_block_sparse_tensor(&t_dns, symm, axis_dir, (const qnumber**)qnums, &t);
	if (!block_sparse_tensor_is_consistent(&t)) {
		return "internal consistency check of the block-sparse tensor converted from a dense tensor failed";
	}

	// entry accessor
	struct block_sparse_tensor_entry_accessor acc;
	create_block_sparse_tensor_entry_accessor(&t, &acc);

	// reconstruct dense tensor entry-by-entry
	struct dense_tensor t_reconstr;
	allocate_zero_dense_tensor(CT_GPU_CTX_ARG(ctx) t.dtype, t.ndim, t.dim_logical, &t_reconstr);
	ct_long* index = ct_calloc(t.ndim, sizeof(ct_long));
	const ct_long nelem = dense_tensor_num_elements(&t_reconstr);
	#ifndef CT_ENABLE_GPU
	float* tdata = t_reconstr.data;
	#else
	// reconstruct in host memory, and upload afterwards
	float* tdata = ct_calloc(nelem, sizeof(float));
	#endif
	for (ct_long k = 0; k < nelem; k++, next_tensor_index(t_reconstr.ndim, t_reconstr.dim, index))
	{
		float* pentry = block_sparse_tensor_get_entry(&acc, index);
		if (pentry != NULL) {
			tdata[tensor_index_to_offset(t_reconstr.ndim, t_reconstr.dim, index)] = (*pentry);
		}
	}
	ct_free(index);
	#ifdef CT_ENABLE_GPU
	dense_tensor_copy_from_host(tdata, &t_reconstr);
	ct_free(tdata);
	#endif

	// compare
	if (!dense_tensor_allclose(&t_reconstr, &t_dns, 0.)) {
		return "reconstructing a tensor entry-by-entry from a block-sparse tensor does not match original tensor";
	}

	// clean up
	delete_dense_tensor(&t_reconstr);
	delete_block_sparse_tensor_entry_accessor(&acc);
	delete_block_sparse_tensor(&t);
	for (int i = 0; i < ndim; i++) {
		ct_free(qnums[i]);
	}
	ct_free(qnums);
	ct_free(axis_dir);
	delete_dense_tensor(&t_dns);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}
