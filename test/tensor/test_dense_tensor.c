#include <math.h>
#include <complex.h>
#include <string.h>
#include "dense_tensor.h"
#include "aligned_memory.h"
#include "hdf5_util.h"


#define ARRLEN(a) (sizeof(a) / sizeof(a[0]))


//________________________________________________________________________________________________________________________
///
/// \brief Read the entries of the (already allocated) dense tensor 't' from the HDF5 dataset 'name',
/// interpreting them according to the numeric data type of 't'. If GPU support is enabled,
/// the entries are read into a temporary host buffer and then uploaded to GPU memory.
///
static herr_t read_hdf5_dense_tensor_data(const hid_t file, const char* name, struct dense_tensor* t)
{
	const ct_long nelem = dense_tensor_num_elements(t);

	// verify that the dataset has the expected number of entries (otherwise the buffer would overflow)
	int ndims;
	if (get_hdf5_dataset_ndims(file, name, &ndims) < 0) {
		return -1;
	}
	hsize_t* dims = ct_malloc((ndims > 0 ? ndims : 1) * sizeof(hsize_t));
	if (get_hdf5_dataset_dims(file, name, dims) < 0) {
		ct_free(dims);
		return -1;
	}
	ct_long nelem_file = 1;
	for (int i = 0; i < ndims; i++) {
		nelem_file *= (ct_long)dims[i];
	}
	ct_free(dims);
	if (nelem_file != nelem) {
		return -1;
	}

	// HDF5 memory data type corresponding to the numeric data type of the tensor
	const hid_t mem_type = numeric_to_hdf5_dtype(t->dtype, false);
	if (mem_type < 0) {
		return -1;
	}

	#ifndef CT_ENABLE_GPU
	herr_t status = read_hdf5_dataset(file, name, mem_type, t->data);
	#else
	const ct_long num_bytes = nelem * sizeof_numeric_type(t->dtype);
	void* host_data = ct_malloc(num_bytes);
	herr_t status = read_hdf5_dataset(file, name, mem_type, host_data);
	if (status >= 0 && mojo_gpu_tensor_upload(t->ctx, t->data, num_bytes, host_data) != 0) {
		status = -1;
	}
	ct_free(host_data);
	#endif

	// complex memory data types are constructed on the fly and must be closed (the real ones are predefined)
	if (t->dtype == CT_SINGLE_COMPLEX || t->dtype == CT_DOUBLE_COMPLEX) {
		H5Tclose(mem_type);
	}

	return status;
}


#ifdef CT_ENABLE_GPU

//________________________________________________________________________________________________________________________
///
/// \brief Download the entries of the dense tensor 't' from GPU memory into a newly allocated host memory buffer.
/// Returns NULL on failure.
///
static void* dense_tensor_copy_data_to_host(const struct dense_tensor* t)
{
	const ct_long num_bytes = dense_tensor_num_elements(t) * sizeof_numeric_type(t->dtype);
	void* host_data = ct_malloc(num_bytes);
	if (mojo_gpu_tensor_download(t->ctx, t->data, num_bytes, host_data) != 0) {
		ct_free(host_data);
		return NULL;
	}
	return host_data;
}

#endif


char* test_tensor_index_to_offset()
{
	const int ndim = 5;
	const ct_long dim[5] = { 7, 1, 6, 2, 11 };

	const ct_long n = integer_product(dim, ndim);
	ct_long index_iter[5] = { 0 };
	for (ct_long k = 0; k < n; k++, next_tensor_index(ndim, dim, index_iter))
	{
		ct_long index_comp[5];
		offset_to_tensor_index(ndim, dim, k, index_comp);

		for (int i = 0; i < ndim; i++) {
			if (index_comp[i] != index_iter[i]) {
				return "inconsistent tensor index computation";
			}
		}
	}

	return 0;
}


char* test_dense_tensor_trace()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_trace.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_trace failed";
	}

	const hid_t hdf5_dcomplex_id = construct_hdf5_double_complex_dtype(false);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	struct dense_tensor t;
	const ct_long tdim[3] = { 5, 5, 5 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 3, tdim, &t);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t", &t) < 0) {
		return "reading tensor entries from disk failed";
	}

	dcomplex tr;
	dense_tensor_trace(&t, &tr);

	// reference value for checking
	dcomplex tr_ref;
	if (read_hdf5_dataset(file, "tr", hdf5_dcomplex_id, &tr_ref) < 0) {
		return "reading trace value from disk failed";
	}

	// compare
	if (cabs(tr - tr_ref) > 1e-13) {
		return "tensor trace does not match reference";
	}

	// clean up
	delete_dense_tensor(&t);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Tclose(hdf5_dcomplex_id);
	H5Fclose(file);

	return 0;
}


char* test_dense_tensor_cyclic_partial_trace()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_cyclic_partial_trace.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_cyclic_partial_trace failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int ndim = 7;
	const int ndim_trace = 2;

	struct dense_tensor t;
	const ct_long tdim[7] = { 5, 2, 3, 4, 1, 5, 2 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, ndim, tdim, &t);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t", &t) < 0) {
		return "reading tensor entries from disk failed";
	}

	struct dense_tensor t_tr;
	dense_tensor_cyclic_partial_trace(&t, ndim_trace, &t_tr);

	// reference tensor
	struct dense_tensor t_tr_ref;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, ndim - 2*ndim_trace, tdim + ndim_trace, &t_tr_ref);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t_tr", &t_tr_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	// compare
	if (!dense_tensor_allclose(&t_tr, &t_tr_ref, 5e-6)) {
		return "cyclic partial trace tensor does not match reference";
	}

	// clean up
	delete_dense_tensor(&t_tr_ref);
	delete_dense_tensor(&t_tr);
	delete_dense_tensor(&t);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_dense_tensor_transpose()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_transpose.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_transpose failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int ndim = 10;

	// create tensor 't'
	struct dense_tensor t;
	const ct_long dim[10] = { 1, 4, 5, 1, 1, 2, 1, 3, 1, 7 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, ndim, dim,  &t);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t", &t) < 0) {
		return "reading tensor entries from disk failed";
	}

	// generalized transposition
	const int perm[10] = { 4, 8, 2, 6, 0, 9, 5, 7, 3, 1 };
	struct dense_tensor t_tp;
	dense_tensor_transpose(perm, &t, &t_tp);

	// reference tensor
	const ct_long refdim[10] = { 1, 1, 5, 1, 1, 7, 2, 3, 1, 4 };
	struct dense_tensor t_tp_ref;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, ndim, refdim, &t_tp_ref);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t_tp", &t_tp_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	// compare
	if (!dense_tensor_allclose(&t_tp, &t_tp_ref, 0.)) {
		return "transposed tensor does not match reference";
	}

	// clean up
	delete_dense_tensor(&t_tp_ref);
	delete_dense_tensor(&t_tp);
	delete_dense_tensor(&t);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_dense_tensor_conjugate_transpose()
{
	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	struct rng_state rng_state;
	seed_rng_state(23, &rng_state);

	// test cases: general dimensions, all dimensions equal to 1, and a scalar (degree 0)
	const int ndims[3] = { 6, 3, 0 };
	const ct_long dims[3][6] = {
		{ 3, 1, 4, 5, 2, 6 },
		{ 1, 1, 1 },
		{ 0 },
	};
	const int perms[3][6] = {
		{ 4, 0, 5, 2, 1, 3 },
		{ 2, 0, 1 },
		{ 0 },
	};

	for (int c = 0; c < 3; c++)
	{
		// data types
		for (int idtype = 0; idtype < CT_NUM_NUMERIC_TYPES; idtype++)
		{
			// construct a random tensor 't'
			struct dense_tensor t;
			allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) idtype, ndims[c], dims[c], &t);
			dense_tensor_fill_random_normal(numeric_one(t.dtype), numeric_zero(t.dtype), &rng_state, &t);

			// fused conjugate transposition
			struct dense_tensor r;
			dense_tensor_conjugate_transpose(perms[c], &t, &r);

			// reference calculation: transposition followed by conjugation
			struct dense_tensor r_ref;
			dense_tensor_transpose(perms[c], &t, &r_ref);
			conjugate_dense_tensor(&r_ref);

			// compare
			if (!dense_tensor_allclose(&r, &r_ref, 0.)) {
				return "conjugate transposed tensor does not match reference";
			}

			delete_dense_tensor(&r_ref);
			delete_dense_tensor(&r);
			delete_dense_tensor(&t);
		}
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	return 0;
}


char* test_dense_tensor_slice()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_slice.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_slice failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// create tensor 't'
	struct dense_tensor t;
	const ct_long dim[5] = { 2, 7, 3, 5, 4 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, 5, dim, &t);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t", &t) < 0) {
		return "reading tensor entries from disk failed";
	}
	// read indices from disk
	const ct_long nind = 10;
	ct_long *ind = ct_malloc(nind * sizeof(ct_long));
	if (read_hdf5_attribute(file, "ind", H5T_NATIVE_LONG, ind) < 0) {
		return "reading slice indices from disk failed";
	}

	struct dense_tensor s;
	dense_tensor_slice(&t, 1, ind, nind, &s);

	// read reference tensor from disk
	struct dense_tensor s_ref;
	const ct_long dim_ref[5] = { 2, 10, 3, 5, 4 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, 5, dim_ref, &s_ref);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "s", &s_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	// compare
	if (!dense_tensor_allclose(&s, &s_ref, 0.)) {
		return "sliced tensor does not match reference";
	}

	// clean up
	delete_dense_tensor(&s_ref);
	delete_dense_tensor(&s);
	ct_free(ind);
	delete_dense_tensor(&t);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


static void dense_tensor_diagonal_matrix(const struct dense_tensor* restrict diag, struct dense_tensor* restrict t)
{
	assert(diag->ndim == 1);

	const ct_long tdim[2] = { diag->dim[0], diag->dim[0] };
	allocate_zero_dense_tensor(CT_GPU_CTX_ARG(diag->ctx) diag->dtype, 2, tdim, t);

	#ifndef CT_ENABLE_GPU

	switch (diag->dtype)
	{
		case CT_SINGLE_REAL:
		{
			const float* ddata = diag->data;
			float*       tdata = t->data;
			for (ct_long i = 0; i < diag->dim[0]; i++) {
				tdata[i * diag->dim[0] + i] = ddata[i];
			}
			break;
		}
		case CT_DOUBLE_REAL:
		{
			const double* ddata = diag->data;
			double*       tdata = t->data;
			for (ct_long i = 0; i < diag->dim[0]; i++) {
				tdata[i * diag->dim[0] + i] = ddata[i];
			}
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			const scomplex* ddata = diag->data;
			scomplex*       tdata = t->data;
			for (ct_long i = 0; i < diag->dim[0]; i++) {
				tdata[i * diag->dim[0] + i] = ddata[i];
			}
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			const dcomplex* ddata = diag->data;
			dcomplex*       tdata = t->data;
			for (ct_long i = 0; i < diag->dim[0]; i++) {
				tdata[i * diag->dim[0] + i] = ddata[i];
			}
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}

	#else

	// construct the diagonal matrix in host memory and upload it
	const ct_long n = diag->dim[0];
	const size_t dtype_size = sizeof_numeric_type(diag->dtype);
	int8_t* ddata = dense_tensor_copy_data_to_host(diag);
	assert(ddata != NULL);
	int8_t* tdata = ct_calloc(n * n, dtype_size);
	for (ct_long i = 0; i < n; i++) {
		memcpy(tdata + (i * n + i) * dtype_size, ddata + i * dtype_size, dtype_size);
	}
	mojo_gpu_tensor_upload(t->ctx, t->data, n * n * dtype_size, tdata);
	ct_free(tdata);
	ct_free(ddata);

	#endif
}


char* test_dense_tensor_slice_scale()
{
	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	struct rng_state rng_state;
	seed_rng_state(21, &rng_state);

	// data types
	for (int idtype = 0; idtype < CT_NUM_NUMERIC_TYPES; idtype++)
	{
		// construct a random tensor 't'
		struct dense_tensor t;
		const ct_long tdim[4] = { 5, 8, 7, 3 };
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) idtype, 4, tdim, &t);
		dense_tensor_fill_random_normal(numeric_one(t.dtype), numeric_zero(t.dtype), &rng_state, &t);

		const int i_ax = 2;
		const ct_long ind[] = { 5, 3, 0, 1, 0, 2, 6, 3, 3 };

		for (int st = 0; st < 2; st++)
		{
			struct dense_tensor s;
			const ct_long sdim[1] = { ARRLEN(ind) };
			allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) st == 0 ? numeric_real_type(t.dtype) : t.dtype, 1, sdim, &s);
			dense_tensor_fill_random_normal(numeric_one(s.dtype), numeric_zero(s.dtype), &rng_state, &s);

			struct dense_tensor r;
			dense_tensor_slice_scale(&t, i_ax, ind, &s, &r);

			// reference calculation
			struct dense_tensor t_slice;
			dense_tensor_slice(&t, i_ax, ind, ARRLEN(ind), &t_slice);
			// construct a diagonal matrix containing the entries in 's'
			struct dense_tensor s_diag;
			if (t.dtype == CT_SINGLE_COMPLEX && s.dtype == CT_SINGLE_REAL)
			{
				struct dense_tensor s_cplx;
				dense_tensor_cast_dtype(&s, CT_SINGLE_COMPLEX, &s_cplx);
				dense_tensor_diagonal_matrix(&s_cplx, &s_diag);
				delete_dense_tensor(&s_cplx);
			}
			else if (t.dtype == CT_DOUBLE_COMPLEX && s.dtype == CT_DOUBLE_REAL)
			{
				struct dense_tensor s_cplx;
				dense_tensor_cast_dtype(&s, CT_DOUBLE_COMPLEX, &s_cplx);
				dense_tensor_diagonal_matrix(&s_cplx, &s_diag);
				delete_dense_tensor(&s_cplx);
			}
			else
			{
				assert(t.dtype == s.dtype);
				dense_tensor_diagonal_matrix(&s, &s_diag);
			}
			struct dense_tensor r_ref;
			dense_tensor_multiply_axes(&t_slice, i_ax, &s_diag, TENSOR_AXIS_RANGE_TRAILING, 1, &r_ref);
			delete_dense_tensor(&s_diag);
			delete_dense_tensor(&t_slice);

			// compare
			if (!dense_tensor_allclose(&r, &r_ref, numeric_real_type(idtype) == CT_SINGLE_REAL ? 1e-6 : 1e-15)) {
				return "sliced and scaled tensor does not match reference";
			}

			delete_dense_tensor(&r_ref);
			delete_dense_tensor(&r);
			delete_dense_tensor(&s);
		}

		delete_dense_tensor(&t);
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	return 0;
}


char* test_dense_tensor_pad_zeros()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_pad_zeros.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_pad_zeros failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// create tensor 't'
	struct dense_tensor t;
	const ct_long tdim[4] = { 2, 5, 1, 4 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, 4, tdim,  &t);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t", &t) < 0) {
		return "reading tensor entries from disk failed";
	}

	const ct_long pad_before[4] = { 0, 3, 2, 0 };
	const ct_long pad_after[4]  = { 1, 0, 7, 0 };

	struct dense_tensor t_pad;
	dense_tensor_pad_zeros(&t, pad_before, pad_after, &t_pad);

	// reference tensor
	const ct_long refdim[4] = {
		pad_before[0] + tdim[0] + pad_after[0],
		pad_before[1] + tdim[1] + pad_after[1],
		pad_before[2] + tdim[2] + pad_after[2],
		pad_before[3] + tdim[3] + pad_after[3],
	};
	struct dense_tensor t_pad_ref;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, 4, refdim, &t_pad_ref);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t_pad", &t_pad_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	// compare
	if (!dense_tensor_allclose(&t_pad, &t_pad_ref, 0.)) {
		return "padded tensor does not match reference";
	}

	delete_dense_tensor(&t_pad_ref);
	delete_dense_tensor(&t_pad);
	delete_dense_tensor(&t);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_dense_tensor_broadcast()
{
	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	struct rng_state rng_state;
	seed_rng_state(22, &rng_state);

	// construct a random tensor 't'
	struct dense_tensor t;
	{
		const ct_long dim[2] = { 5, 13 };
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, 2, dim, &t);
		dense_tensor_fill_random_normal(numeric_one(t.dtype), numeric_zero(t.dtype), &rng_state, &t);
	}

	for (int ndim_add = 0; ndim_add <= 3; ndim_add++)
	{
		const ct_long dim_add[] = { 4, 1, 7 };
		struct dense_tensor r;
		dense_tensor_broadcast(&t, ndim_add, dim_add, &r);
		if (r.ndim != t.ndim + ndim_add) {
			return "dense tensor originating from broadcasting has incorrect degree";
		}

		// slice by selecting a single index along each of the added axes
		struct dense_tensor tmp = r;  // copy internal data pointers
		for (int i_ax = 0; i_ax < ndim_add; i_ax++)
		{
			const ct_long ind[1] = { rand_interval( tmp.dim[i_ax], &rng_state) };
			dense_tensor_slice(&tmp, i_ax, ind, 1, &r);
			delete_dense_tensor(&tmp);
			tmp = r;  // copy internal data pointers
		}

		reshape_dense_tensor(t.ndim, t.dim, &r);

		// compare
		if (!dense_tensor_allclose(&r, &t, 0.)) {
			return "dense tensor after broadcasting and slicing does not agree with original tensor";
		}

		delete_dense_tensor(&r);
	}

	delete_dense_tensor(&t);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	return 0;
}


char* test_dense_tensor_cast_dtype()
{
	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	struct rng_state rng_state;
	seed_rng_state(23, &rng_state);

	// data types
	for (int idtype = 0; idtype < CT_NUM_NUMERIC_TYPES; idtype++)
	{
		// construct a random tensor 't'
		struct dense_tensor t;
		const ct_long dim[3] = { 7, 2, 11 };
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) idtype, 3, dim, &t);
		dense_tensor_fill_random_normal(numeric_one(t.dtype), numeric_zero(t.dtype), &rng_state, &t);

		// perform a cyclic casting sequence

		// allow casting to lower precision type
		{
			struct dense_tensor r;

			struct dense_tensor tmp;
			copy_dense_tensor(&t, &tmp);
			for (int j = 0; j <= CT_NUM_NUMERIC_TYPES; j++)
			{
				const enum numeric_type target_type = (idtype + j) % CT_NUM_NUMERIC_TYPES;
				// skip if casting would delete imaginary entries
				if (is_complex_numeric_type(t.dtype) && is_real_numeric_type(target_type)) {
					continue;
				}
				dense_tensor_cast_dtype(&tmp, target_type, &r);
				if (r.dtype != target_type) {
					return "tensor originating from numeric type casting has wrong data type";
				}
				delete_dense_tensor(&tmp);
				tmp = r;  // copy internal data pointers
			}

			// compare
			if (!dense_tensor_allclose(&t, &r, 1e-6)) {
				return "tensor originating from cyclic numeric type casting sequence does not agree with original tensor";
			}

			delete_dense_tensor(&r);
		}

		// only cast if precision is retained
		{
			struct dense_tensor r;

			struct dense_tensor tmp;
			copy_dense_tensor(&t, &tmp);
			for (int j = 0; j <= CT_NUM_NUMERIC_TYPES; j++)
			{
				const enum numeric_type target_type = (idtype + j) % CT_NUM_NUMERIC_TYPES;
				// skip if casting would delete imaginary entries
				if (is_complex_numeric_type(t.dtype) && is_real_numeric_type(target_type)) {
					continue;
				}
				// skip casting to lower-precision numeric type
				if ((numeric_real_type(t.dtype) == CT_DOUBLE_REAL) && (numeric_real_type(target_type) == CT_SINGLE_REAL)) {
					continue;
				}
				dense_tensor_cast_dtype(&tmp, target_type, &r);
				if (r.dtype != target_type) {
					return "tensor originating from numeric type casting has wrong data type";
				}
				delete_dense_tensor(&tmp);
				tmp = r;  // copy internal data pointers
			}

			// compare
			if (!dense_tensor_allclose(&t, &r, 0.)) {
				return "tensor originating from cyclic numeric type casting sequence does not agree with original tensor";
			}

			delete_dense_tensor(&r);
		}

		delete_dense_tensor(&t);
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	return 0;
}


char* test_dense_tensor_multiply_pointwise()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_multiply_pointwise.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_multiply_pointwise failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// create tensor 't'
	struct dense_tensor t;
	const ct_long tdim[3] = { 2, 6, 5 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, 3, tdim,  &t);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t", &t) < 0) {
		return "reading tensor entries from disk failed";
	}

	for (int i = 0; i < 2; i++)
	{
		// create another tensor 's'
		struct dense_tensor s;
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, 2, &tdim[i], &s);
		// read values from disk
		char varname[1024];
		sprintf(varname, "s%i", i);
		if (read_hdf5_dense_tensor_data(file, varname, &s) < 0) {
			return "reading tensor entries from disk failed";
		}

		// multiply tensors pointwise
		struct dense_tensor t_mult_s;
		dense_tensor_multiply_pointwise(&t, &s, i == 0 ? TENSOR_AXIS_RANGE_LEADING : TENSOR_AXIS_RANGE_TRAILING, &t_mult_s);

		// reference tensors for checking
		const ct_long refdim[3] = { 2, 6, 5 };
		struct dense_tensor t_mult_s_ref;
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, 3, refdim, &t_mult_s_ref);
		// read values from disk
		sprintf(varname, "t_mult_s%i", i);
		if (read_hdf5_dense_tensor_data(file, varname, &t_mult_s_ref) < 0) {
			return "reading tensor entries from disk failed";
		}

		// compare
		if (!dense_tensor_allclose(&t_mult_s, &t_mult_s_ref, 1e-13)) {
			return "pointwise product of tensors does not match reference";
		}

		delete_dense_tensor(&t_mult_s_ref);
		delete_dense_tensor(&t_mult_s);
		delete_dense_tensor(&s);
	}

	delete_dense_tensor(&t);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_dense_tensor_multiply_axes()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_multiply_axes.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_multiply_axes failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// create tensor 's'
	struct dense_tensor s;
	const ct_long sdim[] = { 3, 8, 5, 1, 2, 7 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, ARRLEN(sdim), sdim, &s);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "s", &s) < 0) {
		return "reading tensor entries from disk failed";
	}

	// create tensor 't0'
	struct dense_tensor t0;
	const ct_long t0_dim[] = { 6, 4, 5, 1, 2 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, ARRLEN(t0_dim), t0_dim,  &t0);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t0", &t0) < 0) {
		return "reading tensor entries from disk failed";
	}

	const int i_ax_start = 2;
	const int ndim_mult  = 3;

	// multiply along axes
	struct dense_tensor r0;
	dense_tensor_multiply_axes(&s, i_ax_start, &t0, TENSOR_AXIS_RANGE_TRAILING, ndim_mult, &r0);

	// reference tensor
	const ct_long r0_ref_dim[] = { 3, 8, 6, 4, 7 };
	struct dense_tensor r0_ref;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, ARRLEN(r0_ref_dim), r0_ref_dim, &r0_ref);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "r0", &r0_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	// compare
	if (!dense_tensor_allclose(&r0, &r0_ref, 5e-6)) {
		return "multiplication along axes does not match reference";
	}

	// create tensor 't1'
	struct dense_tensor t1;
	const ct_long t1_dim[] = { 5, 1, 2, 9, 6 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, ARRLEN(t1_dim), t1_dim,  &t1);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t1", &t1) < 0) {
		return "reading tensor entries from disk failed";
	}

	// multiply along axis
	struct dense_tensor r1;
	dense_tensor_multiply_axes(&s, i_ax_start, &t1, TENSOR_AXIS_RANGE_LEADING, ndim_mult, &r1);

	// reference tensor
	const ct_long r1_ref_dim[] = { 3, 8, 9, 6, 7 };
	struct dense_tensor r1_ref;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, ARRLEN(r1_ref_dim), r1_ref_dim, &r1_ref);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "r1", &r1_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	// compare
	if (!dense_tensor_allclose(&r1, &r1_ref, 5e-6)) {
		return "multiplication along axes does not match reference";
	}

	// clean up
	delete_dense_tensor(&r1_ref);
	delete_dense_tensor(&r0_ref);
	delete_dense_tensor(&r1);
	delete_dense_tensor(&r0);
	delete_dense_tensor(&t1);
	delete_dense_tensor(&t0);
	delete_dense_tensor(&s);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_dense_tensor_dot()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_dot.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_dot failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const hid_t hdf5_dcomplex_id = construct_hdf5_double_complex_dtype(false);

	// scalar prefactor
	dcomplex alpha;
	// read value from disk
	if (read_hdf5_attribute(file, "alpha", hdf5_dcomplex_id, &alpha) < 0) {
		return "reading scalar factor from disk failed";
	}

	// create tensor 't'
	struct dense_tensor t;
	const ct_long tdim[5] = { 2, 11, 3, 4, 5 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 5, tdim,  &t);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t", &t) < 0) {
		return "reading tensor entries from disk failed";
	}

	// create another tensor 's'
	struct dense_tensor s;
	const ct_long sdim[4] = { 4, 5, 7, 6 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 4, sdim, &s);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "s", &s) < 0) {
		return "reading tensor entries from disk failed";
	}

	// reference tensor for checking
	const ct_long refdim[5] = { 2, 11, 3, 7, 6 };
	struct dense_tensor t_dot_s_ref;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 5, refdim, &t_dot_s_ref);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t_dot_s", &t_dot_s_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	for (enum tensor_axis_range axrange_t = 0; axrange_t < TENSOR_AXIS_RANGE_NUM; axrange_t++)
	{
		struct dense_tensor tp;
		if (axrange_t == TENSOR_AXIS_RANGE_TRAILING) {
			copy_dense_tensor(&t, &tp);
		}
		else {
			const int perm[5] = { 3, 4, 0, 1, 2 };
			dense_tensor_transpose(perm, &t, &tp);
		}

		for (enum tensor_axis_range axrange_s = 0; axrange_s < TENSOR_AXIS_RANGE_NUM; axrange_s++)
		{
			struct dense_tensor sp;
			if (axrange_s == TENSOR_AXIS_RANGE_LEADING) {
				copy_dense_tensor(&s, &sp);
			}
			else {
				const int perm[4] = { 2, 3, 0, 1 };
				dense_tensor_transpose(perm, &s, &sp);
			}

			// multiply tensors and store result in 't_dot_s'
			struct dense_tensor t_dot_s;
			dense_tensor_dot(&alpha, &tp, axrange_t, &sp, axrange_s, 2, &t_dot_s);

			// compare
			if (!dense_tensor_allclose(&t_dot_s, &t_dot_s_ref, 1e-13)) {
				return "dot product of tensors does not match reference";
			}

			delete_dense_tensor(&t_dot_s);

			delete_dense_tensor(&sp);
		}

		delete_dense_tensor(&tp);
	}

	// clean up
	delete_dense_tensor(&t_dot_s_ref);
	delete_dense_tensor(&s);
	delete_dense_tensor(&t);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Tclose(hdf5_dcomplex_id);
	H5Fclose(file);

	return 0;
}


char* test_dense_tensor_dot_update()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_dot_update.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_dot_update failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const hid_t hdf5_scomplex_id = construct_hdf5_single_complex_dtype(false);

	// scalar factors
	scomplex alpha, beta;
	// read values from disk
	if (read_hdf5_attribute(file, "alpha", hdf5_scomplex_id, &alpha) < 0) {
		return "reading scalar factor from disk failed";
	}
	if (read_hdf5_attribute(file, "beta", hdf5_scomplex_id, &beta) < 0) {
		return "reading scalar factor from disk failed";
	}

	// create tensor 't'
	struct dense_tensor t;
	const ct_long dim[5] = { 2, 11, 3, 4, 5 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, 5, dim, &t);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t", &t) < 0) {
		return "reading tensor entries from disk failed";
	}

	// create another tensor 's'
	struct dense_tensor s;
	const ct_long sdim[4] = { 4, 5, 7, 6 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, 4, sdim, &s);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "s", &s) < 0) {
		return "reading tensor entries from disk failed";
	}

	// reference tensor for checking
	const ct_long refdim[5] = { 2, 11, 3, 7, 6 };
	struct dense_tensor t_dot_s_ref;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, 5, refdim, &t_dot_s_ref);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t_dot_s_1", &t_dot_s_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	for (enum tensor_axis_range axrange_t = 0; axrange_t < TENSOR_AXIS_RANGE_NUM; axrange_t++)
	{
		struct dense_tensor tp;
		if (axrange_t == TENSOR_AXIS_RANGE_TRAILING) {
			copy_dense_tensor(&t, &tp);
		}
		else {
			const int perm[5] = { 3, 4, 0, 1, 2 };
			dense_tensor_transpose(perm, &t, &tp);
		}

		for (enum tensor_axis_range axrange_s = 0; axrange_s < TENSOR_AXIS_RANGE_NUM; axrange_s++)
		{
			struct dense_tensor sp;
			if (axrange_s == TENSOR_AXIS_RANGE_LEADING) {
				copy_dense_tensor(&s, &sp);
			}
			else {
				const int perm[4] = { 2, 3, 0, 1 };
				dense_tensor_transpose(perm, &s, &sp);
			}

			// multiply tensors and update 't_dot_s' with result
			struct dense_tensor t_dot_s;
			const ct_long t_dot_s_dim[5] = { 2, 11, 3, 7, 6 };
			allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, 5, t_dot_s_dim, &t_dot_s);
			// read values from disk
			if (read_hdf5_dense_tensor_data(file, "t_dot_s_0", &t_dot_s) < 0) {
				return "reading tensor entries from disk failed";
			}
			dense_tensor_dot_update(&alpha, &tp, axrange_t, &sp, axrange_s, 2, &beta, &t_dot_s);

			// compare
			if (!dense_tensor_allclose(&t_dot_s, &t_dot_s_ref, 1e-5)) {
				return "tensor updated by dot product of two other tensors does not match reference";
			}

			delete_dense_tensor(&t_dot_s);

			delete_dense_tensor(&sp);
		}

		delete_dense_tensor(&tp);
	}

	// clean up
	delete_dense_tensor(&t_dot_s_ref);
	delete_dense_tensor(&s);
	delete_dense_tensor(&t);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Tclose(hdf5_scomplex_id);
	H5Fclose(file);

	return 0;
}


char* test_dense_tensor_kronecker_product()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_kronecker_product.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_kronecker_product failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// create tensor 's'
	struct dense_tensor s;
	const ct_long sdim[4] = { 6, 5, 7, 2 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 4, sdim, &s);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "s", &s) < 0) {
		return "reading tensor entries from disk failed";
	}

	// create tensor 't'
	struct dense_tensor t;
	const ct_long tdim[4] = { 3, 11, 2, 5 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 4, tdim,  &t);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t", &t) < 0) {
		return "reading tensor entries from disk failed";
	}

	struct dense_tensor r;
	dense_tensor_kronecker_product(&s, &t, &r);

	// load reference values from disk
	struct dense_tensor r_ref;
	const ct_long refdim[4] = { 18, 55, 14, 10 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 4, refdim, &r_ref);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "r", &r_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	// compare
	if (!dense_tensor_allclose(&r, &r_ref, 1e-13)) {
		return "Kronecker product of tensors does not match reference";
	}

	// clean up
	delete_dense_tensor(&r_ref);
	delete_dense_tensor(&r);
	delete_dense_tensor(&t);
	delete_dense_tensor(&s);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_dense_tensor_kronecker_product_degree_zero()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_kronecker_product_degree_zero.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_kronecker_product_degree_zero failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// create tensor 's'
	struct dense_tensor s;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, 0, NULL, &s);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "s", &s) < 0) {
		return "reading tensor entries from disk failed";
	}

	// create tensor 't'
	struct dense_tensor t;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, 0, NULL,  &t);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t", &t) < 0) {
		return "reading tensor entries from disk failed";
	}

	struct dense_tensor r;
	dense_tensor_kronecker_product(&s, &t, &r);

	// load reference values from disk
	struct dense_tensor r_ref;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, 0, NULL, &r_ref);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "r", &r_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	// compare
	if (!dense_tensor_allclose(&r, &r_ref, 1e-5)) {
		return "Kronecker product of tensors does not match reference";
	}

	// clean up
	delete_dense_tensor(&r_ref);
	delete_dense_tensor(&r);
	delete_dense_tensor(&t);
	delete_dense_tensor(&s);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_dense_tensor_concatenate()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_concatenate.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_concatenate failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int num_tensors = 3;

	struct dense_tensor tlist[3];
	const ct_long dims[3][4] = {
		{ 5, 8, 7, 3 },
		{ 5, 8, 9, 3 },
		{ 5, 8, 2, 3 },
	};
	for (int j = 0; j < num_tensors; j++)
	{
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, 4, dims[j], &tlist[j]);
		// read values from disk
		char varname[1024];
		sprintf(varname, "t%i", j);
		if (read_hdf5_dense_tensor_data(file, varname, &tlist[j]) < 0) {
			return "reading tensor entries from disk failed";
		}
	}

	struct dense_tensor r;
	const int i_ax = 2;
	dense_tensor_concatenate(tlist, 3, i_ax, &r);

	// load reference values from disk
	struct dense_tensor r_ref;
	const ct_long refdim[4] = { 5, 8, 18, 3 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_SINGLE_REAL, 4, refdim, &r_ref);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "r", &r_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	// compare
	if (!dense_tensor_allclose(&r, &r_ref, 0.)) {
		return "concatenated tensor does not match reference";
	}

	delete_dense_tensor(&r_ref);
	delete_dense_tensor(&r);
	for (int j = 0; j < num_tensors; j++) {
		delete_dense_tensor(&tlist[j]);
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_dense_tensor_block_diag()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_block_diag.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_block_diag failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const int num_tensors = 3;

	struct dense_tensor tlist[3];
	const ct_long dims[3][5] = {
		{ 5, 8, 7, 3, 4 },
		{ 8, 2, 7, 4, 4 },
		{ 6, 1, 7, 9, 4 },
	};
	for (int j = 0; j < num_tensors; j++)
	{
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_REAL, 5, dims[j], &tlist[j]);
		// read values from disk
		char varname[1024];
		sprintf(varname, "t%i", j);
		if (read_hdf5_dense_tensor_data(file, varname, &tlist[j]) < 0) {
			return "reading tensor entries from disk failed";
		}
	}

	struct dense_tensor r;
	const int i_ax[3] = { 0, 1, 3 };
	dense_tensor_block_diag(tlist, num_tensors, i_ax, 3, &r);

	// load reference values from disk
	struct dense_tensor r_ref;
	const ct_long refdim[5] = { 19, 11, 7, 16, 4 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_REAL, 5, refdim, &r_ref);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "r", &r_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	// compare
	if (!dense_tensor_allclose(&r, &r_ref, 0.)) {
		return "block-diagonal tensor does not match reference";
	}

	delete_dense_tensor(&r_ref);
	delete_dense_tensor(&r);
	for (int j = 0; j < num_tensors; j++) {
		delete_dense_tensor(&tlist[j]);
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_dense_tensor_qr()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_qr.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_qr failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// cases m >= n and m < n
	for (int s = 0; s < 2; s++)
	{
		// decomposition modes
		for (int mode = 0; mode < QR_NUM_MODES; mode++)
		{
			// data types
			for (int idtype = 0; idtype < CT_NUM_NUMERIC_TYPES; idtype++)
			{
				const double tol = (numeric_real_type(idtype) == CT_SINGLE_REAL ? 1e-5 : 1e-13);

				// matrix 'a'
				struct dense_tensor a;
				const ct_long dim[2] = { s == 0 ? 11 : 5, s == 0 ? 7 : 13 };
				allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) idtype, 2, dim, &a);
				// read values from disk
				char varname[1024];
				sprintf(varname, "a_s%i_t%i", s, idtype);
				if (read_hdf5_dense_tensor_data(file, varname, &a) < 0) {
					return "reading tensor entries from disk failed";
				}

				// perform QR decomposition
				struct dense_tensor q, r;
				dense_tensor_qr(&a, mode, &q, &r);

				if (mode == QR_COMPLETE) {
					// 'q' must be a square matrix
					if (!(q.dim[0] == a.dim[0] && q.dim[1] == a.dim[0])) {
						return "Q must be a square matrix with dimension equal to the first dimension of A for the \"complete\" mode";
					}
				}

				// matrix product 'q r' must be equal to 'a'
				struct dense_tensor qr;
				dense_tensor_dot(numeric_one(idtype), &q, TENSOR_AXIS_RANGE_TRAILING, &r, TENSOR_AXIS_RANGE_LEADING, 1, &qr);
				if (!dense_tensor_allclose(&qr, &a, tol)) {
					return "matrix product Q R is not equal to original A matrix";
				}
				delete_dense_tensor(&qr);

				// 'q' must be an isometry
				if (!dense_tensor_is_isometry(&q, tol, false)) {
					return "Q matrix is not an isometry";
				}

				// 'r' must be upper triangular
				const ct_long k = lmin(dim[0], dim[1]);
				void* zero_vec = ct_calloc(k, sizeof_numeric_type(r.dtype));
				#ifndef CT_ENABLE_GPU
				const void* rdata = r.data;
				#else
				// download entries of 'r' to host memory
				void* rdata = dense_tensor_copy_data_to_host(&r);
				if (rdata == NULL) {
					return "copying tensor entries to host memory failed";
				}
				#endif
				const ct_long l = (mode == QR_REDUCED ? k : dim[0]);
				for (ct_long i = 0; i < l; i++) {
					if (uniform_distance(r.dtype, lmin(i, dim[1]), (const int8_t*)rdata + (i*dim[1])*sizeof_numeric_type(r.dtype), zero_vec) != 0) {
						return "R matrix is not upper triangular";
					}
				}
				#ifdef CT_ENABLE_GPU
				ct_free(rdata);
				#endif
				ct_free(zero_vec);

				delete_dense_tensor(&r);
				delete_dense_tensor(&q);
				delete_dense_tensor(&a);
			}
		}
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_dense_tensor_rq()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_rq.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_rq failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// cases m >= n and m < n
	for (int s = 0; s < 2; s++)
	{
		// decomposition modes
		for (int mode = 0; mode < QR_NUM_MODES; mode++)
		{
			// data types
			for (int idtype = 0; idtype < CT_NUM_NUMERIC_TYPES; idtype++)
			{
				const double tol = (numeric_real_type(idtype) == CT_SINGLE_REAL ? 1e-5 : 1e-13);

				// matrix 'a'
				struct dense_tensor a;
				const ct_long dim[2] = { s == 0 ? 11 : 5, s == 0 ? 7 : 13 };
				allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) idtype, 2, dim, &a);
				// read values from disk
				char varname[1024];
				sprintf(varname, "a_s%i_t%i", s, idtype);
				if (read_hdf5_dense_tensor_data(file, varname, &a) < 0) {
					return "reading tensor entries from disk failed";
				}

				// perform RQ decomposition
				struct dense_tensor r, q;
				dense_tensor_rq(&a, mode, &r, &q);

				if (mode == QR_COMPLETE) {
					// 'q' must be a square matrix
					if (!(q.dim[0] == a.dim[1] && q.dim[1] == a.dim[1])) {
						return "Q must be a square matrix with dimension equal to the second dimension of A for the \"complete\" mode";
					}
				}

				// matrix product 'r q' must be equal to 'a'
				struct dense_tensor rq;
				dense_tensor_dot(numeric_one(idtype), &r, TENSOR_AXIS_RANGE_TRAILING, &q, TENSOR_AXIS_RANGE_LEADING, 1, &rq);
				if (!dense_tensor_allclose(&rq, &a, tol)) {
					return "matrix product R Q is not equal to original A matrix";
				}
				delete_dense_tensor(&rq);

				// 'q' must be an isometry
				if (!dense_tensor_is_isometry(&q, tol, true)) {
					return "Q matrix is not an isometry";
				}

				// 'r' must be upper triangular (referenced from the bottom right entry)
				const ct_long k = lmin(dim[0], dim[1]);
				const ct_long l = (mode == QR_REDUCED ? k : dim[1]);
				void* zero_vec = ct_calloc(l, sizeof_numeric_type(r.dtype));
				#ifndef CT_ENABLE_GPU
				const void* rdata = r.data;
				#else
				// download entries of 'r' to host memory
				void* rdata = dense_tensor_copy_data_to_host(&r);
				if (rdata == NULL) {
					return "copying tensor entries to host memory failed";
				}
				#endif
				const ct_long rshift_row = lmax(dim[0] - l, 0);
				const ct_long rshift_col = lmax(l - dim[0], 0);
				for (ct_long i = rshift_row; i < dim[0]; i++) {
					if (uniform_distance(r.dtype, rshift_col + (i - rshift_row), (const int8_t*)rdata + i*l*sizeof_numeric_type(r.dtype), zero_vec) != 0) {
						return "R matrix is not upper triangular";
					}
				}
				#ifdef CT_ENABLE_GPU
				ct_free(rdata);
				#endif
				ct_free(zero_vec);

				delete_dense_tensor(&r);
				delete_dense_tensor(&q);
				delete_dense_tensor(&a);
			}
		}
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_dense_tensor_eigh()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_eigh.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_eigh failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// data types
	for (int idtype = 0; idtype < CT_NUM_NUMERIC_TYPES; idtype++)
	{
		const double tol = (numeric_real_type(idtype) == CT_SINGLE_REAL ? 5e-6 : 1e-13);

		// matrix 'a'
		struct dense_tensor a;
		const ct_long dim[2] = { 7, 7 };
		allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) idtype, 2, dim, &a);
		// read values from disk
		char varname[1024];
		sprintf(varname, "a_t%i", idtype);
		if (read_hdf5_dense_tensor_data(file, varname, &a) < 0) {
			return "reading tensor entries from disk failed";
		}
		if (!dense_tensor_is_self_adjoint(&a, tol)) {
			return "expecting a self-adjoint matrix";
		}

		// compute spectral decomposition
		struct dense_tensor u, lambda;
		if (dense_tensor_eigh(&a, &u, &lambda) < 0) {
			return "'dense_tensor_eigh' failed internally";
		}

		// matrix product 'u lambda u^H' must be equal to 'a'
		struct dense_tensor u_lambda;
		dense_tensor_multiply_pointwise(&u, &lambda, TENSOR_AXIS_RANGE_TRAILING, &u_lambda);
		const int perm[2] = { 1, 0 };
		struct dense_tensor uh;
		dense_tensor_conjugate_transpose(perm, &u, &uh);
		struct dense_tensor u_lambda_uh;
		dense_tensor_dot(numeric_one(idtype), &u_lambda, TENSOR_AXIS_RANGE_TRAILING, &uh, TENSOR_AXIS_RANGE_LEADING, 1, &u_lambda_uh);
		delete_dense_tensor(&uh);
		delete_dense_tensor(&u_lambda);
		if (!dense_tensor_allclose(&u_lambda_uh, &a, tol)) {
			return "matrix product U diag(lambda) U^dag is not equal to original A matrix";
		}
		delete_dense_tensor(&u_lambda_uh);

		// 'u' must be an isometry
		if (!dense_tensor_is_isometry(&u, tol, false)) {
			return "U matrix is not an isometry";
		}

		// compute eigenvalues only
		struct dense_tensor lambda_alt;
		if (dense_tensor_eigvalsh(&a, &lambda_alt) < 0) {
			return "'dense_tensor_eigvalsh' failed internally";
		}

		// compare
		if (!dense_tensor_allclose(&lambda, &lambda_alt, tol)) {
			return "eigenvalues computed by 'dense_tensor_eigh' and 'dense_tensor_eigvalsh' differ";
		}

		delete_dense_tensor(&lambda_alt);
		delete_dense_tensor(&lambda);
		delete_dense_tensor(&u);
		delete_dense_tensor(&a);
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_dense_tensor_svd()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_svd.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_svd failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// cases m >= n and m < n
	for (int i = 0; i < 2; i++)
	{
		// data types
		for (int idtype = 0; idtype < CT_NUM_NUMERIC_TYPES; idtype++)
		{
			const double tol = (numeric_real_type(idtype) == CT_SINGLE_REAL ? 5e-6 : 1e-13);

			// matrix 'a'
			struct dense_tensor a;
			const ct_long dim[2] = { i == 0 ? 11 : 5, i == 0 ? 7 : 13 };
			allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) idtype, 2, dim, &a);
			// read values from disk
			char varname[1024];
			sprintf(varname, "a_s%i_t%i", i, idtype);
			if (read_hdf5_dense_tensor_data(file, varname, &a) < 0) {
				return "reading tensor entries from disk failed";
			}

			// compute singular value decomposition
			struct dense_tensor u, s, vh;
			dense_tensor_svd(&a, &u, &s, &vh);

			// matrix product 'u s vh' must be equal to 'a'
			struct dense_tensor us;
			dense_tensor_multiply_pointwise(&u, &s, TENSOR_AXIS_RANGE_TRAILING, &us);
			struct dense_tensor usvh;
			dense_tensor_dot(numeric_one(idtype), &us, TENSOR_AXIS_RANGE_TRAILING, &vh, TENSOR_AXIS_RANGE_LEADING, 1, &usvh);
			delete_dense_tensor(&us);
			if (!dense_tensor_allclose(&usvh, &a, tol)) {
				return "matrix product U S V^dag is not equal to original A matrix";
			}
			delete_dense_tensor(&usvh);

			// 'u' must be an isometry
			if (!dense_tensor_is_isometry(&u, tol, false)) {
				return "U matrix is not an isometry";
			}

			// 'v' must be an isometry
			if (!dense_tensor_is_isometry(&vh, tol, true)) {
				return "V matrix is not an isometry";
			}

			delete_dense_tensor(&vh);
			delete_dense_tensor(&s);
			delete_dense_tensor(&u);
			delete_dense_tensor(&a);
		}
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_dense_tensor_block()
{
	hid_t file = H5Fopen("../test/tensor/data/test_dense_tensor_block.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_dense_tensor_transpose failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// create tensor 't'
	struct dense_tensor t;
	const ct_long dim[4] = { 2, 3, 4, 5 };
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 4, dim,  &t);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "t", &t) < 0) {
		return "reading tensor entries from disk failed";
	}

	const ct_long bdim[4] = { 1, 2, 4, 3 };

	// indices along each dimension
	const ct_long idx0[1] = { 1 };
	const ct_long idx1[2] = { 0, 2 };
	const ct_long idx2[4] = { 0, 1, 2, 3 };
	const ct_long idx3[3] = { 1, 4, 4 }; // index 4 appears twice
	const ct_long *idx[4] = { idx0, idx1, idx2, idx3 };

	struct dense_tensor b;
	dense_tensor_block(&t, bdim, idx, &b);

	// reference tensor for checking
	struct dense_tensor b_ref;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 4, bdim, &b_ref);
	// read values from disk
	if (read_hdf5_dense_tensor_data(file, "b", &b_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	// compare
	if (!dense_tensor_allclose(&b, &b_ref, 1e-15)) {
		return "extracted sub-block does not match reference";
	}

	// clean up
	delete_dense_tensor(&b_ref);
	delete_dense_tensor(&b);
	delete_dense_tensor(&t);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}
