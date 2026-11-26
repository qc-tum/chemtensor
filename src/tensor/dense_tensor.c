/// \file dense_tensor.c
/// \brief Dense tensor structure, using row-major storage convention.

#include <stdbool.h>
#include <math.h>
#include <string.h>
#include <complex.h>
#include "dense_tensor.h"
#ifndef CT_ENABLE_GPU
#include "cblas_ct.h"
#else
#include "gpu_linalg.h"
#endif
// LAPACK is also used for GPU tensors (factorizations computed on the host)
#include "lapack_ct.h"
#include "aligned_memory.h"
#include "logging.h"


//________________________________________________________________________________________________________________________
///
/// \brief Allocate memory for a dense tensor, without initializing the data entries.
///
void allocate_dense_tensor(CT_GPU_CTX_PARAM const enum numeric_type dtype, const int ndim, const ct_long* dim, struct dense_tensor* t)
{
	t->dtype = dtype;
	#ifdef CT_ENABLE_GPU
	t->ctx = ctx;
	#endif

	assert(ndim >= 0);
	t->ndim = ndim;

	if (ndim > 0)
	{
		t->dim = ct_malloc(ndim * sizeof(ct_long));
		memcpy(t->dim, dim, ndim * sizeof(ct_long));
	}
	else    // ndim == 0
	{
		// ct_malloc(0) not guaranteed to return NULL
		t->dim = NULL;
	}

	const ct_long nelem = dense_tensor_num_elements(t);
	// dimensions must be strictly positive
	assert(nelem > 0);
	#ifndef CT_ENABLE_GPU
	t->data = ct_malloc(nelem * sizeof_numeric_type(dtype));
	#else
	t->data = mojo_gpu_tensor_malloc(ctx, nelem * sizeof_numeric_type(dtype));
	#endif
	assert(t->data != NULL);
}


//________________________________________________________________________________________________________________________
///
/// \brief Allocate memory for a dense tensor, and initialize the data entries with zeros.
///
void allocate_zero_dense_tensor(CT_GPU_CTX_PARAM const enum numeric_type dtype, const int ndim, const ct_long* dim, struct dense_tensor* t)
{
	t->dtype = dtype;
	#ifdef CT_ENABLE_GPU
	t->ctx = ctx;
	#endif

	assert(ndim >= 0);
	t->ndim = ndim;

	if (ndim > 0)
	{
		t->dim = ct_malloc(ndim * sizeof(ct_long));
		memcpy(t->dim, dim, ndim * sizeof(ct_long));
	}
	else    // ndim == 0
	{
		// ct_malloc(0) not guaranteed to return NULL
		t->dim = NULL;
	}

	const ct_long nelem = dense_tensor_num_elements(t);
	// dimensions must be strictly positive
	assert(nelem > 0);
	#ifndef CT_ENABLE_GPU
	t->data = ct_calloc(nelem, sizeof_numeric_type(dtype));
	#else
	t->data = mojo_gpu_tensor_calloc(ctx, nelem * sizeof_numeric_type(dtype));
	#endif
	assert(t->data != NULL);
}


//________________________________________________________________________________________________________________________
///
/// \brief Allocate memory for a dense tensor, except the actual data entries.
///
void allocate_empty_dense_tensor(CT_GPU_CTX_PARAM const enum numeric_type dtype, const int ndim, const ct_long* dim, struct dense_tensor* t)
{
	t->dtype = dtype;
	#ifdef CT_ENABLE_GPU
	t->ctx = ctx;
	#endif

	assert(ndim >= 0);
	t->ndim = ndim;

	if (ndim > 0)
	{
		t->dim = ct_malloc(ndim * sizeof(ct_long));
		memcpy(t->dim, dim, ndim * sizeof(ct_long));
	}
	else    // ndim == 0
	{
		// ct_malloc(0) not guaranteed to return NULL
		t->dim = NULL;
	}

	// dimensions must be strictly positive
	assert(dense_tensor_num_elements(t) > 0);

	t->data = NULL;
}


//________________________________________________________________________________________________________________________
///
/// \brief Delete a dense tensor (free memory).
///
void delete_dense_tensor(struct dense_tensor* t)
{
	#ifndef CT_ENABLE_GPU
	ct_free(t->data);
	#else
	mojo_gpu_tensor_free(t->ctx, t->data, dense_tensor_num_elements(t) * sizeof_numeric_type(t->dtype));
	#endif
	t->data = NULL;

	if (t->ndim > 0)
	{
		ct_free(t->dim);
	}
	t->ndim = 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Delete an empty dense tensor (free memory), i.e., omitting the data entries.
///
void delete_empty_dense_tensor(struct dense_tensor* t)
{
	if (t->ndim > 0)
	{
		ct_free(t->dim);
	}
	t->ndim = 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Copy a tensor, allocating memory for the copy.
///
void copy_dense_tensor(const struct dense_tensor* restrict src, struct dense_tensor* restrict dst)
{
	allocate_dense_tensor(CT_GPU_CTX_ARG(src->ctx) src->dtype, src->ndim, src->dim, dst);

	const ct_long nelem = dense_tensor_num_elements(src);

	#ifndef CT_ENABLE_GPU
	memcpy(dst->data, src->data, nelem * sizeof_numeric_type(src->dtype));
	#else
	mojo_gpu_tensor_memcpy(dst->ctx, dst->data, src->data, nelem * sizeof_numeric_type(src->dtype));
	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Count the number of non-zero elements of a dense tensor.
///
ct_long dense_tensor_num_nonzero_elements(const struct dense_tensor* t)
{
	const ct_long nelem = dense_tensor_num_elements(t);

	ct_long nnz = 0;

	#ifndef CT_ENABLE_GPU

	switch (t->dtype)
	{
		case CT_SINGLE_REAL:
		{
			const float* tdata = t->data;
			for (ct_long i = 0; i < nelem; i++) {
				if (tdata[i] != 0) {
					nnz++;
				}
			}
			break;
		}
		case CT_DOUBLE_REAL:
		{
			const double* tdata = t->data;
			for (ct_long i = 0; i < nelem; i++) {
				if (tdata[i] != 0) {
					nnz++;
				}
			}
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			const scomplex* tdata = t->data;
			for (ct_long i = 0; i < nelem; i++) {
				if (tdata[i] != 0) {
					nnz++;
				}
			}
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			const dcomplex* tdata = t->data;
			for (ct_long i = 0; i < nelem; i++) {
				if (tdata[i] != 0) {
					nnz++;
				}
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

	const int ret = mojo_gpu_count_nonzero(t->ctx, t->dtype, nelem, t->data, &nnz);
	if (ret < 0) {
		logerror("GPU function for counting the number of non-zero entries of a dense tensor failed, return value: %i\n", ret);
	}

	#endif

	return nnz;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the 'trace' of a tensor (generalization of the matrix trace); all dimensions of the tensor must agree.
///
void dense_tensor_trace(const struct dense_tensor* t, void* trace)
{
	assert(t->ndim >= 1);

	#ifndef CT_ENABLE_GPU

	const ct_long n = t->dim[0];

	// geometric sum: stride = 1 + n + n*n + ...
	ct_long stride = 1;
	ct_long dp = 1;
	for (int i = 1; i < t->ndim; i++)
	{
		assert(t->dim[i] == n);
		dp *= n;
		stride += dp;
	}

	switch (t->dtype)
	{
		case CT_SINGLE_REAL:
		{
			float tr = 0;
			const float* data = t->data;
			for (ct_long j = 0; j < n; j++)
			{
				tr += data[j * stride];
			}
			*((float*)trace) = tr;
			break;
		}
		case CT_DOUBLE_REAL:
		{
			double tr = 0;
			const double* data = t->data;
			for (ct_long j = 0; j < n; j++)
			{
				tr += data[j * stride];
			}
			*((double*)trace) = tr;
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			scomplex tr = 0;
			const scomplex* data = t->data;
			for (ct_long j = 0; j < n; j++)
			{
				tr += data[j * stride];
			}
			*((scomplex*)trace) = tr;
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			dcomplex tr = 0;
			const dcomplex* data = t->data;
			for (ct_long j = 0; j < n; j++)
			{
				tr += data[j * stride];
			}
			*((dcomplex*)trace) = tr;
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}

	#else

	const int ret = mojo_gpu_trace(t->ctx, t->dtype, t->ndim, t->dim, t->data, trace);
	if (ret < 0) {
		logerror("GPU function for computing the tensor trace failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the "cyclic" partial trace, by tracing out the 'ndim_trace' leading with the 'ndim_trace' trailing axes.
///
void dense_tensor_cyclic_partial_trace(const struct dense_tensor* t, const int ndim_trace, struct dense_tensor* r)
{
	assert(ndim_trace >= 0);
	assert(t->ndim >= 2 * ndim_trace);
	for (int i = 0; i < ndim_trace; i++) {
		assert(t->dim[i] == t->dim[t->ndim - ndim_trace + i]);
	}

	#ifndef CT_ENABLE_GPU

	// construct new tensor 'r'
	allocate_zero_dense_tensor(t->dtype, t->ndim - 2 * ndim_trace, t->dim + ndim_trace, r);

	dense_tensor_cyclic_partial_trace_update(t, ndim_trace, r);

	#else

	// construct new tensor 'r'; initialization not required since the GPU function overwrites all entries
	allocate_dense_tensor(CT_GPU_CTX_ARG(t->ctx) t->dtype, t->ndim - 2 * ndim_trace, t->dim + ndim_trace, r);

	const int ret = mojo_gpu_cyclic_partial_trace(t->ctx, t->dtype, integer_product(t->dim, ndim_trace), dense_tensor_num_elements(r), t->data, r->data);
	if (ret < 0) {
		logerror("GPU function for computing the cyclic partial trace failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the "cyclic" partial trace, by tracing out the 'ndim_trace' leading with the 'ndim_trace' trailing axes,
/// and add result to 'r'.
///
/// 'r' must have been allocated beforehand.
///
void dense_tensor_cyclic_partial_trace_update(const struct dense_tensor* t, const int ndim_trace, struct dense_tensor* r)
{
	assert(ndim_trace >= 0);
	assert(t->dtype == r->dtype);
	assert(r->ndim == t->ndim - 2 * ndim_trace);
	for (int i = 0; i < ndim_trace; i++) {
		assert(t->dim[i] == t->dim[t->ndim - ndim_trace + i]);
	}
	for (int i = 0; i < r->ndim; i++) {
		assert(t->dim[ndim_trace + i] == r->dim[i]);
	}

	const ct_long stride = integer_product(t->dim, ndim_trace);
	const ct_long nr = dense_tensor_num_elements(r);

	#ifndef CT_ENABLE_GPU

	switch (t->dtype)
	{
		case CT_SINGLE_REAL:
		{
			const float* tdata = t->data;
			float* rdata = r->data;
			for (ct_long k = 0; k < stride; k++)
			{
				for (ct_long j = 0; j < nr; j++)
				{
					rdata[j] += tdata[(k*nr + j)*stride + k];
				}
			}
			break;
		}
		case CT_DOUBLE_REAL:
		{
			const double* tdata = t->data;
			double* rdata = r->data;
			for (ct_long k = 0; k < stride; k++)
			{
				for (ct_long j = 0; j < nr; j++)
				{
					rdata[j] += tdata[(k*nr + j)*stride + k];
				}
			}
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			const scomplex* tdata = t->data;
			scomplex* rdata = r->data;
			for (ct_long k = 0; k < stride; k++)
			{
				for (ct_long j = 0; j < nr; j++)
				{
					rdata[j] += tdata[(k*nr + j)*stride + k];
				}
			}
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			const dcomplex* tdata = t->data;
			dcomplex* rdata = r->data;
			for (ct_long k = 0; k < stride; k++)
			{
				for (ct_long j = 0; j < nr; j++)
				{
					rdata[j] += tdata[(k*nr + j)*stride + k];
				}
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

	assert(t->ctx == r->ctx);

	const int ret = mojo_gpu_cyclic_partial_trace_update(t->ctx, t->dtype, stride, nr, t->data, r->data);
	if (ret < 0) {
		logerror("GPU function for computing the cyclic partial trace failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the 2-norm (Frobenius norm) of the tensor.
///
/// Result is returned as double also for single-precision tensor entries.
///
double dense_tensor_norm2(const struct dense_tensor* t)
{
	const ct_long nelem = dense_tensor_num_elements(t);

	#ifndef CT_ENABLE_GPU

	switch (t->dtype)
	{
		case CT_SINGLE_REAL:
		{
			return cblas_snrm2(nelem, t->data, 1);
		}
		case CT_DOUBLE_REAL:
		{
			return cblas_dnrm2(nelem, t->data, 1);
		}
		case CT_SINGLE_COMPLEX:
		{
			return cblas_scnrm2(nelem, t->data, 1);
		}
		case CT_DOUBLE_COMPLEX:
		{
			return cblas_dznrm2(nelem, t->data, 1);
		}
		default:
		{
			// unknown data type
			assert(false);
			return 0;
		}
	}

	#else

	// the GPU function also stores the result as double for single-precision tensor entries
	double nrm = 0;
	const int ret = mojo_gpu_nrm2(t->ctx, t->dtype, nelem, t->data, &nrm);
	if (ret < 0) {
		logerror("GPU function for computing the tensor norm failed, return value: %i\n", ret);
	}
	return nrm;

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Scale tensor 't' by 'alpha', which must be of the same data type as the tensor entries.
///
void scale_dense_tensor(const void* alpha, struct dense_tensor* t)
{
	#ifndef CT_ENABLE_GPU

	switch (t->dtype)
	{
		case CT_SINGLE_REAL:
		{
			cblas_sscal(dense_tensor_num_elements(t), *((float*)alpha), t->data, 1);
			break;
		}
		case CT_DOUBLE_REAL:
		{
			cblas_dscal(dense_tensor_num_elements(t), *((double*)alpha), t->data, 1);
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			cblas_cscal(dense_tensor_num_elements(t), alpha, t->data, 1);
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			cblas_zscal(dense_tensor_num_elements(t), alpha, t->data, 1);
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}

	#else

	const int ret = mojo_gpu_scal(t->ctx, t->dtype, dense_tensor_num_elements(t), alpha, t->data);
	if (ret < 0) {
		logerror("GPU function for scaling a tensor failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Scale tensor 't' by a real number 'alpha', which must be of the same precision as the tensor entries.
///
void rscale_dense_tensor(const void* alpha, struct dense_tensor* t)
{
	#ifndef CT_ENABLE_GPU

	switch (t->dtype)
	{
		case CT_SINGLE_REAL:
		{
			cblas_sscal(dense_tensor_num_elements(t), *((float*)alpha), t->data, 1);
			break;
		}
		case CT_DOUBLE_REAL:
		{
			cblas_dscal(dense_tensor_num_elements(t), *((double*)alpha), t->data, 1);
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			cblas_csscal(dense_tensor_num_elements(t), *((float*)alpha), t->data, 1);
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			cblas_zdscal(dense_tensor_num_elements(t), *((double*)alpha), t->data, 1);
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}

	#else

	const int ret = mojo_gpu_rscal(t->ctx, t->dtype, dense_tensor_num_elements(t), alpha, t->data);
	if (ret < 0) {
		logerror("GPU function for scaling a tensor by a real number failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Reshape dimensions, i.e., interpret as tensor of different dimension with the same number of elements.
///
void reshape_dense_tensor(const int ndim, const ct_long* dim, struct dense_tensor* t)
{
	// consistency check: number of elements must not change
	assert(integer_product(dim, ndim) == dense_tensor_num_elements(t));

	// new dimensions
	t->ndim = ndim;
	ct_free(t->dim);
	t->dim = ct_malloc(ndim * sizeof(ct_long));
	memcpy(t->dim, dim, ndim * sizeof(ct_long));
}


//________________________________________________________________________________________________________________________
///
/// \brief Elementwise complex conjugation of a dense tensor.
///
/// Function has no effect if entries are real-valued.
///
void conjugate_dense_tensor(struct dense_tensor* t)
{
	#ifndef CT_ENABLE_GPU

	switch (t->dtype)
	{
		case CT_SINGLE_REAL:
		case CT_DOUBLE_REAL:
		{
			// no effect
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			const ct_long nelem = dense_tensor_num_elements(t);
			scomplex* data = t->data;
			for (ct_long i = 0; i < nelem; i++)
			{
				data[i] = conjf(data[i]);
			}
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			const ct_long nelem = dense_tensor_num_elements(t);
			dcomplex* data = t->data;
			for (ct_long i = 0; i < nelem; i++)
			{
				data[i] = conj(data[i]);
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

	// no effect for real-valued entries (handled by the GPU function)
	const int ret = mojo_gpu_conj(t->ctx, t->dtype, dense_tensor_num_elements(t), t->data);
	if (ret < 0) {
		logerror("GPU function for complex conjugation of a tensor failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Flatten the two neighboring axes (tensor legs) 'i_ax' and 'i_ax + 1' into a single axis.
///
void dense_tensor_flatten_axes(struct dense_tensor* t, const int i_ax)
{
	assert(0 <= i_ax && i_ax + 1 < t->ndim);

	// new dimensions
	ct_long* new_dim = ct_malloc((t->ndim - 1) * sizeof(ct_long));
	for (int i = 0; i < i_ax; i++) {
		new_dim[i] = t->dim[i];
	}
	new_dim[i_ax] = t->dim[i_ax] * t->dim[i_ax + 1];
	for (int i = i_ax + 1; i < t->ndim - 1; i++) {
		new_dim[i] = t->dim[i + 1];
	}

	reshape_dense_tensor(t->ndim - 1, new_dim, t);
}


//________________________________________________________________________________________________________________________
///
/// \brief Set the tensor to the identity operator; all dimensions of the tensor must agree.
///
void dense_tensor_set_identity(struct dense_tensor* t)
{
	assert(t->ndim >= 1);

	#ifndef CT_ENABLE_GPU

	const ct_long n = t->dim[0];

	// geometric sum: stride = 1 + n + n*n + ...
	ct_long stride = 1;
	ct_long dp = 1;
	for (int i = 1; i < t->ndim; i++)
	{
		assert(t->dim[i] == n);
		dp *= n;
		stride += dp;
	}
	assert(dense_tensor_num_elements(t) == n*dp);

	switch (t->dtype)
	{
		case CT_SINGLE_REAL:
		{
			float* data = t->data;
			memset(data, 0, n*dp * sizeof(float));
			for (ct_long j = 0; j < n; j++)
			{
				data[j*stride] = 1;
			}
			break;
		}
		case CT_DOUBLE_REAL:
		{
			double* data = t->data;
			memset(data, 0, n*dp * sizeof(double));
			for (ct_long j = 0; j < n; j++)
			{
				data[j*stride] = 1;
			}
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			scomplex* data = t->data;
			memset(data, 0, n*dp * sizeof(scomplex));
			for (ct_long j = 0; j < n; j++)
			{
				data[j*stride] = 1;
			}
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			dcomplex* data = t->data;
			memset(data, 0, n*dp * sizeof(dcomplex));
			for (ct_long j = 0; j < n; j++)
			{
				data[j*stride] = 1;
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

	// the GPU function verifies that all dimensions of the tensor agree
	const int ret = mojo_gpu_set_identity(t->ctx, t->dtype, t->ndim, t->dim, t->data);
	if (ret < 0) {
		logerror("GPU function for setting a tensor to the identity failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Fill a dense tensor with random normal entries.
///
void dense_tensor_fill_random_normal(const void* alpha, const void* shift, struct rng_state* rng_state, struct dense_tensor* t)
{
	const ct_long nelem = dense_tensor_num_elements(t);

	#ifndef CT_ENABLE_GPU
	void* host_data = t->data;
	#else
	// fill a temporary buffer on the host and upload it afterwards,
	// such that the same random numbers are generated as in the CPU version
	void* host_data = ct_malloc(nelem * sizeof_numeric_type(t->dtype));
	#endif

	switch (t->dtype)
	{
		case CT_SINGLE_REAL:
		{
			float* data = host_data;
			const float a = *((float*)alpha);
			const float s = *((float*)shift);
			for (ct_long j = 0; j < nelem; j++) {
				data[j] = a * randnf(rng_state) + s;
			}
			break;
		}
		case CT_DOUBLE_REAL:
		{
			double* data = host_data;
			const double a = *((double*)alpha);
			const double s = *((double*)shift);
			for (ct_long j = 0; j < nelem; j++) {
				data[j] = a * randn(rng_state) + s;
			}
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			scomplex* data = host_data;
			const scomplex a = *((scomplex*)alpha);
			const scomplex s = *((scomplex*)shift);
			for (ct_long j = 0; j < nelem; j++) {
				data[j] = a * crandnf(rng_state) + s;
			}
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			dcomplex* data = host_data;
			const dcomplex a = *((dcomplex*)alpha);
			const dcomplex s = *((dcomplex*)shift);
			for (ct_long j = 0; j < nelem; j++) {
				data[j] = a * crandn(rng_state) + s;
			}
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}

	#ifdef CT_ENABLE_GPU
	// upload waits for completion, such that the host buffer can be freed afterwards
	const int ret = mojo_gpu_tensor_upload(t->ctx, t->data, nelem * sizeof_numeric_type(t->dtype), host_data);
	if (ret < 0) {
		logerror("uploading random tensor entries to the GPU failed, return value: %i\n", ret);
	}
	ct_free(host_data);
	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Temporary data structure storing tensor dimensions and a permutation of them.
///
struct dimension_permutation
{
	ct_long* dim;  //!< dimensions
	int* perm;     //!< permutation
	int ndim;      //!< number of dimensions (degree)
};


//________________________________________________________________________________________________________________________
///
/// \brief "Squeeze" dimensions by removing dimensions equal to one.
///
static void squeeze_dimensions(const struct dimension_permutation* restrict dp, struct dimension_permutation* restrict dp_eff)
{
	assert(dp->ndim >= 1);

	// map from original to effective axis
	int* axis_map = ct_malloc(dp->ndim * sizeof(int));
	dp_eff->ndim = 0;
	for (int i = 0; i < dp->ndim; i++)
	{
		assert(dp->dim[i] >= 1);
		if (dp->dim[i] == 1) {
			axis_map[i] = -1;
		}
		else {
			axis_map[i] = dp_eff->ndim;
			dp_eff->ndim++;
		}
	}
	if (dp_eff->ndim == 0) {
		// special case: all dimensions are 1
		ct_free(axis_map);
		return;
	}

	// effective dimensions
	dp_eff->dim = ct_malloc(dp_eff->ndim * sizeof(ct_long));
	for (int i = 0; i < dp->ndim; i++) {
		if (dp->dim[i] != 1) {
			dp_eff->dim[axis_map[i]] = dp->dim[i];
		}
	}

	// effective permutation
	dp_eff->perm = ct_malloc(dp_eff->ndim * sizeof(int));
	int c = 0;
	for (int i = 0; i < dp->ndim; i++) {
		if (dp->dim[dp->perm[i]] != 1) {
			dp_eff->perm[c] = axis_map[dp->perm[i]];
			c++;
		}
	}
	assert(c == dp_eff->ndim);

	ct_free(axis_map);
}


//________________________________________________________________________________________________________________________
///
/// \brief Fuse axes which remain neighbors after a permutation.
///
static void fuse_permutation_axes(const struct dimension_permutation* restrict dp, struct dimension_permutation* restrict dp_eff)
{
	assert(dp->ndim >= 1);

	// whether to fuse with previous axis
	int* fuse_map = ct_calloc(dp->ndim, sizeof(int));
	for (int i = 1; i < dp->ndim; i++) {
		if (dp->perm[i] == dp->perm[i - 1] + 1) {
			fuse_map[dp->perm[i]] = true;
		}
	}

	// map from original to effective axis
	int* axis_map = ct_malloc(dp->ndim * sizeof(int));
	dp_eff->ndim = 0;
	for (int i = 0; i < dp->ndim; i++) {
		if (fuse_map[i]) {
			axis_map[i] = axis_map[i - 1];
		}
		else {
			axis_map[i] = dp_eff->ndim;
			dp_eff->ndim++;
		}
	}
	assert(dp_eff->ndim >= 1);

	// effective dimensions
	dp_eff->dim = ct_malloc(dp_eff->ndim * sizeof(ct_long));
	for (int i = 0; i < dp_eff->ndim; i++) {
		dp_eff->dim[i] = 1;
	}
	for (int i = 0; i < dp->ndim; i++) {
		assert(dp->dim[i] >= 1);
		dp_eff->dim[axis_map[i]] *= dp->dim[i];
	}

	// effective permutation
	dp_eff->perm = ct_malloc(dp_eff->ndim * sizeof(int));
	int c = 0;
	for (int i = 0; i < dp->ndim; i++) {
		if (!fuse_map[dp->perm[i]]) {
			dp_eff->perm[c] = axis_map[dp->perm[i]];
			c++;
		}
	}
	assert(c == dp_eff->ndim);

	ct_free(fuse_map);
	ct_free(axis_map);
}


//________________________________________________________________________________________________________________________
///
/// \brief Allocate memory for the generalized transpose 'r' of the tensor 't' according to 'perm',
/// i.e., the i-th dimension of 'r' is the perm[i]-th dimension of 't' (without initializing the entries).
///
static void allocate_transposed_dense_tensor(const int* restrict perm, const struct dense_tensor* restrict t, struct dense_tensor* restrict r)
{
	if (t->ndim == 0)
	{
		allocate_dense_tensor(CT_GPU_CTX_ARG(t->ctx) t->dtype, 0, NULL, r);
	}
	else
	{
		// ensure that 'perm' is a valid permutation
		assert(is_permutation(perm, t->ndim));

		// dimensions of new tensor 'r'
		ct_long* rdim = ct_malloc(t->ndim * sizeof(ct_long));
		for (int i = 0; i < t->ndim; i++) {
			rdim[i] = t->dim[perm[i]];
		}
		// create new tensor 'r'
		allocate_dense_tensor(CT_GPU_CTX_ARG(t->ctx) t->dtype, t->ndim, rdim, r);
		ct_free(rdim);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Generalized transpose of a tensor 't' such that
/// the i-th axis in the output tensor 'r' is the perm[i]-th axis of the input tensor 't'.
///
/// Memory will be allocated for 'r'.
///
void dense_tensor_transpose(const int* restrict perm, const struct dense_tensor* restrict t, struct dense_tensor* restrict r)
{
	allocate_transposed_dense_tensor(perm, t, r);
	dense_tensor_transpose_fill(perm, t, r);
}


//________________________________________________________________________________________________________________________
///
/// \brief Generalized transpose of a tensor 't' such that
/// the i-th axis in the output tensor 'r' is the perm[i]-th axis of the input tensor 't',
/// with optional complex conjugation of the entries in the same pass.
/// 'r' must have been allocated beforehand.
///
static void dense_tensor_transpose_optional_conjugate_fill(const int* restrict perm, const struct dense_tensor* restrict t, const bool conjugate, struct dense_tensor* restrict r)
{
	// TODO: consider using an optimized library such as https://github.com/springer13/hptt

	assert(r->dtype == t->dtype);
	assert(r->ndim  == t->ndim);

	#ifndef CT_ENABLE_GPU

	if (t->ndim == 0)
	{
		// copy single scalar entry
		memcpy(r->data, t->data, sizeof_numeric_type(t->dtype));
		if (conjugate) {
			conjugate_dense_tensor(r);
		}
		return;
	}

	// ensure that 'perm' is a valid permutation
	assert(is_permutation(perm, t->ndim));

	// check dimensions of new tensor 'r'
	for (int i = 0; i < t->ndim; i++) {
		assert(r->dim[i] == t->dim[perm[i]]);
	}

	// effective dimensions and permutation
	const struct dimension_permutation dp = { .dim = t->dim, .perm = (int*)perm, .ndim = t->ndim };
	struct dimension_permutation dp_squeeze;
	squeeze_dimensions(&dp, &dp_squeeze);
	if (dp_squeeze.ndim == 0)
	{
		// special case: all dimensions are 1
		// copy single scalar entry
		memcpy(r->data, t->data, sizeof_numeric_type(t->dtype));
		if (conjugate) {
			conjugate_dense_tensor(r);
		}
		return;
	}
	struct dimension_permutation dp_eff;
	fuse_permutation_axes(&dp_squeeze, &dp_eff);
	ct_free(dp_squeeze.perm);
	ct_free(dp_squeeze.dim);

	// effective dimensions of 'r'
	ct_long* rdim_eff = ct_malloc(dp_eff.ndim * sizeof(ct_long));
	for (int i = 0; i < dp_eff.ndim; i++) {
		rdim_eff[i] = dp_eff.dim[dp_eff.perm[i]];
	}

	// stride (offset between successive elements) in new tensor 'r' corresponding to original last axis
	int ax_r_last = -1;
	for (int i = 0; i < dp_eff.ndim; i++) {
		if (dp_eff.perm[i] == dp_eff.ndim - 1) {
			ax_r_last = i;
			break;
		}
	}
	assert(ax_r_last != -1);
	const ct_long stride = integer_product(rdim_eff + ax_r_last + 1, dp_eff.ndim - ax_r_last - 1);

	const ct_long nelem = integer_product(dp_eff.dim, dp_eff.ndim);
	assert(nelem == dense_tensor_num_elements(t));

	ct_long* index_t = ct_calloc(dp_eff.ndim,  sizeof(ct_long));
	ct_long* index_r = ct_malloc(dp_eff.ndim * sizeof(ct_long));

	for (ct_long ot = 0; ot < nelem; ot += dp_eff.dim[dp_eff.ndim - 1])
	{
		// map index of tensor 't' to index of tensor 'r'
		for (int i = 0; i < dp_eff.ndim; i++) {
			index_r[i] = index_t[dp_eff.perm[i]];
		}
		// convert back to offset of tensor 'r'
		const ct_long or = tensor_index_to_offset(dp_eff.ndim, rdim_eff, index_r);

		// main copy loop
		const ct_long n = dp_eff.dim[dp_eff.ndim - 1];
		switch (t->dtype)
		{
			case CT_SINGLE_REAL:
			{
				const float* tdata = (const float*)t->data + ot;
				float*       rdata =       (float*)r->data + or;
				for (ct_long j = 0; j < n; j++)
				{
					rdata[j*stride] = tdata[j];
				}
				break;
			}
			case CT_DOUBLE_REAL:
			{
				const double* tdata = (const double*)t->data + ot;
				double*       rdata =       (double*)r->data + or;
				for (ct_long j = 0; j < n; j++)
				{
					rdata[j*stride] = tdata[j];
				}
				break;
			}
			case CT_SINGLE_COMPLEX:
			{
				const scomplex* tdata = (const scomplex*)t->data + ot;
				scomplex*       rdata =       (scomplex*)r->data + or;
				if (conjugate)
				{
					for (ct_long j = 0; j < n; j++)
					{
						rdata[j*stride] = conjf(tdata[j]);
					}
				}
				else
				{
					for (ct_long j = 0; j < n; j++)
					{
						rdata[j*stride] = tdata[j];
					}
				}
				break;
			}
			case CT_DOUBLE_COMPLEX:
			{
				const dcomplex* tdata = (const dcomplex*)t->data + ot;
				dcomplex*       rdata =       (dcomplex*)r->data + or;
				if (conjugate)
				{
					for (ct_long j = 0; j < n; j++)
					{
						rdata[j*stride] = conj(tdata[j]);
					}
				}
				else
				{
					for (ct_long j = 0; j < n; j++)
					{
						rdata[j*stride] = tdata[j];
					}
				}
				break;
			}
			default:
			{
				// unknown data type
				assert(false);
			}
		}

		// advance index of tensor 't' by dp_eff.dim[dp_eff.ndim - 1] elements
		next_tensor_index(dp_eff.ndim - 1, dp_eff.dim, index_t);
	}

	// clean up
	ct_free(rdim_eff);
	ct_free(dp_eff.perm);
	ct_free(dp_eff.dim);
	ct_free(index_r);
	ct_free(index_t);

	#else

	assert(t->ctx == r->ctx);

	// check dimensions of new tensor 'r' (the GPU function also verifies that 'perm' is a valid permutation)
	assert(is_permutation(perm, t->ndim));
	for (int i = 0; i < t->ndim; i++) {
		assert(r->dim[i] == t->dim[perm[i]]);
	}

	const int ret = conjugate ?
		mojo_gpu_conjugate_transpose(t->ctx, t->dtype, t->ndim, perm, t->dim, t->data, r->data) :
		mojo_gpu_transpose(t->ctx, t->dtype, t->ndim, perm, t->dim, t->data, r->data);
	if (ret < 0) {
		logerror("GPU function for transposing a tensor failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Generalized transpose of a tensor 't' such that
/// the i-th axis in the output tensor 'r' is the perm[i]-th axis of the input tensor 't'.
/// 'r' must have been allocated beforehand.
///
void dense_tensor_transpose_fill(const int* restrict perm, const struct dense_tensor* restrict t, struct dense_tensor* restrict r)
{
	dense_tensor_transpose_optional_conjugate_fill(perm, t, false, r);
}


//________________________________________________________________________________________________________________________
///
/// \brief Generalized conjugate transpose of a tensor 't' such that
/// the i-th axis in the output tensor 'r' is the perm[i]-th axis of the input tensor 't',
/// with transposition and complex conjugation performed in a single pass.
/// 'r' must have been allocated beforehand.
///
void dense_tensor_conjugate_transpose_fill(const int* restrict perm, const struct dense_tensor* restrict t, struct dense_tensor* restrict r)
{
	dense_tensor_transpose_optional_conjugate_fill(perm, t, true, r);
}


//________________________________________________________________________________________________________________________
///
/// \brief Generalized conjugate transpose of a tensor 't' such that
/// the i-th axis in the output tensor 'r' is the perm[i]-th axis of the input tensor 't'.
///
/// Memory will be allocated for 'r'.
///
void dense_tensor_conjugate_transpose(const int* restrict perm, const struct dense_tensor* restrict t, struct dense_tensor* restrict r)
{
	allocate_transposed_dense_tensor(perm, t, r);
	dense_tensor_conjugate_transpose_fill(perm, t, r);
}


//________________________________________________________________________________________________________________________
///
/// \brief Slice an axis of the tensor by selecting logical indices 'ind' along this axis.
///
/// Indices 'ind' can be duplicate and need not be sorted.
/// Memory will be allocated for 'r'.
///
void dense_tensor_slice(const struct dense_tensor* restrict t, const int i_ax, const ct_long* ind, const ct_long nind, struct dense_tensor* restrict r)
{
	assert(0 <= i_ax && i_ax < t->ndim);
	assert(nind > 0);

	// allocate the 'r' tensor
	ct_long* rdim = ct_malloc(t->ndim * sizeof(ct_long));
	memcpy(rdim, t->dim, t->ndim * sizeof(ct_long));
	rdim[i_ax] = nind;
	allocate_dense_tensor(CT_GPU_CTX_ARG(t->ctx) t->dtype, t->ndim, rdim, r);
	ct_free(rdim);

	dense_tensor_slice_fill(t, i_ax, ind, nind, r);
}


//________________________________________________________________________________________________________________________
///
/// \brief Slice an axis of the tensor by selecting indices 'ind' along this axis.
///
/// Indices 'ind' can be duplicate and need not be sorted.
/// 'r' must have been allocated beforehand.
///
void dense_tensor_slice_fill(const struct dense_tensor* restrict t, const int i_ax, const ct_long* ind, const ct_long nind, struct dense_tensor* restrict r)
{
	assert(0 <= i_ax && i_ax < t->ndim);
	assert(nind > 0);
	assert(r->dim[i_ax] == nind);

	// leading dimension of 't' and 'r'
	const ct_long ld = integer_product(t->dim, i_ax);
	// trailing dimension of 't' and 'r'
	const ct_long td = integer_product(&t->dim[i_ax + 1], t->ndim - (i_ax + 1));

	#ifndef CT_ENABLE_GPU

	const ct_long stride = td * sizeof_numeric_type(t->dtype);
	for (ct_long j = 0; j < ld; j++)
	{
		for (ct_long k = 0; k < nind; k++)
		{
			assert(0 <= ind[k] && ind[k] < t->dim[i_ax]);
			// casting to int8_t* to ensure that pointer arithmetic is performed in terms of bytes
			memcpy((int8_t*)r->data + (j * nind + k) * stride, (int8_t*)t->data + (j * t->dim[i_ax] + ind[k]) * stride, stride);
		}
	}

	#else

	assert(t->ctx == r->ctx);

	// the GPU function also verifies that the indices are within range
	const int ret = mojo_gpu_slice(t->ctx, t->dtype, ld, t->dim[i_ax], td, nind, ind, t->data, r->data);
	if (ret < 0) {
		logerror("GPU function for slicing a tensor failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Slice an axis of the tensor by selecting indices 'ind' along this axis, and pointwise-multiply the entries along this axis by the vector 's'.
///
/// Indices 'ind' can be duplicate and need not be sorted.
/// Memory will be allocated for 'r'.
///
void dense_tensor_slice_scale(const struct dense_tensor* restrict t, const int i_ax, const ct_long* ind, const struct dense_tensor* restrict s, struct dense_tensor* restrict r)
{
	assert(0 <= i_ax && i_ax < t->ndim);
	// 's' must be a vector
	assert(s->ndim == 1);

	// allocate the 'r' tensor
	ct_long* rdim = ct_malloc(t->ndim * sizeof(ct_long));
	memcpy(rdim, t->dim, t->ndim * sizeof(ct_long));
	rdim[i_ax] = s->dim[0];
	allocate_dense_tensor(CT_GPU_CTX_ARG(t->ctx) t->dtype, t->ndim, rdim, r);
	ct_free(rdim);

	dense_tensor_slice_scale_fill(t, i_ax, ind, s, r);
}


//________________________________________________________________________________________________________________________
///
/// \brief Slice an axis of the tensor by selecting indices 'ind' along this axis, and pointwise-multiply the entries along this axis by the vector 's'.
///
/// Indices 'ind' can be duplicate and need not be sorted.
/// 'r' must have been allocated beforehand.
///
void dense_tensor_slice_scale_fill(const struct dense_tensor* restrict t, const int i_ax, const ct_long* ind, const struct dense_tensor* restrict s, struct dense_tensor* restrict r)
{
	assert(0 <= i_ax && i_ax < t->ndim);
	// 's' must be a vector
	assert(s->ndim == 1);
	assert(s->dtype == t->dtype || s->dtype == numeric_real_type(t->dtype));
	assert(r->ndim == t->ndim);
	assert(r->dim[i_ax] == s->dim[0]);

	const ct_long nind = s->dim[0];

	// leading dimension of 't' and 'r'
	const ct_long ld = integer_product(t->dim, i_ax);
	// trailing dimension of 't' and 'r'
	const ct_long td = integer_product(&t->dim[i_ax + 1], t->ndim - (i_ax + 1));

	#ifndef CT_ENABLE_GPU

	switch (t->dtype)
	{
		case CT_SINGLE_REAL:
		{
			const float* tdata = t->data;
			const float* sdata = s->data;
			float*       rdata = r->data;

			for (ct_long i = 0; i < ld; i++)
			{
				for (ct_long j = 0; j < nind; j++)
				{
					assert(0 <= ind[j] && ind[j] < t->dim[i_ax]);
					for (ct_long k = 0; k < td; k++)
					{
						rdata[(i * nind + j) * td + k] = sdata[j] * tdata[(i * t->dim[i_ax] + ind[j]) * td + k];
					}
				}
			}

			break;
		}
		case CT_DOUBLE_REAL:
		{
			const double* tdata = t->data;
			const double* sdata = s->data;
			double*       rdata = r->data;

			for (ct_long i = 0; i < ld; i++)
			{
				for (ct_long j = 0; j < nind; j++)
				{
					assert(0 <= ind[j] && ind[j] < t->dim[i_ax]);
					for (ct_long k = 0; k < td; k++)
					{
						rdata[(i * nind + j) * td + k] = sdata[j] * tdata[(i * t->dim[i_ax] + ind[j]) * td + k];
					}
				}
			}

			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			const scomplex* tdata = t->data;
			scomplex*       rdata = r->data;

			if (s->dtype == CT_SINGLE_COMPLEX)
			{
				const scomplex* sdata = s->data;

				for (ct_long i = 0; i < ld; i++)
				{
					for (ct_long j = 0; j < nind; j++)
					{
						assert(0 <= ind[j] && ind[j] < t->dim[i_ax]);
						for (ct_long k = 0; k < td; k++)
						{
							rdata[(i * nind + j) * td + k] = sdata[j] * tdata[(i * t->dim[i_ax] + ind[j]) * td + k];
						}
					}
				}
			}
			else
			{
				assert(s->dtype == CT_SINGLE_REAL);
				const float* sdata = s->data;

				for (ct_long i = 0; i < ld; i++)
				{
					for (ct_long j = 0; j < nind; j++)
					{
						assert(0 <= ind[j] && ind[j] < t->dim[i_ax]);
						for (ct_long k = 0; k < td; k++)
						{
							rdata[(i * nind + j) * td + k] = sdata[j] * tdata[(i * t->dim[i_ax] + ind[j]) * td + k];
						}
					}
				}
			}

			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			const dcomplex* tdata = t->data;
			dcomplex*       rdata = r->data;

			if (s->dtype == CT_DOUBLE_COMPLEX)
			{
				const dcomplex* sdata = s->data;

				for (ct_long i = 0; i < ld; i++)
				{
					for (ct_long j = 0; j < nind; j++)
					{
						assert(0 <= ind[j] && ind[j] < t->dim[i_ax]);
						for (ct_long k = 0; k < td; k++)
						{
							rdata[(i * nind + j) * td + k] = sdata[j] * tdata[(i * t->dim[i_ax] + ind[j]) * td + k];
						}
					}
				}
			}
			else
			{
				assert(s->dtype == CT_DOUBLE_REAL);
				const double* sdata = s->data;

				for (ct_long i = 0; i < ld; i++)
				{
					for (ct_long j = 0; j < nind; j++)
					{
						assert(0 <= ind[j] && ind[j] < t->dim[i_ax]);
						for (ct_long k = 0; k < td; k++)
						{
							rdata[(i * nind + j) * td + k] = sdata[j] * tdata[(i * t->dim[i_ax] + ind[j]) * td + k];
						}
					}
				}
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

	assert(t->ctx == s->ctx);
	assert(t->ctx == r->ctx);

	// the GPU function also verifies that the indices are within range
	const int ret = mojo_gpu_slice_scale(t->ctx, t->dtype, s->dtype, ld, t->dim[i_ax], td, nind, ind, s->data, t->data, r->data);
	if (ret < 0) {
		logerror("GPU function for slicing and scaling a tensor failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Pad a tensor with zeros according to the specified leading and trailing padding width for each axis.
///
void dense_tensor_pad_zeros(const struct dense_tensor* restrict t, const ct_long* restrict pad_before, const ct_long* restrict pad_after, struct dense_tensor* restrict r)
{
	int ndim_eff = 0;
	for (int i = 0; i < t->ndim; i++)
	{
		assert(pad_before[i] >= 0 && pad_after[i] >= 0);
		if (pad_before[i] > 0 || pad_after[i] > 0) {
			ndim_eff = i + 1;
		}
	}
	if (ndim_eff == 0) {
		// nothing to pad
		copy_dense_tensor(t, r);
		return;
	}

	// dimensions of new tensor
	ct_long* rdim = ct_malloc(t->ndim * sizeof(ct_long));
	for (int i = 0; i < t->ndim; i++) {
		rdim[i] = pad_before[i] + t->dim[i] + pad_after[i];
	}

	#ifndef CT_ENABLE_GPU

	allocate_zero_dense_tensor(t->dtype, t->ndim, rdim, r);

	ct_free(rdim);

	// leading dimensions
	const ct_long ld = integer_product(t->dim, ndim_eff - 1);
	// trailing dimensions times data type size
	const ct_long tdd = integer_product(&t->dim[ndim_eff], t->ndim - ndim_eff) * sizeof_numeric_type(t->dtype);

	const ct_long stride = t->dim[ndim_eff - 1] * tdd;

	ct_long* index_t = ct_calloc(ndim_eff, sizeof(ct_long));
	ct_long* index_r = ct_calloc(ndim_eff, sizeof(ct_long));
	for (ct_long ot = 0; ot < ld; ot++, next_tensor_index(ndim_eff - 1, t->dim, index_t))
	{
		for (int i = 0; i < ndim_eff; i++) {
			index_r[i] = pad_before[i] + index_t[i];
		}
		const ct_long or = tensor_index_to_offset(ndim_eff, r->dim, index_r);
		memcpy((int8_t*)r->data + or * tdd,
		       (int8_t*)t->data + ot * stride, stride);
	}

	ct_free(index_r);
	ct_free(index_t);

	#else

	// the GPU function sets the padding entries to zero
	allocate_dense_tensor(CT_GPU_CTX_ARG(t->ctx) t->dtype, t->ndim, rdim, r);

	ct_free(rdim);

	const int ret = mojo_gpu_pad_zeros(t->ctx, t->dtype, t->ndim, t->dim, pad_before, pad_after, t->data, r->data);
	if (ret < 0) {
		logerror("GPU function for padding a tensor with zeros failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Type-cast the entries of a tensor and store them in a newly allocated output tensor.
///
void dense_tensor_cast_dtype(const struct dense_tensor* restrict t, const enum numeric_type target_dtype, struct dense_tensor* restrict r)
{
	allocate_dense_tensor(CT_GPU_CTX_ARG(t->ctx) target_dtype, t->ndim, t->dim, r);

	#ifndef CT_ENABLE_GPU

	memcast_dtype(r->data, r->dtype, t->data, t->dtype, dense_tensor_num_elements(t));

	#else

	const int ret = mojo_gpu_cast_dtype(t->ctx, r->dtype, t->dtype, dense_tensor_num_elements(t), t->data, r->data);
	if (ret < 0) {
		logerror("GPU function for type-casting a tensor failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Broadcast the entries of 't' to a new tensor with additional leading dimensions.
///
void dense_tensor_broadcast(const struct dense_tensor* restrict t, const int ndim_add, const ct_long* dim_add, struct dense_tensor* restrict r)
{
	assert(ndim_add >= 0);

	// allocate 'r'
	{
		const int ndim_r = ndim_add + t->ndim;
		ct_long* dim_r = ct_malloc(ndim_r * sizeof(ct_long));
		memcpy(dim_r, dim_add, ndim_add * sizeof(ct_long));
		memcpy(dim_r + ndim_add, t->dim, t->ndim * sizeof(ct_long));

		allocate_dense_tensor(CT_GPU_CTX_ARG(t->ctx) t->dtype, ndim_r, dim_r, r);

		ct_free(dim_r);
	}

	dense_tensor_broadcast_fill(t, r);
}


//________________________________________________________________________________________________________________________
///
/// \brief Broadcast the entries of 't' to 'r'.
///
/// The dimensions of 't' must agree with the trailing dimensions of 'r'.
/// 'r' must have been allocated beforehand.
///
void dense_tensor_broadcast_fill(const struct dense_tensor* restrict t, struct dense_tensor* restrict r)
{
	assert(t->dtype == r->dtype);

	const int ndim_diff = r->ndim - t->ndim;
	assert(ndim_diff >= 0);

	// check dimension compatibility
	for (int i = 0; i < t->ndim; i++) {
		assert(t->dim[i] == r->dim[ndim_diff + i]);
	}

	const ct_long nt  = dense_tensor_num_elements(t);
	const ct_long ldr = integer_product(r->dim, ndim_diff);

	#ifndef CT_ENABLE_GPU

	const size_t dtype_size = sizeof_numeric_type(t->dtype);

	for (ct_long j = 0; j < ldr; j++)
	{
		// casting to int8_t* to ensure that pointer arithmetic is performed in terms of bytes
		memcpy((int8_t*)r->data + (j*nt) * dtype_size, t->data, nt * dtype_size);
	}

	#else

	assert(t->ctx == r->ctx);

	const int ret = mojo_gpu_broadcast(t->ctx, t->dtype, ldr, nt, t->data, r->data);
	if (ret < 0) {
		logerror("GPU function for broadcasting a tensor failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Scalar multiply and add two tensors: t = alpha*s + t; dimensions and data types of s and t must agree,
/// and alpha must be of the same data type as tensor entries.
///
void dense_tensor_scalar_multiply_add(const void* alpha, const struct dense_tensor* restrict s, struct dense_tensor* restrict t)
{
	// data types must agree
	assert(s->dtype == t->dtype);

	const ct_long nelem = dense_tensor_num_elements(s);

	assert(s->ndim == t->ndim);
	assert(nelem == dense_tensor_num_elements(t));

	#ifndef CT_ENABLE_GPU

	switch (t->dtype)
	{
		case CT_SINGLE_REAL:
		{
			cblas_saxpy(nelem, *((float*)alpha), s->data, 1, t->data, 1);
			break;
		}
		case CT_DOUBLE_REAL:
		{
			cblas_daxpy(nelem, *((double*)alpha), s->data, 1, t->data, 1);
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			cblas_caxpy(nelem, alpha, s->data, 1, t->data, 1);
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			cblas_zaxpy(nelem, alpha, s->data, 1, t->data, 1);
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}

	#else

	assert(s->ctx == t->ctx);

	const int ret = mojo_gpu_axpy(t->ctx, t->dtype, nelem, alpha, s->data, t->data);
	if (ret < 0) {
		logerror("GPU function for scalar multiplication and addition of tensors failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Pointwise multiplication of two tensors, using broadcasting.
/// The output tensor 'r' has the same data type and dimension as 's'.
/// The dimensions of 's' and 't' (starting from the leading or trailing dimension depending on 'axrange') must match.
///
/// Memory will be allocated for 'r'.
///
void dense_tensor_multiply_pointwise(const struct dense_tensor* restrict s, const struct dense_tensor* restrict t, const enum tensor_axis_range axrange, struct dense_tensor* restrict r)
{
	// allocate 'r' with same type and dimension as 's'
	allocate_dense_tensor(CT_GPU_CTX_ARG(s->ctx) s->dtype, s->ndim, s->dim, r);

	dense_tensor_multiply_pointwise_fill(s, t, axrange, r);
}


//________________________________________________________________________________________________________________________
///
/// \brief Pointwise multiplication of two tensors, using broadcasting.
/// The output tensor 'r' has the same data type and dimension as 's'.
/// The dimensions of 's' and 't' (starting from the leading or trailing dimension depending on 'axrange') must match.
///
/// 'r' must have been allocated beforehand.
///
void dense_tensor_multiply_pointwise_fill(const struct dense_tensor* restrict s, const struct dense_tensor* restrict t, const enum tensor_axis_range axrange, struct dense_tensor* restrict r)
{
	assert(s->dtype == t->dtype || numeric_real_type(s->dtype) == t->dtype);
	assert(s->dtype == r->dtype);
	assert(s->ndim  == r->ndim);
	for (int i = 0; i < s->ndim; i++) {
		assert(s->dim[i] == r->dim[i]);
	}

	const int ndim_diff = s->ndim - t->ndim;
	assert(ndim_diff >= 0);

	#ifndef CT_ENABLE_GPU

	if (axrange == TENSOR_AXIS_RANGE_LEADING)
	{
		// check dimension compatibility
		for (int i = 0; i < t->ndim; i++) {
			assert(t->dim[i] == s->dim[i]);
		}

		const ct_long nt = dense_tensor_num_elements(t);
		const ct_long tds = integer_product(&s->dim[t->ndim], ndim_diff);

		switch (s->dtype)
		{
			case CT_SINGLE_REAL:
			{
				const float* sdata = s->data;
				const float* tdata = t->data;
				float*       rdata = r->data;
				for (ct_long j = 0; j < nt; j++)
				{
					for (ct_long k = 0; k < tds; k++)
					{
						rdata[j*tds + k] = sdata[j*tds + k] * tdata[j];
					}
				}
				break;
			}
			case CT_DOUBLE_REAL:
			{
				const double* sdata = s->data;
				const double* tdata = t->data;
				double*       rdata = r->data;
				for (ct_long j = 0; j < nt; j++)
				{
					for (ct_long k = 0; k < tds; k++)
					{
						rdata[j*tds + k] = sdata[j*tds + k] * tdata[j];
					}
				}
				break;
			}
			case CT_SINGLE_COMPLEX:
			{
				const scomplex* sdata = s->data;
				scomplex*       rdata = r->data;
				if (t->dtype == CT_SINGLE_COMPLEX)
				{
					const scomplex* tdata = t->data;
					for (ct_long j = 0; j < nt; j++)
					{
						for (ct_long k = 0; k < tds; k++)
						{
							rdata[j*tds + k] = sdata[j*tds + k] * tdata[j];
						}
					}
				}
				else
				{
					assert(t->dtype == CT_SINGLE_REAL);
					const float* tdata = t->data;
					for (ct_long j = 0; j < nt; j++)
					{
						for (ct_long k = 0; k < tds; k++)
						{
							rdata[j*tds + k] = sdata[j*tds + k] * tdata[j];
						}
					}
				}
				break;
			}
			case CT_DOUBLE_COMPLEX:
			{
				const dcomplex* sdata = s->data;
				dcomplex*       rdata = r->data;
				if (t->dtype == CT_DOUBLE_COMPLEX)
				{
					const dcomplex* tdata = t->data;
					for (ct_long j = 0; j < nt; j++)
					{
						for (ct_long k = 0; k < tds; k++)
						{
							rdata[j*tds + k] = sdata[j*tds + k] * tdata[j];
						}
					}
				}
				else
				{
					assert(t->dtype == CT_DOUBLE_REAL);
					const double* tdata = t->data;
					for (ct_long j = 0; j < nt; j++)
					{
						for (ct_long k = 0; k < tds; k++)
						{
							rdata[j*tds + k] = sdata[j*tds + k] * tdata[j];
						}
					}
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
	else
	{
		assert(axrange == TENSOR_AXIS_RANGE_TRAILING);

		// check dimension compatibility
		for (int i = 0; i < t->ndim; i++) {
			assert(t->dim[i] == s->dim[ndim_diff + i]);
		}

		const ct_long nt = dense_tensor_num_elements(t);
		const ct_long lds = integer_product(s->dim, ndim_diff);

		switch (s->dtype)
		{
			case CT_SINGLE_REAL:
			{
				const float* sdata = s->data;
				const float* tdata = t->data;
				float*       rdata = r->data;
				for (ct_long j = 0; j < lds; j++)
				{
					for (ct_long k = 0; k < nt; k++)
					{
						rdata[j*nt + k] = sdata[j*nt + k] * tdata[k];
					}
				}
				break;
			}
			case CT_DOUBLE_REAL:
			{
				const double* sdata = s->data;
				const double* tdata = t->data;
				double*       rdata = r->data;
				for (ct_long j = 0; j < lds; j++)
				{
					for (ct_long k = 0; k < nt; k++)
					{
						rdata[j*nt + k] = sdata[j*nt + k] * tdata[k];
					}
				}
				break;
			}
			case CT_SINGLE_COMPLEX:
			{
				const scomplex* sdata = s->data;
				scomplex*       rdata = r->data;
				if (t->dtype == CT_SINGLE_COMPLEX)
				{
					const scomplex* tdata = t->data;
					for (ct_long j = 0; j < lds; j++)
					{
						for (ct_long k = 0; k < nt; k++)
						{
							rdata[j*nt + k] = sdata[j*nt + k] * tdata[k];
						}
					}
				}
				else
				{
					assert(t->dtype == CT_SINGLE_REAL);
					const float* tdata = t->data;
					for (ct_long j = 0; j < lds; j++)
					{
						for (ct_long k = 0; k < nt; k++)
						{
							rdata[j*nt + k] = sdata[j*nt + k] * tdata[k];
						}
					}
				}
				break;
			}
			case CT_DOUBLE_COMPLEX:
			{
				const dcomplex* sdata = s->data;
				dcomplex*       rdata = r->data;
				if (t->dtype == CT_DOUBLE_COMPLEX)
				{
					const dcomplex* tdata = t->data;
					for (ct_long j = 0; j < lds; j++)
					{
						for (ct_long k = 0; k < nt; k++)
						{
							rdata[j*nt + k] = sdata[j*nt + k] * tdata[k];
						}
					}
				}
				else
				{
					assert(t->dtype == CT_DOUBLE_REAL);
					const double* tdata = t->data;
					for (ct_long j = 0; j < lds; j++)
					{
						for (ct_long k = 0; k < nt; k++)
						{
							rdata[j*nt + k] = sdata[j*nt + k] * tdata[k];
						}
					}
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

	#else

	assert(s->ctx == t->ctx);
	assert(s->ctx == r->ctx);

	const ct_long nt = dense_tensor_num_elements(t);

	// interpret 's' as m x nt x k array, with 't' broadcast along the leading and trailing axes
	ct_long m, k;
	if (axrange == TENSOR_AXIS_RANGE_LEADING)
	{
		// check dimension compatibility
		for (int i = 0; i < t->ndim; i++) {
			assert(t->dim[i] == s->dim[i]);
		}
		m = 1;
		k = integer_product(&s->dim[t->ndim], ndim_diff);
	}
	else
	{
		assert(axrange == TENSOR_AXIS_RANGE_TRAILING);
		// check dimension compatibility
		for (int i = 0; i < t->ndim; i++) {
			assert(t->dim[i] == s->dim[ndim_diff + i]);
		}
		m = integer_product(s->dim, ndim_diff);
		k = 1;
	}

	const int ret = mojo_gpu_multiply_pointwise(s->ctx, s->dtype, t->dtype, m, nt, k, s->data, t->data, r->data);
	if (ret < 0) {
		logerror("GPU function for pointwise multiplication of tensors failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Multiply the 'i_ax_start, ..., i_ax_start + ndim_mult - 1' axes of 's' with the leading or trailing axes of 't', preserving the overall dimension ordering of 's'.
///
void dense_tensor_multiply_axes(const struct dense_tensor* restrict s, const int i_ax_start, const struct dense_tensor* restrict t, const enum tensor_axis_range axrange_t, const int ndim_mult, struct dense_tensor* restrict r)
{
	// data types must agree
	assert(s->dtype == t->dtype);

	assert(ndim_mult >= 1);
	// 't' must have a degree of at least 'ndim_mult'
	assert(t->ndim >= ndim_mult);
	// to-be contracted axes indices must be valid for 's'
	assert(0 <= i_ax_start && i_ax_start + ndim_mult <= s->ndim);
	// to-be contracted dimensions must match
	for (int i = 0; i < ndim_mult; i++) {
		assert(s->dim[i_ax_start + i] == t->dim[axrange_t == TENSOR_AXIS_RANGE_LEADING ? i : t->ndim - ndim_mult + i]);
	}

	// allocate output tensor
	{
		ct_long* rdim = ct_malloc((s->ndim + t->ndim - 2*ndim_mult) * sizeof(ct_long));
		memcpy( rdim, s->dim, i_ax_start * sizeof(ct_long));
		memcpy(&rdim[i_ax_start], &t->dim[axrange_t == TENSOR_AXIS_RANGE_LEADING ? ndim_mult : 0], (t->ndim - ndim_mult) * sizeof(ct_long));
		memcpy(&rdim[i_ax_start + t->ndim - ndim_mult], &s->dim[i_ax_start + ndim_mult], (s->ndim - i_ax_start - ndim_mult) * sizeof(ct_long));
		allocate_dense_tensor(CT_GPU_CTX_ARG(s->ctx) s->dtype, s->ndim + t->ndim - 2*ndim_mult, rdim, r);
		ct_free(rdim);
	}

	dense_tensor_multiply_axes_update(numeric_one(s->dtype), s, i_ax_start, t, axrange_t, ndim_mult, numeric_zero(s->dtype), r);
}


//________________________________________________________________________________________________________________________
///
/// \brief Multiply the 'i_ax_start, ..., i_ax_start + ndim_mult - 1' axes of 's' with the leading or trailing axes of 't', preserving the overall dimension ordering of 's',
/// scale by 'alpha' and add result to 'r' scaled by beta: r <- alpha * s @ t + beta * r.
///
/// Assuming that 'r' has the appropriate dimensions.
///
void dense_tensor_multiply_axes_update(const void* alpha, const struct dense_tensor* restrict s, const int i_ax_start, const struct dense_tensor* restrict t, const enum tensor_axis_range axrange_t, const int ndim_mult, const void* beta, struct dense_tensor* restrict r)
{
	// data types must agree
	assert(s->dtype == t->dtype);
	assert(s->dtype == r->dtype);

	assert(ndim_mult >= 1);
	// 't' must have a degree of at least 'ndim_mult'
	assert(t->ndim >= ndim_mult);
	// to-be contracted axes indices must be valid for 's'
	assert(0 <= i_ax_start && i_ax_start + ndim_mult <= s->ndim);
	// to-be contracted dimensions must match
	for (int i = 0; i < ndim_mult; i++) {
		assert(s->dim[i_ax_start + i] == t->dim[axrange_t == TENSOR_AXIS_RANGE_LEADING ? i : t->ndim - ndim_mult + i]);
	}
	// 'r' must have appropriate degree and dimensions
	assert(r->ndim == s->ndim + t->ndim - 2*ndim_mult);
	for (int i = 0; i < i_ax_start; i++) {
		assert(r->dim[i] == s->dim[i]);
	}
	for (int i = 0; i < t->ndim - ndim_mult; i++) {
		assert(r->dim[i_ax_start + i] == t->dim[(axrange_t == TENSOR_AXIS_RANGE_LEADING ? ndim_mult : 0) + i]);
	}
	for (int i = i_ax_start + ndim_mult; i < s->ndim; i++) {
		assert(r->dim[t->ndim - 2*ndim_mult + i] == s->dim[i]);
	}

	// outer dimension of 's' and 'r' as a matrix
	const ct_long dim_outer = integer_product(s->dim, i_ax_start);
	const ct_long m = integer_product(&r->dim[i_ax_start], t->ndim - ndim_mult);
	const ct_long k = integer_product(&s->dim[i_ax_start], ndim_mult);
	const ct_long n = integer_product(&s->dim[i_ax_start + ndim_mult], s->ndim - i_ax_start - ndim_mult);

	#ifndef CT_ENABLE_GPU

	// inner dimension of 's' as a matrix
	const ct_long dim_inner_s = integer_product(&s->dim[i_ax_start], s->ndim - i_ax_start);
	// inner dimension of 'r' as a matrix
	const ct_long dim_inner_r = integer_product(&r->dim[i_ax_start], r->ndim - i_ax_start);
	// trailing dimension of 't' as a matrix
	const ct_long tdt = (axrange_t == TENSOR_AXIS_RANGE_LEADING ? integer_product(&t->dim[ndim_mult], t->ndim - ndim_mult) : integer_product(&t->dim[t->ndim - ndim_mult], ndim_mult));

	const int transa = (axrange_t == TENSOR_AXIS_RANGE_LEADING ? CblasTrans : CblasNoTrans);

	switch (s->dtype)
	{
		case CT_SINGLE_REAL:
		{
			const float* sdata = s->data;
			float*       rdata = r->data;
			for (ct_long j = 0; j < dim_outer; j++)
			{
				cblas_sgemm(CblasRowMajor, transa, CblasNoTrans, m, n, k, *((float*)alpha), t->data, tdt, &sdata[j*dim_inner_s], n, *((float*)beta), &rdata[j*dim_inner_r], n);
			}
			break;
		}
		case CT_DOUBLE_REAL:
		{
			const double* sdata = s->data;
			double*       rdata = r->data;
			for (ct_long j = 0; j < dim_outer; j++)
			{
				cblas_dgemm(CblasRowMajor, transa, CblasNoTrans, m, n, k, *((double*)alpha), t->data, tdt, &sdata[j*dim_inner_s], n, *((double*)beta), &rdata[j*dim_inner_r], n);
			}
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			const scomplex* sdata = s->data;
			scomplex*       rdata = r->data;
			for (ct_long j = 0; j < dim_outer; j++)
			{
				cblas_cgemm(CblasRowMajor, transa, CblasNoTrans, m, n, k, alpha, t->data, tdt, &sdata[j*dim_inner_s], n, beta, &rdata[j*dim_inner_r], n);
			}
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			const dcomplex* sdata = s->data;
			dcomplex*       rdata = r->data;
			for (ct_long j = 0; j < dim_outer; j++)
			{
				cblas_zgemm(CblasRowMajor, transa, CblasNoTrans, m, n, k, alpha, t->data, tdt, &sdata[j*dim_inner_s], n, beta, &rdata[j*dim_inner_r], n);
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

	assert(s->ctx == t->ctx);
	assert(s->ctx == r->ctx);

	mojo_gpu_context* ctx = s->ctx;
	const size_t dtype_size = sizeof_numeric_type(s->dtype);
	int ret = 0;

	// 't' as m x k matrix, or as k x m matrix (transposed) for multiplication with the leading axes of 't'
	const int trans_t = (axrange_t == TENSOR_AXIS_RANGE_LEADING);

	if (dim_outer == 1)
	{
		// single matrix multiplication r <- alpha * op(t) @ s + beta * r
		ret = mojo_gpu_gemm(ctx, s->dtype, trans_t, 0, m, n, k, alpha, t->data, s->data, beta, r->data);
	}
	else
	{
		// map the batch of matrix multiplications to a single matrix multiplication:
		// interpret 's' as dim_outer x k x n and 'r' as dim_outer x m x n array, permute the leading two axes,
		// and compute r' <- alpha * op(t) @ s' + beta * r', with s' and r' as k x (dim_outer * n) and m x (dim_outer * n) matrices
		// (the permutations are not required if k == 1 or m == 1, respectively)
		const int perm[3] = { 1, 0, 2 };
		const bool beta_zero = (memcmp(beta, numeric_zero(s->dtype), dtype_size) == 0);

		mojo_gpu_tensor* s_tp = NULL;
		const mojo_gpu_tensor* smat = s->data;
		if (k > 1)
		{
			s_tp = mojo_gpu_tensor_malloc(ctx, dim_outer * k * n * dtype_size);
			const ct_long sdim3[3] = { dim_outer, k, n };
			ret = (s_tp == NULL ? -1 : mojo_gpu_transpose(ctx, s->dtype, 3, perm, sdim3, s->data, s_tp));
			smat = s_tp;
		}

		mojo_gpu_tensor* r_tp = NULL;
		mojo_gpu_tensor* rmat = r->data;
		if (ret == 0 && m > 1)
		{
			r_tp = mojo_gpu_tensor_malloc(ctx, dim_outer * m * n * dtype_size);
			ret = (r_tp == NULL ? -1 : 0);
			if (ret == 0 && !beta_zero)
			{
				// previous entries of 'r' are only accessed for beta != 0
				const ct_long rdim3[3] = { dim_outer, m, n };
				ret = mojo_gpu_transpose(ctx, s->dtype, 3, perm, rdim3, r->data, r_tp);
			}
			rmat = r_tp;
		}

		if (ret == 0) {
			ret = mojo_gpu_gemm(ctx, s->dtype, trans_t, 0, m, dim_outer * n, k, alpha, t->data, smat, beta, rmat);
		}

		if (ret == 0 && m > 1)
		{
			// permute back to dim_outer x m x n
			const ct_long rdim3_tp[3] = { m, dim_outer, n };
			ret = mojo_gpu_transpose(ctx, s->dtype, 3, perm, rdim3_tp, r_tp, r->data);
		}

		// temporary GPU tensors are released in stream order after the enqueued operations
		mojo_gpu_tensor_free(ctx, r_tp, dim_outer * m * n * dtype_size);
		mojo_gpu_tensor_free(ctx, s_tp, dim_outer * k * n * dtype_size);
	}

	if (ret < 0) {
		logerror("GPU function for multiplying tensor axes failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Multiply (leading or trailing) 'ndim_mult' axes in 's' by 'ndim_mult' axes in 't', scale by 'alpha', and store result in 'r'.
/// Whether to use leading or trailing axes is specified by axis range.
///
/// Memory will be allocated for 'r'.
///
void dense_tensor_dot(const void* alpha, const struct dense_tensor* restrict s, const enum tensor_axis_range axrange_s, const struct dense_tensor* restrict t, const enum tensor_axis_range axrange_t, const int ndim_mult, struct dense_tensor* restrict r)
{
	// data types must agree
	assert(s->dtype == t->dtype);

	assert(ndim_mult >= 1);
	assert(s->ndim >= ndim_mult && t->ndim >= ndim_mult);
	for (int i = 0; i < ndim_mult; i++)
	{
		assert(s->dim[(axrange_s == TENSOR_AXIS_RANGE_LEADING ? 0 : s->ndim - ndim_mult) + i]
		    == t->dim[(axrange_t == TENSOR_AXIS_RANGE_LEADING ? 0 : t->ndim - ndim_mult) + i]);
	}

	// dimensions of new tensor 'r'
	const int ndimr = s->ndim + t->ndim - 2*ndim_mult;
	ct_long* rdim = ct_malloc(ndimr * sizeof(ct_long));
	const int offset_s = (axrange_s == TENSOR_AXIS_RANGE_LEADING ? ndim_mult : 0);
	const int offset_t = (axrange_t == TENSOR_AXIS_RANGE_LEADING ? ndim_mult : 0);
	for (int i = 0; i < s->ndim - ndim_mult; i++)
	{
		rdim[i] = s->dim[offset_s + i];
	}
	for (int i = 0; i < t->ndim - ndim_mult; i++)
	{
		rdim[(s->ndim - ndim_mult) + i] = t->dim[offset_t + i];
	}
	// create new tensor 'r'
	allocate_dense_tensor(CT_GPU_CTX_ARG(s->ctx) s->dtype, ndimr, rdim, r);
	ct_free(rdim);

	const int nlds = (axrange_s == TENSOR_AXIS_RANGE_LEADING ? ndim_mult : s->ndim - ndim_mult);
	const int nldt = (axrange_t == TENSOR_AXIS_RANGE_LEADING ? ndim_mult : t->ndim - ndim_mult);

	// leading dimension of 's' as a matrix
	const ct_long lds = integer_product(s->dim, nlds);
	// trailing dimension of 's' as a matrix
	const ct_long tds = integer_product(&s->dim[nlds], s->ndim - nlds);

	// leading dimension of 't' as a matrix
	const ct_long ldt = integer_product(t->dim, nldt);
	// trailing dimension of 't' as a matrix
	const ct_long tdt = integer_product(&t->dim[nldt], t->ndim - nldt);

	// matrix-matrix multiplication
	const ct_long m = (axrange_s == TENSOR_AXIS_RANGE_LEADING ? tds : lds);
	const ct_long n = (axrange_t == TENSOR_AXIS_RANGE_LEADING ? tdt : ldt);
	const ct_long k = (axrange_s == TENSOR_AXIS_RANGE_LEADING ? lds : tds);
	assert(k == (axrange_t == TENSOR_AXIS_RANGE_LEADING ? ldt : tdt));

	#ifndef CT_ENABLE_GPU

	const int transa = (axrange_s == TENSOR_AXIS_RANGE_LEADING ? CblasTrans : CblasNoTrans);
	const int transb = (axrange_t == TENSOR_AXIS_RANGE_LEADING ? CblasNoTrans : CblasTrans);

	switch (s->dtype)
	{
		case CT_SINGLE_REAL:
		{
			cblas_sgemm(CblasRowMajor, transa, transb, m, n, k, *((float*)alpha), s->data, tds, t->data, tdt, 0.f, r->data, n);
			break;
		}
		case CT_DOUBLE_REAL:
		{
			cblas_dgemm(CblasRowMajor, transa, transb, m, n, k, *((double*)alpha), s->data, tds, t->data, tdt, 0.0, r->data, n);
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			const scomplex zero = 0;
			cblas_cgemm(CblasRowMajor, transa, transb, m, n, k, alpha, s->data, tds, t->data, tdt, &zero, r->data, n);
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			const dcomplex zero = 0;
			cblas_zgemm(CblasRowMajor, transa, transb, m, n, k, alpha, s->data, tds, t->data, tdt, &zero, r->data, n);
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}

	#else

	assert(s->ctx == t->ctx);
	assert(s->ctx == r->ctx);

	// 's' is stored as k x m matrix (transposed) for multiplication with its leading axes,
	// and 't' as n x k matrix (transposed) for multiplication with its trailing axes
	const int ret = mojo_gpu_gemm(s->ctx, s->dtype, axrange_s == TENSOR_AXIS_RANGE_LEADING, axrange_t == TENSOR_AXIS_RANGE_TRAILING,
		m, n, k, alpha, s->data, t->data, numeric_zero(s->dtype), r->data);
	if (ret < 0) {
		logerror("GPU function for tensor multiplication failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Multiply (leading or trailing) 'ndim_mult' axes in 's' by 'ndim_mult' axes in 't', scale by 'alpha' and
/// add result to 'r' scaled by beta: r <- alpha * s @ t + beta * r.
/// Whether to use leading or trailing axes is specified by axis range.
///
/// Assuming that 'r' has the appropriate dimensions.
///
void dense_tensor_dot_update(const void* alpha, const struct dense_tensor* restrict s, const enum tensor_axis_range axrange_s, const struct dense_tensor* restrict t, const enum tensor_axis_range axrange_t, const int ndim_mult, const void* beta, struct dense_tensor* restrict r)
{
	// data types must agree
	assert(s->dtype == t->dtype);
	assert(s->dtype == r->dtype);

	assert(ndim_mult >= 1);
	assert(s->ndim >= ndim_mult && t->ndim >= ndim_mult);
	for (int i = 0; i < ndim_mult; i++)
	{
		assert(s->dim[(axrange_s == TENSOR_AXIS_RANGE_LEADING ? 0 : s->ndim - ndim_mult) + i] ==
		       t->dim[(axrange_t == TENSOR_AXIS_RANGE_LEADING ? 0 : t->ndim - ndim_mult) + i]);
	}
	assert(r->ndim == s->ndim + t->ndim - 2*ndim_mult);
	#ifndef NDEBUG
	const int offset_s = (axrange_s == TENSOR_AXIS_RANGE_LEADING ? ndim_mult : 0);
	const int offset_t = (axrange_t == TENSOR_AXIS_RANGE_LEADING ? ndim_mult : 0);
	for (int i = 0; i < s->ndim - ndim_mult; i++)
	{
		assert(r->dim[i] == s->dim[offset_s + i]);
	}
	for (int i = 0; i < t->ndim - ndim_mult; i++)
	{
		assert(r->dim[(s->ndim - ndim_mult) + i] == t->dim[offset_t + i]);
	}
	#endif

	const int nlds = (axrange_s == TENSOR_AXIS_RANGE_LEADING ? ndim_mult : s->ndim - ndim_mult);
	const int nldt = (axrange_t == TENSOR_AXIS_RANGE_LEADING ? ndim_mult : t->ndim - ndim_mult);

	// leading dimension of 's' as a matrix
	const ct_long lds = integer_product(s->dim, nlds);
	// trailing dimension of 's' as a matrix
	const ct_long tds = integer_product(&s->dim[nlds], s->ndim - nlds);

	// leading dimension of 't' as a matrix
	const ct_long ldt = integer_product(t->dim, nldt);
	// trailing dimension of 't' as a matrix
	const ct_long tdt = integer_product(&t->dim[nldt], t->ndim - nldt);

	// matrix-matrix multiplication
	const ct_long m = (axrange_s == TENSOR_AXIS_RANGE_LEADING ? tds : lds);
	const ct_long n = (axrange_t == TENSOR_AXIS_RANGE_LEADING ? tdt : ldt);
	const ct_long k = (axrange_s == TENSOR_AXIS_RANGE_LEADING ? lds : tds);
	assert(k == (axrange_t == TENSOR_AXIS_RANGE_LEADING ? ldt : tdt));

	#ifndef CT_ENABLE_GPU

	const int transa = (axrange_s == TENSOR_AXIS_RANGE_LEADING ? CblasTrans : CblasNoTrans);
	const int transb = (axrange_t == TENSOR_AXIS_RANGE_LEADING ? CblasNoTrans : CblasTrans);

	switch (s->dtype)
	{
		case CT_SINGLE_REAL:
		{
			cblas_sgemm(CblasRowMajor, transa, transb, m, n, k, *((float*)alpha), s->data, tds, t->data, tdt, *((float*)beta), r->data, n);
			break;
		}
		case CT_DOUBLE_REAL:
		{
			cblas_dgemm(CblasRowMajor, transa, transb, m, n, k, *((double*)alpha), s->data, tds, t->data, tdt, *((double*)beta), r->data, n);
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			cblas_cgemm(CblasRowMajor, transa, transb, m, n, k, alpha, s->data, tds, t->data, tdt, beta, r->data, n);
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			cblas_zgemm(CblasRowMajor, transa, transb, m, n, k, alpha, s->data, tds, t->data, tdt, beta, r->data, n);
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}

	#else

	assert(s->ctx == t->ctx);
	assert(s->ctx == r->ctx);

	// 's' is stored as k x m matrix (transposed) for multiplication with its leading axes,
	// and 't' as n x k matrix (transposed) for multiplication with its trailing axes
	const int ret = mojo_gpu_gemm(s->ctx, s->dtype, axrange_s == TENSOR_AXIS_RANGE_LEADING, axrange_t == TENSOR_AXIS_RANGE_TRAILING,
		m, n, k, alpha, s->data, t->data, beta, r->data);
	if (ret < 0) {
		logerror("GPU function for tensor multiplication failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the Kronecker product of two tensors; the tensors must have the same degree.
///
void dense_tensor_kronecker_product(const struct dense_tensor* restrict s, const struct dense_tensor* restrict t, struct dense_tensor* restrict r)
{
	// data types must agree
	assert(s->dtype == t->dtype);

	// tensors must have the same degree
	assert(s->ndim == t->ndim);

	#ifndef CT_ENABLE_GPU

	if (s->ndim == 0)
	{
		allocate_dense_tensor(s->dtype, 0, NULL, r);

		// multiply single scalar entries
		switch (s->dtype)
		{
			case CT_SINGLE_REAL:
			{
				const float* sdata = s->data;
				const float* tdata = t->data;
				float*       rdata = r->data;
				rdata[0] = sdata[0] * tdata[0];
				break;
			}
			case CT_DOUBLE_REAL:
			{
				const double* sdata = s->data;
				const double* tdata = t->data;
				double*       rdata = r->data;
				rdata[0] = sdata[0] * tdata[0];
				break;
			}
			case CT_SINGLE_COMPLEX:
			{
				const scomplex* sdata = s->data;
				const scomplex* tdata = t->data;
				scomplex*       rdata = r->data;
				rdata[0] = sdata[0] * tdata[0];
				break;
			}
			case CT_DOUBLE_COMPLEX:
			{
				const dcomplex* sdata = s->data;
				const dcomplex* tdata = t->data;
				dcomplex*       rdata = r->data;
				rdata[0] = sdata[0] * tdata[0];
				break;
			}
			default:
			{
				// unknown data type
				assert(false);
			}
		}

		return;
	}

	// interleave dimensions of 's' and 't'
	ct_long* rdim_il = ct_malloc((s->ndim + t->ndim) * sizeof(ct_long));
	for (int i = 0; i < s->ndim; i++)
	{
		rdim_il[2*i  ] = s->dim[i];
		rdim_il[2*i+1] = t->dim[i];
	}
	allocate_zero_dense_tensor(s->dtype, s->ndim + t->ndim, rdim_il, r);
	ct_free(rdim_il);

	ct_long* index_s = ct_calloc(s->ndim, sizeof(ct_long));
	ct_long* index_t = ct_calloc(t->ndim, sizeof(ct_long));
	ct_long* index_r = ct_calloc(r->ndim, sizeof(ct_long));

	const ct_long last_dim_s = s->dim[s->ndim - 1];
	const ct_long last_dim_t = t->dim[t->ndim - 1];

	const ct_long nelem = dense_tensor_num_elements(r);

	// advance index of tensor 'r' by last_dim_s*last_dim_t elements in each iteration
	for (ct_long or = 0; or < nelem; or += last_dim_s*last_dim_t, next_tensor_index(r->ndim - 2, r->dim, index_r))
	{
		// decode indices for 's' and 't'
		for (int i = 0; i < s->ndim; i++)
		{
			index_s[i] = index_r[2*i  ];
			index_t[i] = index_r[2*i+1];
		}
		const ct_long os = tensor_index_to_offset(s->ndim, s->dim, index_s);
		const ct_long ot = tensor_index_to_offset(t->ndim, t->dim, index_t);

		// outer product; r->data must have been initialized with zeros
		switch (s->dtype)
		{
			case CT_SINGLE_REAL:
			{
				cblas_sger(CblasRowMajor, last_dim_s, last_dim_t, 1.f, (const float*)s->data + os, 1, (const float*)t->data + ot, 1, (float*)r->data + or, last_dim_t);
				break;
			}
			case CT_DOUBLE_REAL:
			{
				cblas_dger(CblasRowMajor, last_dim_s, last_dim_t, 1.0, (const double*)s->data + os, 1, (const double*)t->data + ot, 1, (double*)r->data + or, last_dim_t);
				break;
			}
			case CT_SINGLE_COMPLEX:
			{
				const scomplex one = 1;
				cblas_cgeru(CblasRowMajor, last_dim_s, last_dim_t, &one, (const scomplex*)s->data + os, 1, (const scomplex*)t->data + ot, 1, (scomplex*)r->data + or, last_dim_t);
				break;
			}
			case CT_DOUBLE_COMPLEX:
			{
				const dcomplex one = 1;
				cblas_zgeru(CblasRowMajor, last_dim_s, last_dim_t, &one, (const dcomplex*)s->data + os, 1, (const dcomplex*)t->data + ot, 1, (dcomplex*)r->data + or, last_dim_t);
				break;
			}
			default:
			{
				// unknown data type
				assert(false);
			}
		}
	}

	ct_free(index_r);
	ct_free(index_t);
	ct_free(index_s);

	// actual dimensions of 'r'
	ct_long* rdim = ct_malloc(s->ndim * sizeof(ct_long));
	for (int i = 0; i < s->ndim; i++)
	{
		rdim[i] = s->dim[i] * t->dim[i];
	}
	reshape_dense_tensor(s->ndim, rdim, r);
	ct_free(rdim);

	#else

	assert(s->ctx == t->ctx);

	// dimensions of 'r'
	ct_long* rdim = ct_malloc(s->ndim * sizeof(ct_long));
	for (int i = 0; i < s->ndim; i++)
	{
		rdim[i] = s->dim[i] * t->dim[i];
	}
	allocate_dense_tensor(CT_GPU_CTX_ARG(s->ctx) s->dtype, s->ndim, rdim, r);
	ct_free(rdim);

	const int ret = mojo_gpu_kronecker(s->ctx, s->dtype, s->ndim, s->dim, t->dim, s->data, t->data, r->data);
	if (ret < 0) {
		logerror("GPU function for the Kronecker product of tensors failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Concatenate tensors along the specified axis. All other dimensions must respectively agree.
///
void dense_tensor_concatenate(const struct dense_tensor* restrict tlist, const int num_tensors, const int i_ax, struct dense_tensor* restrict r)
{
	// consistency and compatibility checks
	assert(num_tensors >= 1);
	assert(0 <= i_ax && i_ax < tlist[0].ndim);
	for (int j = 0; j < num_tensors - 1; j++)
	{
		// data types must match
		assert(tlist[j].dtype == tlist[j + 1].dtype);
		// degrees must match
		assert(tlist[j].ndim == tlist[j + 1].ndim);
	}

	// dimensions of new tensor
	ct_long dim_concat = 0;
	for (int j = 0; j < num_tensors; j++) {
		dim_concat += tlist[j].dim[i_ax];
	}
	ct_long* rdim = ct_malloc(tlist[0].ndim * sizeof(ct_long));
	for (int i = 0; i < tlist[0].ndim; i++)
	{
		rdim[i] = (i == i_ax ? dim_concat : tlist[0].dim[i]);
	}

	// allocate new tensor
	allocate_dense_tensor(CT_GPU_CTX_ARG(tlist[0].ctx) tlist[0].dtype, tlist[0].ndim, rdim, r);

	ct_free(rdim);

	dense_tensor_concatenate_fill(tlist, num_tensors, i_ax, r);
}


//________________________________________________________________________________________________________________________
///
/// \brief Concatenate tensors along the specified axis. All other dimensions must respectively agree.
///
/// 'r' must have been allocated beforehand with the correct data type and dimensions.
///
void dense_tensor_concatenate_fill(const struct dense_tensor* restrict tlist, const int num_tensors, const int i_ax, struct dense_tensor* restrict r)
{
	// consistency and compatibility checks
	assert(num_tensors >= 1);
	assert(r->dtype == tlist[0].dtype);
	assert(r->ndim  == tlist[0].ndim);
	assert(0 <= i_ax && i_ax < r->ndim);
	#ifndef NDEBUG
	for (int j = 0; j < num_tensors - 1; j++)
	{
		// data types must match
		assert(tlist[j].dtype == tlist[j + 1].dtype);
		// degrees must match
		assert(tlist[j].ndim == tlist[j + 1].ndim);
		for (int i = 0; i < tlist[j].ndim; i++) {
			if (i != i_ax) {
				// other dimensions must match
				assert(tlist[j].dim[i] == tlist[j + 1].dim[i]);
			}
		}
	}
	ct_long dim_concat = 0;
	for (int j = 0; j < num_tensors; j++) {
		dim_concat += tlist[j].dim[i_ax];
	}
	for (int i = 0; i < r->ndim; i++)
	{
		assert(r->dim[i] == (i == i_ax ? dim_concat : tlist[0].dim[i]));
	}
	#endif

	// leading dimensions
	const ct_long ld = integer_product(r->dim, i_ax);

	#ifndef CT_ENABLE_GPU

	// trailing dimensions times data type size
	const ct_long tdd = integer_product(&r->dim[i_ax + 1], r->ndim - (i_ax + 1)) * sizeof_numeric_type(r->dtype);

	ct_long offset = 0;
	for (int j = 0; j < num_tensors; j++)
	{
		const ct_long stride = tlist[j].dim[i_ax] * tdd;

		for (ct_long i = 0; i < ld; i++) {
			memcpy((int8_t*)r->data + (i * r->dim[i_ax] + offset) * tdd,
			       (int8_t*)tlist[j].data + i * stride, stride);
		}

		offset += tlist[j].dim[i_ax];
	}

	#else

	// trailing dimensions
	const ct_long td = integer_product(&r->dim[i_ax + 1], r->ndim - (i_ax + 1));

	// interpret 'r' as ld x r->dim[i_ax] x td array, and copy each tensor in the list
	// (interpreted as ld x tlist[j].dim[i_ax] x td array) into the corresponding slice along the middle axis
	ct_long offset = 0;
	for (int j = 0; j < num_tensors; j++)
	{
		assert(tlist[j].ctx == r->ctx);

		const ct_long cols = tlist[j].dim[i_ax] * td;
		const int ret = mojo_gpu_copy_2d(r->ctx, r->dtype, ld, cols, tlist[j].data, 0, cols, r->data, offset * td, r->dim[i_ax] * td);
		if (ret < 0) {
			logerror("GPU function for concatenating tensors failed, return value: %i\n", ret);
			return;
		}

		offset += tlist[j].dim[i_ax];
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Compose tensors along the specified axes, creating a block-diagonal pattern. All other dimensions must respectively agree.
///
void dense_tensor_block_diag(const struct dense_tensor* restrict tlist, const int num_tensors, const int* i_ax, const int ndim_block, struct dense_tensor* restrict r)
{
	// consistency and compatibility checks
	assert(num_tensors >= 1);
	const int ndim = tlist[0].ndim;
	assert(1 <= ndim_block && ndim_block <= ndim);
	for (int j = 0; j < num_tensors - 1; j++)
	{
		// data types must match
		assert(tlist[j].dtype == tlist[j + 1].dtype);
		// degrees must match
		assert(tlist[j].ndim == tlist[j + 1].ndim);
	}

	bool* i_ax_indicator = ct_calloc(ndim, sizeof(bool));
	for (int i = 0; i < ndim_block; i++)
	{
		assert(0 <= i_ax[i] && i_ax[i] < ndim);
		assert(!i_ax_indicator[i_ax[i]]);  // axis index can only appear once
		i_ax_indicator[i_ax[i]] = true;
	}

	// dimensions of new tensor
	ct_long* rdim = ct_malloc(ndim * sizeof(ct_long));
	for (int i = 0; i < ndim; i++)
	{
		if (i_ax_indicator[i]) {
			ct_long dsum = 0;
			for (int j = 0; j < num_tensors; j++) {
				dsum += tlist[j].dim[i];
			}
			rdim[i] = dsum;
		}
		else {
			rdim[i] = tlist[0].dim[i];
		}
	}

	// allocate new tensor
	allocate_zero_dense_tensor(CT_GPU_CTX_ARG(tlist[0].ctx) tlist[0].dtype, ndim, rdim, r);

	ct_free(rdim);
	ct_free(i_ax_indicator);

	dense_tensor_block_diag_fill(tlist, num_tensors, i_ax, ndim_block, r);
}


//________________________________________________________________________________________________________________________
///
/// \brief Compose tensors along the specified axes, creating a block-diagonal pattern. All other dimensions must respectively agree.
///
/// 'r' must have been allocated beforehand with the correct data type and dimensions.
///
void dense_tensor_block_diag_fill(const struct dense_tensor* restrict tlist, const int num_tensors, const int* i_ax, const int ndim_block, struct dense_tensor* restrict r)
{
	// consistency and compatibility checks
	assert(num_tensors >= 1);
	assert(r->dtype == tlist[0].dtype);
	assert(r->ndim  == tlist[0].ndim);
	assert(1 <= ndim_block && ndim_block <= r->ndim);

	bool* i_ax_indicator = ct_calloc(r->ndim, sizeof(bool));
	for (int i = 0; i < ndim_block; i++)
	{
		assert(0 <= i_ax[i] && i_ax[i] < r->ndim);
		assert(!i_ax_indicator[i_ax[i]]);  // axis index can only appear once
		i_ax_indicator[i_ax[i]] = true;
	}

	#ifndef NDEBUG
	for (int j = 0; j < num_tensors - 1; j++)
	{
		// data types must match
		assert(tlist[j].dtype == tlist[j + 1].dtype);
		// degrees must match
		assert(tlist[j].ndim == tlist[j + 1].ndim);
		for (int i = 0; i < tlist[j].ndim; i++) {
			if (!i_ax_indicator[i]) {
				// other dimensions must match
				assert(tlist[j].dim[i] == tlist[j + 1].dim[i]);
			}
		}
	}
	for (int i = 0; i < r->ndim; i++)
	{
		if (i_ax_indicator[i]) {
			ct_long dsum = 0;
			for (int j = 0; j < num_tensors; j++) {
				dsum += tlist[j].dim[i];
			}
			assert(r->dim[i] == dsum);
		}
		else {
			assert(r->dim[i] == tlist[0].dim[i]);
		}
	}
	#endif

	#ifndef CT_ENABLE_GPU

	// effective dimensions used for indexing tensor slices
	int ndim_eff = 0;
	for (int i = 0; i < r->ndim; i++) {
		if (i_ax_indicator[i]) {
			ndim_eff = i + 1;
		}
	}
	assert(ndim_eff >= 1);

	// trailing dimensions times data type size
	const ct_long tdd = integer_product(&r->dim[ndim_eff], r->ndim - ndim_eff) * sizeof_numeric_type(r->dtype);

	ct_long* offset = ct_calloc(ndim_eff, sizeof(ct_long));

	ct_long* index_t = ct_calloc(ndim_eff, sizeof(ct_long));
	ct_long* index_r = ct_calloc(ndim_eff, sizeof(ct_long));

	for (int j = 0; j < num_tensors; j++)
	{
		// leading dimensions
		const ct_long ld = integer_product(tlist[j].dim, ndim_eff - 1);

		const ct_long stride = tlist[j].dim[ndim_eff - 1] * tdd;

		memset(index_t, 0, ndim_eff * sizeof(ct_long));
		for (ct_long ot = 0; ot < ld; ot++, next_tensor_index(ndim_eff - 1, tlist[j].dim, index_t))
		{
			for (int i = 0; i < ndim_eff; i++) {
				index_r[i] = offset[i] + index_t[i];
				assert(index_r[i] < r->dim[i]);
			}
			const ct_long or = tensor_index_to_offset(ndim_eff, r->dim, index_r);
			memcpy((int8_t*)r->data + or * tdd,
			       (int8_t*)tlist[j].data + ot * stride, stride);
		}

		for (int i = 0; i < ndim_eff; i++) {
			if (i_ax_indicator[i]) {
				offset[i] += tlist[j].dim[i];
			}
		}
	}

	ct_free(index_r);
	ct_free(index_t);
	ct_free(offset);

	#else

	// offsets of the current block in 'r'
	ct_long* offset = ct_calloc(r->ndim, sizeof(ct_long));

	for (int j = 0; j < num_tensors; j++)
	{
		assert(tlist[j].ctx == r->ctx);

		// insert the tensor as block, leaving the other entries of 'r' unchanged
		const int ret = mojo_gpu_insert_block(r->ctx, r->dtype, r->ndim, tlist[j].dim, r->dim, offset, tlist[j].data, r->data);
		if (ret < 0) {
			logerror("GPU function for composing a block-diagonal tensor failed, return value: %i\n", ret);
			break;
		}

		for (int i = 0; i < r->ndim; i++) {
			if (i_ax_indicator[i]) {
				offset[i] += tlist[j].dim[i];
			}
		}
	}

	ct_free(offset);

	#endif

	ct_free(i_ax_indicator);
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the QR decomposition of the matrix 'a', and store the result in 'q' and 'r' (will be allocated).
///
int dense_tensor_qr(const struct dense_tensor* restrict a, const enum qr_mode mode, struct dense_tensor* restrict q, struct dense_tensor* restrict r)
{
	// require a matrix
	assert(a->ndim == 2);

	const ct_long m = a->dim[0];
	const ct_long n = a->dim[1];
	const ct_long l = (mode == QR_REDUCED ? lmin(m, n) : m);

	const ct_long dim_q[2] = { m, l };
	const ct_long dim_r[2] = { l, n };
	allocate_dense_tensor(CT_GPU_CTX_ARG(a->ctx) a->dtype, 2, dim_q, q);
	allocate_dense_tensor(CT_GPU_CTX_ARG(a->ctx) a->dtype, 2, dim_r, r);

	return dense_tensor_qr_fill(a, mode, q, r);
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the QR decomposition of the m x n matrix 'a_data' (row-major, in host memory) of numeric data type 'dtype' using LAPACK,
/// and store the result in 'q_data' (m x l) and 'r_data' (l x n), with l = min(m, n) for the reduced and l = m for the complete QR decomposition.
///
static int dense_tensor_qr_host(const enum numeric_type dtype, const ct_long m, const ct_long n, const enum qr_mode mode,
	const void* restrict a_data, void* restrict q_data, void* restrict r_data)
{
	const ct_long k = lmin(m, n);
	const ct_long l = (mode == QR_REDUCED ? k : m);

	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			float* tau = ct_malloc(k * sizeof(float));

			// temporary matrix 't' using column-major order
			float* t = ct_malloc(m * (mode == QR_REDUCED ? n : lmax(m, n)) * sizeof(float));

			// copy 'a' into 't'
			const float* adata = a_data;
			for (ct_long i = 0; i < m; i++) {
				for (ct_long j = 0; j < n; j++) {
					// column-major order for 't'
					t[i + m*j] = adata[i*n + j];
				}
			}

			// compute QR factorization
			{
				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				float work_size;
				const lapack_int mlp = m;
				const lapack_int nlp = n;
				LAPACK_sgeqrf(&mlp, &nlp, NULL, &mlp, NULL, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'sgeqrf' failed, return value: %i\n", info);
					return -1;
				}
				lwork = (lapack_int)work_size;
				float* work = ct_malloc(lwork * sizeof(float));
				// data entries of 't' are overwritten
				LAPACK_sgeqrf(&mlp, &nlp, t, &mlp, tau, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'sgeqrf' failed, return value: %i\n", info);
					return -1;
				}
			}

			// copy entries in upper triangular part into 'r' matrix
			float* rdata = r_data;
			for (ct_long i = 0; i < l; i++)
			{
				const ct_long numzero = lmin(i, n);
				for (ct_long j = 0; j < numzero; j++) {
					rdata[i*n + j] = 0;
				}
				for (ct_long j = numzero; j < n; j++) {
					// column-major order for 't'
					rdata[i*n + j] = t[i + m*j];
				}
			}

			// generate the 'q' matrix
			{
				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				float work_size;
				const lapack_int mlp = m;
				const lapack_int llp = l;
				const lapack_int klp = k;
				LAPACK_sorgqr(&mlp, &llp, &klp, NULL, &mlp, NULL, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'sorgqr' failed, return value: %i\n", info);
					return -2;
				}
				lwork = (lapack_int)work_size;
				float* work = ct_malloc(lwork * sizeof(float));
				// data entries of 't' are overwritten
				LAPACK_sorgqr(&mlp, &llp, &klp, t, &mlp, tau, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'sorgqr' failed, return value: %i\n", info);
					return -2;
				}
				// copy entries into 'q'
				float* qdata = q_data;
				for (ct_long i = 0; i < m; i++) {
					for (ct_long j = 0; j < l; j++) {
						// column-major order for 't'
						qdata[i*l + j] = t[i + m*j];
					}
				}
			}

			ct_free(t);
			ct_free(tau);

			break;
		}
		case CT_DOUBLE_REAL:
		{
			double* tau = ct_malloc(k * sizeof(double));

			// temporary matrix 't' using column-major order
			double* t = ct_malloc(m * (mode == QR_REDUCED ? n : lmax(m, n)) * sizeof(double));

			// copy 'a' into 't'
			const double* adata = a_data;
			for (ct_long i = 0; i < m; i++) {
				for (ct_long j = 0; j < n; j++) {
					// column-major order for 't'
					t[i + m*j] = adata[i*n + j];
				}
			}

			// compute QR factorization
			{
				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				double work_size;
				const lapack_int mlp = m;
				const lapack_int nlp = n;
				LAPACK_dgeqrf(&mlp, &nlp, NULL, &mlp, NULL, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'dgeqrf' failed, return value: %i\n", info);
					return -1;
				}
				lwork = (lapack_int)work_size;
				double* work = ct_malloc(lwork * sizeof(double));
				// data entries of 't' are overwritten
				LAPACK_dgeqrf(&mlp, &nlp, t, &mlp, tau, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'dgeqrf' failed, return value: %i\n", info);
					return -1;
				}
			}

			// copy entries in upper triangular part into 'r' matrix
			double* rdata = r_data;
			for (ct_long i = 0; i < l; i++)
			{
				const ct_long numzero = lmin(i, n);
				for (ct_long j = 0; j < numzero; j++) {
					rdata[i*n + j] = 0;
				}
				for (ct_long j = numzero; j < n; j++) {
					// column-major order for 't'
					rdata[i*n + j] = t[i + m*j];
				}
			}

			// generate the 'q' matrix
			{
				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				double work_size;
				const lapack_int mlp = m;
				const lapack_int llp = l;
				const lapack_int klp = k;
				LAPACK_dorgqr(&mlp, &llp, &klp, NULL, &mlp, NULL, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'dorgqr' failed, return value: %i\n", info);
					return -2;
				}
				lwork = (lapack_int)work_size;
				double* work = ct_malloc(lwork * sizeof(double));
				// data entries of 't' are overwritten
				LAPACK_dorgqr(&mlp, &llp, &klp, t, &mlp, tau, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'dorgqr' failed, return value: %i\n", info);
					return -2;
				}
				// copy entries into 'q'
				double* qdata = q_data;
				for (ct_long i = 0; i < m; i++) {
					for (ct_long j = 0; j < l; j++) {
						// column-major order for 't'
						qdata[i*l + j] = t[i + m*j];
					}
				}
			}

			ct_free(t);
			ct_free(tau);

			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			scomplex* tau = ct_malloc(k * sizeof(scomplex));

			// temporary matrix 't' using column-major order
			scomplex* t = ct_malloc(m * (mode == QR_REDUCED ? n : lmax(m, n)) * sizeof(scomplex));

			// copy 'a' into 't'
			const scomplex* adata = a_data;
			for (ct_long i = 0; i < m; i++) {
				for (ct_long j = 0; j < n; j++) {
					// column-major order for 't'
					t[i + m*j] = adata[i*n + j];
				}
			}

			// compute QR factorization
			{
				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				scomplex work_size;
				const lapack_int mlp = m;
				const lapack_int nlp = n;
				LAPACK_cgeqrf(&mlp, &nlp, NULL, &mlp, NULL, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'cgeqrf' failed, return value: %i\n", info);
					return -1;
				}
				lwork = (lapack_int)work_size;
				scomplex* work = ct_malloc(lwork * sizeof(scomplex));
				// data entries of 't' are overwritten
				LAPACK_cgeqrf(&mlp, &nlp, t, &mlp, tau, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'cgeqrf' failed, return value: %i\n", info);
					return -1;
				}
			}

			// copy entries in upper triangular part into 'r' matrix
			scomplex* rdata = r_data;
			for (ct_long i = 0; i < l; i++)
			{
				const ct_long numzero = lmin(i, n);
				for (ct_long j = 0; j < numzero; j++) {
					rdata[i*n + j] = 0;
				}
				for (ct_long j = numzero; j < n; j++) {
					// column-major order for 't'
					rdata[i*n + j] = t[i + m*j];
				}
			}

			// generate the 'q' matrix
			{
				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				scomplex work_size;
				const lapack_int mlp = m;
				const lapack_int llp = l;
				const lapack_int klp = k;
				LAPACK_cungqr(&mlp, &llp, &klp, NULL, &mlp, NULL, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'cungqr' failed, return value: %i\n", info);
					return -2;
				}
				lwork = (lapack_int)work_size;
				scomplex* work = ct_malloc(lwork * sizeof(scomplex));
				// data entries of 't' are overwritten
				LAPACK_cungqr(&mlp, &llp, &klp, t, &mlp, tau, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'cungqr' failed, return value: %i\n", info);
					return -2;
				}
				// copy entries into 'q'
				scomplex* qdata = q_data;
				for (ct_long i = 0; i < m; i++) {
					for (ct_long j = 0; j < l; j++) {
						// column-major order for 't'
						qdata[i*l + j] = t[i + m*j];
					}
				}
			}

			ct_free(t);
			ct_free(tau);

			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			dcomplex* tau = ct_malloc(k * sizeof(dcomplex));

			// temporary matrix 't' using column-major order
			dcomplex* t = ct_malloc(m * (mode == QR_REDUCED ? n : lmax(m, n)) * sizeof(dcomplex));

			// copy 'a' into 't'
			const dcomplex* adata = a_data;
			for (ct_long i = 0; i < m; i++) {
				for (ct_long j = 0; j < n; j++) {
					// column-major order for 't'
					t[i + m*j] = adata[i*n + j];
				}
			}

			// compute QR factorization
			{
				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				dcomplex work_size;
				const lapack_int mlp = m;
				const lapack_int nlp = n;
				LAPACK_zgeqrf(&mlp, &nlp, NULL, &mlp, NULL, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'zgeqrf' failed, return value: %i\n", info);
					return -1;
				}
				lwork = (lapack_int)work_size;
				dcomplex* work = ct_malloc(lwork * sizeof(dcomplex));
				// data entries of 't' are overwritten
				LAPACK_zgeqrf(&mlp, &nlp, t, &mlp, tau, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'zgeqrf' failed, return value: %i\n", info);
					return -1;
				}
			}

			// copy entries in upper triangular part into 'r' matrix
			dcomplex* rdata = r_data;
			for (ct_long i = 0; i < l; i++)
			{
				const ct_long numzero = lmin(i, n);
				for (ct_long j = 0; j < numzero; j++) {
					rdata[i*n + j] = 0;
				}
				for (ct_long j = numzero; j < n; j++) {
					// column-major order for 't'
					rdata[i*n + j] = t[i + m*j];
				}
			}

			// generate the 'q' matrix
			{
				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				dcomplex work_size;
				const lapack_int mlp = m;
				const lapack_int llp = l;
				const lapack_int klp = k;
				LAPACK_zungqr(&mlp, &llp, &klp, NULL, &mlp, NULL, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'zungqr' failed, return value: %i\n", info);
					return -2;
				}
				lwork = (lapack_int)work_size;
				dcomplex* work = ct_malloc(lwork * sizeof(dcomplex));
				// data entries of 't' are overwritten
				LAPACK_zungqr(&mlp, &llp, &klp, t, &mlp, tau, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'zungqr' failed, return value: %i\n", info);
					return -2;
				}
				// copy entries into 'q'
				dcomplex* qdata = q_data;
				for (ct_long i = 0; i < m; i++) {
					for (ct_long j = 0; j < l; j++) {
						// column-major order for 't'
						qdata[i*l + j] = t[i + m*j];
					}
				}
			}

			ct_free(t);
			ct_free(tau);

			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the QR decomposition of the matrix 'a', and store the result in 'q' and 'r', which must have been allocated beforehand.
///
int dense_tensor_qr_fill(const struct dense_tensor* restrict a, const enum qr_mode mode, struct dense_tensor* restrict q, struct dense_tensor* restrict r)
{
	assert(q->dtype == a->dtype);
	assert(r->dtype == a->dtype);

	// require matrices
	assert(a->ndim == 2);
	assert(q->ndim == 2);
	assert(r->ndim == 2);

	const ct_long m = a->dim[0];
	const ct_long n = a->dim[1];
	const ct_long k = lmin(m, n);
	const ct_long l = (mode == QR_REDUCED ? k : m);

	assert(q->dim[0] == m);
	assert(q->dim[1] == l);
	assert(r->dim[0] == l);
	assert(r->dim[1] == n);

	#ifndef CT_ENABLE_GPU

	return dense_tensor_qr_host(a->dtype, m, n, mode, a->data, q->data, r->data);

	#else

	assert(a->ctx == q->ctx);
	assert(a->ctx == r->ctx);

	// download the matrix 'a' to host memory, compute the QR decomposition on the CPU, and upload the result
	const size_t dtype_size = sizeof_numeric_type(a->dtype);
	void* a_host = ct_malloc(m * n * dtype_size);
	void* q_host = ct_malloc(m * l * dtype_size);
	void* r_host = ct_malloc(l * n * dtype_size);

	int ret = mojo_gpu_tensor_download(a->ctx, a->data, m * n * dtype_size, a_host);
	if (ret < 0) {
		logerror("downloading tensor from GPU failed, return value: %i\n", ret);
		ret = -3;
	}
	else
	{
		ret = dense_tensor_qr_host(a->dtype, m, n, mode, a_host, q_host, r_host);
		if (ret == 0)
		{
			const int ret_q = mojo_gpu_tensor_upload(q->ctx, q->data, m * l * dtype_size, q_host);
			const int ret_r = mojo_gpu_tensor_upload(r->ctx, r->data, l * n * dtype_size, r_host);
			if (ret_q < 0 || ret_r < 0) {
				logerror("uploading tensor to GPU failed, return values: %i, %i\n", ret_q, ret_r);
				ret = -3;
			}
		}
	}

	ct_free(r_host);
	ct_free(q_host);
	ct_free(a_host);

	return ret;

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the RQ decomposition (upper triangular times isometry) of the matrix 'a', and store the result in 'r' and 'q' (will be allocated).
///
int dense_tensor_rq(const struct dense_tensor* restrict a, const enum qr_mode mode, struct dense_tensor* restrict r, struct dense_tensor* restrict q)
{
	// require a matrix
	assert(a->ndim == 2);

	const ct_long m = a->dim[0];
	const ct_long n = a->dim[1];
	const ct_long l = (mode == QR_REDUCED ? lmin(m, n) : n);

	const ct_long dim_r[2] = { m, l };
	const ct_long dim_q[2] = { l, n };
	allocate_dense_tensor(CT_GPU_CTX_ARG(a->ctx) a->dtype, 2, dim_r, r);
	allocate_dense_tensor(CT_GPU_CTX_ARG(a->ctx) a->dtype, 2, dim_q, q);

	return dense_tensor_rq_fill(a, mode, r, q);
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the RQ decomposition of the m x n matrix 'a_data' (row-major, in host memory) of numeric data type 'dtype' using LAPACK,
/// and store the result in 'r_data' (m x l) and 'q_data' (l x n), with l = min(m, n) for the reduced and l = n for the complete RQ decomposition.
///
static int dense_tensor_rq_host(const enum numeric_type dtype, const ct_long m, const ct_long n, const enum qr_mode mode,
	const void* restrict a_data, void* restrict r_data, void* restrict q_data)
{
	const ct_long k = lmin(m, n);
	const ct_long l = (mode == QR_REDUCED ? k : n);

	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			float* tau = ct_malloc(k * sizeof(float));

			// temporary matrix 't' using column-major order
			const ct_long ldt = (mode == QR_REDUCED ? m : lmax(m, n));  // leading dimension of 't'
			float* t = ct_calloc(ldt * n, sizeof(float));  // initialize with zeros to avoid NaN check issues
			const ct_long tshift_row = (mode == QR_REDUCED ? 0 : lmax(n - m, 0));
			const ct_long tshift_col = (mode == QR_REDUCED ? lmax(n - m, 0) : 0);

			// copy 'a' into 't'
			const float* adata = a_data;
			for (ct_long i = 0; i < m; i++) {
				for (ct_long j = 0; j < n; j++) {
					// column-major order for 't'
					t[tshift_row + i + ldt*j] = adata[i*n + j];
				}
			}

			// compute RQ factorization
			{
				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				float work_size;
				const lapack_int mlp = m;
				const lapack_int nlp = n;
				const lapack_int tlp = ldt;
				LAPACK_sgerqf(&mlp, &nlp, NULL, &tlp, NULL, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'sgerqf' failed, return value: %i\n", info);
					return -1;
				}
				lwork = (lapack_int)work_size;
				float* work = ct_malloc(lwork * sizeof(float));
				// data entries of 't' are overwritten
				LAPACK_sgerqf(&mlp, &nlp, t + tshift_row, &tlp, tau, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'sgerqf' failed, return value: %i\n", info);
					return -1;
				}
			}

			// copy entries in upper triangular part into 'r' matrix
			float* rdata = r_data;
			const ct_long rshift_row = lmax(m - l, 0);
			const ct_long rshift_col = lmax(l - m, 0);
			for (ct_long i = 0; i < m; i++)
			{
				const ct_long numzero = rshift_col + lmax(i - rshift_row, 0);
				for (ct_long j = 0; j < numzero; j++) {
					rdata[i*l + j] = 0;
				}
				for (ct_long j = numzero; j < l; j++) {
					// column-major order for 't'
					rdata[i*l + j] = t[tshift_row + i + ldt*(tshift_col + j)];
				}
			}

			// generate the 'q' matrix
			{
				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				float work_size;
				const lapack_int llp = l;
				const lapack_int nlp = n;
				const lapack_int klp = k;
				const lapack_int tlp = ldt;
				LAPACK_sorgrq(&llp, &nlp, &klp, NULL, &tlp, NULL, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'sorgrq' failed, return value: %i\n", info);
					return -2;
				}
				lwork = (lapack_int)work_size;
				float* work = ct_malloc(lwork * sizeof(float));
				// data entries of 't' are overwritten
				LAPACK_sorgrq(&llp, &nlp, &klp, t + rshift_row, &tlp, tau, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'sorgrq' failed, return value: %i\n", info);
					return -2;
				}
				// copy entries into 'q'
				float* qdata = q_data;
				for (ct_long i = 0; i < l; i++) {
					for (ct_long j = 0; j < n; j++) {
						// column-major order for 't'
						qdata[i*n + j] = t[rshift_row + i + ldt*j];
					}
				}
			}

			ct_free(t);
			ct_free(tau);

			break;
		}
		case CT_DOUBLE_REAL:
		{
			double* tau = ct_malloc(k * sizeof(double));

			// temporary matrix 't' using column-major order
			const ct_long ldt = (mode == QR_REDUCED ? m : lmax(m, n));  // leading dimension of 't'
			double* t = ct_calloc(ldt * n, sizeof(double));  // initialize with zeros to avoid NaN check issues
			const ct_long tshift_row = (mode == QR_REDUCED ? 0 : lmax(n - m, 0));
			const ct_long tshift_col = (mode == QR_REDUCED ? lmax(n - m, 0) : 0);

			// copy 'a' into 't'
			const double* adata = a_data;
			for (ct_long i = 0; i < m; i++) {
				for (ct_long j = 0; j < n; j++) {
					// column-major order for 't'
					t[tshift_row + i + ldt*j] = adata[i*n + j];
				}
			}

			// compute RQ factorization
			{
				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				double work_size;
				const lapack_int mlp = m;
				const lapack_int nlp = n;
				const lapack_int tlp = ldt;
				LAPACK_dgerqf(&mlp, &nlp, NULL, &tlp, NULL, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'dgerqf' failed, return value: %i\n", info);
					return -1;
				}
				lwork = (lapack_int)work_size;
				double* work = ct_malloc(lwork * sizeof(double));
				// data entries of 't' are overwritten
				LAPACK_dgerqf(&mlp, &nlp, t + tshift_row, &tlp, tau, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'dgerqf' failed, return value: %i\n", info);
					return -1;
				}
			}

			// copy entries in upper triangular part into 'r' matrix
			double* rdata = r_data;
			const ct_long rshift_row = lmax(m - l, 0);
			const ct_long rshift_col = lmax(l - m, 0);
			for (ct_long i = 0; i < m; i++)
			{
				const ct_long numzero = rshift_col + lmax(i - rshift_row, 0);
				for (ct_long j = 0; j < numzero; j++) {
					rdata[i*l + j] = 0;
				}
				for (ct_long j = numzero; j < l; j++) {
					// column-major order for 't'
					rdata[i*l + j] = t[tshift_row + i + ldt*(tshift_col + j)];
				}
			}

			// generate the 'q' matrix
			{
				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				double work_size;
				const lapack_int llp = l;
				const lapack_int nlp = n;
				const lapack_int klp = k;
				const lapack_int tlp = ldt;
				LAPACK_dorgrq(&llp, &nlp, &klp, NULL, &tlp, NULL, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'dorgrq' failed, return value: %i\n", info);
					return -2;
				}
				lwork = (lapack_int)work_size;
				double* work = ct_malloc(lwork * sizeof(double));
				// data entries of 't' are overwritten
				LAPACK_dorgrq(&llp, &nlp, &klp, t + rshift_row, &tlp, tau, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'dorgrq' failed, return value: %i\n", info);
					return -2;
				}
				// copy entries into 'q'
				double* qdata = q_data;
				for (ct_long i = 0; i < l; i++) {
					for (ct_long j = 0; j < n; j++) {
						// column-major order for 't'
						qdata[i*n + j] = t[rshift_row + i + ldt*j];
					}
				}
			}

			ct_free(t);
			ct_free(tau);

			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			scomplex* tau = ct_malloc(k * sizeof(scomplex));

			// temporary matrix 't' using column-major order
			const ct_long ldt = (mode == QR_REDUCED ? m : lmax(m, n));  // leading dimension of 't'
			scomplex* t = ct_calloc(ldt * n, sizeof(scomplex));  // initialize with zeros to avoid NaN check issues
			const ct_long tshift_row = (mode == QR_REDUCED ? 0 : lmax(n - m, 0));
			const ct_long tshift_col = (mode == QR_REDUCED ? lmax(n - m, 0) : 0);

			// copy 'a' into 't'
			const scomplex* adata = a_data;
			for (ct_long i = 0; i < m; i++) {
				for (ct_long j = 0; j < n; j++) {
					// column-major order for 't'
					t[tshift_row + i + ldt*j] = adata[i*n + j];
				}
			}

			// compute RQ factorization
			{
				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				scomplex work_size;
				const lapack_int mlp = m;
				const lapack_int nlp = n;
				const lapack_int tlp = ldt;
				LAPACK_cgerqf(&mlp, &nlp, NULL, &tlp, NULL, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'cgerqf' failed, return value: %i\n", info);
					return -1;
				}
				lwork = (lapack_int)work_size;
				scomplex* work = ct_malloc(lwork * sizeof(scomplex));
				// data entries of 't' are overwritten
				LAPACK_cgerqf(&mlp, &nlp, t + tshift_row, &tlp, tau, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'cgerqf' failed, return value: %i\n", info);
					return -1;
				}
			}

			// copy entries in upper triangular part into 'r' matrix
			scomplex* rdata = r_data;
			const ct_long rshift_row = lmax(m - l, 0);
			const ct_long rshift_col = lmax(l - m, 0);
			for (ct_long i = 0; i < m; i++)
			{
				const ct_long numzero = rshift_col + lmax(i - rshift_row, 0);
				for (ct_long j = 0; j < numzero; j++) {
					rdata[i*l + j] = 0;
				}
				for (ct_long j = numzero; j < l; j++) {
					// column-major order for 't'
					rdata[i*l + j] = t[tshift_row + i + ldt*(tshift_col + j)];
				}
			}

			// generate the 'q' matrix
			{
				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				scomplex work_size;
				const lapack_int llp = l;
				const lapack_int nlp = n;
				const lapack_int klp = k;
				const lapack_int tlp = ldt;
				LAPACK_cungrq(&llp, &nlp, &klp, NULL, &tlp, NULL, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'cungrq' failed, return value: %i\n", info);
					return -2;
				}
				lwork = (lapack_int)work_size;
				scomplex* work = ct_malloc(lwork * sizeof(scomplex));
				// data entries of 't' are overwritten
				LAPACK_cungrq(&llp, &nlp, &klp, t + rshift_row, &tlp, tau, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'cungrq' failed, return value: %i\n", info);
					return -2;
				}
				// copy entries into 'q'
				scomplex* qdata = q_data;
				for (ct_long i = 0; i < l; i++) {
					for (ct_long j = 0; j < n; j++) {
						// column-major order for 't'
						qdata[i*n + j] = t[rshift_row + i + ldt*j];
					}
				}
			}

			ct_free(t);
			ct_free(tau);

			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			dcomplex* tau = ct_malloc(k * sizeof(dcomplex));

			// temporary matrix 't' using column-major order
			const ct_long ldt = (mode == QR_REDUCED ? m : lmax(m, n));  // leading dimension of 't'
			dcomplex* t = ct_calloc(ldt * n, sizeof(dcomplex));  // initialize with zeros to avoid NaN check issues
			const ct_long tshift_row = (mode == QR_REDUCED ? 0 : lmax(n - m, 0));
			const ct_long tshift_col = (mode == QR_REDUCED ? lmax(n - m, 0) : 0);

			// copy 'a' into 't'
			const dcomplex* adata = a_data;
			for (ct_long i = 0; i < m; i++) {
				for (ct_long j = 0; j < n; j++) {
					// column-major order for 't'
					t[tshift_row + i + ldt*j] = adata[i*n + j];
				}
			}

			// compute RQ factorization
			{
				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				dcomplex work_size;
				const lapack_int mlp = m;
				const lapack_int nlp = n;
				const lapack_int tlp = ldt;
				LAPACK_zgerqf(&mlp, &nlp, NULL, &tlp, NULL, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'zgerqf' failed, return value: %i\n", info);
					return -1;
				}
				lwork = (lapack_int)work_size;
				dcomplex* work = ct_malloc(lwork * sizeof(dcomplex));
				// data entries of 't' are overwritten
				LAPACK_zgerqf(&mlp, &nlp, t + tshift_row, &tlp, tau, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'zgerqf' failed, return value: %i\n", info);
					return -1;
				}
			}

			// copy entries in upper triangular part into 'r' matrix
			dcomplex* rdata = r_data;
			const ct_long rshift_row = lmax(m - l, 0);
			const ct_long rshift_col = lmax(l - m, 0);
			for (ct_long i = 0; i < m; i++)
			{
				const ct_long numzero = rshift_col + lmax(i - rshift_row, 0);
				for (ct_long j = 0; j < numzero; j++) {
					rdata[i*l + j] = 0;
				}
				for (ct_long j = numzero; j < l; j++) {
					// column-major order for 't'
					rdata[i*l + j] = t[tshift_row + i + ldt*(tshift_col + j)];
				}
			}

			// generate the 'q' matrix
			{
				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				dcomplex work_size;
				const lapack_int llp = l;
				const lapack_int nlp = n;
				const lapack_int klp = k;
				const lapack_int tlp = ldt;
				LAPACK_zungrq(&llp, &nlp, &klp, NULL, &tlp, NULL, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'zungrq' failed, return value: %i\n", info);
					return -2;
				}
				lwork = (lapack_int)work_size;
				dcomplex* work = ct_malloc(lwork * sizeof(dcomplex));
				// data entries of 't' are overwritten
				LAPACK_zungrq(&llp, &nlp, &klp, t + rshift_row, &tlp, tau, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'zungrq' failed, return value: %i\n", info);
					return -2;
				}
				// copy entries into 'q'
				dcomplex* qdata = q_data;
				for (ct_long i = 0; i < l; i++) {
					for (ct_long j = 0; j < n; j++) {
						// column-major order for 't'
						qdata[i*n + j] = t[rshift_row + i + ldt*j];
					}
				}
			}

			ct_free(t);
			ct_free(tau);

			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the RQ decomposition (upper triangular times isometry) of the matrix 'a', and store the result in 'r' and 'q', which must have been allocated beforehand.
///
int dense_tensor_rq_fill(const struct dense_tensor* restrict a, const enum qr_mode mode, struct dense_tensor* restrict r, struct dense_tensor* restrict q)
{
	assert(q->dtype == a->dtype);
	assert(r->dtype == a->dtype);

	// require matrices
	assert(a->ndim == 2);
	assert(r->ndim == 2);
	assert(q->ndim == 2);

	const ct_long m = a->dim[0];
	const ct_long n = a->dim[1];
	const ct_long k = lmin(m, n);
	const ct_long l = (mode == QR_REDUCED ? k : n);

	assert(r->dim[0] == m);
	assert(r->dim[1] == l);
	assert(q->dim[0] == l);
	assert(q->dim[1] == n);

	#ifndef CT_ENABLE_GPU

	return dense_tensor_rq_host(a->dtype, m, n, mode, a->data, r->data, q->data);

	#else

	assert(a->ctx == r->ctx);
	assert(a->ctx == q->ctx);

	// download the matrix 'a' to host memory, compute the RQ decomposition on the CPU, and upload the result
	const size_t dtype_size = sizeof_numeric_type(a->dtype);
	void* a_host = ct_malloc(m * n * dtype_size);
	void* r_host = ct_malloc(m * l * dtype_size);
	void* q_host = ct_malloc(l * n * dtype_size);

	int ret = mojo_gpu_tensor_download(a->ctx, a->data, m * n * dtype_size, a_host);
	if (ret < 0) {
		logerror("downloading tensor from GPU failed, return value: %i\n", ret);
		ret = -3;
	}
	else
	{
		ret = dense_tensor_rq_host(a->dtype, m, n, mode, a_host, r_host, q_host);
		if (ret == 0)
		{
			const int ret_r = mojo_gpu_tensor_upload(r->ctx, r->data, m * l * dtype_size, r_host);
			const int ret_q = mojo_gpu_tensor_upload(q->ctx, q->data, l * n * dtype_size, q_host);
			if (ret_r < 0 || ret_q < 0) {
				logerror("uploading tensor to GPU failed, return values: %i, %i\n", ret_r, ret_q);
				ret = -3;
			}
		}
	}

	ct_free(q_host);
	ct_free(r_host);
	ct_free(a_host);

	return ret;

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the real eigenvalues 'lambda_data' (vector of length n, in host memory) of the real symmetric or complex Hermitian
/// n x n matrix 'a_work' (in host memory) of numeric data type 'dtype' using LAPACK. The entries of 'a_work' are overwritten.
///
static int dense_tensor_eigvalsh_host(const enum numeric_type dtype, const ct_long n, void* restrict a_work, void* restrict lambda_data)
{
	// row-major vs. column-major order not relevant here since eigenvalues are invariant under transposition

	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			lapack_int info;
			// query workspace size
			lapack_int lwork = -1;
			float work_size;
			const lapack_int nlp = n;
			// "L" corresponds to "U" due to column-major order convention of LAPACK
			LAPACK_ssyev("N", "L", &nlp, NULL, &nlp, NULL, &work_size, &lwork, &info);
			if (info != 0) {
				logerror("LAPACK function 'ssyev' failed, return value: %i\n", info);
				return -1;
			}
			lwork = (lapack_int)work_size;
			float* work = ct_malloc(lwork * sizeof(float));
			// data entries of 'adata' are overwritten
			float* adata = a_work;
			LAPACK_ssyev("N", "L", &nlp, adata, &nlp, lambda_data, work, &lwork, &info);
			ct_free(work);
			if (info != 0) {
				logerror("LAPACK function 'ssyev' failed, return value: %i\n", info);
				return -1;
			}

			break;
		}
		case CT_DOUBLE_REAL:
		{
			lapack_int info;
			// query workspace size
			lapack_int lwork = -1;
			double work_size;
			const lapack_int nlp = n;
			// "L" corresponds to "U" due to column-major order convention of LAPACK
			LAPACK_dsyev("N", "L", &nlp, NULL, &nlp, NULL, &work_size, &lwork, &info);
			if (info != 0) {
				logerror("LAPACK function 'dsyev' failed, return value: %i\n", info);
				return -1;
			}
			lwork = (lapack_int)work_size;
			double* work = ct_malloc(lwork * sizeof(double));
			// data entries of 'adata' are overwritten
			double* adata = a_work;
			LAPACK_dsyev("N", "L", &nlp, adata, &nlp, lambda_data, work, &lwork, &info);
			ct_free(work);
			if (info != 0) {
				logerror("LAPACK function 'dsyev' failed, return value: %i\n", info);
				return -1;
			}

			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			lapack_int info;
			// query workspace size
			lapack_int lwork = -1;
			scomplex work_size;
			const lapack_int nlp = n;
			// "L" corresponds to "U" due to column-major order convention of LAPACK
			LAPACK_cheev("N", "L", &nlp, NULL, &nlp, NULL, &work_size, &lwork, NULL, &info);
			if (info != 0) {
				logerror("LAPACK function 'cheev' failed, return value: %i\n", info);
				return -1;
			}
			lwork = (lapack_int)work_size;
			scomplex* work = ct_malloc(lwork * sizeof(scomplex));
			float* rwork   = ct_malloc((lmax(1, 3*n - 2)) * sizeof(float));
			// data entries of 'adata' are overwritten
			scomplex* adata = a_work;
			LAPACK_cheev("N", "L", &nlp, adata, &nlp, lambda_data, work, &lwork, rwork, &info);
			ct_free(rwork);
			ct_free(work);
			if (info != 0) {
				logerror("LAPACK function 'cheev' failed, return value: %i\n", info);
				return -1;
			}

			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			lapack_int info;
			// query workspace size
			lapack_int lwork = -1;
			dcomplex work_size;
			const lapack_int nlp = n;
			// "L" corresponds to "U" due to column-major order convention of LAPACK
			LAPACK_zheev("N", "L", &nlp, NULL, &nlp, NULL, &work_size, &lwork, NULL, &info);
			if (info != 0) {
				logerror("LAPACK function 'zheev' failed, return value: %i\n", info);
				return -1;
			}
			lwork = (lapack_int)work_size;
			dcomplex* work = ct_malloc(lwork * sizeof(dcomplex));
			double* rwork  = ct_malloc((lmax(1, 3*n - 2)) * sizeof(double));
			// data entries of 'adata' are overwritten
			dcomplex* adata = a_work;
			LAPACK_zheev("N", "L", &nlp, adata, &nlp, lambda_data, work, &lwork, rwork, &info);
			ct_free(rwork);
			ct_free(work);
			if (info != 0) {
				logerror("LAPACK function 'zheev' failed, return value: %i\n", info);
				return -1;
			}

			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the real eigenvalues of a real symmetric or complex Hermitian matrix 'a'.
///
int dense_tensor_eigvalsh(const struct dense_tensor* restrict a, struct dense_tensor* restrict lambda)
{
	assert(a->ndim == 2);
	assert(a->dim[0] == a->dim[1]);
	const ct_long n = a->dim[0];

	const ct_long dim_lambda[1] = { n };
	allocate_dense_tensor(CT_GPU_CTX_ARG(a->ctx) numeric_real_type(a->dtype), 1, dim_lambda, lambda);

	#ifndef CT_ENABLE_GPU

	// working copy of 'a', since its entries are overwritten by LAPACK
	const size_t a_nbytes = n * n * sizeof_numeric_type(a->dtype);
	void* a_work = ct_malloc(a_nbytes);
	memcpy(a_work, a->data, a_nbytes);

	const int ret = dense_tensor_eigvalsh_host(a->dtype, n, a_work, lambda->data);

	ct_free(a_work);

	return ret;

	#else

	// download the matrix 'a' to host memory (serving as working copy for LAPACK), compute the eigenvalues on the CPU, and upload the result
	const size_t a_nbytes      = n * n * sizeof_numeric_type(a->dtype);
	const size_t lambda_nbytes = n * sizeof_numeric_type(lambda->dtype);
	void* a_host      = ct_malloc(a_nbytes);
	void* lambda_host = ct_malloc(lambda_nbytes);

	int ret = mojo_gpu_tensor_download(a->ctx, a->data, a_nbytes, a_host);
	if (ret < 0) {
		logerror("downloading tensor from GPU failed, return value: %i\n", ret);
		ret = -3;
	}
	else
	{
		ret = dense_tensor_eigvalsh_host(a->dtype, n, a_host, lambda_host);
		if (ret == 0)
		{
			const int ret_up = mojo_gpu_tensor_upload(lambda->ctx, lambda->data, lambda_nbytes, lambda_host);
			if (ret_up < 0) {
				logerror("uploading tensor to GPU failed, return value: %i\n", ret_up);
				ret = -3;
			}
		}
	}

	ct_free(lambda_host);
	ct_free(a_host);

	return ret;

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the eigenvalues and -vectors of a (real symmetric or complex Hermitian) matrix 'a',
/// and store the result in 'u' and 'lambda' (will be allocated).
/// The eigenvalues are real and returned as vector.
///
int dense_tensor_eigh(const struct dense_tensor* restrict a, struct dense_tensor* restrict u, struct dense_tensor* restrict lambda)
{
	// require a square matrix
	assert(a->ndim == 2);
	assert(a->dim[0] == a->dim[1]);

	const ct_long dim_lambda[1]  = { a->dim[0] };
	allocate_dense_tensor(CT_GPU_CTX_ARG(a->ctx) a->dtype, a->ndim, a->dim, u);
	allocate_dense_tensor(CT_GPU_CTX_ARG(a->ctx) numeric_real_type(a->dtype), 1, dim_lambda, lambda);

	return dense_tensor_eigh_fill(a, u, lambda);
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the eigenvalues 'lambda_data' (real vector of length n, in host memory) and eigenvectors 'u_data' (n x n matrix,
/// in host memory) of the real symmetric or complex Hermitian n x n matrix 'a_work' (in host memory) of numeric data type 'dtype'
/// using LAPACK. The entries of 'a_work' are overwritten.
///
static int dense_tensor_eigh_host(const enum numeric_type dtype, const ct_long n, void* restrict a_work, void* restrict u_data, void* restrict lambda_data)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			// working copy of 'a' as temporary matrix 't' using column-major order (entries are overwritten)
			float* t = a_work;

			lapack_int info;
			// query workspace size
			lapack_int lwork  = -1;
			lapack_int liwork = -1;
			float work_size;
			lapack_int iwork_size;
			const lapack_int nlp = n;
			// "L" corresponds to "U" due to column-major order convention of LAPACK
			LAPACK_ssyevd("V", "L", &nlp, NULL, &nlp, NULL, &work_size, &lwork, &iwork_size, &liwork, &info);
			if (info != 0) {
				logerror("LAPACK function 'ssyevd' failed, return value: %i\n", info);
				return -1;
			}
			lwork  = (lapack_int)work_size;
			liwork = (lapack_int)iwork_size;
			float* work       = ct_malloc(lwork * sizeof(float));
			lapack_int* iwork = ct_malloc(liwork * sizeof(lapack_int));
			// data entries of 't' are overwritten with result
			LAPACK_ssyevd("V", "L", &nlp, t, &nlp, lambda_data, work, &lwork, iwork, &liwork, &info);
			ct_free(iwork);
			ct_free(work);
			if (info != 0) {
				logerror("LAPACK function 'ssyevd' failed, return value: %i\n", info);
				return -1;
			}

			// convert from column-major to row-major ordering
			float* udata = u_data;
			for (ct_long i = 0; i < n; i++) {
				for (ct_long j = 0; j < n; j++) {
					// column-major order for 't'
					udata[i*n + j] = t[i + n*j];
				}
			}


			break;
		}
		case CT_DOUBLE_REAL:
		{
			// working copy of 'a' as temporary matrix 't' using column-major order (entries are overwritten)
			double* t = a_work;

			lapack_int info;
			// query workspace size
			lapack_int lwork  = -1;
			lapack_int liwork = -1;
			double work_size;
			lapack_int iwork_size;
			const lapack_int nlp = n;
			// "L" corresponds to "U" due to column-major order convention of LAPACK
			LAPACK_dsyevd("V", "L", &nlp, NULL, &nlp, NULL, &work_size, &lwork, &iwork_size, &liwork, &info);
			if (info != 0) {
				logerror("LAPACK function 'dsyevd' failed, return value: %i\n", info);
				return -1;
			}
			lwork  = (lapack_int)work_size;
			liwork = (lapack_int)iwork_size;
			double* work      = ct_malloc(lwork * sizeof(double));
			lapack_int* iwork = ct_malloc(liwork * sizeof(lapack_int));
			// data entries of 't' are overwritten with result
			LAPACK_dsyevd("V", "L", &nlp, t, &nlp, lambda_data, work, &lwork, iwork, &liwork, &info);
			ct_free(iwork);
			ct_free(work);
			if (info != 0) {
				logerror("LAPACK function 'dsyevd' failed, return value: %i\n", info);
				return -1;
			}

			// convert from column-major to row-major ordering
			double* udata = u_data;
			for (ct_long i = 0; i < n; i++) {
				for (ct_long j = 0; j < n; j++) {
					// column-major order for 't'
					udata[i*n + j] = t[i + n*j];
				}
			}


			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			// working copy of 'a' as temporary matrix 't' using column-major order (entries are overwritten)
			scomplex* t = a_work;
			for (ct_long i = 0; i < n*n; i++) {
				t[i] = conjf(t[i]);
			}

			lapack_int info;
			// query workspace size
			lapack_int lwork  = -1;
			lapack_int lrwork = -1;
			lapack_int liwork = -1;
			scomplex work_size;
			float rwork_size;
			lapack_int iwork_size;
			const lapack_int nlp = n;
			// "L" corresponds to "U" due to column-major order convention of LAPACK
			LAPACK_cheevd("V", "L", &nlp, NULL, &nlp, NULL, &work_size, &lwork, &rwork_size, &lrwork, &iwork_size, &liwork, &info);
			if (info != 0) {
				logerror("LAPACK function 'cheevd' failed, return value: %i\n", info);
				return -1;
			}
			lwork  = (lapack_int)work_size;
			lrwork = (lapack_int)rwork_size;
			liwork = (lapack_int)iwork_size;
			scomplex* work    = ct_malloc(lwork * sizeof(scomplex));
			float* rwork      = ct_malloc(lrwork * sizeof(float));
			lapack_int* iwork = ct_malloc(liwork * sizeof(lapack_int));
			// data entries of 't' are overwritten with result
			LAPACK_cheevd("V", "L", &nlp, t, &nlp, lambda_data, work, &lwork, rwork, &lrwork, iwork, &liwork, &info);
			ct_free(iwork);
			ct_free(rwork);
			ct_free(work);
			if (info != 0) {
				logerror("LAPACK function 'cheevd' failed, return value: %i\n", info);
				return -1;
			}

			// convert from column-major to row-major ordering
			scomplex* udata = u_data;
			for (ct_long i = 0; i < n; i++) {
				for (ct_long j = 0; j < n; j++) {
					// column-major order for 't'
					udata[i*n + j] = t[i + n*j];
				}
			}


			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			// working copy of 'a' as temporary matrix 't' using column-major order (entries are overwritten)
			dcomplex* t = a_work;
			for (ct_long i = 0; i < n*n; i++) {
				t[i] = conj(t[i]);
			}

			lapack_int info;
			// query workspace size
			lapack_int lwork  = -1;
			lapack_int lrwork = -1;
			lapack_int liwork = -1;
			dcomplex work_size;
			double rwork_size;
			lapack_int iwork_size;
			const lapack_int nlp = n;
			// "L" corresponds to "U" due to column-major order convention of LAPACK
			LAPACK_zheevd("V", "L", &nlp, NULL, &nlp, NULL, &work_size, &lwork, &rwork_size, &lrwork, &iwork_size, &liwork, &info);
			if (info != 0) {
				logerror("LAPACK function 'zheevd' failed, return value: %i\n", info);
				return -1;
			}
			lwork  = (lapack_int)work_size;
			lrwork = (lapack_int)rwork_size;
			liwork = (lapack_int)iwork_size;
			dcomplex* work    = ct_malloc(lwork * sizeof(dcomplex));
			double* rwork     = ct_malloc(lrwork * sizeof(double));
			lapack_int* iwork = ct_malloc(liwork * sizeof(lapack_int));
			// data entries of 't' are overwritten with result
			LAPACK_zheevd("V", "L", &nlp, t, &nlp, lambda_data, work, &lwork, rwork, &lrwork, iwork, &liwork, &info);
			ct_free(iwork);
			ct_free(rwork);
			ct_free(work);
			if (info != 0) {
				logerror("LAPACK function 'zheevd' failed, return value: %i\n", info);
				return -1;
			}

			// convert from column-major to row-major ordering
			dcomplex* udata = u_data;
			for (ct_long i = 0; i < n; i++) {
				for (ct_long j = 0; j < n; j++) {
					// column-major order for 't'
					udata[i*n + j] = t[i + n*j];
				}
			}


			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the eigenvalues and -vectors of a (real symmetric or complex Hermitian) matrix 'a',
/// and store the result in 'u' and 'lambda', which must have been allocated beforehand.
/// The eigenvalues are real and returned as vector.
///
int dense_tensor_eigh_fill(const struct dense_tensor* restrict a, struct dense_tensor* restrict u, struct dense_tensor* restrict lambda)
{
	assert(u->dtype == a->dtype);
	assert(lambda->dtype == numeric_real_type(a->dtype));

	assert(a->ndim == 2);
	assert(u->ndim == 2);
	assert(lambda->ndim == 1);

	assert(a->dim[0] == a->dim[1]);
	const ct_long n = a->dim[0];

	assert(u->dim[0] == n);
	assert(u->dim[1] == n);
	assert(lambda->dim[0] == n);

	#ifndef CT_ENABLE_GPU

	// working copy of 'a', since its entries are overwritten by LAPACK
	const size_t a_nbytes = n * n * sizeof_numeric_type(a->dtype);
	void* a_work = ct_malloc(a_nbytes);
	memcpy(a_work, a->data, a_nbytes);

	const int ret = dense_tensor_eigh_host(a->dtype, n, a_work, u->data, lambda->data);

	ct_free(a_work);

	return ret;

	#else

	assert(a->ctx == u->ctx);
	assert(a->ctx == lambda->ctx);

	// download the matrix 'a' to host memory (serving as working copy for LAPACK), compute the eigen-decomposition on the CPU, and upload the result
	const size_t a_nbytes      = n * n * sizeof_numeric_type(a->dtype);
	const size_t lambda_nbytes = n * sizeof_numeric_type(lambda->dtype);
	void* a_host      = ct_malloc(a_nbytes);
	void* u_host      = ct_malloc(a_nbytes);
	void* lambda_host = ct_malloc(lambda_nbytes);

	int ret = mojo_gpu_tensor_download(a->ctx, a->data, a_nbytes, a_host);
	if (ret < 0) {
		logerror("downloading tensor from GPU failed, return value: %i\n", ret);
		ret = -3;
	}
	else
	{
		ret = dense_tensor_eigh_host(a->dtype, n, a_host, u_host, lambda_host);
		if (ret == 0)
		{
			const int ret_u      = mojo_gpu_tensor_upload(u->ctx, u->data, a_nbytes, u_host);
			const int ret_lambda = mojo_gpu_tensor_upload(lambda->ctx, lambda->data, lambda_nbytes, lambda_host);
			if (ret_u < 0 || ret_lambda < 0) {
				logerror("uploading tensor to GPU failed, return values: %i, %i\n", ret_u, ret_lambda);
				ret = -3;
			}
		}
	}

	ct_free(lambda_host);
	ct_free(u_host);
	ct_free(a_host);

	return ret;

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the "economical" singular value decomposition of the matrix 'a', and store the result in 'u', 's' and 'vh' (will be allocated).
/// The singular values 's' are returned as vector.
///
int dense_tensor_svd(const struct dense_tensor* restrict a, struct dense_tensor* restrict u, struct dense_tensor* restrict s, struct dense_tensor* restrict vh)
{
	// require a matrix
	assert(a->ndim == 2);

	const ct_long m = a->dim[0];
	const ct_long n = a->dim[1];
	const ct_long k = lmin(m, n);

	const ct_long dim_u[2]  = { m, k };
	const ct_long dim_s[1]  = { k };
	const ct_long dim_vh[2] = { k, n };
	allocate_dense_tensor(CT_GPU_CTX_ARG(a->ctx) a->dtype, 2, dim_u, u);
	allocate_dense_tensor(CT_GPU_CTX_ARG(a->ctx) numeric_real_type(a->dtype), 1, dim_s, s);
	allocate_dense_tensor(CT_GPU_CTX_ARG(a->ctx) a->dtype, 2, dim_vh, vh);

	return dense_tensor_svd_fill(a, u, s, vh);
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the "economical" singular value decomposition of the m x n matrix 'a_data' (row-major, in host memory) of numeric
/// data type 'dtype' using LAPACK, and store the result in 'u_data' (m x k), 's_data' (real vector of length k) and 'vh_data' (k x n),
/// with k = min(m, n), all in host memory. The output buffer 'u_data' (for m >= n) or 'vh_data' (for m < n) serves as working matrix;
/// 'a_data' may refer to this buffer, in which case its entries are overwritten and no copy of 'a' is required.
///
static int dense_tensor_svd_host(const enum numeric_type dtype, const ct_long m, const ct_long n,
	const void* a_data, void* u_data, void* restrict s_data, void* vh_data)
{
	const ct_long k = lmin(m, n);

	// flipping u <-> vh to avoid transpositions due to column- vs. row-major convention

	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			if (m >= n)
			{
				// copy 'a' into 'u' (unless 'a_data' already refers to 'u')
				if (a_data != u_data) {
					memcpy(u_data, a_data, m*n * sizeof(float));
				}

				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				float work_size;
				const lapack_int mlp = m;
				const lapack_int nlp = n;
				const lapack_int klp = k;
				LAPACK_sgesvd("S", "O", &nlp, &mlp, NULL, &klp, NULL, NULL, &nlp, NULL, &klp, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'sgesvd' failed, return value: %i\n", info);
					return -1;
				}
				lwork = (lapack_int)work_size;
				float* work = ct_malloc(lwork * sizeof(float));
				// data entries of 'u' are overwritten with result
				LAPACK_sgesvd("S", "O", &nlp, &mlp, u_data, &klp, s_data, vh_data, &nlp, NULL, &klp, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'sgesvd' failed, return value: %i\n", info);
					return -1;
				}
			}
			else  // m < n
			{
				// copy 'a' into 'vh' (unless 'a_data' already refers to 'vh')
				if (a_data != vh_data) {
					memcpy(vh_data, a_data, m*n * sizeof(float));
				}

				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				float work_size;
				const lapack_int mlp = m;
				const lapack_int nlp = n;
				const lapack_int klp = k;
				LAPACK_sgesvd("O", "S", &nlp, &mlp, NULL, &nlp, NULL, NULL, &nlp, NULL, &klp, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'sgesvd' failed, return value: %i\n", info);
					return -1;
				}
				lwork = (lapack_int)work_size;
				float* work = ct_malloc(lwork * sizeof(float));
				// data entries of 'vh' are overwritten with result
				LAPACK_sgesvd("O", "S", &nlp, &mlp, vh_data, &nlp, s_data, NULL, &nlp, u_data, &klp, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'sgesvd' failed, return value: %i\n", info);
					return -1;
				}
			}

			break;
		}
		case CT_DOUBLE_REAL:
		{
			if (m >= n)
			{
				// copy 'a' into 'u' (unless 'a_data' already refers to 'u')
				if (a_data != u_data) {
					memcpy(u_data, a_data, m*n * sizeof(double));
				}

				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				double work_size;
				const lapack_int mlp = m;
				const lapack_int nlp = n;
				const lapack_int klp = k;
				LAPACK_dgesvd("S", "O", &nlp, &mlp, NULL, &klp, NULL, NULL, &nlp, NULL, &klp, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'dgesvd' failed, return value: %i\n", info);
					return -1;
				}
				lwork = (lapack_int)work_size;
				double* work = ct_malloc(lwork * sizeof(double));
				// data entries of 'u' are overwritten with result
				LAPACK_dgesvd("S", "O", &nlp, &mlp, u_data, &klp, s_data, vh_data, &nlp, NULL, &klp, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'dgesvd' failed, return value: %i\n", info);
					return -1;
				}
			}
			else  // m < n
			{
				// copy 'a' into 'vh' (unless 'a_data' already refers to 'vh')
				if (a_data != vh_data) {
					memcpy(vh_data, a_data, m*n * sizeof(double));
				}

				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				double work_size;
				const lapack_int mlp = m;
				const lapack_int nlp = n;
				const lapack_int klp = k;
				LAPACK_dgesvd("O", "S", &nlp, &mlp, NULL, &nlp, NULL, NULL, &nlp, NULL, &klp, &work_size, &lwork, &info);
				if (info != 0) {
					logerror("LAPACK function 'dgesvd' failed, return value: %i\n", info);
					return -1;
				}
				lwork = (lapack_int)work_size;
				double* work = ct_malloc(lwork * sizeof(double));
				// data entries of 'vh' are overwritten with result
				LAPACK_dgesvd("O", "S", &nlp, &mlp, vh_data, &nlp, s_data, NULL, &nlp, u_data, &klp, work, &lwork, &info);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'dgesvd' failed, return value: %i\n", info);
					return -1;
				}
			}

			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			if (m >= n)
			{
				// copy 'a' into 'u' (unless 'a_data' already refers to 'u')
				if (a_data != u_data) {
					memcpy(u_data, a_data, m*n * sizeof(scomplex));
				}

				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				scomplex work_size;
				const lapack_int mlp = m;
				const lapack_int nlp = n;
				const lapack_int klp = k;
				LAPACK_cgesvd("S", "O", &nlp, &mlp, NULL, &klp, NULL, NULL, &nlp, NULL, &klp, &work_size, &lwork, NULL, &info);
				if (info != 0) {
					logerror("LAPACK function 'cgesvd' failed, return value: %i\n", info);
					return -1;
				}
				lwork = (lapack_int)work_size;
				scomplex* work = ct_malloc(lwork * sizeof(scomplex));
				float* rwork   = ct_malloc(5*k * sizeof(float));
				// data entries of 'u' are overwritten with result
				LAPACK_cgesvd("S", "O", &nlp, &mlp, u_data, &klp, s_data, vh_data, &nlp, NULL, &klp, work, &lwork, rwork, &info);
				ct_free(rwork);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'cgesvd' failed, return value: %i\n", info);
					return -1;
				}
			}
			else  // m < n
			{
				// copy 'a' into 'vh' (unless 'a_data' already refers to 'vh')
				if (a_data != vh_data) {
					memcpy(vh_data, a_data, m*n * sizeof(scomplex));
				}

				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				scomplex work_size;
				const lapack_int mlp = m;
				const lapack_int nlp = n;
				const lapack_int klp = k;
				LAPACK_cgesvd("O", "S", &nlp, &mlp, NULL, &nlp, NULL, NULL, &nlp, NULL, &klp, &work_size, &lwork, NULL, &info);
				if (info != 0) {
					logerror("LAPACK function 'cgesvd' failed, return value: %i\n", info);
					return -1;
				}
				lwork = (lapack_int)work_size;
				scomplex* work = ct_malloc(lwork * sizeof(scomplex));
				float* rwork   = ct_malloc(5*k * sizeof(float));
				// data entries of 'vh' are overwritten with result
				LAPACK_cgesvd("O", "S", &nlp, &mlp, vh_data, &nlp, s_data, NULL, &nlp, u_data, &klp, work, &lwork, rwork, &info);
				ct_free(rwork);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'cgesvd' failed, return value: %i\n", info);
					return -1;
				}
			}

			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			if (m >= n)
			{
				// copy 'a' into 'u' (unless 'a_data' already refers to 'u')
				if (a_data != u_data) {
					memcpy(u_data, a_data, m*n * sizeof(dcomplex));
				}

				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				dcomplex work_size;
				const lapack_int mlp = m;
				const lapack_int nlp = n;
				const lapack_int klp = k;
				LAPACK_zgesvd("S", "O", &nlp, &mlp, NULL, &klp, NULL, NULL, &nlp, NULL, &klp, &work_size, &lwork, NULL, &info);
				if (info != 0) {
					logerror("LAPACK function 'zgesvd' failed, return value: %i\n", info);
					return -1;
				}
				lwork = (lapack_int)work_size;
				dcomplex* work = ct_malloc(lwork * sizeof(dcomplex));
				double* rwork   = ct_malloc(5*k * sizeof(double));
				// data entries of 'u' are overwritten with result
				LAPACK_zgesvd("S", "O", &nlp, &mlp, u_data, &klp, s_data, vh_data, &nlp, NULL, &klp, work, &lwork, rwork, &info);
				ct_free(rwork);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'zgesvd' failed, return value: %i\n", info);
					return -1;
				}
			}
			else  // m < n
			{
				// copy 'a' into 'vh' (unless 'a_data' already refers to 'vh')
				if (a_data != vh_data) {
					memcpy(vh_data, a_data, m*n * sizeof(dcomplex));
				}

				lapack_int info;
				// query workspace size
				lapack_int lwork = -1;
				dcomplex work_size;
				const lapack_int mlp = m;
				const lapack_int nlp = n;
				const lapack_int klp = k;
				LAPACK_zgesvd("O", "S", &nlp, &mlp, NULL, &nlp, NULL, NULL, &nlp, NULL, &klp, &work_size, &lwork, NULL, &info);
				if (info != 0) {
					logerror("LAPACK function 'zgesvd' failed, return value: %i\n", info);
					return -1;
				}
				lwork = (lapack_int)work_size;
				dcomplex* work = ct_malloc(lwork * sizeof(dcomplex));
				double* rwork  = ct_malloc(5*k * sizeof(double));
				// data entries of 'vh' are overwritten with result
				LAPACK_zgesvd("O", "S", &nlp, &mlp, vh_data, &nlp, s_data, NULL, &nlp, u_data, &klp, work, &lwork, rwork, &info);
				ct_free(rwork);
				ct_free(work);
				if (info != 0) {
					logerror("LAPACK function 'zgesvd' failed, return value: %i\n", info);
					return -1;
				}
			}

			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the "economical" singular value decomposition of the matrix 'a', and store the result in 'u', 's' and 'vh',
/// which must have been allocated beforehand. The singular values 's' are returned as vector.
///
int dense_tensor_svd_fill(const struct dense_tensor* restrict a, struct dense_tensor* restrict u, struct dense_tensor* restrict s, struct dense_tensor* restrict vh)
{
	assert( u->dtype == a->dtype);
	assert( s->dtype == numeric_real_type(a->dtype));
	assert(vh->dtype == a->dtype);

	assert( a->ndim == 2);
	assert( u->ndim == 2);
	assert( s->ndim == 1);
	assert(vh->ndim == 2);

	const ct_long m = a->dim[0];
	const ct_long n = a->dim[1];
	const ct_long k = lmin(m, n);

	assert( u->dim[0] == m);
	assert( u->dim[1] == k);
	assert( s->dim[0] == k);
	assert(vh->dim[0] == k);
	assert(vh->dim[1] == n);

	#ifndef CT_ENABLE_GPU

	return dense_tensor_svd_host(a->dtype, m, n, a->data, u->data, s->data, vh->data);

	#else

	assert(a->ctx ==  u->ctx);
	assert(a->ctx ==  s->ctx);
	assert(a->ctx == vh->ctx);

	// download the matrix 'a' to host memory, directly into the buffer serving as working matrix for LAPACK
	// ('u' for m >= n, 'vh' for m < n), compute the singular value decomposition on the CPU, and upload the result
	const size_t dtype_size = sizeof_numeric_type(a->dtype);
	const size_t u_nbytes  = m * k * dtype_size;
	const size_t s_nbytes  = k * sizeof_numeric_type(s->dtype);
	const size_t vh_nbytes = k * n * dtype_size;
	void*  u_host = ct_malloc(u_nbytes);
	void*  s_host = ct_malloc(s_nbytes);
	void* vh_host = ct_malloc(vh_nbytes);
	void*  a_host = (m >= n ? u_host : vh_host);

	int ret = mojo_gpu_tensor_download(a->ctx, a->data, m * n * dtype_size, a_host);
	if (ret < 0) {
		logerror("downloading tensor from GPU failed, return value: %i\n", ret);
		ret = -3;
	}
	else
	{
		ret = dense_tensor_svd_host(a->dtype, m, n, a_host, u_host, s_host, vh_host);
		if (ret == 0)
		{
			const int ret_u  = mojo_gpu_tensor_upload( u->ctx,  u->data,  u_nbytes,  u_host);
			const int ret_s  = mojo_gpu_tensor_upload( s->ctx,  s->data,  s_nbytes,  s_host);
			const int ret_vh = mojo_gpu_tensor_upload(vh->ctx, vh->data, vh_nbytes, vh_host);
			if (ret_u < 0 || ret_s < 0 || ret_vh < 0) {
				logerror("uploading tensor to GPU failed, return values: %i, %i, %i\n", ret_u, ret_s, ret_vh);
				ret = -3;
			}
		}
	}

	ct_free(vh_host);
	ct_free( s_host);
	ct_free( u_host);

	return ret;

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Extract the sub-block with dimensions 'bdim' by taking elements indexed by 'idx' along each dimension
/// from the original tensor 't'; the degree remains the same as in 't'.
///
void dense_tensor_block(const struct dense_tensor* restrict t, const ct_long* restrict bdim, const ct_long** idx, struct dense_tensor* restrict b)
{
	// create new tensor 'b' of same data type and degree as 't'
	allocate_dense_tensor(CT_GPU_CTX_ARG(t->ctx) t->dtype, t->ndim, bdim, b);

	#ifndef CT_ENABLE_GPU

	if (t->ndim == 0)
	{
		// copy single scalar entry
		memcpy(b->data, t->data, sizeof_numeric_type(t->dtype));
		return;
	}

	const ct_long nelem = dense_tensor_num_elements(b);

	ct_long* index_t = ct_calloc(t->ndim, sizeof(ct_long));
	ct_long* index_b = ct_calloc(b->ndim, sizeof(ct_long));

	// map first index of tensor 'b' to index of tensor 't', except for last dimension (will be handled in copy loop)
	for (int i = 0; i < t->ndim - 1; i++)
	{
		assert(t->dim[i] > 0 && b->dim[i] > 0);
		index_t[i] = idx[i][0];
	}
	// convert back to offset of tensor 't'
	ct_long ot = tensor_index_to_offset(t->ndim, t->dim, index_t);

	const ct_long* last_idx = idx[b->ndim - 1];

	for (ct_long ob = 0; ob < nelem; ob += b->dim[b->ndim - 1])
	{
		// main copy loop along last dimension
		// (treating last dimension separately to avoid calling index conversion function for each single element)
		const ct_long n = b->dim[b->ndim - 1];
		switch (t->dtype)
		{
			case CT_SINGLE_REAL:
			{
				const float* tdata = (const float*)t->data + ot;
				float*       bdata =       (float*)b->data + ob;
				for (ct_long j = 0; j < n; j++)
				{
					bdata[j] = tdata[last_idx[j]];
				}
				break;
			}
			case CT_DOUBLE_REAL:
			{
				const double* tdata = (const double*)t->data + ot;
				double*       bdata =       (double*)b->data + ob;
				for (ct_long j = 0; j < n; j++)
				{
					bdata[j] = tdata[last_idx[j]];
				}
				break;
			}
			case CT_SINGLE_COMPLEX:
			{
				const scomplex* tdata = (const scomplex*)t->data + ot;
				scomplex*       bdata =       (scomplex*)b->data + ob;
				for (ct_long j = 0; j < n; j++)
				{
					bdata[j] = tdata[last_idx[j]];
				}
				break;
			}
			case CT_DOUBLE_COMPLEX:
			{
				const dcomplex* tdata = (const dcomplex*)t->data + ot;
				dcomplex*       bdata =       (dcomplex*)b->data + ob;
				for (ct_long j = 0; j < n; j++)
				{
					bdata[j] = tdata[last_idx[j]];
				}
				break;
			}
			default:
			{
				// unknown data type
				assert(false);
			}
		}

		// advance index of tensor 'b' by b->dim[b->ndim - 1] elements
		next_tensor_index(b->ndim - 1, b->dim, index_b);
		// map index of tensor 'b' to index of tensor 't', except for last dimension (will be handled in copy loop)
		for (int i = 0; i < t->ndim - 1; i++) {
			index_t[i] = idx[i][index_b[i]];
		}
		// convert back to offset of tensor 't'
		ot = tensor_index_to_offset(t->ndim, t->dim, index_t);
	}

	// clean up
	ct_free(index_b);
	ct_free(index_t);

	#else

	const int ret = mojo_gpu_block(t->ctx, t->dtype, t->ndim, t->dim, bdim, idx, t->data, b->data);
	if (ret < 0) {
		logerror("GPU function for extracting a tensor block failed, return value: %i\n", ret);
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Test whether two dense tensors agree elementwise within tolerance 'tol'.
///
bool dense_tensor_allclose(const struct dense_tensor* restrict s, const struct dense_tensor* restrict t, const double tol)
{
	// compare data types
	if (s->dtype != t->dtype) {
		return false;
	}

	// compare degrees
	if (s->ndim != t->ndim) {
		return false;
	}

	// compare dimensions
	for (int i = 0; i < s->ndim; i++)
	{
		if (s->dim[i] != t->dim[i]) {
			return false;
		}
	}

	// compare entries
	const ct_long nelem = dense_tensor_num_elements(s);

	#ifndef CT_ENABLE_GPU

	if (uniform_distance(s->dtype, nelem, s->data, t->data) > tol) {
		return false;
	}

	return true;

	#else

	assert(s->ctx == t->ctx);

	// count the entries deviating by more than 'tol'
	// (equivalent to comparing the uniform distance with 'tol', since NaN differences are ignored by the maximum as well)
	ct_long count;
	const int ret = mojo_gpu_count_abs_diff_greater(s->ctx, s->dtype, nelem, s->data, t->data, tol, &count);
	if (ret < 0) {
		logerror("GPU function for comparing tensors failed, return value: %i\n", ret);
		return false;
	}

	return count == 0;

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Test whether a dense tensors is entrywise zero within tolerance 'tol'.
///
/// To test whether the tensor is exactly zero, set 'tol = 0.0'.
///
bool dense_tensor_is_zero(const struct dense_tensor* t, const double tol)
{
	const ct_long nelem = dense_tensor_num_elements(t);

	#ifndef CT_ENABLE_GPU

	switch (t->dtype)
	{
		case CT_SINGLE_REAL:
		{
			const float* data = t->data;
			for (ct_long i = 0; i < nelem; i++) {
				if (fabsf(data[i]) > tol) {
					return false;
				}
			}
			break;
		}
		case CT_DOUBLE_REAL:
		{
			const double* data = t->data;
			for (ct_long i = 0; i < nelem; i++) {
				if (fabs(data[i]) > tol) {
					return false;
				}
			}
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			const scomplex* data = t->data;
			for (ct_long i = 0; i < nelem; i++) {
				if (cabsf(data[i]) > tol) {
					return false;
				}
			}
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			const dcomplex* data = t->data;
			for (ct_long i = 0; i < nelem; i++) {
				if (cabs(data[i]) > tol) {
					return false;
				}
			}
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
			return false;
		}
	}

	return true;

	#else

	// count the entries with absolute value greater than 'tol'
	ct_long count;
	const int ret = mojo_gpu_count_abs_greater(t->ctx, t->dtype, nelem, t->data, tol, &count);
	if (ret < 0) {
		logerror("GPU function for testing whether a tensor is zero failed, return value: %i\n", ret);
		return false;
	}

	return count == 0;

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Test whether a dense tensors is close to the identity matrix within tolerance 'tol'.
///
bool dense_tensor_is_identity(const struct dense_tensor* t, const double tol)
{
	// must be a matrix
	if (t->ndim != 2) {
		return false;
	}

	// must be a square matrix
	if (t->dim[0] != t->dim[1]) {
		return false;
	}

	#ifndef CT_ENABLE_GPU

	// entries
	const ct_long n = t->dim[0] * t->dim[1];
	switch (t->dtype)
	{
		case CT_SINGLE_REAL:
		{
			const float* data = t->data;
			for (ct_long i = 0; i < n; i++)
			{
				const float ref = (i % (t->dim[0] + 1) == 0 ? 1 : 0);
				if (fabsf(data[i] - ref) > tol) {
					return false;
				}
			}
			break;
		}
		case CT_DOUBLE_REAL:
		{
			const double* data = t->data;
			for (ct_long i = 0; i < n; i++)
			{
				const double ref = (i % (t->dim[0] + 1) == 0 ? 1 : 0);
				if (fabs(data[i] - ref) > tol) {
					return false;
				}
			}
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			const scomplex* data = t->data;
			for (ct_long i = 0; i < n; i++)
			{
				const scomplex ref = (i % (t->dim[0] + 1) == 0 ? 1 : 0);
				if (cabsf(data[i] - ref) > tol) {
					return false;
				}
			}
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			const dcomplex* data = t->data;
			for (ct_long i = 0; i < n; i++)
			{
				const dcomplex ref = (i % (t->dim[0] + 1) == 0 ? 1 : 0);
				if (cabs(data[i] - ref) > tol) {
					return false;
				}
			}
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
			return false;
		}
	}

	return true;

	#else

	// count the entries deviating from the identity matrix by more than 'tol'
	ct_long count;
	const int ret = mojo_gpu_count_identity_deviation(t->ctx, t->dtype, t->dim[0], t->data, tol, &count);
	if (ret < 0) {
		logerror("GPU function for testing whether a tensor is the identity failed, return value: %i\n", ret);
		return false;
	}

	return count == 0;

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Test whether a dense tensors is self-adjoint (a real symmetric or complex Hermitian matrix) within tolerance 'tol'.
///
bool dense_tensor_is_self_adjoint(const struct dense_tensor* t, const double tol)
{
	// must be a matrix
	if (t->ndim != 2) {
		return false;
	}

	// must be a square matrix
	if (t->dim[0] != t->dim[1]) {
		return false;
	}

	#ifndef CT_ENABLE_GPU

	// entries
	switch (t->dtype)
	{
		case CT_SINGLE_REAL:
		{
			const float* data = t->data;
			for (ct_long i = 0; i < t->dim[0]; i++) {
				for (ct_long j = i + 1; j < t->dim[1]; j++) {
					if (fabsf(data[i*t->dim[1] + j] - data[j*t->dim[1] + i]) > tol) {
						return false;
					}
				}
			}
			break;
		}
		case CT_DOUBLE_REAL:
		{
			const double* data = t->data;
			for (ct_long i = 0; i < t->dim[0]; i++) {
				for (ct_long j = i + 1; j < t->dim[1]; j++) {
					if (fabs(data[i*t->dim[1] + j] - data[j*t->dim[1] + i]) > tol) {
						return false;
					}
				}
			}
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			const scomplex* data = t->data;
			for (ct_long i = 0; i < t->dim[0]; i++) {
				for (ct_long j = i; j < t->dim[1]; j++) {
					if (cabsf(data[i*t->dim[1] + j] - conjf(data[j*t->dim[1] + i])) > tol) {
						return false;
					}
				}
			}
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			const dcomplex* data = t->data;
			for (ct_long i = 0; i < t->dim[0]; i++) {
				for (ct_long j = i; j < t->dim[1]; j++) {
					if (cabs(data[i*t->dim[1] + j] - conj(data[j*t->dim[1] + i])) > tol) {
						return false;
					}
				}
			}
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
			return false;
		}
	}

	return true;

	#else

	// count the entries deviating from the corresponding entries of the adjoint matrix by more than 'tol'
	ct_long count;
	const int ret = mojo_gpu_count_adjoint_deviation(t->ctx, t->dtype, t->dim[0], t->data, tol, &count);
	if (ret < 0) {
		logerror("GPU function for testing whether a tensor is self-adjoint failed, return value: %i\n", ret);
		return false;
	}

	return count == 0;

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Test whether a dense tensors is an isometry within tolerance 'tol'.
///
bool dense_tensor_is_isometry(const struct dense_tensor* t, const double tol, const bool transpose)
{
	// must be a matrix
	if (t->ndim != 2) {
		return false;
	}

	bool is_isometry;
	if (is_real_numeric_type(t->dtype))
	{
		struct dense_tensor t2;
		if (!transpose) {
			dense_tensor_dot(numeric_one(t->dtype), t, TENSOR_AXIS_RANGE_LEADING, t, TENSOR_AXIS_RANGE_LEADING, 1, &t2);
		}
		else {
			dense_tensor_dot(numeric_one(t->dtype), t, TENSOR_AXIS_RANGE_TRAILING, t, TENSOR_AXIS_RANGE_TRAILING, 1, &t2);
		}

		is_isometry = dense_tensor_is_identity(&t2, tol);

		delete_dense_tensor(&t2);
	}
	else
	{
		struct dense_tensor tc;
		copy_dense_tensor(t, &tc);
		conjugate_dense_tensor(&tc);

		struct dense_tensor t2;
		if (!transpose) {
			dense_tensor_dot(numeric_one(t->dtype), &tc, TENSOR_AXIS_RANGE_LEADING, t, TENSOR_AXIS_RANGE_LEADING, 1, &t2);
		}
		else {
			dense_tensor_dot(numeric_one(t->dtype), t, TENSOR_AXIS_RANGE_TRAILING, &tc, TENSOR_AXIS_RANGE_TRAILING, 1, &t2);
		}

		is_isometry = dense_tensor_is_identity(&t2, tol);

		delete_dense_tensor(&t2);
		delete_dense_tensor(&tc);
	}

	return is_isometry;
}
