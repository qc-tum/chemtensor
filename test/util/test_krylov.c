#include <math.h>
#include <complex.h>
#include "krylov.h"
#include "cblas_ct.h"
#include "aligned_memory.h"
#include "hdf5_util.h"


static void multiply_matrix_vector_s(const ct_long n, const void* restrict data, const float* restrict v, float* restrict ret)
{
	const float* a = (float*)data;

	// perform matrix-vector multiplication
	cblas_sgemv(CblasRowMajor, CblasNoTrans, n, n, 1.f, a, n, v, 1, 0.f, ret, 1);
}


static void multiply_matrix_vector_d(const ct_long n, const void* restrict data, const double* restrict v, double* restrict ret)
{
	const double* a = (double*)data;

	// perform matrix-vector multiplication
	cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n, 1., a, n, v, 1, 0., ret, 1);
}


static void multiply_matrix_vector_c(const ct_long n, const void* restrict data, const scomplex* restrict v, scomplex* restrict ret)
{
	const scomplex* a = (scomplex*)data;

	// perform matrix-vector multiplication
	const scomplex one  = 1;
	const scomplex zero = 0;
	cblas_cgemv(CblasRowMajor, CblasNoTrans, n, n, &one, a, n, v, 1, &zero, ret, 1);
}


static void multiply_matrix_vector_z(const ct_long n, const void* restrict data, const dcomplex* restrict v, dcomplex* restrict ret)
{
	const dcomplex* a = (dcomplex*)data;

	// perform matrix-vector multiplication
	const dcomplex one  = 1;
	const dcomplex zero = 0;
	cblas_zgemv(CblasRowMajor, CblasNoTrans, n, n, &one, a, n, v, 1, &zero, ret, 1);
}


#ifdef CT_ENABLE_GPU

//________________________________________________________________________________________________________________________
///
/// \brief Square matrix (row-major) in GPU memory, for the GPU matrix-vector multiplication callback.
///
struct gpu_matrix_data
{
	mojo_gpu_context* ctx;      //!< GPU context
	enum numeric_type dtype;    //!< numeric data type
	const mojo_gpu_tensor* a;   //!< square matrix (row-major) in GPU memory
};


static void multiply_matrix_vector_gpu(const ct_long n, const void* data, const mojo_gpu_tensor* v, mojo_gpu_tensor* ret)
{
	const struct gpu_matrix_data* mdata = data;
	mojo_gpu_gemm(mdata->ctx, mdata->dtype, 0, 0, n, 1, n, numeric_one(mdata->dtype), mdata->a, v, numeric_zero(mdata->dtype), ret);
}


//________________________________________________________________________________________________________________________
///
/// \brief Convert real numbers stored in double precision to the real data type 'rdtype'.
///
static void store_real_numbers(const enum numeric_type rdtype, const ct_long n, const double* x, void* y)
{
	for (ct_long i = 0; i < n; i++) {
		numeric_from_double(x[i], rdtype, (int8_t*)y + i * sizeof_numeric_type(rdtype));
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Negate the entries of the vector 'x' of length n and numeric data type 'dtype' (real and imaginary parts).
///
static void negate_vector(const enum numeric_type dtype, const ct_long n, void* x)
{
	// number of real components
	const ct_long nr = n * (ct_long)(sizeof_numeric_type(dtype) / sizeof_numeric_type(numeric_real_type(dtype)));
	if (numeric_real_type(dtype) == CT_SINGLE_REAL) {
		for (ct_long k = 0; k < nr; k++) {
			((float*)x)[k] = -((float*)x)[k];
		}
	}
	else {
		for (ct_long k = 0; k < nr; k++) {
			((double*)x)[k] = -((double*)x)[k];
		}
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Run the GPU Lanczos iteration on the matrix 'a' and starting vector 'vstart' (host memory), and compare with the reference data.
///
static char* check_lanczos_iteration_gpu(const enum numeric_type dtype, const ct_long n, const int maxiter, const void* a, const void* vstart,
	const void* alpha_ref, const void* beta_ref, const void* v_ref, const double tol)
{
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}

	const enum numeric_type rdtype = numeric_real_type(dtype);
	const size_t dtype_size = sizeof_numeric_type(dtype);

	mojo_gpu_tensor* a_gpu      = mojo_gpu_tensor_malloc(ctx, n*n * dtype_size);
	mojo_gpu_tensor* vstart_gpu = mojo_gpu_tensor_malloc(ctx, n   * dtype_size);
	mojo_gpu_tensor* v_gpu      = mojo_gpu_tensor_malloc(ctx, n*maxiter * dtype_size);
	mojo_gpu_tensor_upload(ctx, a_gpu,      n*n * dtype_size, a);
	mojo_gpu_tensor_upload(ctx, vstart_gpu, n   * dtype_size, vstart);

	struct gpu_matrix_data mdata = { .ctx = ctx, .dtype = dtype, .a = a_gpu };

	// alpha and beta are returned in double precision
	double* alpha = ct_malloc(maxiter       * sizeof(double));
	double* beta  = ct_malloc((maxiter - 1) * sizeof(double));
	int numiter;
	if (lanczos_iteration_gpu(ctx, dtype, n, multiply_matrix_vector_gpu, &mdata, vstart_gpu, maxiter, alpha, beta, v_gpu, &numiter) < 0) {
		return "Lanczos iteration on GPU failed";
	}
	if (numiter != maxiter) {
		return "number of reported iterations on GPU does not match expected number";
	}

	void* alpha_r = ct_malloc(maxiter       * sizeof(double));
	void* beta_r  = ct_malloc((maxiter - 1) * sizeof(double));
	store_real_numbers(rdtype, maxiter,     alpha, alpha_r);
	store_real_numbers(rdtype, maxiter - 1, beta,  beta_r);
	void* v = ct_malloc(n*maxiter * dtype_size);
	mojo_gpu_tensor_download(ctx, v_gpu, n*maxiter * dtype_size, v);

	// compare
	if (uniform_distance(rdtype, maxiter, alpha_r, alpha_ref) > tol) {
		return "'alpha' vector computed on GPU does not match reference";
	}
	if (uniform_distance(rdtype, maxiter - 1, beta_r, beta_ref) > tol) {
		return "'beta' vector computed on GPU does not match reference";
	}
	if (uniform_distance(dtype, maxiter*n, v, v_ref) > tol) {
		return "'v' matrix computed on GPU does not match reference";
	}

	// clean up
	ct_free(v);
	ct_free(beta_r);
	ct_free(alpha_r);
	ct_free(beta);
	ct_free(alpha);
	mojo_gpu_tensor_free(ctx, v_gpu,      n*maxiter * dtype_size);
	mojo_gpu_tensor_free(ctx, vstart_gpu, n   * dtype_size);
	mojo_gpu_tensor_free(ctx, a_gpu,      n*n * dtype_size);
	mojo_gpu_destroy_context(ctx);

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Run the GPU Krylov eigensolver on the matrix 'a' and starting vector 'vstart' (host memory), and compare with the
/// reference eigenvalues and eigenvectors ('numeig' columns of 'u_ritz_ref'), also testing the special case of a single eigenvector.
///
static char* check_eigensystem_krylov_symmetric_gpu(const enum numeric_type dtype, const ct_long n, const int maxiter, const int numeig,
	const void* a, const void* vstart, const void* lambda_ref, const void* u_ritz_ref, const double tol_lambda, const double tol_u)
{
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}

	const enum numeric_type rdtype = numeric_real_type(dtype);
	const size_t dtype_size = sizeof_numeric_type(dtype);

	mojo_gpu_tensor* a_gpu      = mojo_gpu_tensor_malloc(ctx, n*n * dtype_size);
	mojo_gpu_tensor* vstart_gpu = mojo_gpu_tensor_malloc(ctx, n   * dtype_size);
	mojo_gpu_tensor_upload(ctx, a_gpu,      n*n * dtype_size, a);
	mojo_gpu_tensor_upload(ctx, vstart_gpu, n   * dtype_size, vstart);

	struct gpu_matrix_data mdata = { .ctx = ctx, .dtype = dtype, .a = a_gpu };

	// full number of eigenvalues, and the special case of a single eigenvector
	const int numeig_list[2] = { numeig, 1 };
	for (int r = 0; r < 2; r++)
	{
		const int ne = numeig_list[r];

		mojo_gpu_tensor* u_ritz_gpu = mojo_gpu_tensor_malloc(ctx, n*ne * dtype_size);
		double* lambda = ct_malloc(ne * sizeof(double));
		if (eigensystem_krylov_symmetric_gpu(ctx, dtype, n, multiply_matrix_vector_gpu, &mdata, vstart_gpu, maxiter, ne, lambda, u_ritz_gpu) < 0) {
			return "'eigensystem_krylov_symmetric_gpu' failed internally";
		}
		void* lambda_r = ct_malloc(ne * sizeof(double));
		store_real_numbers(rdtype, ne, lambda, lambda_r);
		void* u_ritz = ct_malloc(n*ne * dtype_size);
		mojo_gpu_tensor_download(ctx, u_ritz_gpu, n*ne * dtype_size, u_ritz);

		// compare
		if (uniform_distance(rdtype, ne, lambda_r, lambda_ref) > tol_lambda) {
			return "Ritz eigenvalues computed on GPU do not match reference";
		}
		// Ritz eigenvectors can differ by sign factors
		void* x = ct_malloc(n * dtype_size);
		void* y = ct_malloc(n * dtype_size);
		double d = 0;
		for (int i = 0; i < ne; i++)
		{
			// extract i-th Ritz eigenvector and reference vector (columns of the n x ne and n x numeig matrices)
			for (ct_long j = 0; j < n; j++)
			{
				// casting to int8_t* to ensure that pointer arithmetic is performed in terms of bytes
				memcpy((int8_t*)x + j * dtype_size, (const int8_t*)u_ritz     + (j*ne     + i) * dtype_size, dtype_size);
				memcpy((int8_t*)y + j * dtype_size, (const int8_t*)u_ritz_ref + (j*numeig + i) * dtype_size, dtype_size);
			}
			const double dv0 = uniform_distance(dtype, n, x, y);
			// include (-1) factor
			negate_vector(dtype, n, x);
			const double dv1 = uniform_distance(dtype, n, x, y);
			d = fmax(d, fmin(dv0, dv1));
		}
		ct_free(y);
		ct_free(x);
		if (d > tol_u) {
			return "Ritz eigenvectors computed on GPU do not match reference";
		}

		ct_free(u_ritz);
		ct_free(lambda_r);
		ct_free(lambda);
		mojo_gpu_tensor_free(ctx, u_ritz_gpu, n*ne * dtype_size);
	}

	// clean up
	mojo_gpu_tensor_free(ctx, vstart_gpu, n   * dtype_size);
	mojo_gpu_tensor_free(ctx, a_gpu,      n*n * dtype_size);
	mojo_gpu_destroy_context(ctx);

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Run the GPU Krylov matrix exponential on the matrix 'a', vector 'v' and time step 'dt' (scalar of type 'dtype'),
/// all in host memory, and compare with the reference vector.
///
static char* check_expm_krylov_symmetric_gpu(const enum numeric_type dtype, const ct_long n, const int maxiter, const void* a, const void* v,
	const void* dt, const void* vt_ref, const double tol)
{
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}

	const size_t dtype_size = sizeof_numeric_type(dtype);

	mojo_gpu_tensor* a_gpu  = mojo_gpu_tensor_malloc(ctx, n*n * dtype_size);
	mojo_gpu_tensor* v_gpu  = mojo_gpu_tensor_malloc(ctx, n   * dtype_size);
	mojo_gpu_tensor* vt_gpu = mojo_gpu_tensor_malloc(ctx, n   * dtype_size);
	mojo_gpu_tensor_upload(ctx, a_gpu, n*n * dtype_size, a);
	mojo_gpu_tensor_upload(ctx, v_gpu, n   * dtype_size, v);

	struct gpu_matrix_data mdata = { .ctx = ctx, .dtype = dtype, .a = a_gpu };

	if (expm_krylov_symmetric_gpu(ctx, dtype, n, multiply_matrix_vector_gpu, &mdata, v_gpu, dt, maxiter, vt_gpu) < 0) {
		return "'expm_krylov_symmetric_gpu' failed internally";
	}
	void* vt = ct_malloc(n * dtype_size);
	mojo_gpu_tensor_download(ctx, vt_gpu, n * dtype_size, vt);

	// compare
	if (uniform_distance(dtype, n, vt, vt_ref) > tol) {
		return "Krylov subspace approximation of matrix exponential applied to vector computed on GPU does not match reference";
	}

	// clean up
	ct_free(vt);
	mojo_gpu_tensor_free(ctx, vt_gpu, n   * dtype_size);
	mojo_gpu_tensor_free(ctx, v_gpu,  n   * dtype_size);
	mojo_gpu_tensor_free(ctx, a_gpu,  n*n * dtype_size);
	mojo_gpu_destroy_context(ctx);

	return 0;
}

#endif


char* test_lanczos_iteration_s()
{
	hid_t file = H5Fopen("../test/util/data/test_lanczos_iteration_s.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_lanczos_iteration_s failed";
	}

	// "large" matrix dimension
	const ct_long n = 273;

	// maximum number of iterations
	const int maxiter = 19;

	// load 'a' matrix from disk
	float* a = ct_malloc(n*n * sizeof(float));
	if (read_hdf5_dataset(file, "a", H5T_NATIVE_FLOAT, a) < 0) {
		return "reading matrix entries from disk failed";
	}

	// load starting vector from disk
	float* vstart = ct_malloc(n * sizeof(float));
	if (read_hdf5_dataset(file, "vstart", H5T_NATIVE_FLOAT, vstart) < 0) {
		return "reading starting vector from disk failed";
	}

	float* alpha = ct_malloc(maxiter       * sizeof(float));
	float* beta  = ct_malloc((maxiter - 1) * sizeof(float));
	float* v     = ct_malloc(n*maxiter     * sizeof(float));

	// perform Lanczos iteration
	int numiter;
	lanczos_iteration_s(n, multiply_matrix_vector_s, a, vstart, maxiter, alpha, beta, v, &numiter);

	if (numiter != maxiter) {
		return "number of reported iterations does not match expected number";
	}

	// load reference data from disk
	float* alpha_ref = ct_malloc(maxiter       * sizeof(float));
	float* beta_ref  = ct_malloc((maxiter - 1) * sizeof(float));
	float* v_ref     = ct_malloc(maxiter*n     * sizeof(float));
	if (read_hdf5_dataset(file, "alpha", H5T_NATIVE_FLOAT, alpha_ref) < 0) {
		return "reading 'alpha' vector from disk failed";
	}
	if (read_hdf5_dataset(file, "beta", H5T_NATIVE_FLOAT, beta_ref) < 0) {
		return "reading 'beta' vector from disk failed";
	}
	if (read_hdf5_dataset(file, "v", H5T_NATIVE_FLOAT, v_ref) < 0) {
		return "reading 'v' matrix from disk failed";
	}

	// compare
	if (uniform_distance(CT_SINGLE_REAL, maxiter, alpha, alpha_ref) > 1e-5) {
		return "'alpha' vector does not match reference";
	}
	if (uniform_distance(CT_SINGLE_REAL, maxiter - 1, beta, beta_ref) > 1e-5) {
		return "'beta' vector does not match reference";
	}
	if (uniform_distance(CT_SINGLE_REAL, maxiter*n, v, v_ref) > 1e-5) {
		return "'v' matrix does not match reference";
	}

	#ifdef CT_ENABLE_GPU
	// GPU version on the same data
	char* msg = check_lanczos_iteration_gpu(CT_SINGLE_REAL, n, maxiter, a, vstart, alpha_ref, beta_ref, v_ref, 1e-5);
	if (msg != NULL) {
		return msg;
	}
	#endif

	// clean up
	ct_free(v_ref);
	ct_free(beta_ref);
	ct_free(alpha_ref);
	ct_free(v);
	ct_free(beta);
	ct_free(alpha);
	ct_free(vstart);
	ct_free(a);

	H5Fclose(file);

	return 0;
}


char* test_lanczos_iteration_d()
{
	hid_t file = H5Fopen("../test/util/data/test_lanczos_iteration_d.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_lanczos_iteration_d failed";
	}

	// "large" matrix dimension
	const ct_long n = 319;

	// maximum number of iterations
	const int maxiter = 24;

	// load 'a' matrix from disk
	double* a = ct_malloc(n*n * sizeof(double));
	if (read_hdf5_dataset(file, "a", H5T_NATIVE_DOUBLE, a) < 0) {
		return "reading matrix entries from disk failed";
	}

	// load starting vector from disk
	double* vstart = ct_malloc(n * sizeof(double));
	if (read_hdf5_dataset(file, "vstart", H5T_NATIVE_DOUBLE, vstart) < 0) {
		return "reading starting vector from disk failed";
	}

	double* alpha = ct_malloc(maxiter       * sizeof(double));
	double* beta  = ct_malloc((maxiter - 1) * sizeof(double));
	double* v     = ct_malloc(n*maxiter     * sizeof(double));

	// perform Lanczos iteration
	int numiter;
	lanczos_iteration_d(n, multiply_matrix_vector_d, a, vstart, maxiter, alpha, beta, v, &numiter);

	if (numiter != maxiter) {
		return "number of reported iterations does not match expected number";
	}

	// load reference data from disk
	double* alpha_ref = ct_malloc(maxiter       * sizeof(double));
	double* beta_ref  = ct_malloc((maxiter - 1) * sizeof(double));
	double* v_ref     = ct_malloc(maxiter*n     * sizeof(double));
	if (read_hdf5_dataset(file, "alpha", H5T_NATIVE_DOUBLE, alpha_ref) < 0) {
		return "reading 'alpha' vector from disk failed";
	}
	if (read_hdf5_dataset(file, "beta", H5T_NATIVE_DOUBLE, beta_ref) < 0) {
		return "reading 'beta' vector from disk failed";
	}
	if (read_hdf5_dataset(file, "v", H5T_NATIVE_DOUBLE, v_ref) < 0) {
		return "reading 'v' matrix from disk failed";
	}

	// compare
	if (uniform_distance(CT_DOUBLE_REAL, maxiter, alpha, alpha_ref) > 1e-13) {
		return "'alpha' vector does not match reference";
	}
	if (uniform_distance(CT_DOUBLE_REAL, maxiter - 1, beta, beta_ref) > 1e-13) {
		return "'beta' vector does not match reference";
	}
	if (uniform_distance(CT_DOUBLE_REAL, maxiter*n, v, v_ref) > 1e-13) {
		return "'v' matrix does not match reference";
	}

	#ifdef CT_ENABLE_GPU
	// GPU version on the same data
	char* msg = check_lanczos_iteration_gpu(CT_DOUBLE_REAL, n, maxiter, a, vstart, alpha_ref, beta_ref, v_ref, 1e-13);
	if (msg != NULL) {
		return msg;
	}
	#endif

	// clean up
	ct_free(v_ref);
	ct_free(beta_ref);
	ct_free(alpha_ref);
	ct_free(v);
	ct_free(beta);
	ct_free(alpha);
	ct_free(vstart);
	ct_free(a);

	H5Fclose(file);

	return 0;
}


char* test_lanczos_iteration_c()
{
	hid_t file = H5Fopen("../test/util/data/test_lanczos_iteration_c.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_lanczos_iteration_c failed";
	}

	const hid_t hdf5_scomplex_id = construct_hdf5_single_complex_dtype(false);

	// "large" matrix dimension
	const ct_long n = 283;

	// maximum number of iterations
	const int maxiter = 25;

	// load 'a' matrix from disk
	scomplex* a = ct_malloc(n*n * sizeof(scomplex));
	if (read_hdf5_dataset(file, "a", hdf5_scomplex_id, a) < 0) {
		return "reading matrix entries from disk failed";
	}

	// load starting vector from disk
	scomplex* vstart = ct_malloc(n * sizeof(scomplex));
	if (read_hdf5_dataset(file, "vstart", hdf5_scomplex_id, vstart) < 0) {
		return "reading starting vector from disk failed";
	}

	float* alpha = ct_malloc(maxiter       * sizeof(float));
	float* beta  = ct_malloc((maxiter - 1) * sizeof(float));
	scomplex* v  = ct_malloc(maxiter*n     * sizeof(scomplex));

	// perform Lanczos iteration
	int numiter;
	lanczos_iteration_c(n, multiply_matrix_vector_c, a, vstart, maxiter, alpha, beta, v, &numiter);

	if (numiter != maxiter) {
		return "number of reported iterations does not match expected number";
	}

	// load reference data from disk
	float* alpha_ref = ct_malloc(maxiter       * sizeof(float));
	float* beta_ref  = ct_malloc((maxiter - 1) * sizeof(float));
	scomplex* v_ref  = ct_malloc(maxiter*n     * sizeof(scomplex));
	if (read_hdf5_dataset(file, "alpha", H5T_NATIVE_FLOAT, alpha_ref) < 0) {
		return "reading 'alpha' vector from disk failed";
	}
	if (read_hdf5_dataset(file, "beta", H5T_NATIVE_FLOAT, beta_ref) < 0) {
		return "reading 'beta' vector from disk failed";
	}
	if (read_hdf5_dataset(file, "v", hdf5_scomplex_id, v_ref) < 0) {
		return "reading 'v' matrix from disk failed";
	}

	// compare
	if (uniform_distance(CT_SINGLE_REAL, maxiter, alpha, alpha_ref) > 1e-5) {
		return "'alpha' vector does not match reference";
	}
	if (uniform_distance(CT_SINGLE_REAL, maxiter - 1, beta, beta_ref) > 1e-5) {
		return "'beta' vector does not match reference";
	}
	if (uniform_distance(CT_SINGLE_COMPLEX, maxiter*n, v, v_ref) > 1e-5) {
		return "'v' matrix does not match reference";
	}

	#ifdef CT_ENABLE_GPU
	// GPU version on the same data
	char* msg = check_lanczos_iteration_gpu(CT_SINGLE_COMPLEX, n, maxiter, a, vstart, alpha_ref, beta_ref, v_ref, 1e-5);
	if (msg != NULL) {
		return msg;
	}
	#endif

	// clean up
	ct_free(v_ref);
	ct_free(beta_ref);
	ct_free(alpha_ref);
	ct_free(v);
	ct_free(beta);
	ct_free(alpha);
	ct_free(vstart);
	ct_free(a);

	H5Tclose(hdf5_scomplex_id);
	H5Fclose(file);

	return 0;
}


char* test_lanczos_iteration_z()
{
	hid_t file = H5Fopen("../test/util/data/test_lanczos_iteration_z.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_lanczos_iteration_z failed";
	}

	const hid_t hdf5_dcomplex_id = construct_hdf5_double_complex_dtype(false);

	// "large" matrix dimension
	const ct_long n = 173;

	// maximum number of iterations
	const int maxiter = 24;

	// load 'a' matrix from disk
	dcomplex* a = ct_malloc(n*n * sizeof(dcomplex));
	if (read_hdf5_dataset(file, "a", hdf5_dcomplex_id, a) < 0) {
		return "reading matrix entries from disk failed";
	}

	// load starting vector from disk
	dcomplex* vstart = ct_malloc(n * sizeof(dcomplex));
	if (read_hdf5_dataset(file, "vstart", hdf5_dcomplex_id, vstart) < 0) {
		return "reading starting vector from disk failed";
	}

	double* alpha = ct_malloc(maxiter       * sizeof(double));
	double* beta  = ct_malloc((maxiter - 1) * sizeof(double));
	dcomplex* v   = ct_malloc(maxiter*n     * sizeof(dcomplex));

	// perform Lanczos iteration
	int numiter;
	lanczos_iteration_z(n, multiply_matrix_vector_z, a, vstart, maxiter, alpha, beta, v, &numiter);

	if (numiter != maxiter) {
		return "number of reported iterations does not match expected number";
	}

	// load reference data from disk
	double* alpha_ref = ct_malloc(maxiter       * sizeof(double));
	double* beta_ref  = ct_malloc((maxiter - 1) * sizeof(double));
	dcomplex* v_ref   = ct_malloc(maxiter*n     * sizeof(dcomplex));
	if (read_hdf5_dataset(file, "alpha", H5T_NATIVE_DOUBLE, alpha_ref) < 0) {
		return "reading 'alpha' vector from disk failed";
	}
	if (read_hdf5_dataset(file, "beta", H5T_NATIVE_DOUBLE, beta_ref) < 0) {
		return "reading 'beta' vector from disk failed";
	}
	if (read_hdf5_dataset(file, "v", hdf5_dcomplex_id, v_ref) < 0) {
		return "reading 'v' matrix from disk failed";
	}

	// compare
	if (uniform_distance(CT_DOUBLE_REAL, maxiter, alpha, alpha_ref) > 1e-13) {
		return "'alpha' vector does not match reference";
	}
	if (uniform_distance(CT_DOUBLE_REAL, maxiter - 1, beta, beta_ref) > 1e-13) {
		return "'beta' vector does not match reference";
	}
	if (uniform_distance(CT_DOUBLE_COMPLEX, maxiter*n, v, v_ref) > 1e-13) {
		return "'v' matrix does not match reference";
	}

	#ifdef CT_ENABLE_GPU
	// GPU version on the same data
	char* msg = check_lanczos_iteration_gpu(CT_DOUBLE_COMPLEX, n, maxiter, a, vstart, alpha_ref, beta_ref, v_ref, 1e-13);
	if (msg != NULL) {
		return msg;
	}
	#endif

	// clean up
	ct_free(v_ref);
	ct_free(beta_ref);
	ct_free(alpha_ref);
	ct_free(v);
	ct_free(beta);
	ct_free(alpha);
	ct_free(vstart);
	ct_free(a);

	H5Tclose(hdf5_dcomplex_id);
	H5Fclose(file);

	return 0;
}


char* test_eigensystem_krylov_symmetric_s()
{
	hid_t file = H5Fopen("../test/util/data/test_eigensystem_krylov_symmetric_s.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_eigensystem_krylov_symmetric_s failed";
	}

	// "large" matrix dimension
	const ct_long n = 203;

	// maximum number of iterations
	const int maxiter = 29;

	// number of eigenvalues and -vectors
	const int numeig = 4;

	// load 'a' matrix from disk
	float* a = ct_malloc(n*n * sizeof(float));
	if (read_hdf5_dataset(file, "a", H5T_NATIVE_FLOAT, a) < 0) {
		return "reading matrix entries from disk failed";
	}

	// load starting vector from disk
	float* vstart = ct_malloc(n * sizeof(float));
	if (read_hdf5_dataset(file, "vstart", H5T_NATIVE_FLOAT, vstart) < 0) {
		return "reading starting vector from disk failed";
	}

	float* lambda = ct_malloc(numeig   * sizeof(float));
	float* u_ritz = ct_malloc(n*numeig * sizeof(float));
	int ret = eigensystem_krylov_symmetric_s(n, multiply_matrix_vector_s, a, vstart, maxiter, numeig, lambda, u_ritz);
	if (ret < 0) {
		return "'eigensystem_krylov_symmetric_s' failed internally";
	}

	// load reference data from disk
	float* lambda_ref = ct_malloc(numeig   * sizeof(float));
	float* u_ritz_ref = ct_malloc(n*numeig * sizeof(float));
	if (read_hdf5_dataset(file, "lambda", H5T_NATIVE_FLOAT, lambda_ref) < 0) {
		return "reading Ritz eigenvalues from disk failed";
	}
	if (read_hdf5_dataset(file, "u_ritz", H5T_NATIVE_FLOAT, u_ritz_ref) < 0) {
		return "reading Ritz eigenvectors from disk failed";
	}

	// compare
	if (uniform_distance(CT_SINGLE_REAL, numeig, lambda, lambda_ref) > 1e-5) {
		return "Ritz eigenvalues do not match reference";
	}
	// Ritz eigenvectors can differ by sign factors
	float d = 0;
	for (int i = 0; i < numeig; i++)
	{
		float dv0 = 0;
		for (ct_long j = 0; j < n; j++)
		{
			dv0 = fmaxf(dv0, fabsf(u_ritz[j*numeig + i] - u_ritz_ref[j*numeig + i]));
		}
		// include (-1) factor
		float dv1 = 0;
		for (ct_long j = 0; j < n; j++)
		{
			dv1 = fmaxf(dv1, fabsf(u_ritz[j*numeig + i] + u_ritz_ref[j*numeig + i]));
		}
		d = fmaxf(d, fminf(dv0, dv1));
	}
	if (d > 1e-5) {
		return "Ritz eigenvectors do not match reference";
	}

	#ifdef CT_ENABLE_GPU
	// GPU version on the same data
	char* msg = check_eigensystem_krylov_symmetric_gpu(CT_SINGLE_REAL, n, maxiter, numeig, a, vstart, lambda_ref, u_ritz_ref, 1e-5, 1e-5);
	if (msg != NULL) {
		return msg;
	}
	#endif

	ct_free(u_ritz_ref);
	ct_free(lambda_ref);
	ct_free(u_ritz);
	ct_free(lambda);
	ct_free(vstart);
	ct_free(a);

	H5Fclose(file);

	return 0;
}


char* test_eigensystem_krylov_symmetric_d()
{
	hid_t file = H5Fopen("../test/util/data/test_eigensystem_krylov_symmetric_d.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_eigensystem_krylov_symmetric_d failed";
	}

	// "large" matrix dimension
	const ct_long n = 197;

	// maximum number of iterations
	const int maxiter = 35;

	// number of eigenvalues and -vectors
	const int numeig = 5;

	// load 'a' matrix from disk
	double* a = ct_malloc(n*n * sizeof(double));
	if (read_hdf5_dataset(file, "a", H5T_NATIVE_DOUBLE, a) < 0) {
		return "reading matrix entries from disk failed";
	}

	// load starting vector from disk
	double* vstart = ct_malloc(n * sizeof(double));
	if (read_hdf5_dataset(file, "vstart", H5T_NATIVE_DOUBLE, vstart) < 0) {
		return "reading starting vector from disk failed";
	}

	double* lambda = ct_malloc(numeig   * sizeof(double));
	double* u_ritz = ct_malloc(n*numeig * sizeof(double));
	int ret = eigensystem_krylov_symmetric_d(n, multiply_matrix_vector_d, a, vstart, maxiter, numeig, lambda, u_ritz);
	if (ret < 0) {
		return "'eigensystem_krylov_symmetric_d' failed internally";
	}

	// load reference data from disk
	double* lambda_ref = ct_malloc(numeig   * sizeof(double));
	double* u_ritz_ref = ct_malloc(n*numeig * sizeof(double));
	if (read_hdf5_dataset(file, "lambda", H5T_NATIVE_DOUBLE, lambda_ref) < 0) {
		return "reading Ritz eigenvalues from disk failed";
	}
	if (read_hdf5_dataset(file, "u_ritz", H5T_NATIVE_DOUBLE, u_ritz_ref) < 0) {
		return "reading Ritz eigenvectors from disk failed";
	}

	// compare
	if (uniform_distance(CT_DOUBLE_REAL, numeig, lambda, lambda_ref) > 1e-13) {
		return "Ritz eigenvalues do not match reference";
	}
	// Ritz eigenvectors can differ by sign factors
	double d = 0;
	for (int i = 0; i < numeig; i++)
	{
		double dv0 = 0;
		for (ct_long j = 0; j < n; j++)
		{
			dv0 = fmax(dv0, fabs(u_ritz[j*numeig + i] - u_ritz_ref[j*numeig + i]));
		}
		// include (-1) factor
		double dv1 = 0;
		for (ct_long j = 0; j < n; j++)
		{
			dv1 = fmax(dv1, fabs(u_ritz[j*numeig + i] + u_ritz_ref[j*numeig + i]));
		}
		d = fmax(d, fmin(dv0, dv1));
	}
	if (d > 1e-12) {
		return "Ritz eigenvectors do not match reference";
	}

	#ifdef CT_ENABLE_GPU
	// GPU version on the same data
	char* msg = check_eigensystem_krylov_symmetric_gpu(CT_DOUBLE_REAL, n, maxiter, numeig, a, vstart, lambda_ref, u_ritz_ref, 1e-13, 1e-12);
	if (msg != NULL) {
		return msg;
	}
	#endif

	ct_free(u_ritz_ref);
	ct_free(lambda_ref);
	ct_free(u_ritz);
	ct_free(lambda);
	ct_free(vstart);
	ct_free(a);

	H5Fclose(file);

	return 0;
}


char* test_eigensystem_krylov_symmetric_c()
{
	hid_t file = H5Fopen("../test/util/data/test_eigensystem_krylov_symmetric_c.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_eigensystem_krylov_symmetric_c failed";
	}

	const hid_t hdf5_scomplex_id = construct_hdf5_single_complex_dtype(false);

	// "large" matrix dimension
	const ct_long n = 174;

	// maximum number of iterations
	const int maxiter = 33;

	// number of eigenvalues and -vectors
	const int numeig = 5;

	// load 'a' matrix from disk
	scomplex* a = ct_malloc(n*n * sizeof(scomplex));
	if (read_hdf5_dataset(file, "a", hdf5_scomplex_id, a) < 0) {
		return "reading matrix entries from disk failed";
	}

	// load starting vector from disk
	scomplex* vstart = ct_malloc(n * sizeof(scomplex));
	if (read_hdf5_dataset(file, "vstart", hdf5_scomplex_id, vstart) < 0) {
		return "reading starting vector from disk failed";
	}

	float* lambda    = ct_malloc(numeig   * sizeof(float));
	scomplex* u_ritz = ct_malloc(n*numeig * sizeof(scomplex));
	int ret = eigensystem_krylov_symmetric_c(n, multiply_matrix_vector_c, a, vstart, maxiter, numeig, lambda, u_ritz);
	if (ret < 0) {
		return "'eigensystem_krylov_symmetric_c' failed internally";
	}

	// load reference data from disk
	float*    lambda_ref = ct_malloc(numeig   * sizeof(float));
	scomplex* u_ritz_ref = ct_malloc(n*numeig * sizeof(scomplex));
	if (read_hdf5_dataset(file, "lambda", H5T_NATIVE_FLOAT, lambda_ref) < 0) {
		return "reading Ritz eigenvalues from disk failed";
	}
	if (read_hdf5_dataset(file, "u_ritz", hdf5_scomplex_id, u_ritz_ref) < 0) {
		return "reading Ritz eigenvectors from disk failed";
	}

	// compare
	if (uniform_distance(CT_SINGLE_REAL, numeig, lambda, lambda_ref) > 1e-5) {
		return "Ritz eigenvalues do not match reference";
	}
	// Ritz eigenvectors can differ by phase factors
	float d = 0;
	for (int i = 0; i < numeig; i++)
	{
		float dv0 = 0;
		for (ct_long j = 0; j < n; j++)
		{
			dv0 = fmaxf(dv0, cabsf(u_ritz[j*numeig + i] - u_ritz_ref[j*numeig + i]));
		}
		// include (-1) factor
		float dv1 = 0;
		for (ct_long j = 0; j < n; j++)
		{
			dv1 = fmaxf(dv1, cabsf(u_ritz[j*numeig + i] + u_ritz_ref[j*numeig + i]));
		}
		d = fmaxf(d, fminf(dv0, dv1));
	}
	if (d > 1e-5) {
		return "Ritz eigenvectors do not match reference";
	}

	#ifdef CT_ENABLE_GPU
	// GPU version on the same data
	char* msg = check_eigensystem_krylov_symmetric_gpu(CT_SINGLE_COMPLEX, n, maxiter, numeig, a, vstart, lambda_ref, u_ritz_ref, 1e-5, 1e-5);
	if (msg != NULL) {
		return msg;
	}
	#endif

	ct_free(u_ritz_ref);
	ct_free(lambda_ref);
	ct_free(u_ritz);
	ct_free(lambda);
	ct_free(vstart);
	ct_free(a);

	H5Tclose(hdf5_scomplex_id);
	H5Fclose(file);

	return 0;
}


char* test_eigensystem_krylov_symmetric_z()
{
	hid_t file = H5Fopen("../test/util/data/test_eigensystem_krylov_symmetric_z.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_eigensystem_krylov_symmetric_z failed";
	}

	const hid_t hdf5_dcomplex_id = construct_hdf5_double_complex_dtype(false);

	// "large" matrix dimension
	const ct_long n = 185;

	// maximum number of iterations
	const int maxiter = 37;

	// number of eigenvalues and -vectors
	const int numeig = 6;

	// load 'a' matrix from disk
	dcomplex* a = ct_malloc(n*n * sizeof(dcomplex));
	if (read_hdf5_dataset(file, "a", hdf5_dcomplex_id, a) < 0) {
		return "reading matrix entries from disk failed";
	}

	// load starting vector from disk
	dcomplex* vstart = ct_malloc(n * sizeof(dcomplex));
	if (read_hdf5_dataset(file, "vstart", hdf5_dcomplex_id, vstart) < 0) {
		return "reading starting vector from disk failed";
	}

	double* lambda   = ct_malloc(numeig   * sizeof(double));
	dcomplex* u_ritz = ct_malloc(n*numeig * sizeof(dcomplex));
	int ret = eigensystem_krylov_symmetric_z(n, multiply_matrix_vector_z, a, vstart, maxiter, numeig, lambda, u_ritz);
	if (ret < 0) {
		return "'eigensystem_krylov_symmetric_z' failed internally";
	}

	// load reference data from disk
	double*   lambda_ref = ct_malloc(numeig   * sizeof(double));
	dcomplex* u_ritz_ref = ct_malloc(n*numeig * sizeof(dcomplex));
	if (read_hdf5_dataset(file, "lambda", H5T_NATIVE_DOUBLE, lambda_ref) < 0) {
		return "reading Ritz eigenvalues from disk failed";
	}
	if (read_hdf5_dataset(file, "u_ritz", hdf5_dcomplex_id, u_ritz_ref) < 0) {
		return "reading Ritz eigenvectors from disk failed";
	}

	// compare
	if (uniform_distance(CT_DOUBLE_REAL, numeig, lambda, lambda_ref) > 1e-13) {
		return "Ritz eigenvalues do not match reference";
	}
	// Ritz eigenvectors can differ by phase factors
	double d = 0;
	for (int i = 0; i < numeig; i++)
	{
		double dv0 = 0;
		for (ct_long j = 0; j < n; j++)
		{
			dv0 = fmax(dv0, cabs(u_ritz[j*numeig + i] - u_ritz_ref[j*numeig + i]));
		}
		// include (-1) factor
		double dv1 = 0;
		for (ct_long j = 0; j < n; j++)
		{
			dv1 = fmax(dv1, cabs(u_ritz[j*numeig + i] + u_ritz_ref[j*numeig + i]));
		}
		d = fmax(d, fmin(dv0, dv1));
	}
	if (d > 1e-12) {
		return "Ritz eigenvectors do not match reference";
	}

	#ifdef CT_ENABLE_GPU
	// GPU version on the same data
	char* msg = check_eigensystem_krylov_symmetric_gpu(CT_DOUBLE_COMPLEX, n, maxiter, numeig, a, vstart, lambda_ref, u_ritz_ref, 1e-13, 1e-12);
	if (msg != NULL) {
		return msg;
	}
	#endif

	ct_free(u_ritz_ref);
	ct_free(lambda_ref);
	ct_free(u_ritz);
	ct_free(lambda);
	ct_free(vstart);
	ct_free(a);

	H5Tclose(hdf5_dcomplex_id);
	H5Fclose(file);

	return 0;
}


char* test_expm_krylov_symmetric_s()
{
	hid_t file = H5Fopen("../test/util/data/test_expm_krylov_symmetric_s.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_expm_krylov_symmetric_s failed";
	}

	// "large" matrix dimension
	const ct_long n = 196;

	// maximum number of iterations
	const int maxiter = 15;

	// time step
	float dt;
	if (read_hdf5_attribute(file, "dt", H5T_NATIVE_FLOAT, &dt) < 0) {
		return "reading time step from disk failed";
	}

	// load 'a' matrix from disk
	float* a = ct_malloc(n*n * sizeof(float));
	if (read_hdf5_dataset(file, "a", H5T_NATIVE_FLOAT, a) < 0) {
		return "reading matrix entries from disk failed";
	}

	// load input vector from disk
	float* v = ct_malloc(n * sizeof(float));
	if (read_hdf5_dataset(file, "v", H5T_NATIVE_FLOAT, v) < 0) {
		return "reading input vector from disk failed";
	}

	float* vt = ct_malloc(n * sizeof(float));
	if (expm_krylov_symmetric_s(n, multiply_matrix_vector_s, a, v, dt, maxiter, vt) < 0) {
		return "'expm_krylov_symmetric_s' failed internally";
	}

	// load reference data from disk
	float* vt_ref = ct_malloc(n * sizeof(float));
	if (read_hdf5_dataset(file, "vt", H5T_NATIVE_FLOAT, vt_ref) < 0) {
		return "reading reference vector from disk failed";
	}

	// compare
	if (uniform_distance(CT_SINGLE_REAL, n, vt, vt_ref) > 1e-5) {
		return "Krylov subspace approximation of matrix exponential applied to vector does not match reference";
	}

	#ifdef CT_ENABLE_GPU
	// GPU version on the same data
	char* msg = check_expm_krylov_symmetric_gpu(CT_SINGLE_REAL, n, maxiter, a, v, &dt, vt_ref, 1e-5);
	if (msg != NULL) {
		return msg;
	}
	#endif

	ct_free(vt_ref);
	ct_free(vt);
	ct_free(v);
	ct_free(a);

	H5Fclose(file);

	return 0;
}


char* test_expm_krylov_symmetric_d()
{
	hid_t file = H5Fopen("../test/util/data/test_expm_krylov_symmetric_d.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_expm_krylov_symmetric_d failed";
	}

	// "large" matrix dimension
	const ct_long n = 213;

	// maximum number of iterations
	const int maxiter = 21;

	// time step
	double dt;
	if (read_hdf5_attribute(file, "dt", H5T_NATIVE_DOUBLE, &dt) < 0) {
		return "reading time step from disk failed";
	}

	// load 'a' matrix from disk
	double* a = ct_malloc(n*n * sizeof(double));
	if (read_hdf5_dataset(file, "a", H5T_NATIVE_DOUBLE, a) < 0) {
		return "reading matrix entries from disk failed";
	}

	// load input vector from disk
	double* v = ct_malloc(n * sizeof(double));
	if (read_hdf5_dataset(file, "v", H5T_NATIVE_DOUBLE, v) < 0) {
		return "reading input vector from disk failed";
	}

	double* vt = ct_malloc(n * sizeof(double));
	if (expm_krylov_symmetric_d(n, multiply_matrix_vector_d, a, v, dt, maxiter, vt) < 0) {
		return "'expm_krylov_symmetric_d' failed internally";
	}

	// load reference data from disk
	double* vt_ref = ct_malloc(n * sizeof(double));
	if (read_hdf5_dataset(file, "vt", H5T_NATIVE_DOUBLE, vt_ref) < 0) {
		return "reading reference vector from disk failed";
	}

	// compare
	if (uniform_distance(CT_DOUBLE_REAL, n, vt, vt_ref) > 1e-12) {
		return "Krylov subspace approximation of matrix exponential applied to vector does not match reference";
	}

	#ifdef CT_ENABLE_GPU
	// GPU version on the same data
	char* msg = check_expm_krylov_symmetric_gpu(CT_DOUBLE_REAL, n, maxiter, a, v, &dt, vt_ref, 1e-12);
	if (msg != NULL) {
		return msg;
	}
	#endif

	ct_free(vt_ref);
	ct_free(vt);
	ct_free(v);
	ct_free(a);

	H5Fclose(file);

	return 0;
}


char* test_expm_krylov_symmetric_c()
{
	hid_t file = H5Fopen("../test/util/data/test_expm_krylov_symmetric_c.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_expm_krylov_symmetric_c failed";
	}

	const hid_t hdf5_scomplex_id = construct_hdf5_single_complex_dtype(false);

	// "large" matrix dimension
	const ct_long n = 187;

	// maximum number of iterations
	const int maxiter = 16;

	// complex time step
	scomplex dt;
	if (read_hdf5_attribute(file, "dt", hdf5_scomplex_id, &dt) < 0) {
		return "reading time step from disk failed";
	}

	// load 'a' matrix from disk
	scomplex* a = ct_malloc(n*n * sizeof(scomplex));
	if (read_hdf5_dataset(file, "a", hdf5_scomplex_id, a) < 0) {
		return "reading matrix entries from disk failed";
	}

	// load input vector from disk
	scomplex* v = ct_malloc(n * sizeof(scomplex));
	if (read_hdf5_dataset(file, "v", hdf5_scomplex_id, v) < 0) {
		return "reading input vector from disk failed";
	}

	scomplex* vt = ct_malloc(n * sizeof(scomplex));
	if (expm_krylov_symmetric_c(n, multiply_matrix_vector_c, a, v, dt, maxiter, vt) < 0) {
		return "'expm_krylov_symmetric_c' failed internally";
	}

	// load reference data from disk
	scomplex* vt_ref = ct_malloc(n * sizeof(scomplex));
	if (read_hdf5_dataset(file, "vt", hdf5_scomplex_id, vt_ref) < 0) {
		return "reading reference vector from disk failed";
	}

	// compare
	if (uniform_distance(CT_SINGLE_COMPLEX, n, vt, vt_ref) > 1e-5) {
		return "Krylov subspace approximation of matrix exponential applied to vector does not match reference";
	}

	#ifdef CT_ENABLE_GPU
	// GPU version on the same data
	char* msg = check_expm_krylov_symmetric_gpu(CT_SINGLE_COMPLEX, n, maxiter, a, v, &dt, vt_ref, 1e-5);
	if (msg != NULL) {
		return msg;
	}
	#endif

	ct_free(vt_ref);
	ct_free(vt);
	ct_free(v);
	ct_free(a);

	H5Tclose(hdf5_scomplex_id);
	H5Fclose(file);

	return 0;
}


char* test_expm_krylov_symmetric_z()
{
	hid_t file = H5Fopen("../test/util/data/test_expm_krylov_symmetric_z.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_expm_krylov_symmetric_z failed";
	}

	const hid_t hdf5_dcomplex_id = construct_hdf5_double_complex_dtype(false);

	// "large" matrix dimension
	const ct_long n = 232;

	// maximum number of iterations
	const int maxiter = 24;

	// complex time step
	dcomplex dt;
	if (read_hdf5_attribute(file, "dt", hdf5_dcomplex_id, &dt) < 0) {
		return "reading time step from disk failed";
	}

	// load 'a' matrix from disk
	dcomplex* a = ct_malloc(n*n * sizeof(dcomplex));
	if (read_hdf5_dataset(file, "a", hdf5_dcomplex_id, a) < 0) {
		return "reading matrix entries from disk failed";
	}

	// load input vector from disk
	dcomplex* v = ct_malloc(n * sizeof(dcomplex));
	if (read_hdf5_dataset(file, "v", hdf5_dcomplex_id, v) < 0) {
		return "reading input vector from disk failed";
	}

	dcomplex* vt = ct_malloc(n * sizeof(dcomplex));
	if (expm_krylov_symmetric_z(n, multiply_matrix_vector_z, a, v, dt, maxiter, vt) < 0) {
		return "'expm_krylov_symmetric_z' failed internally";
	}

	// load reference data from disk
	dcomplex* vt_ref = ct_malloc(n * sizeof(dcomplex));
	if (read_hdf5_dataset(file, "vt", hdf5_dcomplex_id, vt_ref) < 0) {
		return "reading reference vector from disk failed";
	}

	// compare
	if (uniform_distance(CT_DOUBLE_COMPLEX, n, vt, vt_ref) > 1e-12) {
		return "Krylov subspace approximation of matrix exponential applied to vector does not match reference";
	}

	#ifdef CT_ENABLE_GPU
	// GPU version on the same data
	char* msg = check_expm_krylov_symmetric_gpu(CT_DOUBLE_COMPLEX, n, maxiter, a, v, &dt, vt_ref, 1e-12);
	if (msg != NULL) {
		return msg;
	}
	#endif

	ct_free(vt_ref);
	ct_free(vt);
	ct_free(v);
	ct_free(a);

	H5Tclose(hdf5_dcomplex_id);
	H5Fclose(file);

	return 0;
}
