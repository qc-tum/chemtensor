/// \file krylov.c
/// \brief Krylov subspace algorithms.

#include <math.h>
#include <complex.h>
#include <assert.h>
#include "krylov.h"
#include "cblas_ct.h"
#include "lapack_ct.h"
#include "aligned_memory.h"
#include "util.h"
#include "logging.h"


#ifndef FLT_EPSILON
// 2^{-23}
#define FLT_EPSILON 1.1920928955078125e-7
#endif

#ifndef DBL_EPSILON
// 2^{-52}
#define DBL_EPSILON 2.2204460492503131e-16
#endif


//________________________________________________________________________________________________________________________
///
/// \brief Perform a "matrix free" Lanczos iteration for real-valued single precision vectors.
///
void lanczos_iteration_s(const ct_long n, lanczos_linear_func_s afunc, const void* restrict adata, const float* restrict vstart, const int maxiter,
	float* restrict alpha, float* restrict beta, float* restrict v, int* restrict numiter)
{
	float* w = ct_malloc(n * sizeof(float));

	// set first "v" vector to normalized starting vector
	memcpy(v, vstart, n * sizeof(float));
	float nrm = cblas_snrm2(n, v, 1);
	assert(nrm > 0);
	cblas_sscal(n, 1/nrm, v, 1);

	for (int j = 0; j < maxiter - 1; j++)
	{
		// w' = A v_j
		afunc(n, adata, &v[j*n], w);

		// alpha_j = <w', v_j>
		alpha[j] = cblas_sdot(n, w, 1, &v[j*n], 1);

		// w = w' - alpha_j v_j - beta_j v_{j-1}
		if (j > 0) {
			for (ct_long i = 0; i < n; i++) {
				w[i] -= alpha[j] * v[j*n + i] + beta[j - 1] * v[(j - 1)*n + i];
			}
		}
		else {
			for (ct_long i = 0; i < n; i++) {
				w[i] -= alpha[j] * v[j*n + i];
			}
		}

		// beta_{j+1} = ||w||
		beta[j] = cblas_snrm2(n, w, 1);

		if (beta[j] < 100 * n * (float)FLT_EPSILON)
		{
			// premature end of iterations
			(*numiter) = j + 1;
			ct_free(w);
			return;
		}

		// v_{j+1} = w / beta[j+1]
		assert(beta[j] > 0);
		const float inv_beta = 1 / beta[j];
		for (ct_long i = 0; i < n; i++)
		{
			v[(j + 1)*n + i] = inv_beta * w[i];
		}
	}

	// complete final iteration
	{
		int j = maxiter - 1;

		// w' = A v_j
		afunc(n, adata, &v[j*n], w);

		// alpha_j = <w', v_j>
		alpha[j] = cblas_sdot(n, w, 1, &v[j*n], 1);
	}

	ct_free(w);

	(*numiter) = maxiter;
}


//________________________________________________________________________________________________________________________
///
/// \brief Perform a "matrix free" Lanczos iteration for real-valued double precision vectors.
///
void lanczos_iteration_d(const ct_long n, lanczos_linear_func_d afunc, const void* restrict adata, const double* restrict vstart, const int maxiter,
	double* restrict alpha, double* restrict beta, double* restrict v, int* restrict numiter)
{
	double* w = ct_malloc(n * sizeof(double));

	// set first "v" vector to normalized starting vector
	memcpy(v, vstart, n * sizeof(double));
	double nrm = cblas_dnrm2(n, v, 1);
	assert(nrm > 0);
	cblas_dscal(n, 1/nrm, v, 1);

	for (int j = 0; j < maxiter - 1; j++)
	{
		// w' = A v_j
		afunc(n, adata, &v[j*n], w);

		// alpha_j = <w', v_j>
		alpha[j] = cblas_ddot(n, w, 1, &v[j*n], 1);

		// w = w' - alpha_j v_j - beta_j v_{j-1}
		if (j > 0) {
			for (ct_long i = 0; i < n; i++) {
				w[i] -= alpha[j] * v[j*n + i] + beta[j - 1] * v[(j - 1)*n + i];
			}
		}
		else {
			for (ct_long i = 0; i < n; i++) {
				w[i] -= alpha[j] * v[j*n + i];
			}
		}

		// beta_{j+1} = ||w||
		beta[j] = cblas_dnrm2(n, w, 1);

		if (beta[j] < 100 * n * DBL_EPSILON)
		{
			// premature end of iterations
			(*numiter) = j + 1;
			ct_free(w);
			return;
		}

		// v_{j+1} = w / beta[j+1]
		assert(beta[j] > 0);
		const double inv_beta = 1 / beta[j];
		for (ct_long i = 0; i < n; i++)
		{
			v[(j + 1)*n + i] = inv_beta * w[i];
		}
	}

	// complete final iteration
	{
		int j = maxiter - 1;

		// w' = A v_j
		afunc(n, adata, &v[j*n], w);

		// alpha_j = <w', v_j>
		alpha[j] = cblas_ddot(n, w, 1, &v[j*n], 1);
	}

	ct_free(w);

	(*numiter) = maxiter;
}


//________________________________________________________________________________________________________________________
///
/// \brief Perform a "matrix free" Lanczos iteration for complex-valued single precision vectors.
///
void lanczos_iteration_c(const ct_long n, lanczos_linear_func_c afunc, const void* restrict adata, const scomplex* restrict vstart, const int maxiter,
	float* restrict alpha, float* restrict beta, scomplex* restrict v, int* restrict numiter)
{
	scomplex* w = ct_malloc(n * sizeof(scomplex));

	// set first "v" vector to normalized starting vector
	memcpy(v, vstart, n * sizeof(scomplex));
	float nrm = cblas_scnrm2(n, v, 1);
	assert(nrm > 0);
	cblas_csscal(n, 1/nrm, v, 1);

	for (int j = 0; j < maxiter - 1; j++)
	{
		// w' = A v_j
		afunc(n, adata, &v[j*n], w);

		// alpha_j = <w', v_j>
		scomplex t;
		cblas_cdotc_sub(n, w, 1, &v[j*n], 1, &t);
		alpha[j] = crealf(t);  // should be real for self-adjoint linear operation

		// w = w' - alpha_j v_j - beta_j v_{j-1}
		if (j > 0) {
			for (ct_long i = 0; i < n; i++) {
				w[i] -= alpha[j] * v[j*n + i] + beta[j - 1] * v[(j - 1)*n + i];
			}
		}
		else {
			for (ct_long i = 0; i < n; i++) {
				w[i] -= alpha[j] * v[j*n + i];
			}
		}

		// beta_{j+1} = ||w||
		beta[j] = cblas_scnrm2(n, w, 1);

		if (beta[j] < 100 * n * (float)FLT_EPSILON)
		{
			// premature end of iterations
			(*numiter) = j + 1;
			ct_free(w);
			return;
		}

		// v_{j+1} = w / beta[j+1]
		assert(beta[j] > 0);
		const float inv_beta = 1 / beta[j];
		for (ct_long i = 0; i < n; i++)
		{
			v[(j + 1)*n + i] = inv_beta * w[i];
		}
	}

	// complete final iteration
	{
		int j = maxiter - 1;

		// w' = A v_j
		afunc(n, adata, &v[j*n], w);

		// alpha_j = <w', v_j>
		scomplex t;
		cblas_cdotc_sub(n, w, 1, &v[j*n], 1, &t);
		alpha[j] = crealf(t);  // should be real for self-adjoint linear operation
	}

	ct_free(w);

	(*numiter) = maxiter;
}


//________________________________________________________________________________________________________________________
///
/// \brief Perform a "matrix free" Lanczos iteration for complex-valued double precision vectors.
///
void lanczos_iteration_z(const ct_long n, lanczos_linear_func_z afunc, const void* restrict adata, const dcomplex* restrict vstart, const int maxiter,
	double* restrict alpha, double* restrict beta, dcomplex* restrict v, int* restrict numiter)
{
	dcomplex* w = ct_malloc(n * sizeof(dcomplex));

	// set first "v" vector to normalized starting vector
	memcpy(v, vstart, n * sizeof(dcomplex));
	double nrm = cblas_dznrm2(n, v, 1);
	assert(nrm > 0);
	cblas_zdscal(n, 1/nrm, v, 1);

	for (int j = 0; j < maxiter - 1; j++)
	{
		// w' = A v_j
		afunc(n, adata, &v[j*n], w);

		// alpha_j = <w', v_j>
		dcomplex t;
		cblas_zdotc_sub(n, w, 1, &v[j*n], 1, &t);
		alpha[j] = creal(t);  // should be real for self-adjoint linear operation

		// w = w' - alpha_j v_j - beta_j v_{j-1}
		if (j > 0) {
			for (ct_long i = 0; i < n; i++) {
				w[i] -= alpha[j] * v[j*n + i] + beta[j - 1] * v[(j - 1)*n + i];
			}
		}
		else {
			for (ct_long i = 0; i < n; i++) {
				w[i] -= alpha[j] * v[j*n + i];
			}
		}

		// beta_{j+1} = ||w||
		beta[j] = cblas_dznrm2(n, w, 1);

		if (beta[j] < 100 * n * DBL_EPSILON)
		{
			// premature end of iterations
			(*numiter) = j + 1;
			ct_free(w);
			return;
		}

		// v_{j+1} = w / beta[j+1]
		assert(beta[j] > 0);
		const double inv_beta = 1 / beta[j];
		for (ct_long i = 0; i < n; i++)
		{
			v[(j + 1)*n + i] = inv_beta * w[i];
		}
	}

	// complete final iteration
	{
		int j = maxiter - 1;

		// w' = A v_j
		afunc(n, adata, &v[j*n], w);

		// alpha_j = <w', v_j>
		dcomplex t;
		cblas_zdotc_sub(n, w, 1, &v[j*n], 1, &t);
		alpha[j] = creal(t);  // should be real for self-adjoint linear operation
	}

	ct_free(w);

	(*numiter) = maxiter;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the Krylov subspace approximation of eigenvalues and vectors, real symmetric single precision version.
///
int eigensystem_krylov_symmetric_s(const ct_long n, lanczos_linear_func_s afunc, const void* restrict adata,
	const float* restrict vstart, const int maxiter, const int numeig,
	float* restrict lambda, float* restrict u_ritz)
{
	assert(numeig <= maxiter);

	#ifndef NDEBUG
	{
		// test symmetry of the matrix representation of 'afunc'

		float* h_dns_t = ct_malloc(n * n * sizeof(float));
		float* unitvec = ct_malloc(n * sizeof(float));
		for (ct_long j = 0; j < n; j++)
		{
			memset(unitvec, 0, n * sizeof(float));
			unitvec[j] = 1;
			afunc(n, adata, unitvec, &h_dns_t[j * n]);
		}
		ct_free(unitvec);

		const float tol = 1e-6;
		bool is_symm = true;
		float err = 0;
		for (ct_long i = 0; i < n; i++)
		{
			for (ct_long j = i + 1; j < n; j++)
			{
				const float err_loc = fabsf(h_dns_t[i*n + j] - h_dns_t[j*n + i]);
				err += err_loc;
				if (err_loc > tol) {
					is_symm = false;
				}
			}
		}
		ct_free(h_dns_t);

		if (!is_symm) {
			logprint("Warning: linear function 'afunc' in 'eigensystem_krylov_symmetric_s' is not symmetric; overall error: %g\n", err);
		}
	}
	#endif

	float* alpha = ct_malloc(maxiter       * sizeof(float));
	float* beta  = ct_malloc((maxiter - 1) * sizeof(float));
	float* v     = ct_malloc(maxiter*n     * sizeof(float));
	int numiter;
	lanczos_iteration_s(n, afunc, adata, vstart, maxiter, alpha, beta, v, &numiter);

	if (numiter < numeig) {
		logerror("Lanczos iteration stopped after %i iterations, cannot compute %i eigenvalues\n", numiter, numeig);
		return -1;
	}

	// diagonalize Hessenberg matrix
	float* u = ct_malloc(numiter*numiter * sizeof(float));
	float* work = ct_malloc(imax(1, 2*numiter - 2) * sizeof(float));
	lapack_int numiterlp = numiter;
	lapack_int info;
	LAPACK_ssteqr("I", &numiterlp, alpha, beta, u, &numiterlp, work, &info);
	ct_free(work);
	if (info != 0) {
		logerror("LAPACK function 'ssteqr' failed, return value: %i\n", info);
		return -2;
	}

	// 'alpha' now contains the eigenvalues
	memcpy(lambda, alpha, numeig * sizeof(float));

	// compute Ritz eigenvectors
	// using transposition of 'u' for implicit column- to row-major order conversion
	cblas_sgemm(CblasRowMajor, CblasTrans, CblasTrans, n, numeig, numiter, 1.f, v, n, u, numiter, 0.f, u_ritz, numeig);

	// clean up
	ct_free(u);
	ct_free(v);
	ct_free(beta);
	ct_free(alpha);

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the Krylov subspace approximation of eigenvalues and vectors, real symmetric double precision version.
///
int eigensystem_krylov_symmetric_d(const ct_long n, lanczos_linear_func_d afunc, const void* restrict adata,
	const double* restrict vstart, const int maxiter, const int numeig,
	double* restrict lambda, double* restrict u_ritz)
{
	assert(numeig <= maxiter);

	#ifndef NDEBUG
	{
		// test symmetry of the matrix representation of 'afunc'

		double* h_dns_t = ct_malloc(n * n * sizeof(double));
		double* unitvec = ct_malloc(n * sizeof(double));
		for (ct_long j = 0; j < n; j++)
		{
			memset(unitvec, 0, n * sizeof(double));
			unitvec[j] = 1;
			afunc(n, adata, unitvec, &h_dns_t[j * n]);
		}
		ct_free(unitvec);

		const double tol = 1e-12;
		bool is_symm = true;
		double err = 0;
		for (ct_long i = 0; i < n; i++)
		{
			for (ct_long j = i + 1; j < n; j++)
			{
				const double err_loc = fabs(h_dns_t[i*n + j] - h_dns_t[j*n + i]);
				err += err_loc;
				if (err_loc > tol) {
					is_symm = false;
				}
			}
		}
		ct_free(h_dns_t);

		if (!is_symm) {
			logprint("Warning: linear function 'afunc' in 'eigensystem_krylov_symmetric_d' is not symmetric; overall error: %g\n", err);
		}
	}
	#endif

	double* alpha = ct_malloc(maxiter       * sizeof(double));
	double* beta  = ct_malloc((maxiter - 1) * sizeof(double));
	double* v     = ct_malloc(maxiter*n     * sizeof(double));
	int numiter;
	lanczos_iteration_d(n, afunc, adata, vstart, maxiter, alpha, beta, v, &numiter);

	if (numiter < numeig) {
		logerror("Lanczos iteration stopped after %i iterations, cannot compute %i eigenvalues\n", numiter, numeig);
		return -1;
	}

	// diagonalize Hessenberg matrix
	double* u = ct_malloc(numiter*numiter * sizeof(double));
	double* work = ct_malloc(imax(1, 2*numiter - 2) * sizeof(double));
	lapack_int numiterlp = numiter;
	lapack_int info;
	LAPACK_dsteqr("I", &numiterlp, alpha, beta, u, &numiterlp, work, &info);
	ct_free(work);
	if (info != 0) {
		logerror("LAPACK function 'dsteqr' failed, return value: %i\n", info);
		return -2;
	}

	// 'alpha' now contains the eigenvalues
	memcpy(lambda, alpha, numeig * sizeof(double));

	// compute Ritz eigenvectors
	// using transposition of 'u' for implicit column- to row-major order conversion
	cblas_dgemm(CblasRowMajor, CblasTrans, CblasTrans, n, numeig, numiter, 1., v, n, u, numiter, 0., u_ritz, numeig);

	// clean up
	ct_free(u);
	ct_free(v);
	ct_free(beta);
	ct_free(alpha);

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the Krylov subspace approximation of eigenvalues and vectors, complex Hermitian single precision version.
///
int eigensystem_krylov_symmetric_c(const ct_long n, lanczos_linear_func_c afunc, const void* restrict adata,
	const scomplex* restrict vstart, const int maxiter, const int numeig,
	float* restrict lambda, scomplex* restrict u_ritz)
{
	assert(numeig <= maxiter);

	#ifndef NDEBUG
	{
		// test symmetry of the matrix representation of 'afunc'

		scomplex* h_dns_t = ct_malloc(n * n * sizeof(scomplex));
		scomplex* unitvec = ct_malloc(n * sizeof(scomplex));
		for (ct_long j = 0; j < n; j++)
		{
			memset(unitvec, 0, n * sizeof(scomplex));
			unitvec[j] = 1;
			afunc(n, adata, unitvec, &h_dns_t[j * n]);
		}
		ct_free(unitvec);

		const float tol = 1e-6;
		bool is_symm = true;
		float err = 0;
		for (ct_long i = 0; i < n; i++)
		{
			for (ct_long j = i; j < n; j++)  // starting at j == i since diagonal entries must be real
			{
				const float err_loc = cabsf(h_dns_t[i*n + j] - conjf(h_dns_t[j*n + i]));
				err += err_loc;
				if (err_loc > tol) {
					is_symm = false;
				}
			}
		}
		ct_free(h_dns_t);

		if (!is_symm) {
			logprint("Warning: linear function 'afunc' in 'eigensystem_krylov_symmetric_c' is not Hermitian; overall error: %g\n", err);
		}
	}
	#endif

	float* alpha = ct_malloc(maxiter       * sizeof(float));
	float* beta  = ct_malloc((maxiter - 1) * sizeof(float));
	scomplex* v  = ct_malloc(maxiter*n     * sizeof(scomplex));
	int numiter;
	lanczos_iteration_c(n, afunc, adata, vstart, maxiter, alpha, beta, v, &numiter);

	if (numiter < numeig) {
		logerror("Lanczos iteration stopped after %i iterations, cannot compute %i eigenvalues\n", numiter, numeig);
		return -1;
	}

	// diagonalize Hessenberg matrix
	float* u = ct_malloc(numiter*numiter * sizeof(float));
	float* work = ct_malloc(imax(1, 2*numiter - 2) * sizeof(float));
	lapack_int numiterlp = numiter;
	lapack_int info;
	LAPACK_ssteqr("I", &numiterlp, alpha, beta, u, &numiterlp, work, &info);
	ct_free(work);
	if (info != 0) {
		logerror("LAPACK function 'dsteqr' failed, return value: %i\n", info);
		return -2;
	}

	// 'alpha' now contains the eigenvalues
	memcpy(lambda, alpha, numeig * sizeof(float));

	// compute Ritz eigenvectors
	// require complex 'u' entries for matrix multiplication
	scomplex* uz = ct_malloc(numiter*numiter * sizeof(scomplex));
	for (int i = 0; i < numiter*numiter; i++) {
		uz[i] = (scomplex)u[i];
	}
	const scomplex one  = 1;
	const scomplex zero = 0;
	// using transposition of 'uz' for implicit column- to row-major order conversion
	cblas_cgemm(CblasRowMajor, CblasTrans, CblasTrans, n, numeig, numiter, &one, v, n, uz, numiter, &zero, u_ritz, numeig);

	// clean up
	ct_free(uz);
	ct_free(u);
	ct_free(v);
	ct_free(beta);
	ct_free(alpha);

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the Krylov subspace approximation of eigenvalues and vectors, complex Hermitian double precision version.
///
int eigensystem_krylov_symmetric_z(const ct_long n, lanczos_linear_func_z afunc, const void* restrict adata,
	const dcomplex* restrict vstart, const int maxiter, const int numeig,
	double* restrict lambda, dcomplex* restrict u_ritz)
{
	assert(numeig <= maxiter);

	#ifndef NDEBUG
	{
		// test symmetry of the matrix representation of 'afunc'

		dcomplex* h_dns_t = ct_malloc(n * n * sizeof(dcomplex));
		dcomplex* unitvec = ct_malloc(n * sizeof(dcomplex));
		for (ct_long j = 0; j < n; j++)
		{
			memset(unitvec, 0, n * sizeof(dcomplex));
			unitvec[j] = 1;
			afunc(n, adata, unitvec, &h_dns_t[j * n]);
		}
		ct_free(unitvec);

		const double tol = 1e-12;
		bool is_symm = true;
		double err = 0;
		for (ct_long i = 0; i < n; i++)
		{
			for (ct_long j = i; j < n; j++)  // starting at j == i since diagonal entries must be real
			{
				const double err_loc = cabs(h_dns_t[i*n + j] - conj(h_dns_t[j*n + i]));
				err += err_loc;
				if (err_loc > tol) {
					is_symm = false;
				}
			}
		}
		ct_free(h_dns_t);

		if (!is_symm) {
			logprint("Warning: linear function 'afunc' in 'eigensystem_krylov_symmetric_z' is not Hermitian; overall error: %g\n", err);
		}
	}
	#endif

	double* alpha = ct_malloc(maxiter       * sizeof(double));
	double* beta  = ct_malloc((maxiter - 1) * sizeof(double));
	dcomplex* v   = ct_malloc(maxiter*n     * sizeof(dcomplex));
	int numiter;
	lanczos_iteration_z(n, afunc, adata, vstart, maxiter, alpha, beta, v, &numiter);

	if (numiter < numeig) {
		logerror("Lanczos iteration stopped after %i iterations, cannot compute %i eigenvalues\n", numiter, numeig);
		return -1;
	}

	// diagonalize Hessenberg matrix
	double* u = ct_malloc(numiter*numiter * sizeof(double));
	double* work = ct_malloc(imax(1, 2*numiter - 2) * sizeof(double));
	lapack_int numiterlp = numiter;
	lapack_int info;
	LAPACK_dsteqr("I", &numiterlp, alpha, beta, u, &numiterlp, work, &info);
	ct_free(work);
	if (info != 0) {
		logerror("LAPACK function 'dsteqr' failed, return value: %i\n", info);
		return -2;
	}

	// 'alpha' now contains the eigenvalues
	memcpy(lambda, alpha, numeig * sizeof(double));

	// compute Ritz eigenvectors
	// require complex 'u' entries for matrix multiplication
	dcomplex* uz = ct_malloc(numiter*numiter * sizeof(dcomplex));
	for (int i = 0; i < numiter*numiter; i++) {
		uz[i] = (dcomplex)u[i];
	}
	const dcomplex one  = 1;
	const dcomplex zero = 0;
	// using transposition of 'uz' for implicit column- to row-major order conversion
	cblas_zgemm(CblasRowMajor, CblasTrans, CblasTrans, n, numeig, numiter, &one, v, n, uz, numiter, &zero, u_ritz, numeig);

	// clean up
	ct_free(uz);
	ct_free(u);
	ct_free(v);
	ct_free(beta);
	ct_free(alpha);

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the Krylov subspace approximation of the matrix exponential applied to the input vector, `expm(dt*A) v`,
/// for a real symmetric linear operator 'A' (provided as "matrix free" function 'afunc'), single precision version.
///
/// Reference:
///     M. Hochbruck and C. Lubich
///     On Krylov subspace approximations to the matrix exponential operator
///     SIAM J. Numer. Anal. 34, 1911 (1997)
///
int expm_krylov_symmetric_s(const ct_long n, lanczos_linear_func_s afunc, const void* restrict adata,
	const float* restrict v, const float dt, const int maxiter, float* restrict ret)
{
	assert(maxiter >= 1);

	const float nrm = cblas_snrm2(n, v, 1);
	if (nrm == 0) {
		// matrix exponential applied to zero vector is zero
		memset(ret, 0, n * sizeof(float));
		return 0;
	}

	float* alpha = ct_malloc(maxiter            * sizeof(float));
	float* beta  = ct_malloc(imax(1, maxiter-1) * sizeof(float));
	float* vl    = ct_malloc(maxiter*n          * sizeof(float));
	int numiter;
	lanczos_iteration_s(n, afunc, adata, v, maxiter, alpha, beta, vl, &numiter);

	// diagonalize Hessenberg matrix
	float* u = ct_malloc(numiter*numiter * sizeof(float));
	float* work = ct_malloc(imax(1, 2*numiter - 2) * sizeof(float));
	lapack_int numiterlp = numiter;
	lapack_int info;
	LAPACK_ssteqr("I", &numiterlp, alpha, beta, u, &numiterlp, work, &info);
	ct_free(work);
	if (info != 0) {
		logerror("LAPACK function 'ssteqr' failed, return value: %i\n", info);
		ct_free(u);
		ct_free(vl);
		ct_free(beta);
		ct_free(alpha);
		return -1;
	}

	// 'alpha' now contains the eigenvalues, and 'u' the eigenvectors in column-major order

	// z_j = ||v|| exp(dt w_j) u_{0,j}
	float* z = ct_malloc(numiter * sizeof(float));
	for (int j = 0; j < numiter; j++) {
		z[j] = nrm * expf(dt * alpha[j]) * u[j*numiter];
	}
	// y = u z, with 'u' stored in column-major order
	float* y = ct_malloc(numiter * sizeof(float));
	cblas_sgemv(CblasColMajor, CblasNoTrans, numiter, numiter, 1.f, u, numiter, z, 1, 0.f, y, 1);

	// project back onto original space: ret = vl^T y
	cblas_sgemv(CblasRowMajor, CblasTrans, numiter, n, 1.f, vl, n, y, 1, 0.f, ret, 1);

	// clean up
	ct_free(y);
	ct_free(z);
	ct_free(u);
	ct_free(vl);
	ct_free(beta);
	ct_free(alpha);

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the Krylov subspace approximation of the matrix exponential applied to the input vector, `expm(dt*A) v`,
/// for a real symmetric linear operator 'A' (provided as "matrix free" function 'afunc'), double precision version.
///
/// Reference:
///     M. Hochbruck and C. Lubich
///     On Krylov subspace approximations to the matrix exponential operator
///     SIAM J. Numer. Anal. 34, 1911 (1997)
///
int expm_krylov_symmetric_d(const ct_long n, lanczos_linear_func_d afunc, const void* restrict adata,
	const double* restrict v, const double dt, const int maxiter, double* restrict ret)
{
	assert(maxiter >= 1);

	const double nrm = cblas_dnrm2(n, v, 1);
	if (nrm == 0) {
		// matrix exponential applied to zero vector is zero
		memset(ret, 0, n * sizeof(double));
		return 0;
	}

	double* alpha = ct_malloc(maxiter            * sizeof(double));
	double* beta  = ct_malloc(imax(1, maxiter-1) * sizeof(double));
	double* vl    = ct_malloc(maxiter*n          * sizeof(double));
	int numiter;
	lanczos_iteration_d(n, afunc, adata, v, maxiter, alpha, beta, vl, &numiter);

	// diagonalize Hessenberg matrix
	double* u = ct_malloc(numiter*numiter * sizeof(double));
	double* work = ct_malloc(imax(1, 2*numiter - 2) * sizeof(double));
	lapack_int numiterlp = numiter;
	lapack_int info;
	LAPACK_dsteqr("I", &numiterlp, alpha, beta, u, &numiterlp, work, &info);
	ct_free(work);
	if (info != 0) {
		logerror("LAPACK function 'dsteqr' failed, return value: %i\n", info);
		ct_free(u);
		ct_free(vl);
		ct_free(beta);
		ct_free(alpha);
		return -1;
	}

	// 'alpha' now contains the eigenvalues, and 'u' the eigenvectors in column-major order

	// z_j = ||v|| exp(dt w_j) u_{0,j}
	double* z = ct_malloc(numiter * sizeof(double));
	for (int j = 0; j < numiter; j++) {
		z[j] = nrm * exp(dt * alpha[j]) * u[j*numiter];
	}
	// y = u z, with 'u' stored in column-major order
	double* y = ct_malloc(numiter * sizeof(double));
	cblas_dgemv(CblasColMajor, CblasNoTrans, numiter, numiter, 1.0, u, numiter, z, 1, 0.0, y, 1);

	// project back onto original space: ret = vl^T y
	cblas_dgemv(CblasRowMajor, CblasTrans, numiter, n, 1.0, vl, n, y, 1, 0.0, ret, 1);

	// clean up
	ct_free(y);
	ct_free(z);
	ct_free(u);
	ct_free(vl);
	ct_free(beta);
	ct_free(alpha);

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the Krylov subspace approximation of the matrix exponential applied to the input vector, `expm(dt*A) v`,
/// for a Hermitian linear operator 'A' (provided as "matrix free" function 'afunc'), single precision complex version.
///
/// The time step 'dt' can be complex, e.g., -i*t for real-time evolution.
///
/// Reference:
///     M. Hochbruck and C. Lubich
///     On Krylov subspace approximations to the matrix exponential operator
///     SIAM J. Numer. Anal. 34, 1911 (1997)
///
int expm_krylov_symmetric_c(const ct_long n, lanczos_linear_func_c afunc, const void* restrict adata,
	const scomplex* restrict v, const scomplex dt, const int maxiter, scomplex* restrict ret)
{
	assert(maxiter >= 1);

	const float nrm = cblas_scnrm2(n, v, 1);
	if (nrm == 0) {
		// matrix exponential applied to zero vector is zero
		memset(ret, 0, n * sizeof(scomplex));
		return 0;
	}

	float* alpha = ct_malloc(maxiter            * sizeof(float));
	float* beta  = ct_malloc(imax(1, maxiter-1) * sizeof(float));
	scomplex* vl = ct_malloc(maxiter*n          * sizeof(scomplex));
	int numiter;
	lanczos_iteration_c(n, afunc, adata, v, maxiter, alpha, beta, vl, &numiter);

	// diagonalize Hessenberg matrix (real symmetric tridiagonal)
	float* u = ct_malloc(numiter*numiter * sizeof(float));
	float* work = ct_malloc(imax(1, 2*numiter - 2) * sizeof(float));
	lapack_int numiterlp = numiter;
	lapack_int info;
	LAPACK_ssteqr("I", &numiterlp, alpha, beta, u, &numiterlp, work, &info);
	ct_free(work);
	if (info != 0) {
		logerror("LAPACK function 'ssteqr' failed, return value: %i\n", info);
		ct_free(u);
		ct_free(vl);
		ct_free(beta);
		ct_free(alpha);
		return -1;
	}

	// 'alpha' now contains the eigenvalues, and 'u' the eigenvectors in column-major order

	// z_j = ||v|| exp(dt w_j) u_{0,j}
	scomplex* z = ct_malloc(numiter * sizeof(scomplex));
	for (int j = 0; j < numiter; j++) {
		z[j] = nrm * cexpf(dt * alpha[j]) * u[j*numiter];
	}
	// y = u z, with 'u' stored in column-major order
	// since 'u' is real, apply it separately to the real and imaginary parts of 'z',
	// interpreting the complex vectors as real arrays with interleaved real and imaginary parts (stride 2)
	scomplex* y = ct_malloc(numiter * sizeof(scomplex));
	cblas_sgemv(CblasColMajor, CblasNoTrans, numiter, numiter, 1.f, u, numiter, (const float*)z,     2, 0.f, (float*)y,     2);
	cblas_sgemv(CblasColMajor, CblasNoTrans, numiter, numiter, 1.f, u, numiter, (const float*)z + 1, 2, 0.f, (float*)y + 1, 2);

	const scomplex one  = 1;
	const scomplex zero = 0;

	// project back onto original space: ret = vl^T y (without complex conjugation)
	cblas_cgemv(CblasRowMajor, CblasTrans, numiter, n, &one, vl, n, y, 1, &zero, ret, 1);

	// clean up
	ct_free(y);
	ct_free(z);
	ct_free(u);
	ct_free(vl);
	ct_free(beta);
	ct_free(alpha);

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the Krylov subspace approximation of the matrix exponential applied to the input vector, `expm(dt*A) v`,
/// for a Hermitian linear operator 'A' (provided as "matrix free" function 'afunc'), double precision complex version.
///
/// The time step 'dt' can be complex, e.g., -i*t for real-time evolution.
///
/// Reference:
///     M. Hochbruck and C. Lubich
///     On Krylov subspace approximations to the matrix exponential operator
///     SIAM J. Numer. Anal. 34, 1911 (1997)
///
int expm_krylov_symmetric_z(const ct_long n, lanczos_linear_func_z afunc, const void* restrict adata,
	const dcomplex* restrict v, const dcomplex dt, const int maxiter, dcomplex* restrict ret)
{
	assert(maxiter >= 1);

	const double nrm = cblas_dznrm2(n, v, 1);
	if (nrm == 0) {
		// matrix exponential applied to zero vector is zero
		memset(ret, 0, n * sizeof(dcomplex));
		return 0;
	}

	double* alpha = ct_malloc(maxiter            * sizeof(double));
	double* beta  = ct_malloc(imax(1, maxiter-1) * sizeof(double));
	dcomplex* vl  = ct_malloc(maxiter*n          * sizeof(dcomplex));
	int numiter;
	lanczos_iteration_z(n, afunc, adata, v, maxiter, alpha, beta, vl, &numiter);

	// diagonalize Hessenberg matrix (real symmetric tridiagonal)
	double* u = ct_malloc(numiter*numiter * sizeof(double));
	double* work = ct_malloc(imax(1, 2*numiter - 2) * sizeof(double));
	lapack_int numiterlp = numiter;
	lapack_int info;
	LAPACK_dsteqr("I", &numiterlp, alpha, beta, u, &numiterlp, work, &info);
	ct_free(work);
	if (info != 0) {
		logerror("LAPACK function 'dsteqr' failed, return value: %i\n", info);
		ct_free(u);
		ct_free(vl);
		ct_free(beta);
		ct_free(alpha);
		return -1;
	}

	// 'alpha' now contains the eigenvalues, and 'u' the eigenvectors in column-major order

	// z_j = ||v|| exp(dt w_j) u_{0,j}
	dcomplex* z = ct_malloc(numiter * sizeof(dcomplex));
	for (int j = 0; j < numiter; j++) {
		z[j] = nrm * cexp(dt * alpha[j]) * u[j*numiter];
	}
	// y = u z, with 'u' stored in column-major order
	// since 'u' is real, apply it separately to the real and imaginary parts of 'z',
	// interpreting the complex vectors as real arrays with interleaved real and imaginary parts (stride 2)
	dcomplex* y = ct_malloc(numiter * sizeof(dcomplex));
	cblas_dgemv(CblasColMajor, CblasNoTrans, numiter, numiter, 1.0, u, numiter, (const double*)z,     2, 0.0, (double*)y,     2);
	cblas_dgemv(CblasColMajor, CblasNoTrans, numiter, numiter, 1.0, u, numiter, (const double*)z + 1, 2, 0.0, (double*)y + 1, 2);

	const dcomplex one  = 1;
	const dcomplex zero = 0;

	// project back onto original space: ret = vl^T y (without complex conjugation)
	cblas_zgemv(CblasRowMajor, CblasTrans, numiter, n, &one, vl, n, y, 1, &zero, ret, 1);

	// clean up
	ct_free(y);
	ct_free(z);
	ct_free(u);
	ct_free(vl);
	ct_free(beta);
	ct_free(alpha);

	return 0;
}


#ifdef CT_ENABLE_GPU

//________________________________________________________________________________________________________________________
///
/// \brief Pointer to the j-th vector of length n (of numeric data type 'dtype') within a contiguous array of vectors in GPU memory.
///
static inline mojo_gpu_tensor* krylov_gpu_vector(const enum numeric_type dtype, const ct_long n, const mojo_gpu_tensor* v, const int j)
{
	// casting to int8_t* to ensure that pointer arithmetic is performed in terms of bytes
	return (mojo_gpu_tensor*)((const int8_t*)v + (size_t)j * n * sizeof_numeric_type(dtype));
}


//________________________________________________________________________________________________________________________
///
/// \brief Enqueue x <- alpha x for a real factor 'alpha' and a vector 'x' of length n in GPU memory.
///
static inline int krylov_gpu_rscal(mojo_gpu_context* ctx, const enum numeric_type dtype, const ct_long n, const double alpha, mojo_gpu_tensor* x)
{
	if (numeric_real_type(dtype) == CT_SINGLE_REAL) {
		const float alpha_f = (float)alpha;
		return mojo_gpu_rscal(ctx, dtype, n, &alpha_f, x);
	}
	else {
		return mojo_gpu_rscal(ctx, dtype, n, &alpha, x);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Enqueue y <- y - alpha x for a real factor 'alpha' and vectors 'x' and 'y' of length n in GPU memory.
///
static int krylov_gpu_sub_scaled(mojo_gpu_context* ctx, const enum numeric_type dtype, const ct_long n, const double alpha, const mojo_gpu_tensor* x, mojo_gpu_tensor* y)
{
	ct_numeric neg_alpha;
	numeric_from_double(-alpha, dtype, neg_alpha);
	return mojo_gpu_axpy(ctx, dtype, n, neg_alpha, x, y);
}


//________________________________________________________________________________________________________________________
///
/// \brief Real part of the inner product of the vectors 'x' and 'y' of length n in GPU memory.
///
static int krylov_gpu_dot_real(mojo_gpu_context* ctx, const enum numeric_type dtype, const ct_long n, const mojo_gpu_tensor* x, const mojo_gpu_tensor* y, double* result)
{
	ct_numeric t;
	const int ret = mojo_gpu_dot(ctx, dtype, n, x, y, t);
	switch (dtype)
	{
		case CT_SINGLE_REAL:    (*result) = *((float*)t);            break;
		case CT_DOUBLE_REAL:    (*result) = *((double*)t);           break;
		case CT_SINGLE_COMPLEX: (*result) = crealf(*((scomplex*)t)); break;
		case CT_DOUBLE_COMPLEX: (*result) = creal(*((dcomplex*)t));  break;
		default: assert(false); return -1;
	}
	return ret;
}


//________________________________________________________________________________________________________________________
///
/// \brief Perform a "matrix free" Lanczos iteration for vectors of numeric data type 'dtype' in GPU memory.
///
/// The Lanczos vectors are stored contiguously in 'v' (array of 'maxiter' vectors of length n in GPU memory), and the entries
/// of the tridiagonal matrix in 'alpha' (length 'maxiter') and 'beta' (length 'maxiter - 1') in host memory, in double precision
/// for all data types. The linear operator 'afunc' must be self-adjoint, and map a vector in GPU memory to a vector in GPU memory.
/// Only the scalar results of inner products and norms are transferred to the host.
///
int lanczos_iteration_gpu(mojo_gpu_context* ctx, const enum numeric_type dtype, const ct_long n, lanczos_linear_func_gpu afunc, const void* restrict adata,
	const mojo_gpu_tensor* vstart, const int maxiter, double* restrict alpha, double* restrict beta, mojo_gpu_tensor* v, int* restrict numiter)
{
	assert(maxiter >= 1);

	const size_t dtype_size = sizeof_numeric_type(dtype);
	const double eps = (numeric_real_type(dtype) == CT_SINGLE_REAL ? (double)FLT_EPSILON : DBL_EPSILON);

	// set first "v" vector to normalized starting vector
	if (mojo_gpu_tensor_memcpy(ctx, v, vstart, n * dtype_size) < 0) {
		return -1;
	}
	double nrm;
	if (mojo_gpu_nrm2(ctx, dtype, n, v, &nrm) < 0) {
		return -1;
	}
	assert(nrm > 0);
	krylov_gpu_rscal(ctx, dtype, n, 1 / nrm, v);

	for (int j = 0; j < maxiter - 1; j++)
	{
		const mojo_gpu_tensor* vj = krylov_gpu_vector(dtype, n, v, j);
		// the next Lanczos vector is computed in place
		mojo_gpu_tensor* w = krylov_gpu_vector(dtype, n, v, j + 1);

		// w' = A v_j
		afunc(n, adata, vj, w);

		// alpha_j = <w', v_j>
		if (krylov_gpu_dot_real(ctx, dtype, n, w, vj, &alpha[j]) < 0) {
			return -1;
		}

		// w = w' - alpha_j v_j - beta_j v_{j-1}
		krylov_gpu_sub_scaled(ctx, dtype, n, alpha[j], vj, w);
		if (j > 0) {
			krylov_gpu_sub_scaled(ctx, dtype, n, beta[j - 1], krylov_gpu_vector(dtype, n, v, j - 1), w);
		}

		// beta_{j+1} = ||w||
		if (mojo_gpu_nrm2(ctx, dtype, n, w, &beta[j]) < 0) {
			return -1;
		}

		if (beta[j] < 100 * n * eps)
		{
			// premature end of iterations
			(*numiter) = j + 1;
			return 0;
		}

		// v_{j+1} = w / beta[j+1]
		assert(beta[j] > 0);
		krylov_gpu_rscal(ctx, dtype, n, 1 / beta[j], w);
	}

	// complete final iteration
	{
		const int j = maxiter - 1;
		const mojo_gpu_tensor* vj = krylov_gpu_vector(dtype, n, v, j);

		mojo_gpu_tensor* w = mojo_gpu_tensor_malloc(ctx, n * dtype_size);

		// w' = A v_j
		afunc(n, adata, vj, w);

		// alpha_j = <w', v_j>
		const int ret = krylov_gpu_dot_real(ctx, dtype, n, w, vj, &alpha[j]);

		mojo_gpu_tensor_free(ctx, w, n * dtype_size);

		if (ret < 0) {
			return -1;
		}
	}

	(*numiter) = maxiter;

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Upload the real matrix 'u_host' (m x n, row-major, double precision) as matrix of numeric data type 'dtype' to GPU memory.
///
static mojo_gpu_tensor* krylov_gpu_upload_real_matrix(mojo_gpu_context* ctx, const enum numeric_type dtype, const ct_long m, const ct_long n, const double* u_host)
{
	const size_t dtype_size = sizeof_numeric_type(dtype);
	void* u_conv = ct_malloc(m * n * dtype_size);
	for (ct_long i = 0; i < m * n; i++) {
		numeric_from_double(u_host[i], dtype, (int8_t*)u_conv + i * dtype_size);
	}
	mojo_gpu_tensor* u_gpu = mojo_gpu_tensor_malloc(ctx, m * n * dtype_size);
	mojo_gpu_tensor_upload(ctx, u_gpu, m * n * dtype_size, u_conv);
	ct_free(u_conv);
	return u_gpu;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the lowest few eigenvalues and corresponding eigenvectors of a symmetric (real) or Hermitian (complex)
/// linear operator 'A' (provided as "matrix free" function 'afunc' operating on vectors in GPU memory) using the Lanczos algorithm.
///
/// The starting vector 'vstart' and the Ritz eigenvectors 'u_ritz' (n x numeig matrix, row-major, as for the host versions)
/// reside in GPU memory, and the eigenvalues 'lambda' (length 'numeig') in host memory, in double precision for all data types.
///
/// In contrast to the host versions, a single implementation serves all numeric data types: the operations on vectors of length n
/// are performed on the GPU in the numeric data type 'dtype', whereas the small tridiagonal eigenvalue problem (of size at most
/// 'maxiter') is solved on the host in double precision for all data types (at negligible cost and without loss of accuracy).
///
int eigensystem_krylov_symmetric_gpu(mojo_gpu_context* ctx, const enum numeric_type dtype, const ct_long n, lanczos_linear_func_gpu afunc, const void* restrict adata,
	const mojo_gpu_tensor* vstart, const int maxiter, const int numeig,
	double* restrict lambda, mojo_gpu_tensor* u_ritz)
{
	assert(numeig <= maxiter);

	const size_t dtype_size = sizeof_numeric_type(dtype);

	double* alpha = ct_malloc(maxiter                 * sizeof(double));
	double* beta  = ct_malloc(imax(1, maxiter - 1)    * sizeof(double));
	mojo_gpu_tensor* v = mojo_gpu_tensor_malloc(ctx, maxiter * n * dtype_size);
	int numiter;
	if (lanczos_iteration_gpu(ctx, dtype, n, afunc, adata, vstart, maxiter, alpha, beta, v, &numiter) < 0) {
		logerror("Lanczos iteration on GPU failed\n");
		mojo_gpu_tensor_free(ctx, v, maxiter * n * dtype_size);
		ct_free(beta);
		ct_free(alpha);
		return -3;
	}

	if (numiter < numeig) {
		logerror("Lanczos iteration stopped after %i iterations, cannot compute %i eigenvalues\n", numiter, numeig);
		mojo_gpu_tensor_free(ctx, v, maxiter * n * dtype_size);
		ct_free(beta);
		ct_free(alpha);
		return -1;
	}

	// diagonalize Hessenberg matrix
	double* u = ct_malloc(numiter*numiter * sizeof(double));
	double* work = ct_malloc(imax(1, 2*numiter - 2) * sizeof(double));
	lapack_int numiterlp = numiter;
	lapack_int info;
	LAPACK_dsteqr("I", &numiterlp, alpha, beta, u, &numiterlp, work, &info);
	ct_free(work);
	if (info != 0) {
		logerror("LAPACK function 'dsteqr' failed, return value: %i\n", info);
		ct_free(u);
		mojo_gpu_tensor_free(ctx, v, maxiter * n * dtype_size);
		ct_free(beta);
		ct_free(alpha);
		return -2;
	}

	// 'alpha' now contains the eigenvalues
	memcpy(lambda, alpha, numeig * sizeof(double));

	// compute Ritz eigenvectors: the first 'numeig' columns of 'u' (column-major) are the first 'numeig' rows of 'u' in row-major order
	mojo_gpu_tensor* u_gpu = krylov_gpu_upload_real_matrix(ctx, dtype, numeig, numiter, u);
	int ret = 0;
	if (numeig == 1)
	{
		// u_ritz = u[0, :] v (1 x n)
		if (mojo_gpu_gemm(ctx, dtype, 0, 0, 1, n, numiter, numeric_one(dtype), u_gpu, v, numeric_zero(dtype), u_ritz) < 0) {
			ret = -3;
		}
	}
	else
	{
		// u_ritz = v^T u[0:numeig, :]^T (n x numeig, row-major)
		if (mojo_gpu_gemm(ctx, dtype, 1, 1, n, numeig, numiter, numeric_one(dtype), v, u_gpu, numeric_zero(dtype), u_ritz) < 0) {
			ret = -3;
		}
	}

	// clean up
	mojo_gpu_tensor_free(ctx, u_gpu, numeig * numiter * dtype_size);
	ct_free(u);
	mojo_gpu_tensor_free(ctx, v, maxiter * n * dtype_size);
	ct_free(beta);
	ct_free(alpha);

	return ret;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the Krylov subspace approximation of the matrix exponential applied to the input vector, `expm(dt*A) v`,
/// for a symmetric (real) or Hermitian (complex) linear operator 'A' (provided as "matrix free" function 'afunc' operating on vectors in GPU memory).
///
/// The input vector 'v' and the output vector 'ret' reside in GPU memory. 'dt' points to a scalar of numeric data type 'dtype' in host memory;
/// for complex data types, the time step can be complex, e.g., -i*t for real-time evolution.
///
/// In contrast to the host versions, a single implementation serves all numeric data types: the operations on vectors of length n
/// (Lanczos iteration and projection back onto the original space) are performed on the GPU in the numeric data type 'dtype',
/// whereas the small tridiagonal eigenvalue problem and the exponential in the Krylov subspace (of dimension at most 'maxiter')
/// are evaluated on the host in double precision for all data types (at negligible cost and without loss of accuracy),
/// before the coefficient vector is converted to 'dtype'.
///
int expm_krylov_symmetric_gpu(mojo_gpu_context* ctx, const enum numeric_type dtype, const ct_long n, lanczos_linear_func_gpu afunc, const void* restrict adata,
	const mojo_gpu_tensor* v, const void* dt, const int maxiter, mojo_gpu_tensor* ret)
{
	assert(maxiter >= 1);

	const size_t dtype_size = sizeof_numeric_type(dtype);

	double nrm;
	if (mojo_gpu_nrm2(ctx, dtype, n, v, &nrm) < 0) {
		return -2;
	}
	if (nrm == 0) {
		// matrix exponential applied to zero vector is zero
		return (mojo_gpu_tensor_memcpy(ctx, ret, v, n * dtype_size) < 0 ? -2 : 0);
	}

	double* alpha = ct_malloc(maxiter            * sizeof(double));
	double* beta  = ct_malloc(imax(1, maxiter-1) * sizeof(double));
	mojo_gpu_tensor* vl = mojo_gpu_tensor_malloc(ctx, maxiter * n * dtype_size);
	int numiter;
	if (lanczos_iteration_gpu(ctx, dtype, n, afunc, adata, v, maxiter, alpha, beta, vl, &numiter) < 0) {
		logerror("Lanczos iteration on GPU failed\n");
		mojo_gpu_tensor_free(ctx, vl, maxiter * n * dtype_size);
		ct_free(beta);
		ct_free(alpha);
		return -2;
	}

	// diagonalize Hessenberg matrix
	double* u = ct_malloc(numiter*numiter * sizeof(double));
	double* work = ct_malloc(imax(1, 2*numiter - 2) * sizeof(double));
	lapack_int numiterlp = numiter;
	lapack_int info;
	LAPACK_dsteqr("I", &numiterlp, alpha, beta, u, &numiterlp, work, &info);
	ct_free(work);
	if (info != 0) {
		logerror("LAPACK function 'dsteqr' failed, return value: %i\n", info);
		ct_free(u);
		mojo_gpu_tensor_free(ctx, vl, maxiter * n * dtype_size);
		ct_free(beta);
		ct_free(alpha);
		return -1;
	}

	// 'alpha' now contains the eigenvalues, and 'u' the eigenvectors in column-major order

	// time step as double precision complex number
	dcomplex dt_z;
	switch (dtype)
	{
		case CT_SINGLE_REAL:    dt_z = *((const float*)dt);    break;
		case CT_DOUBLE_REAL:    dt_z = *((const double*)dt);   break;
		case CT_SINGLE_COMPLEX: dt_z = *((const scomplex*)dt); break;
		case CT_DOUBLE_COMPLEX: dt_z = *((const dcomplex*)dt); break;
		default: assert(false); dt_z = 0;              break;
	}

	// y = u z with z_j = ||v|| exp(dt w_j) u_{0,j}, computed on the host
	void* y = ct_malloc(numiter * dtype_size);
	for (int i = 0; i < numiter; i++)
	{
		dcomplex yi = 0;
		for (int j = 0; j < numiter; j++) {
			yi += u[j*numiter + i] * (nrm * cexp(dt_z * alpha[j]) * u[j*numiter]);
		}
		// casting to int8_t* to ensure that pointer arithmetic is performed in terms of bytes
		numeric_from_dcomplex(yi, dtype, (int8_t*)y + i * dtype_size);
	}
	mojo_gpu_tensor* y_gpu = mojo_gpu_tensor_malloc(ctx, numiter * dtype_size);
	mojo_gpu_tensor_upload(ctx, y_gpu, numiter * dtype_size, y);
	ct_free(y);

	// project back onto original space: ret = vl^T y (without complex conjugation), computed as y^T vl (1 x n)
	int status = 0;
	if (mojo_gpu_gemm(ctx, dtype, 0, 0, 1, n, numiter, numeric_one(dtype), y_gpu, vl, numeric_zero(dtype), ret) < 0) {
		status = -2;
	}

	// clean up
	mojo_gpu_tensor_free(ctx, y_gpu, numiter * dtype_size);
	ct_free(u);
	mojo_gpu_tensor_free(ctx, vl, maxiter * n * dtype_size);
	ct_free(beta);
	ct_free(alpha);

	return status;
}

#endif
