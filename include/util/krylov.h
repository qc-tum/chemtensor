/// \file krylov.h
/// \brief Krylov subspace algorithms.

#pragma once

#include "numeric.h"
#include "util.h"
#ifdef CT_ENABLE_GPU
#include "gpu_linalg.h"
#endif


typedef void lanczos_linear_func_s(const ct_long n, const void* data, const float* v, float* ret);

typedef void lanczos_linear_func_d(const ct_long n, const void* data, const double* v, double* ret);

typedef void lanczos_linear_func_c(const ct_long n, const void* data, const scomplex* v, scomplex* ret);

typedef void lanczos_linear_func_z(const ct_long n, const void* data, const dcomplex* v, dcomplex* ret);


void lanczos_iteration_s(const ct_long n, lanczos_linear_func_s afunc, const void* adata, const float* vstart, const int maxiter,
	float* alpha, float* beta, float* v, int* numiter);

void lanczos_iteration_d(const ct_long n, lanczos_linear_func_d afunc, const void* adata, const double* vstart, const int maxiter,
	double* alpha, double* beta, double* v, int* numiter);

void lanczos_iteration_c(const ct_long n, lanczos_linear_func_c afunc, const void* adata, const scomplex* vstart, const int maxiter,
	float* alpha, float* beta, scomplex* v, int* numiter);

void lanczos_iteration_z(const ct_long n, lanczos_linear_func_z afunc, const void* adata, const dcomplex* vstart, const int maxiter,
	double* alpha, double* beta, dcomplex* v, int* numiter);

//________________________________________________________________________________________________________________________
//

int eigensystem_krylov_symmetric_s(const ct_long n, lanczos_linear_func_s afunc, const void* adata,
	const float* vstart, const int maxiter, const int numeig,
	float* lambda, float* u_ritz);

int eigensystem_krylov_symmetric_d(const ct_long n, lanczos_linear_func_d afunc, const void* adata,
	const double* vstart, const int maxiter, const int numeig,
	double* lambda, double* u_ritz);

int eigensystem_krylov_symmetric_c(const ct_long n, lanczos_linear_func_c afunc, const void* adata,
	const scomplex* vstart, const int maxiter, const int numeig,
	float* lambda, scomplex* u_ritz);

int eigensystem_krylov_symmetric_z(const ct_long n, lanczos_linear_func_z afunc, const void* adata,
	const dcomplex* vstart, const int maxiter, const int numeig,
	double* lambda, dcomplex* u_ritz);

//________________________________________________________________________________________________________________________
//

int expm_krylov_symmetric_s(const ct_long n, lanczos_linear_func_s afunc, const void* adata,
	const float* v, const float dt, const int maxiter, float* ret);

int expm_krylov_symmetric_d(const ct_long n, lanczos_linear_func_d afunc, const void* adata,
	const double* v, const double dt, const int maxiter, double* ret);

int expm_krylov_symmetric_c(const ct_long n, lanczos_linear_func_c afunc, const void* adata,
	const scomplex* v, const scomplex dt, const int maxiter, scomplex* ret);

int expm_krylov_symmetric_z(const ct_long n, lanczos_linear_func_z afunc, const void* adata,
	const dcomplex* v, const dcomplex dt, const int maxiter, dcomplex* ret);


#ifdef CT_ENABLE_GPU

//________________________________________________________________________________________________________________________
//
// GPU versions: the vectors reside in GPU memory, and the numeric data type is a runtime parameter
//

/// \brief Linear function for the GPU versions of the Krylov algorithms, mapping the vector 'v' of length n to 'ret' (both in GPU memory).
typedef void lanczos_linear_func_gpu(const ct_long n, const void* data, const mojo_gpu_tensor* v, mojo_gpu_tensor* ret);

int lanczos_iteration_gpu(mojo_gpu_context* ctx, const enum numeric_type dtype, const ct_long n, lanczos_linear_func_gpu afunc, const void* adata,
	const mojo_gpu_tensor* vstart, const int maxiter, double* alpha, double* beta, mojo_gpu_tensor* v, int* numiter);

int eigensystem_krylov_symmetric_gpu(mojo_gpu_context* ctx, const enum numeric_type dtype, const ct_long n, lanczos_linear_func_gpu afunc, const void* adata,
	const mojo_gpu_tensor* vstart, const int maxiter, const int numeig,
	double* lambda, mojo_gpu_tensor* u_ritz);

int expm_krylov_symmetric_gpu(mojo_gpu_context* ctx, const enum numeric_type dtype, const ct_long n, lanczos_linear_func_gpu afunc, const void* adata,
	const mojo_gpu_tensor* v, const void* dt, const int maxiter, mojo_gpu_tensor* ret);

#endif
