/// \file tdvp.c
/// \brief TDVP time integration algorithm for MPS, based on a Lanczos iteration for the local time evolution steps.

#include <math.h>
#include <complex.h>
#include "tdvp.h"
#include "chain_ops.h"
#include "krylov.h"
#include "aligned_memory.h"
#include "timing.h"
#include "logging.h"


//________________________________________________________________________________________________________________________
///
/// \brief Container of Hamiltonian data for applying a site-local Hamiltonian operator.
///
struct local_hamiltonian_data
{
	const struct block_sparse_tensor* w;  //!< local Hamiltonian operator
	const struct block_sparse_tensor* l;  //!< left tensor network block
	const struct block_sparse_tensor* r;  //!< right tensor network block
	struct block_sparse_tensor* a;        //!< local input MPS tensor (entries will be filled dynamically)
};


//________________________________________________________________________________________________________________________
///
/// \brief Container of data for applying a "zero-site" bond contraction.
///
struct local_bond_data
{
	const struct block_sparse_tensor* l;  //!< left tensor network block
	const struct block_sparse_tensor* r;  //!< right tensor network block
	struct block_sparse_tensor* c;        //!< local input bond matrix (entries will be filled dynamically)
};


#ifndef CT_ENABLE_GPU

//________________________________________________________________________________________________________________________
///
/// \brief Apply the site-local Hamiltonian operator to the vector 'v', interpreted as entries of the local MPS tensor.
///
static void apply_local_hamiltonian_vector(const ct_long n, const void* restrict data, const void* restrict v, void* restrict ret)
{
	// suppress unused parameter warning
	#ifdef NDEBUG
	(void)n;
	#endif

	struct local_hamiltonian_data* hdata = (struct local_hamiltonian_data*)data;

	assert(hdata->a->nelem == n);
	// interpret input vector as MPS tensor entries
	block_sparse_tensor_redirect_data_pointer(hdata->a, (void*)v);

	struct block_sparse_tensor ha;
	apply_local_hamiltonian(hdata->a, hdata->w, hdata->l, hdata->r, &ha);

	assert(ha.dtype == hdata->a->dtype);
	assert(ha.nelem == n);
	memcpy(ret, ha.data, ha.nelem * sizeof_numeric_type(ha.dtype));

	delete_block_sparse_tensor(&ha);
}

static void apply_local_hamiltonian_wrapper_s(const ct_long n, const void* restrict data, const float* restrict v, float* restrict ret)
{
	assert(((struct local_hamiltonian_data*)data)->a->dtype == CT_SINGLE_REAL);
	apply_local_hamiltonian_vector(n, data, v, ret);
}

static void apply_local_hamiltonian_wrapper_d(const ct_long n, const void* restrict data, const double* restrict v, double* restrict ret)
{
	assert(((struct local_hamiltonian_data*)data)->a->dtype == CT_DOUBLE_REAL);
	apply_local_hamiltonian_vector(n, data, v, ret);
}

static void apply_local_hamiltonian_wrapper_c(const ct_long n, const void* restrict data, const scomplex* restrict v, scomplex* restrict ret)
{
	assert(((struct local_hamiltonian_data*)data)->a->dtype == CT_SINGLE_COMPLEX);
	apply_local_hamiltonian_vector(n, data, v, ret);
}

static void apply_local_hamiltonian_wrapper_z(const ct_long n, const void* restrict data, const dcomplex* restrict v, dcomplex* restrict ret)
{
	assert(((struct local_hamiltonian_data*)data)->a->dtype == CT_DOUBLE_COMPLEX);
	apply_local_hamiltonian_vector(n, data, v, ret);
}

#else

//________________________________________________________________________________________________________________________
///
/// \brief Apply the site-local Hamiltonian operator to the vector 'v' in GPU memory, interpreted as entries of the local MPS tensor,
/// and store the result in 'ret' (GPU memory), required for the GPU Lanczos iteration.
///
static void apply_local_hamiltonian_wrapper_gpu(const ct_long n, const void* restrict data, const mojo_gpu_tensor* v, mojo_gpu_tensor* ret)
{
	// suppress unused parameter warning
	#ifdef NDEBUG
	(void)n;
	#endif

	struct local_hamiltonian_data* hdata = (struct local_hamiltonian_data*)data;

	assert(hdata->a->nelem == n);
	// interpret input vector as MPS tensor entries
	block_sparse_tensor_redirect_data_pointer(hdata->a, (void*)v);

	struct block_sparse_tensor ha;
	apply_local_hamiltonian(hdata->a, hdata->w, hdata->l, hdata->r, &ha);

	assert(ha.dtype == hdata->a->dtype);
	assert(ha.nelem == n);
	mojo_gpu_tensor_memcpy(ha.ctx, ret, ha.data, ha.nelem * sizeof_numeric_type(ha.dtype));

	delete_block_sparse_tensor(&ha);
}

#endif


#ifndef CT_ENABLE_GPU

//________________________________________________________________________________________________________________________
///
/// \brief Apply the "zero-site" bond contraction to the vector 'v', interpreted as entries of the bond matrix.
///
static void apply_local_bond_contraction_vector(const ct_long n, const void* restrict data, const void* restrict v, void* restrict ret)
{
	// suppress unused parameter warning
	#ifdef NDEBUG
	(void)n;
	#endif

	struct local_bond_data* bdata = (struct local_bond_data*)data;

	assert(bdata->c->nelem == n);
	// interpret input vector as bond matrix entries
	block_sparse_tensor_redirect_data_pointer(bdata->c, (void*)v);

	struct block_sparse_tensor bc;
	apply_local_bond_contraction(bdata->c, bdata->l, bdata->r, &bc);

	assert(bc.dtype == bdata->c->dtype);
	assert(bc.nelem == n);
	memcpy(ret, bc.data, bc.nelem * sizeof_numeric_type(bc.dtype));

	delete_block_sparse_tensor(&bc);
}

static void apply_local_bond_contraction_wrapper_s(const ct_long n, const void* restrict data, const float* restrict v, float* restrict ret)
{
	assert(((struct local_bond_data*)data)->c->dtype == CT_SINGLE_REAL);
	apply_local_bond_contraction_vector(n, data, v, ret);
}

static void apply_local_bond_contraction_wrapper_d(const ct_long n, const void* restrict data, const double* restrict v, double* restrict ret)
{
	assert(((struct local_bond_data*)data)->c->dtype == CT_DOUBLE_REAL);
	apply_local_bond_contraction_vector(n, data, v, ret);
}

static void apply_local_bond_contraction_wrapper_c(const ct_long n, const void* restrict data, const scomplex* restrict v, scomplex* restrict ret)
{
	assert(((struct local_bond_data*)data)->c->dtype == CT_SINGLE_COMPLEX);
	apply_local_bond_contraction_vector(n, data, v, ret);
}

static void apply_local_bond_contraction_wrapper_z(const ct_long n, const void* restrict data, const dcomplex* restrict v, dcomplex* restrict ret)
{
	assert(((struct local_bond_data*)data)->c->dtype == CT_DOUBLE_COMPLEX);
	apply_local_bond_contraction_vector(n, data, v, ret);
}

#else

//________________________________________________________________________________________________________________________
///
/// \brief Apply the "zero-site" bond contraction to the vector 'v' in GPU memory, interpreted as entries of the bond matrix,
/// and store the result in 'ret' (GPU memory), required for the GPU Lanczos iteration.
///
static void apply_local_bond_contraction_wrapper_gpu(const ct_long n, const void* restrict data, const mojo_gpu_tensor* v, mojo_gpu_tensor* ret)
{
	// suppress unused parameter warning
	#ifdef NDEBUG
	(void)n;
	#endif

	struct local_bond_data* bdata = (struct local_bond_data*)data;

	assert(bdata->c->nelem == n);
	// interpret input vector as bond matrix entries
	block_sparse_tensor_redirect_data_pointer(bdata->c, (void*)v);

	struct block_sparse_tensor bc;
	apply_local_bond_contraction(bdata->c, bdata->l, bdata->r, &bc);

	assert(bc.dtype == bdata->c->dtype);
	assert(bc.nelem == n);
	mojo_gpu_tensor_memcpy(bc.ctx, ret, bc.data, bc.nelem * sizeof_numeric_type(bc.dtype));

	delete_block_sparse_tensor(&bc);
}

#endif


//________________________________________________________________________________________________________________________
///
/// \brief Local time step effected by the Hamiltonian, `a <- expm(dt H_loc) a`, based on a Lanczos iteration.
///
/// The time step 'dt' must point to a scalar of the same numeric type as the tensors,
/// and already includes the (-1) factor of the time evolution operator `expm(-t H)`.
///
static int local_hamiltonian_step(const struct block_sparse_tensor* restrict w, const struct block_sparse_tensor* restrict l, const struct block_sparse_tensor* restrict r,
	const void* dt, const int numiter, struct block_sparse_tensor* restrict a)
{
	assert(w->dtype == l->dtype);
	assert(w->dtype == r->dtype);
	assert(w->dtype == a->dtype);

	struct block_sparse_tensor a_iter = *a;  // copy internal data pointers (data pointer will be redirected to the Lanczos vectors)
	// Lanczos iteration operates directly on the tensor entries (in GPU memory if GPU support is enabled)
	const void* vstart = a->data;
	struct local_hamiltonian_data hdata = { .w = w, .l = l, .r = r, .a = &a_iter };

	struct block_sparse_tensor a_next;
	allocate_block_sparse_tensor_like(a, &a_next);
	void* v_next = a_next.data;

	int ret;

	#ifndef CT_ENABLE_GPU

	switch (a->dtype)
	{
		case CT_SINGLE_REAL:
		{
			ret = expm_krylov_symmetric_s(a->nelem, apply_local_hamiltonian_wrapper_s, &hdata, vstart, *((const float*)dt), numiter, v_next);
			break;
		}
		case CT_DOUBLE_REAL:
		{
			ret = expm_krylov_symmetric_d(a->nelem, apply_local_hamiltonian_wrapper_d, &hdata, vstart, *((const double*)dt), numiter, v_next);
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			ret = expm_krylov_symmetric_c(a->nelem, apply_local_hamiltonian_wrapper_c, &hdata, vstart, *((const scomplex*)dt), numiter, v_next);
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			ret = expm_krylov_symmetric_z(a->nelem, apply_local_hamiltonian_wrapper_z, &hdata, vstart, *((const dcomplex*)dt), numiter, v_next);
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
			ret = -1;
		}
	}

	#else

	ret = expm_krylov_symmetric_gpu(a->ctx, a->dtype, a->nelem, apply_local_hamiltonian_wrapper_gpu, &hdata, vstart, dt, numiter, v_next);

	#endif

	// replace 'a' by time-evolved tensor
	delete_block_sparse_tensor(a);
	*a = a_next;  // copy internal data pointers

	return ret;
}


//________________________________________________________________________________________________________________________
///
/// \brief Local "zero-site" bond step, `c <- expm(dt K_loc) c`, based on a Lanczos iteration.
///
/// The time step 'dt' must point to a scalar of the same numeric type as the tensors,
/// and already includes the (-1) factor of the time evolution operator `expm(-t K)`.
///
static int local_bond_step(const struct block_sparse_tensor* restrict l, const struct block_sparse_tensor* restrict r,
	const void* dt, const int numiter, struct block_sparse_tensor* restrict c)
{
	assert(l->dtype == r->dtype);
	assert(l->dtype == c->dtype);

	struct block_sparse_tensor c_iter = *c;  // copy internal data pointers (data pointer will be redirected to the Lanczos vectors)
	// Lanczos iteration operates directly on the tensor entries (in GPU memory if GPU support is enabled)
	const void* vstart = c->data;
	struct local_bond_data bdata = { .l = l, .r = r, .c = &c_iter };

	struct block_sparse_tensor c_next;
	allocate_block_sparse_tensor_like(c, &c_next);
	void* v_next = c_next.data;

	int ret;

	#ifndef CT_ENABLE_GPU

	switch (c->dtype)
	{
		case CT_SINGLE_REAL:
		{
			ret = expm_krylov_symmetric_s(c->nelem, apply_local_bond_contraction_wrapper_s, &bdata, vstart, *((const float*)dt), numiter, v_next);
			break;
		}
		case CT_DOUBLE_REAL:
		{
			ret = expm_krylov_symmetric_d(c->nelem, apply_local_bond_contraction_wrapper_d, &bdata, vstart, *((const double*)dt), numiter, v_next);
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			ret = expm_krylov_symmetric_c(c->nelem, apply_local_bond_contraction_wrapper_c, &bdata, vstart, *((const scomplex*)dt), numiter, v_next);
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			ret = expm_krylov_symmetric_z(c->nelem, apply_local_bond_contraction_wrapper_z, &bdata, vstart, *((const dcomplex*)dt), numiter, v_next);
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
			ret = -1;
		}
	}

	#else

	ret = expm_krylov_symmetric_gpu(c->ctx, c->dtype, c->nelem, apply_local_bond_contraction_wrapper_gpu, &bdata, vstart, dt, numiter, v_next);

	#endif

	// replace 'c' by time-evolved bond matrix
	delete_block_sparse_tensor(c);
	*c = c_next;  // copy internal data pointers

	return ret;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the effective time step 'factor * dt' (with 'dt' of numeric type 'dtype') as Krylov exponential prefactor.
///
static inline void scaled_time_step(const enum numeric_type dtype, const void* dt, const double factor, void* ret)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			*((float*)ret) = (float)factor * (*((const float*)dt));
			break;
		}
		case CT_DOUBLE_REAL:
		{
			*((double*)ret) = factor * (*((const double*)dt));
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			*((scomplex*)ret) = (float)factor * (*((const scomplex*)dt));
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			*((dcomplex*)ret) = factor * (*((const dcomplex*)dt));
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
/// \brief Symmetric single-site TDVP integration, approximating `expm(-numsteps*dt * H) psi`.
///
/// 'psi' is overwritten in-place by the time-evolved state.
/// The time step 'dt' must point to a scalar of the same numeric type as the MPS and MPO tensors.
/// For real-time evolution, use complex-valued tensors and a purely imaginary 'dt'.
///
/// Reference:
///     J. Haegeman, C. Lubich, I. Oseledets, B. Vandereycken, F. Verstraete
///     Unifying time evolution and optimization with matrix product states
///     Phys. Rev. B 94, 165116 (2016) (arXiv:1408.5056)
///
int tdvp_singlesite(const struct mpo* hamiltonian, const void* dt, const int num_steps, const int numiter_lanczos, struct mps* psi)
{
	// number of lattice sites
	const int nsites = hamiltonian->nsites;
	assert(nsites == psi->nsites);
	assert(nsites >= 1);

	assert(num_steps >= 0);
	assert(numiter_lanczos > 0);

	// numeric types of Hamiltonian and state must agree
	assert(hamiltonian->a[0].dtype == psi->a[0].dtype);

	if (ct_verbosity > CT_VERBOSITY_NONE) {
		logprint("Starting single-site TDVP on a %i-site system (using num_steps = %i, numiter_lanczos = %i)...\n",
			nsites, num_steps, numiter_lanczos);
	}

	// get the tick resolution
	const double ticks_per_sec = (double)get_tick_resolution();

	const uint64_t tick_start_tdvp = (ct_verbosity == CT_VERBOSITY_TIMING ? get_time_ticks() : 0);

	// right-normalize input matrix product state
	const double nrm = mps_orthonormalize_qr(psi, MPS_ORTHONORMAL_RIGHT);
	if (nrm == 0) {
		logprint("Warning: in 'tdvp_singlesite': initial MPS has norm zero (possibly due to mismatching quantum numbers)\n");
	}

	// left and right operator blocks
	struct block_sparse_tensor* lblocks = ct_malloc(nsites * sizeof(struct block_sparse_tensor));
	struct block_sparse_tensor* rblocks = ct_malloc(nsites * sizeof(struct block_sparse_tensor));
	compute_right_operator_blocks(psi, psi, hamiltonian, rblocks);
	create_dummy_operator_block_left(&psi->a[0], &psi->a[0], &hamiltonian->a[0], &lblocks[0]);
	for (int i = 1; i < nsites; i++) {
		copy_block_sparse_tensor(&lblocks[0], &lblocks[i]);
	}

	// prefactors of the local Krylov exponentials, including the (-1) factor of the time evolution operator:
	// forward in time by half and full time step, and backward in time by half a time step
	ct_numeric dt_half_forward, dt_full_forward, dt_half_backward;
	scaled_time_step(psi->a[0].dtype, dt, -0.5, dt_half_forward);
	scaled_time_step(psi->a[0].dtype, dt, -1.0, dt_full_forward);
	scaled_time_step(psi->a[0].dtype, dt,  0.5, dt_half_backward);

	for (int n = 0; n < num_steps; n++)
	{
		const uint64_t tick_start_step = (ct_verbosity == CT_VERBOSITY_TIMING ? get_time_ticks() : 0);

		// sweep from left to right
		for (int i = 0; i < nsites - 1; i++)
		{
			// evolve psi->a[i] forward in time by half a time step
			int ret = local_hamiltonian_step(&hamiltonian->a[i], &lblocks[i], &rblocks[i], dt_half_forward, numiter_lanczos, &psi->a[i]);
			if (ret < 0) {
				return ret;
			}

			// left-orthonormalize current psi->a[i]
			struct block_sparse_tensor c;
			mps_tensor_split_qr(&psi->a[i], &c);

			// update the left blocks
			delete_block_sparse_tensor(&lblocks[i + 1]);
			contraction_operator_step_left(&psi->a[i], &psi->a[i], &hamiltonian->a[i], &lblocks[i], &lblocks[i + 1]);

			// evolve 'c' backward in time by half a time step
			ret = local_bond_step(&lblocks[i + 1], &rblocks[i], dt_half_backward, numiter_lanczos, &c);
			if (ret < 0) {
				return ret;
			}

			// update psi->a[i + 1] tensor: multiply with 'c' from left
			struct block_sparse_tensor a_next;
			block_sparse_tensor_dot(&c, TENSOR_AXIS_RANGE_TRAILING, &psi->a[i + 1], TENSOR_AXIS_RANGE_LEADING, 1, &a_next);
			delete_block_sparse_tensor(&psi->a[i + 1]);
			psi->a[i + 1] = a_next;  // copy internal data pointers
			delete_block_sparse_tensor(&c);
		}

		// evolve psi->a[nsites - 1] forward in time by a full time step
		int ret = local_hamiltonian_step(&hamiltonian->a[nsites - 1], &lblocks[nsites - 1], &rblocks[nsites - 1], dt_full_forward, numiter_lanczos, &psi->a[nsites - 1]);
		if (ret < 0) {
			return ret;
		}

		// sweep from right to left
		for (int i = nsites - 1; i > 0; i--)
		{
			// right-orthonormalize current psi->a[i]
			struct block_sparse_tensor c;
			mps_tensor_split_rq(&psi->a[i], &c);
			int ret;

			// update the right blocks
			delete_block_sparse_tensor(&rblocks[i - 1]);
			contraction_operator_step_right(&psi->a[i], &psi->a[i], &hamiltonian->a[i], &rblocks[i], &rblocks[i - 1]);

			// evolve 'c' backward in time by half a time step
			ret = local_bond_step(&lblocks[i], &rblocks[i - 1], dt_half_backward, numiter_lanczos, &c);
			if (ret < 0) {
				return ret;
			}

			// update psi->a[i - 1] tensor: multiply with 'c' from right
			struct block_sparse_tensor a_prev;
			block_sparse_tensor_dot(&psi->a[i - 1], TENSOR_AXIS_RANGE_TRAILING, &c, TENSOR_AXIS_RANGE_LEADING, 1, &a_prev);
			delete_block_sparse_tensor(&psi->a[i - 1]);
			psi->a[i - 1] = a_prev;  // copy internal data pointers
			delete_block_sparse_tensor(&c);

			// evolve psi->a[i - 1] forward in time by half a time step
			ret = local_hamiltonian_step(&hamiltonian->a[i - 1], &lblocks[i - 1], &rblocks[i - 1], dt_half_forward, numiter_lanczos, &psi->a[i - 1]);
			if (ret < 0) {
				return ret;
			}
		}

		const uint64_t tick_end_step = (ct_verbosity == CT_VERBOSITY_TIMING ? get_time_ticks() : 0);

		if (ct_verbosity > CT_VERBOSITY_NONE) {
			logprint("    time step %i done\n", n + 1);
		}
		if (ct_verbosity == CT_VERBOSITY_TIMING) {
			logprint("    wall clock time for time step: %g seconds\n", (tick_end_step - tick_start_step) / ticks_per_sec);
		}
	}

	// re-absorb normalization factor
	if (numeric_real_type(psi->a[0].dtype) == CT_SINGLE_REAL)
	{
		const float nrmf = (float)nrm;
		rscale_block_sparse_tensor(&nrmf, &psi->a[0]);
	}
	else
	{
		rscale_block_sparse_tensor(&nrm, &psi->a[0]);
	}

	// clean up
	for (int i = 0; i < nsites; i++)
	{
		delete_block_sparse_tensor(&rblocks[i]);
		delete_block_sparse_tensor(&lblocks[i]);
	}
	ct_free(rblocks);
	ct_free(lblocks);

	const uint64_t tick_end_tdvp = (ct_verbosity == CT_VERBOSITY_TIMING ? get_time_ticks() : 0);

	if (ct_verbosity > CT_VERBOSITY_NONE) {
		logprint("Completed single-site TDVP algorithm.\n");
	}
	if (ct_verbosity == CT_VERBOSITY_TIMING) {
		logprint("wall clock time for TDVP: %g seconds\n", (tick_end_tdvp - tick_start_tdvp) / ticks_per_sec);
	}

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Set default two-site TDVP options.
///
void tdvp_twosite_default_options(struct tdvp_twosite_options* options)
{
	options->numiter_lanczos = 20;
	options->tol_split       = 1e-10;
	options->max_vdim        = 256;
}


//________________________________________________________________________________________________________________________
///
/// \brief Symmetric two-site TDVP integration, approximating `expm(-numsteps*dt * H) psi`.
///
/// 'psi' is overwritten in-place by the time-evolved state.
/// The time step 'dt' must point to a scalar of the same numeric type as the MPS and MPO tensors.
/// For real-time evolution, use complex-valued tensors and a purely imaginary 'dt'.
///
/// Reference:
///     J. Haegeman, C. Lubich, I. Oseledets, B. Vandereycken, F. Verstraete
///     Unifying time evolution and optimization with matrix product states
///     Phys. Rev. B 94, 165116 (2016) (arXiv:1408.5056)
///
int tdvp_twosite(const struct mpo* hamiltonian, const void* dt, const int num_steps, const struct tdvp_twosite_options* options, struct mps* psi)
{
	// number of lattice sites
	const int nsites = hamiltonian->nsites;
	assert(nsites == psi->nsites);
	assert(nsites >= 2);

	assert(num_steps >= 0);

	// validity check of options
	assert(options->numiter_lanczos > 0);
	assert(options->tol_split >= 0);
	assert(options->max_vdim > 0);

	// numeric types of Hamiltonian and state must agree
	assert(hamiltonian->a[0].dtype == psi->a[0].dtype);

	if (ct_verbosity > CT_VERBOSITY_NONE) {
		logprint("Starting two-site TDVP on a %i-site system (using num_steps = %i, numiter_lanczos = %i, tol_split = %g, max_vdim = %li)...\n",
			nsites, num_steps, options->numiter_lanczos, options->tol_split, options->max_vdim);
	}

	// get the tick resolution
	const double ticks_per_sec = (double)get_tick_resolution();

	const uint64_t tick_start_tdvp = (ct_verbosity == CT_VERBOSITY_TIMING ? get_time_ticks() : 0);

	// right-normalize input matrix product state
	const double nrm = mps_orthonormalize_qr(psi, MPS_ORTHONORMAL_RIGHT);
	if (nrm == 0) {
		logprint("Warning: in 'tdvp_twosite': initial MPS has norm zero (possibly due to mismatching quantum numbers)\n");
	}

	// left and right operator blocks
	struct block_sparse_tensor* lblocks = ct_malloc(nsites * sizeof(struct block_sparse_tensor));
	struct block_sparse_tensor* rblocks = ct_malloc(nsites * sizeof(struct block_sparse_tensor));
	compute_right_operator_blocks(psi, psi, hamiltonian, rblocks);
	create_dummy_operator_block_left(&psi->a[0], &psi->a[0], &hamiltonian->a[0], &lblocks[0]);
	for (int i = 1; i < nsites; i++) {
		copy_block_sparse_tensor(&lblocks[0], &lblocks[i]);
	}

	// precompute merged neighboring Hamiltonian MPO tensors
	struct block_sparse_tensor* h2 = ct_malloc((nsites - 1) * sizeof(struct block_sparse_tensor));
	for (int i = 0; i < nsites - 1; i++) {
		mpo_merge_tensor_pair(&hamiltonian->a[i], &hamiltonian->a[i + 1], &h2[i]);
	}

	// physical dimensions and quantum numbers of a merged tensor pair
	const ct_long d_pair[2] = { psi->d, psi->d };
	const qnumber* qsite_pair[2] = { psi->qsite, psi->qsite };

	// prefactors of the local Krylov exponentials, including the (-1) factor of the time evolution operator:
	// forward in time by half and full time step, and backward in time by half a time step
	ct_numeric dt_half_forward, dt_full_forward, dt_half_backward;
	scaled_time_step(psi->a[0].dtype, dt, -0.5, dt_half_forward);
	scaled_time_step(psi->a[0].dtype, dt, -1.0, dt_full_forward);
	scaled_time_step(psi->a[0].dtype, dt,  0.5, dt_half_backward);

	for (int n = 0; n < num_steps; n++)
	{
		const uint64_t tick_start_step = (ct_verbosity == CT_VERBOSITY_TIMING ? get_time_ticks() : 0);

		// sweep from left to right
		for (int i = 0; i < nsites - 2; i++)
		{
			// merge neighboring MPS tensors
			struct block_sparse_tensor a_cur;
			mps_merge_tensor_pair(&psi->a[i], &psi->a[i + 1], &a_cur);
			delete_block_sparse_tensor(&psi->a[i]);
			delete_block_sparse_tensor(&psi->a[i + 1]);

			// evolve 'a_cur' forward in time by half a time step
			int ret = local_hamiltonian_step(&h2[i], &lblocks[i], &rblocks[i + 1], dt_half_forward, options->numiter_lanczos, &a_cur);
			if (ret < 0) {
				return ret;
			}

			// split 'a_cur'
			struct trunc_info trunc_info;
			ret = mps_split_tensor_svd(&a_cur, d_pair, qsite_pair, options->tol_split, options->max_vdim, false, SVD_DISTR_RIGHT, &psi->a[i], &psi->a[i + 1], &trunc_info);
			if (ret < 0) {
				return ret;
			}
			delete_block_sparse_tensor(&a_cur);

			// update the left blocks
			delete_block_sparse_tensor(&lblocks[i + 1]);
			contraction_operator_step_left(&psi->a[i], &psi->a[i], &hamiltonian->a[i], &lblocks[i], &lblocks[i + 1]);

			// evolve psi->a[i + 1] backward in time by half a time step
			ret = local_hamiltonian_step(&hamiltonian->a[i + 1], &lblocks[i + 1], &rblocks[i + 1], dt_half_backward, options->numiter_lanczos, &psi->a[i + 1]);
			if (ret < 0) {
				return ret;
			}
		}

		// rightmost tensor pair
		{
			const int i = nsites - 2;

			// merge neighboring MPS tensors
			struct block_sparse_tensor a_cur;
			mps_merge_tensor_pair(&psi->a[i], &psi->a[i + 1], &a_cur);
			delete_block_sparse_tensor(&psi->a[i]);
			delete_block_sparse_tensor(&psi->a[i + 1]);

			// evolve 'a_cur' forward in time by a full time step
			int ret = local_hamiltonian_step(&h2[i], &lblocks[i], &rblocks[i + 1], dt_full_forward, options->numiter_lanczos, &a_cur);
			if (ret < 0) {
				return ret;
			}

			// split 'a_cur'
			struct trunc_info trunc_info;
			ret = mps_split_tensor_svd(&a_cur, d_pair, qsite_pair, options->tol_split, options->max_vdim, false, SVD_DISTR_LEFT, &psi->a[i], &psi->a[i + 1], &trunc_info);
			if (ret < 0) {
				return ret;
			}
			delete_block_sparse_tensor(&a_cur);

			// update the right blocks
			delete_block_sparse_tensor(&rblocks[i]);
			contraction_operator_step_right(&psi->a[i + 1], &psi->a[i + 1], &hamiltonian->a[i + 1], &rblocks[i + 1], &rblocks[i]);
		}

		// sweep from right to left
		for (int i = nsites - 3; i >= 0; i--)
		{
			// evolve psi->a[i + 1] backward in time by half a time step
			int ret = local_hamiltonian_step(&hamiltonian->a[i + 1], &lblocks[i + 1], &rblocks[i + 1], dt_half_backward, options->numiter_lanczos, &psi->a[i + 1]);
			if (ret < 0) {
				return ret;
			}

			// merge neighboring MPS tensors
			struct block_sparse_tensor a_cur;
			mps_merge_tensor_pair(&psi->a[i], &psi->a[i + 1], &a_cur);
			delete_block_sparse_tensor(&psi->a[i]);
			delete_block_sparse_tensor(&psi->a[i + 1]);

			// evolve 'a_cur' forward in time by half a time step
			ret = local_hamiltonian_step(&h2[i], &lblocks[i], &rblocks[i + 1], dt_half_forward, options->numiter_lanczos, &a_cur);
			if (ret < 0) {
				return ret;
			}

			// split 'a_cur'
			struct trunc_info trunc_info;
			ret = mps_split_tensor_svd(&a_cur, d_pair, qsite_pair, options->tol_split, options->max_vdim, false, SVD_DISTR_LEFT, &psi->a[i], &psi->a[i + 1], &trunc_info);
			if (ret < 0) {
				return ret;
			}
			delete_block_sparse_tensor(&a_cur);

			// update the right blocks
			delete_block_sparse_tensor(&rblocks[i]);
			contraction_operator_step_right(&psi->a[i + 1], &psi->a[i + 1], &hamiltonian->a[i + 1], &rblocks[i + 1], &rblocks[i]);
		}

		const uint64_t tick_end_step = (ct_verbosity == CT_VERBOSITY_TIMING ? get_time_ticks() : 0);

		if (ct_verbosity > CT_VERBOSITY_NONE)
		{
			ct_long max_bond_dim = 0;
			for (int i = 1; i < nsites; i++) {
				max_bond_dim = lmax(max_bond_dim, mps_bond_dim(psi, i));
			}
			logprint("    time step %i done, maximum virtual bond dimension: %li\n", n + 1, max_bond_dim);
		}
		if (ct_verbosity == CT_VERBOSITY_TIMING) {
			logprint("    wall clock time for time step: %g seconds\n", (tick_end_step - tick_start_step) / ticks_per_sec);
		}
	}

	// re-absorb normalization factor
	if (numeric_real_type(psi->a[0].dtype) == CT_SINGLE_REAL)
	{
		const float nrmf = (float)nrm;
		rscale_block_sparse_tensor(&nrmf, &psi->a[0]);
	}
	else
	{
		rscale_block_sparse_tensor(&nrm, &psi->a[0]);
	}

	// clean up
	for (int i = 0; i < nsites - 1; i++)
	{
		delete_block_sparse_tensor(&h2[i]);
	}
	ct_free(h2);
	for (int i = 0; i < nsites; i++)
	{
		delete_block_sparse_tensor(&rblocks[i]);
		delete_block_sparse_tensor(&lblocks[i]);
	}
	ct_free(rblocks);
	ct_free(lblocks);

	const uint64_t tick_end_tdvp = (ct_verbosity == CT_VERBOSITY_TIMING ? get_time_ticks() : 0);

	if (ct_verbosity > CT_VERBOSITY_NONE)
	{
		logprint("Completed two-site TDVP algorithm.\n");

		logprint("psi bond dimensions: ");
		for (int i = 0; i < nsites + 1; i++) {
			logprint("%li ", mps_bond_dim(psi, i));
		}
		logprint("\n");
	}
	if (ct_verbosity == CT_VERBOSITY_TIMING) {
		logprint("wall clock time for TDVP: %g seconds\n", (tick_end_tdvp - tick_start_tdvp) / ticks_per_sec);
	}

	return 0;
}
