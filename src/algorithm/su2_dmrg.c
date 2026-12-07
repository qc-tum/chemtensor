/// \file su2_dmrg.c
/// \brief DMRG algorithm for SU(2) symmetric tensors.

#include <math.h>
#include "su2_dmrg.h"
#include "su2_chain_ops.h"
#include "krylov.h"
#include "aligned_memory.h"
#include "timing.h"
#include "logging.h"


//________________________________________________________________________________________________________________________
///
/// \brief Container of SU(2) symmetric Hamiltonian data for applying a site-local Hamiltonian operator.
///
struct su2_local_hamiltonian_data
{
	const struct su2_tensor* w;  //!< local Hamiltonian operator
	const struct su2_tensor* l;  //!< left tensor network block
	const struct su2_tensor* r;  //!< right tensor network block
	struct su2_tensor* a;        //!< local input MPS tensor (entries will be filled dynamically)
};


//________________________________________________________________________________________________________________________
///
/// \brief Wrapper function for applying a site-local Hamiltonian operator, required for Lanczos iteration.
///
static void su2_apply_local_hamiltonian_wrapper_s(const ct_long n, const void* restrict data, const float* restrict v, float* restrict ret)
{
	// suppress unused parameter warning
	#ifdef NDEBUG
	(void)n;
	#endif

	struct su2_local_hamiltonian_data* hdata = (struct su2_local_hamiltonian_data*)data;

	// interpret input vector as MPS tensor entries
	assert(hdata->a->dtype == CT_SINGLE_REAL);
	assert(n == su2_tensor_num_elements_degensors(hdata->a));
	su2_tensor_deserialize_renormalized_entries(hdata->a, v);

	struct su2_tensor ha;
	su2_apply_local_hamiltonian(hdata->a, hdata->w, hdata->l, hdata->r, &ha);

	assert(ha.dtype == CT_SINGLE_REAL);
	assert(n == su2_tensor_num_elements_degensors(&ha));
	assert(charge_sectors_equal(&ha.charge_sectors, &hdata->a->charge_sectors));
	su2_tensor_serialize_renormalized_entries(&ha, ret);

	delete_su2_tensor(&ha);
}


//________________________________________________________________________________________________________________________
///
/// \brief Wrapper function for applying a site-local Hamiltonian operator, required for Lanczos iteration.
///
static void su2_apply_local_hamiltonian_wrapper_d(const ct_long n, const void* restrict data, const double* restrict v, double* restrict ret)
{
	// suppress unused parameter warning
	#ifdef NDEBUG
	(void)n;
	#endif

	struct su2_local_hamiltonian_data* hdata = (struct su2_local_hamiltonian_data*)data;

	// interpret input vector as MPS tensor entries
	assert(hdata->a->dtype == CT_DOUBLE_REAL);
	assert(n == su2_tensor_num_elements_degensors(hdata->a));
	su2_tensor_deserialize_renormalized_entries(hdata->a, v);

	struct su2_tensor ha;
	su2_apply_local_hamiltonian(hdata->a, hdata->w, hdata->l, hdata->r, &ha);

	assert(ha.dtype == CT_DOUBLE_REAL);
	assert(n == su2_tensor_num_elements_degensors(&ha));
	assert(charge_sectors_equal(&ha.charge_sectors, &hdata->a->charge_sectors));
	su2_tensor_serialize_renormalized_entries(&ha, ret);

	delete_su2_tensor(&ha);
}


//________________________________________________________________________________________________________________________
///
/// \brief Wrapper function for applying a site-local Hamiltonian operator, required for Lanczos iteration.
///
static void su2_apply_local_hamiltonian_wrapper_c(const ct_long n, const void* restrict data, const scomplex* restrict v, scomplex* restrict ret)
{
	// suppress unused parameter warning
	#ifdef NDEBUG
	(void)n;
	#endif

	struct su2_local_hamiltonian_data* hdata = (struct su2_local_hamiltonian_data*)data;

	// interpret input vector as MPS tensor entries
	assert(hdata->a->dtype == CT_SINGLE_COMPLEX);
	assert(n == su2_tensor_num_elements_degensors(hdata->a));
	su2_tensor_deserialize_renormalized_entries(hdata->a, v);

	struct su2_tensor ha;
	su2_apply_local_hamiltonian(hdata->a, hdata->w, hdata->l, hdata->r, &ha);

	assert(ha.dtype == CT_SINGLE_COMPLEX);
	assert(n == su2_tensor_num_elements_degensors(&ha));
	assert(charge_sectors_equal(&ha.charge_sectors, &hdata->a->charge_sectors));
	su2_tensor_serialize_renormalized_entries(&ha, ret);

	delete_su2_tensor(&ha);
}


//________________________________________________________________________________________________________________________
///
/// \brief Wrapper function for applying a site-local Hamiltonian operator, required for Lanczos iteration.
///
static void su2_apply_local_hamiltonian_wrapper_z(const ct_long n, const void* restrict data, const dcomplex* restrict v, dcomplex* restrict ret)
{
	// suppress unused parameter warning
	#ifdef NDEBUG
	(void)n;
	#endif

	struct su2_local_hamiltonian_data* hdata = (struct su2_local_hamiltonian_data*)data;

	// interpret input vector as MPS tensor entries
	assert(hdata->a->dtype == CT_DOUBLE_COMPLEX);
	assert(n == su2_tensor_num_elements_degensors(hdata->a));
	su2_tensor_deserialize_renormalized_entries(hdata->a, v);

	struct su2_tensor ha;
	su2_apply_local_hamiltonian(hdata->a, hdata->w, hdata->l, hdata->r, &ha);

	assert(ha.dtype == CT_DOUBLE_COMPLEX);
	assert(n == su2_tensor_num_elements_degensors(&ha));
	assert(charge_sectors_equal(&ha.charge_sectors, &hdata->a->charge_sectors));
	su2_tensor_serialize_renormalized_entries(&ha, ret);

	delete_su2_tensor(&ha);
}


//________________________________________________________________________________________________________________________
///
/// \brief Minimize site-local energy by a Lanczos iteration; memory will be allocated for result 'a_opt'.
///
static int su2_minimize_local_energy(const struct su2_tensor* restrict w, const struct su2_tensor* restrict l, const struct su2_tensor* restrict r,
	const struct su2_tensor* restrict a_start, const int maxiter, double* restrict en_min, struct su2_tensor* restrict a_opt)
{
	assert(w->dtype == l->dtype);
	assert(w->dtype == r->dtype);
	assert(w->dtype == a_start->dtype);

	const ct_long n = su2_tensor_num_elements_degensors(a_start);
	void* vstart = ct_malloc(n * sizeof_numeric_type(a_start->dtype));
	su2_tensor_serialize_renormalized_entries(a_start, vstart);

	// using 'a_opt' as temporary tensor for iterations
	allocate_su2_tensor_like(a_start, a_opt);

	struct su2_local_hamiltonian_data hdata = { .w = w, .l = l, .r = r, .a = a_opt };

	void* u_opt = ct_malloc(n * sizeof_numeric_type(a_start->dtype));

	switch (a_start->dtype)
	{
		case CT_SINGLE_REAL:
		{
			float en_min_f;
			int ret = eigensystem_krylov_symmetric_s(n, su2_apply_local_hamiltonian_wrapper_s, &hdata, vstart, maxiter, 1, &en_min_f, u_opt);
			if (ret < 0) {
				return ret;
			}
			(*en_min) = (double)en_min_f;
			break;
		}
		case CT_DOUBLE_REAL:
		{
			int ret = eigensystem_krylov_symmetric_d(n, su2_apply_local_hamiltonian_wrapper_d, &hdata, vstart, maxiter, 1, en_min, u_opt);
			if (ret < 0) {
				return ret;
			}
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			float en_min_f;
			int ret = eigensystem_krylov_symmetric_c(n, su2_apply_local_hamiltonian_wrapper_c, &hdata, vstart, maxiter, 1, &en_min_f, u_opt);
			if (ret < 0) {
				return ret;
			}
			(*en_min) = (double)en_min_f;
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			int ret = eigensystem_krylov_symmetric_z(n, su2_apply_local_hamiltonian_wrapper_z, &hdata, vstart, maxiter, 1, en_min, u_opt);
			if (ret < 0) {
				return ret;
			}
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}

	su2_tensor_deserialize_renormalized_entries(a_opt, u_opt);

	ct_free(u_opt);
	ct_free(vstart);

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Set default single-site DMRG options for SU(2) symmetric tensors.
///
void su2_dmrg_singlesite_default_options(struct su2_dmrg_singlesite_options* options)
{
	options->delta_en_tol    = 1e-8;
	options->max_num_sweeps  = 6;
	options->maxiter_lanczos = 20;
}


//________________________________________________________________________________________________________________________
///
/// \brief Delete the single-site DMRG information for SU(2) symmetric tensors (free memory).
///
void delete_su2_dmrg_singlesite_info(struct su2_dmrg_singlesite_info* info)
{
	ct_free(info->en_sweeps);
	info->num_sweeps = 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Run the single-site DMRG algorithm for SU(2) symmetric tensors:
/// Approximate the ground state as MPS via left and right sweeps and local single-site optimizations.
/// The input 'psi' is used as the starting state and is updated in-place during the optimization. Its virtual bond dimensions cannot increase.
///
int su2_dmrg_singlesite(const struct su2_mpo* hamiltonian, const struct su2_dmrg_singlesite_options* options, struct su2_mps* psi, struct su2_dmrg_singlesite_info* info)
{
	// number of lattice sites
	const int nsites = hamiltonian->nsites;
	assert(nsites == psi->nsites);
	assert(nsites >= 1);

	// validity check of options
	assert(options->delta_en_tol >= 0);
	assert(options->max_num_sweeps > 0);
	assert(options->maxiter_lanczos > 0);

	if (ct_verbosity > CT_VERBOSITY_NONE) {
		logprint("Starting single-site DMRG for SU(2) symmetric tensors on a %i-site system (using delta_en_tol = %g, max_num_sweeps = %i, maxiter_lanczos = %i)...\n",
			nsites,
			options->delta_en_tol,
			options->max_num_sweeps,
			options->maxiter_lanczos);
	}

	// get the tick resolution
	const double ticks_per_sec = (double)get_tick_resolution();

	const uint64_t tick_start_dmrg = (ct_verbosity == CT_VERBOSITY_TIMING ? get_time_ticks() : 0);

	// right-normalize input matrix product state
	double nrm = su2_mps_orthonormalize_qr(psi, SU2_MPS_ORTHONORMAL_RIGHT);
	if (nrm == 0) {
		logprint("Warning: in 'su2_dmrg_singlesite': initial MPS has norm zero (possibly due to mismatching quantum numbers)\n");
	}

	// left and right operator blocks
	struct su2_tensor* lblocks = ct_malloc(nsites * sizeof(struct su2_tensor));
	struct su2_tensor* rblocks = ct_malloc(nsites * sizeof(struct su2_tensor));
	su2_compute_right_operator_blocks(psi, psi, hamiltonian, rblocks);
	su2_create_dummy_operator_block_left(CT_GPU_CTX_ARG(hamiltonian->a[0].ctx) hamiltonian->a[0].dtype, &lblocks[0]);
	for (int i = 1; i < nsites; i++) {
		copy_su2_tensor(&lblocks[0], &lblocks[i]);
	}

	info->en_sweeps = ct_calloc(options->max_num_sweeps, sizeof(double));

	for (int n = 0; n < options->max_num_sweeps; n++)
	{
		const uint64_t tick_start_sweep = (ct_verbosity == CT_VERBOSITY_TIMING ? get_time_ticks() : 0);

		double en;

		// sweep from left to right
		for (int i = 0; i < nsites - 1; i++)
		{
			struct su2_tensor a_opt;
			int ret = su2_minimize_local_energy(&hamiltonian->a[i], &lblocks[i], &rblocks[i], &psi->a[i], options->maxiter_lanczos, &en, &a_opt);
			if (ret < 0) {
				return ret;
			}
			assert(a_opt.ndim_logical == 3 && a_opt.ndim_auxiliary == 0);
			delete_su2_tensor(&psi->a[i]);
			psi->a[i] = a_opt;  // copy internal data pointers

			// left-orthonormalize current psi->a[i]
			su2_mps_local_orthonormalize_qr(&psi->a[i], &psi->a[i + 1]);

			// update the left blocks
			delete_su2_tensor(&lblocks[i + 1]);
			su2_contraction_operator_step_left(&psi->a[i], &psi->a[i], &hamiltonian->a[i], &lblocks[i], &lblocks[i + 1]);
		}

		// sweep from right to left
		for (int i = nsites - 1; i > 0; i--)
		{
			struct su2_tensor a_opt;
			int ret = su2_minimize_local_energy(&hamiltonian->a[i], &lblocks[i], &rblocks[i], &psi->a[i], options->maxiter_lanczos, &en, &a_opt);
			if (ret < 0) {
				return ret;
			}
			assert(a_opt.ndim_logical == 3 && a_opt.ndim_auxiliary == 0);
			delete_su2_tensor(&psi->a[i]);
			psi->a[i] = a_opt;  // copy internal data pointers

			// right-orthonormalize current psi->a[i]
			su2_mps_local_orthonormalize_rq(&psi->a[i], &psi->a[i - 1]);

			// update the right blocks
			delete_su2_tensor(&rblocks[i - 1]);
			su2_contraction_operator_step_right(&psi->a[i], &psi->a[i], &hamiltonian->a[i], &rblocks[i], &rblocks[i - 1]);
		}

		// right-normalize leftmost tensor to ensure that 'psi' is normalized
		{
			// dummy tensor at site "-1"
			struct su2_tensor a_head;
			su2_mps_create_dummy_head_tensor(&psi->a[0], &a_head);

			su2_mps_local_orthonormalize_rq(&psi->a[0], &a_head);

			delete_su2_tensor(&a_head);
		}

		// record number of sweeps and energy after each sweep
		info->num_sweeps = n + 1;
		info->en_sweeps[n] = en;

		const uint64_t tick_end_sweep = (ct_verbosity == CT_VERBOSITY_TIMING ? get_time_ticks() : 0);

		if (ct_verbosity > CT_VERBOSITY_NONE) {
			logprint("    sweep %i done, current energy: %g\n", info->num_sweeps, en);
		}
		if (ct_verbosity == CT_VERBOSITY_TIMING) {
			logprint("    wall clock time for sweep: %g seconds\n", (tick_end_sweep - tick_start_sweep) / ticks_per_sec);
		}

		// stopping criterion based on relative energy difference
		if (n > 0)
		{
			const double delta_en = fabs(info->en_sweeps[n] - info->en_sweeps[n - 1]) / fmax(fabs(info->en_sweeps[n]), 1);
			if (delta_en < options->delta_en_tol)
			{
				if (ct_verbosity > CT_VERBOSITY_NONE) {
					logprint("    stopping early after sweep %i due to small relative energy difference %g\n", info->num_sweeps, delta_en);
				}
				break;
			}
		}
	}

	// clean up
	for (int i = 0; i < nsites; i++)
	{
		delete_su2_tensor(&rblocks[i]);
		delete_su2_tensor(&lblocks[i]);
	}
	ct_free(rblocks);
	ct_free(lblocks);

	const uint64_t tick_end_dmrg = (ct_verbosity == CT_VERBOSITY_TIMING ? get_time_ticks() : 0);

	if (ct_verbosity > CT_VERBOSITY_NONE)
	{
		logprint("Completed single-site DMRG algorithm for SU(2) symmetric tensors.\n");

		logprint("energy after each DMRG sweep:\n");
		for (int n = 0; n < info->num_sweeps; n++) {
			logprint("%i: %.15g\n", n + 1, info->en_sweeps[n]);
		}
	}
	if (ct_verbosity == CT_VERBOSITY_TIMING) {
		logprint("wall clock time for DMRG: %g seconds\n", (tick_end_dmrg - tick_start_dmrg) / ticks_per_sec);
	}

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Set default two-site DMRG options for SU(2) symmetric tensors.
///
void su2_dmrg_twosite_default_options(struct su2_dmrg_twosite_options* options)
{
	options->delta_en_tol    = 1e-8;
	options->max_num_sweeps  = 6;
	options->maxiter_lanczos = 20;
	options->tol_split       = 1e-10;
	options->max_vdim        = 256;
}


//________________________________________________________________________________________________________________________
///
/// \brief Delete the two-site DMRG information for SU(2) symmetric tensors (free memory).
///
void delete_su2_dmrg_twosite_info(struct su2_dmrg_twosite_info* info)
{
	ct_free(info->entropy);
	ct_free(info->en_sweeps);
	info->num_sweeps = 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Run the two-site DMRG algorithm for SU(2) symmetric tensors:
/// Approximate the ground state as MPS via left and right sweeps and local two-site optimizations.
/// The input 'psi' is used as the starting state and is updated in-place during the optimization.
///
int su2_dmrg_twosite(const struct su2_mpo* hamiltonian, const struct su2_dmrg_twosite_options* options, struct su2_mps* psi, struct su2_dmrg_twosite_info* info)
{
	// number of lattice sites
	const int nsites = hamiltonian->nsites;
	assert(nsites == psi->nsites);
	assert(nsites >= 2);

	// validity check of options
	assert(options->delta_en_tol >= 0);
	assert(options->max_num_sweeps > 0);
	assert(options->maxiter_lanczos > 0);
	assert(options->tol_split >= 0);
	assert(options->max_vdim > 0);

	if (ct_verbosity > CT_VERBOSITY_NONE) {
		logprint("Starting two-site DMRG for SU(2) symmetric tensors on a %i-site system (using delta_en_tol = %g, max_num_sweeps = %i, maxiter_lanczos = %i, tol_split = %g, max_vdim = %li)...\n",
			nsites,
			options->delta_en_tol,
			options->max_num_sweeps,
			options->maxiter_lanczos,
			options->tol_split,
			options->max_vdim);
	}

	// get the tick resolution
	const double ticks_per_sec = (double)get_tick_resolution();

	const uint64_t tick_start_dmrg = (ct_verbosity == CT_VERBOSITY_TIMING ? get_time_ticks() : 0);

	// right-normalize input matrix product state
	double nrm = su2_mps_orthonormalize_qr(psi, SU2_MPS_ORTHONORMAL_RIGHT);
	if (nrm == 0) {
		logprint("Warning: in 'su2_dmrg_twosite': initial MPS has norm zero (possibly due to mismatching quantum numbers)\n");
	}

	// left and right operator blocks
	struct su2_tensor* lblocks = ct_malloc(nsites * sizeof(struct su2_tensor));
	struct su2_tensor* rblocks = ct_malloc(nsites * sizeof(struct su2_tensor));
	su2_compute_right_operator_blocks(psi, psi, hamiltonian, rblocks);
	su2_create_dummy_operator_block_left(CT_GPU_CTX_ARG(hamiltonian->a[0].ctx) hamiltonian->a[0].dtype, &lblocks[0]);
	for (int i = 1; i < nsites; i++) {
		copy_su2_tensor(&lblocks[0], &lblocks[i]);
	}

	// precompute merged neighboring Hamiltonian MPO tensors
	struct su2_tensor* h2 = ct_malloc((nsites - 1) * sizeof(struct su2_tensor));
	for (int i = 0; i < nsites - 1; i++) {
		su2_mpo_merge_tensor_pair(&hamiltonian->a[i], &hamiltonian->a[i + 1], &h2[i]);
	}

	info->en_sweeps = ct_calloc(options->max_num_sweeps, sizeof(double));
	info->entropy   = ct_malloc((nsites - 1) * sizeof(double));

	for (int n = 0; n < options->max_num_sweeps; n++)
	{
		const uint64_t tick_start_sweep = (ct_verbosity == CT_VERBOSITY_TIMING ? get_time_ticks() : 0);

		double en;

		// sweep from left to right
		for (int i = 0; i < nsites - 2; i++)
		{
			// save 'j' quantum numbers and degeneracy dimensions for the current two physical sites
			struct su2_irreducible_list site_irreps[2];
			copy_su2_irreducible_list(&psi->a[i    ].outer_irreps[1], &site_irreps[0]);
			copy_su2_irreducible_list(&psi->a[i + 1].outer_irreps[1], &site_irreps[1]);
			const qnumber site_j_max[2] = {
				su2_irreducible_list_j_max(&site_irreps[0]),
				su2_irreducible_list_j_max(&site_irreps[1]),
			};
			ct_long* site_dim_degen[2] = {
				ct_malloc((site_j_max[0] + 1) * sizeof(ct_long)),
				ct_malloc((site_j_max[1] + 1) * sizeof(ct_long)),
			};
			memcpy(site_dim_degen[0], psi->a[i    ].dim_degen[1], (site_j_max[0] + 1) * sizeof(ct_long));
			memcpy(site_dim_degen[1], psi->a[i + 1].dim_degen[1], (site_j_max[1] + 1) * sizeof(ct_long));

			// merge neighboring MPS tensors
			struct su2_tensor a_cur;
			su2_mps_merge_tensor_pair(&psi->a[i], &psi->a[i + 1], &a_cur);
			delete_su2_tensor(&psi->a[i]);
			delete_su2_tensor(&psi->a[i + 1]);

			// minimize local two-site energy using merged tensor as starting point
			struct su2_tensor a_opt;
			int ret = su2_minimize_local_energy(&h2[i], &lblocks[i], &rblocks[i + 1], &a_cur, options->maxiter_lanczos, &en, &a_opt);
			delete_su2_tensor(&a_cur);
			if (ret < 0) {
				return ret;
			}

			// split optimized two-site MPS tensor into two tensors
			struct trunc_info trunc_info;
			ret = su2_mps_split_tensor_svd(&a_opt, site_irreps, (const ct_long**)site_dim_degen, options->tol_split, options->max_vdim, SU2_SVD_DISTR_RIGHT, &psi->a[i], &psi->a[i + 1], &trunc_info);
			if (ret < 0) {
				return ret;
			}
			ct_free(site_dim_degen[0]);
			ct_free(site_dim_degen[1]);
			delete_su2_irreducible_list(&site_irreps[0]);
			delete_su2_irreducible_list(&site_irreps[1]);
			delete_su2_tensor(&a_opt);

			// update the left blocks
			delete_su2_tensor(&lblocks[i + 1]);
			su2_contraction_operator_step_left(&psi->a[i], &psi->a[i], &hamiltonian->a[i], &lblocks[i], &lblocks[i + 1]);
		}

		// sweep from right to left
		for (int i = nsites - 2; i >= 0; i--)
		{
			// save 'j' quantum numbers and degeneracy dimensions for the current two physical sites
			struct su2_irreducible_list site_irreps[2];
			copy_su2_irreducible_list(&psi->a[i    ].outer_irreps[1], &site_irreps[0]);
			copy_su2_irreducible_list(&psi->a[i + 1].outer_irreps[1], &site_irreps[1]);
			const qnumber site_j_max[2] = {
				su2_irreducible_list_j_max(&site_irreps[0]),
				su2_irreducible_list_j_max(&site_irreps[1]),
			};
			ct_long* site_dim_degen[2] = {
				ct_malloc((site_j_max[0] + 1) * sizeof(ct_long)),
				ct_malloc((site_j_max[1] + 1) * sizeof(ct_long)),
			};
			memcpy(site_dim_degen[0], psi->a[i    ].dim_degen[1], (site_j_max[0] + 1) * sizeof(ct_long));
			memcpy(site_dim_degen[1], psi->a[i + 1].dim_degen[1], (site_j_max[1] + 1) * sizeof(ct_long));

			// merge neighboring MPS tensors
			struct su2_tensor a_cur;
			su2_mps_merge_tensor_pair(&psi->a[i], &psi->a[i + 1], &a_cur);
			delete_su2_tensor(&psi->a[i]);
			delete_su2_tensor(&psi->a[i + 1]);

			// minimize local two-site energy using merged tensor as starting point
			struct su2_tensor a_opt;
			int ret = su2_minimize_local_energy(&h2[i], &lblocks[i], &rblocks[i + 1], &a_cur, options->maxiter_lanczos, &en, &a_opt);
			delete_su2_tensor(&a_cur);
			if (ret < 0) {
				return ret;
			}

			// split optimized two-site MPS tensor into two tensors
			struct trunc_info trunc_info;
			ret = su2_mps_split_tensor_svd(&a_opt, site_irreps, (const ct_long**)site_dim_degen, options->tol_split, options->max_vdim, SU2_SVD_DISTR_LEFT, &psi->a[i], &psi->a[i + 1], &trunc_info);
			if (ret < 0) {
				return ret;
			}
			ct_free(site_dim_degen[0]);
			ct_free(site_dim_degen[1]);
			delete_su2_irreducible_list(&site_irreps[0]);
			delete_su2_irreducible_list(&site_irreps[1]);
			delete_su2_tensor(&a_opt);
			// record entropy
			info->entropy[i] = trunc_info.entropy;

			// update the right blocks
			delete_su2_tensor(&rblocks[i]);
			su2_contraction_operator_step_right(&psi->a[i + 1], &psi->a[i + 1], &hamiltonian->a[i + 1], &rblocks[i + 1], &rblocks[i]);
		}

		// right-normalize leftmost tensor to ensure that 'psi' is normalized
		{
			// dummy tensor at site "-1"
			struct su2_tensor a_head;
			su2_mps_create_dummy_head_tensor(&psi->a[0], &a_head);

			su2_mps_local_orthonormalize_rq(&psi->a[0], &a_head);

			delete_su2_tensor(&a_head);
		}

		// record number of sweeps and energy after each sweep
		info->num_sweeps = n + 1;
		info->en_sweeps[n] = en;

		const uint64_t tick_end_sweep = (ct_verbosity == CT_VERBOSITY_TIMING ? get_time_ticks() : 0);

		if (ct_verbosity > CT_VERBOSITY_NONE) {
			logprint("    sweep %i done, current energy: %g\n", info->num_sweeps, en);
		}
		if (ct_verbosity == CT_VERBOSITY_TIMING) {
			logprint("    wall clock time for sweep: %g seconds\n", (tick_end_sweep - tick_start_sweep) / ticks_per_sec);
		}

		// stopping criterion based on relative energy difference
		if (n > 0)
		{
			const double delta_en = fabs(info->en_sweeps[n] - info->en_sweeps[n - 1]) / fmax(fabs(info->en_sweeps[n]), 1);
			if (delta_en < options->delta_en_tol)
			{
				if (ct_verbosity > CT_VERBOSITY_NONE) {
					logprint("    stopping early after sweep %i due to small relative energy difference %g\n", info->num_sweeps, delta_en);
				}
				break;
			}
		}
	}

	// clean up
	for (int i = 0; i < nsites - 1; i++)
	{
		delete_su2_tensor(&h2[i]);
	}
	ct_free(h2);
	for (int i = 0; i < nsites; i++)
	{
		delete_su2_tensor(&rblocks[i]);
		delete_su2_tensor(&lblocks[i]);
	}
	ct_free(rblocks);
	ct_free(lblocks);

	const uint64_t tick_end_dmrg = (ct_verbosity == CT_VERBOSITY_TIMING ? get_time_ticks() : 0);

	if (ct_verbosity > CT_VERBOSITY_NONE)
	{
		logprint("Completed two-site DMRG algorithm for SU(2) symmetric tensors.\n");

		logprint("psi logical bond dimensions: ");
		for (int i = 0; i < nsites + 1; i++) {
			logprint("%li ", su2_mps_bond_dim(psi, i));
		}
		logprint("\n");
		logprint("splitting entropies for each bond: ");
		for (int i = 0; i < nsites - 1; i++) {
			logprint("%g ", info->entropy[i]);
		}
		logprint("\n");

		logprint("energy after each DMRG sweep:\n");
		for (int n = 0; n < info->num_sweeps; n++) {
			logprint("%i: %.15g\n", n + 1, info->en_sweeps[n]);
		}
	}
	if (ct_verbosity == CT_VERBOSITY_TIMING) {
		logprint("wall clock time for DMRG: %g seconds\n", (tick_end_dmrg - tick_start_dmrg) / ticks_per_sec);
	}

	return 0;
}
