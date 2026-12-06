// Fermi-Hubbard model Hamiltonian and TDVP
//
// This demonstration uses the C interface
// to construct the Fermi-Hubbard Hamiltonian as a matrix product operator
// and to run two-site TDVP to simulate the time evolution of a state governed by this Hamiltonian.

#include <math.h>
#include <complex.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "cblas_ct.h"
#include "lapack_ct.h"
#include "hamiltonian.h"
#include "tdvp.h"
#include "aligned_memory.h"
#include "rng.h"
#include "util.h"
#include "logging.h"
#include "logo.h"


int main()
{
	// log file
	fd_log = fopen("basic_tdvp_fermi_hubbard.log", "a");
	if (fd_log == NULL) {
		logprint("Warning: cannot create or open log file\n");
	}
	// set verbosity level
	ct_verbosity = CT_VERBOSITY_BASIC;

	logprint(ct_logo);
	logprint("Git version: %s\n", CT_GIT_VERSION);

	#ifdef CT_ENABLE_GPU
	// GPU device context
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		logerror("creating GPU context failed\n");
		return -1;
	}
	logprint("GPU support enabled\n");
	#endif

	logprint("\n");

	// number of spin-endowed lattice sites (local dimension is 4)
	const int nsites = 6;
	const ct_long dim_fock = ipow(4, nsites);
	logprint("number of spin-endowed lattice sites: %i -> Hilbert space dimension: %li\n", nsites, dim_fock);

	// Hamiltonian parameters
	const double t  = 1.0;
	const double u  = 4.0;
	const double mu = 1.5;
	logprint("Fermi-Hubbard Hamiltonian parameters: t = %g, u = %g, mu = %g\n", t, u, mu);

	// construct MPO representation of Hamiltonian,
	// and its matrix representation for reference calculation below
	struct mpo hamiltonian;
	struct dense_tensor hmat;
	{
		struct mpo_assembly assembly;
		construct_fermi_hubbard_1d_mpo_assembly(CT_GPU_CTX_ARG(ctx) nsites, t, u, mu, &assembly);
		mpo_from_assembly(&assembly, &hamiltonian);
		delete_mpo_assembly(&assembly);

		// use the real-valued version for reference calculation
		struct block_sparse_tensor hsparse;
		mpo_to_matrix(&hamiltonian, &hsparse);
		block_sparse_to_dense_tensor(&hsparse, &hmat);
		delete_block_sparse_tensor(&hsparse);

		// dimension and data type consistency checks
		assert(hmat.ndim == 4);
		// dummy virtual bond dimensions are retained
		assert(hmat.dim[0] == 1);
		assert(hmat.dim[1] == dim_fock);
		assert(hmat.dim[2] == dim_fock);
		assert(hmat.dim[3] == 1);
		assert(hmat.dtype == CT_DOUBLE_REAL);

		const ct_long dim_mat[2] = { hmat.dim[1], hmat.dim[2] };
		reshape_dense_tensor(2, dim_mat, &hmat);
	}
	// cast to complex data type since time-evolved state is likewise complex
	mpo_cast_dtype(&hamiltonian, CT_DOUBLE_COMPLEX);
	if (!mpo_is_consistent(&hamiltonian)) {
		logerror("internal consistency check for Fermi-Hubbard Hamiltonian MPO failed");
		return -1;
	}

	// overall quantum number sector of quantum state (particle number and spin)
	const qnumber q_pnum = 7;
	const qnumber q_spin = 1;
	logprint("initial psi restricted to overall quantum number sector with particle number %i and spin %i (integer convention)\n", q_pnum, q_spin);
	const qnumber qnum_sector = encode_quantum_number_pair(q_pnum, q_spin);

	// initial state vector as (random) MPS
	struct mps psi;
	{
		struct rng_state rng_state;
		seed_rng_state(42, &rng_state);

		// maximum allowed MPS bond dimension
		const ct_long max_vdim = 12;

		construct_random_mps(CT_GPU_CTX_ARG(ctx) hamiltonian.a[0].dtype, hamiltonian.nsites, hamiltonian.d, hamiltonian.symm, hamiltonian.qsite, qnum_sector, max_vdim, &rng_state, &psi);
		// scale tensor entries to obtain an approximately normalized state
		for (int i = 0; i < psi.nsites; i++)
		{
			const double alpha = 5;
			rscale_block_sparse_tensor(&alpha, &psi.a[i]);
		}
		if (!mps_is_consistent(&psi)) {
			logerror("internal MPS consistency check failed");
			return -1;
		}
	}

	logprint("||psi(0)||: %g\n", mps_norm(&psi));

	// initial state as dense vector
	struct dense_tensor psi_vec_init;
	{
		struct block_sparse_tensor psi_sparse;
		mps_to_statevector(&psi, &psi_sparse);
		block_sparse_to_dense_tensor(&psi_sparse, &psi_vec_init);
		delete_block_sparse_tensor(&psi_sparse);

		// dimension and data type consistency checks
		assert(psi_vec_init.ndim == 3);
		// dummy virtual bond dimensions are retained
		assert(psi_vec_init.dim[0] == 1);
		assert(psi_vec_init.dim[1] == dim_fock);
		assert(psi_vec_init.dim[2] == 1);
		assert(psi_vec_init.dtype == CT_DOUBLE_COMPLEX);

		const ct_long dim_vec[1] = { psi_vec_init.dim[1] };
		reshape_dense_tensor(1, dim_vec, &psi_vec_init);
	}

	#ifdef _OPENMP
	logprint("maximum number of OpenMP threads: %d\n", omp_get_max_threads());
	#else
	logprint("OpenMP not available\n");
	#endif

	// time step
	const dcomplex dt = -0.02 + 0.05 * _Complex_I;
	// number of steps
	int num_steps = 10;

	logprint("evolution time: %g%+gi\n", creal(num_steps*dt), cimag(num_steps*dt));

	// run two-site TDVP
	struct tdvp_twosite_options options;
	tdvp_twosite_default_options(&options);
	if (tdvp_twosite(&hamiltonian, &dt, num_steps, &options, &psi) < 0) {
		logerror("'tdvp_twosite' failed internally");
		return -2;
	}

	logprint("||psi(t)||: %g\n", mps_norm(&psi));

	// convert the time-evolved MPS to a dense vector
	struct dense_tensor psi_vec_t;
	{
		struct block_sparse_tensor psi_vec_sparse;
		mps_to_statevector(&psi, &psi_vec_sparse);
		block_sparse_to_dense_tensor(&psi_vec_sparse, &psi_vec_t);
		delete_block_sparse_tensor(&psi_vec_sparse);
		assert(dense_tensor_num_elements(&psi_vec_t) == dim_fock);
	}

	// reference calculation

	logprint("Starting reference calculation based on exact diagonalization...\n");

	// reference eigensystem (based on exact diagonalization of matrix representation)
	struct dense_tensor v;
	struct dense_tensor lambda;
	if (dense_tensor_eigh(&hmat, &v, &lambda) < 0) {
		logerror("computing reference eigensystem failed");
		return -3;
	}
	assert(v.dtype == CT_DOUBLE_REAL);
	assert(lambda.dtype == CT_DOUBLE_REAL);

	// entries of the dense tensors in host memory (downloaded from GPU memory if GPU support is enabled)
	#ifndef CT_ENABLE_GPU
	const double*   v_data            = v.data;
	const double*   lambda_data       = lambda.data;
	const dcomplex* psi_vec_init_data = psi_vec_init.data;
	const dcomplex* psi_vec_t_data    = psi_vec_t.data;
	#else
	double*   v_data            = ct_malloc(dim_fock * dim_fock * sizeof(double));
	double*   lambda_data       = ct_malloc(dim_fock * sizeof(double));
	dcomplex* psi_vec_init_data = ct_malloc(dim_fock * sizeof(dcomplex));
	dcomplex* psi_vec_t_data    = ct_malloc(dim_fock * sizeof(dcomplex));
	dense_tensor_copy_to_host(&v,            v_data);
	dense_tensor_copy_to_host(&lambda,       lambda_data);
	dense_tensor_copy_to_host(&psi_vec_init, psi_vec_init_data);
	dense_tensor_copy_to_host(&psi_vec_t,    psi_vec_t_data);
	#endif

	// evaluate \psi(t) = v exp(-t lambda) v^\dagger \psi_init
	dcomplex* psi_vec_ref = ct_malloc(dim_fock * sizeof(dcomplex));
	{
		// since 'v' is real, apply it separately to the real and imaginary parts of 'psi_vec_init',
		// interpreting the complex vector as real array with interleaved real and imaginary parts (stride 2)
		dcomplex* y = ct_malloc(dim_fock * sizeof(dcomplex));
		cblas_dgemv(CblasRowMajor, CblasTrans, dim_fock, dim_fock, 1.0, v_data, dim_fock, (const double*)psi_vec_init_data,     2, 0.0, (double*)y,     2);
		cblas_dgemv(CblasRowMajor, CblasTrans, dim_fock, dim_fock, 1.0, v_data, dim_fock, (const double*)psi_vec_init_data + 1, 2, 0.0, (double*)y + 1, 2);
		const dcomplex t_evolve = num_steps * dt;
		for (ct_long i = 0; i < dim_fock; i++)
		{
			y[i] *= cexp(-t_evolve * lambda_data[i]);
		}
		cblas_dgemv(CblasRowMajor, CblasNoTrans, dim_fock, dim_fock, 1.0, v_data, dim_fock, (const double*)y,     2, 0.0, (double*)psi_vec_ref,     2);
		cblas_dgemv(CblasRowMajor, CblasNoTrans, dim_fock, dim_fock, 1.0, v_data, dim_fock, (const double*)y + 1, 2, 0.0, (double*)psi_vec_ref + 1, 2);
		ct_free(y);
	}

	// compare
	const double err = uniform_distance(psi_vec_t.dtype, dim_fock, psi_vec_t_data, psi_vec_ref);
	logprint("infinity norm distance to reference time-evolved state: %g\n", err);

	ct_free(psi_vec_ref);
	#ifdef CT_ENABLE_GPU
	ct_free(psi_vec_t_data);
	ct_free(psi_vec_init_data);
	ct_free(lambda_data);
	ct_free(v_data);
	#endif
	delete_dense_tensor(&lambda);
	delete_dense_tensor(&v);
	delete_dense_tensor(&psi_vec_init);
	delete_dense_tensor(&psi_vec_t);
	delete_dense_tensor(&hmat);
	delete_mps(&psi);
	delete_mpo(&hamiltonian);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	if (fd_log != NULL)
	{
		fclose(fd_log);
		fd_log = NULL;
	}

	return 0;
}
