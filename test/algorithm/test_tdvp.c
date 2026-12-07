#include <math.h>
#include <complex.h>
#include "tdvp.h"
#include "aligned_memory.h"
#include "hdf5_util.h"
#include "hdf5_tensor_util.h"


//________________________________________________________________________________________________________________________
///
/// \brief Read virtual bond quantum numbers with variable name prefix 'prefix' from disk.
///
static inline int read_qbonds(const hid_t file, const char* prefix, const int nsites, ct_long* dim_bonds, qnumber** qbonds)
{
	for (int i = 0; i < nsites + 1; i++)
	{
		char varname[1024];
		sprintf(varname, "%s_qbond%i", prefix, i);
		hsize_t qdims[1];
		if (get_hdf5_attribute_dims(file, varname, qdims) < 0) {
			return -1;
		}
		dim_bonds[i] = qdims[0];
		qbonds[i] = ct_malloc(dim_bonds[i] * sizeof(qnumber));
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qbonds[i]) < 0) {
			return -1;
		}
	}
	return 0;
}


char* test_tdvp_singlesite()
{
	hid_t file = H5Fopen("../test/algorithm/data/test_tdvp_singlesite.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_tdvp_singlesite failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const hid_t hdf5_dcomplex_id = construct_hdf5_double_complex_dtype(false);

	// number of lattice sites
	const int nsites = 6;
	// local physical dimension
	const ct_long d = 3;

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	// physical quantum numbers
	qnumber* qsite = ct_malloc(d * sizeof(qnumber));
	if (read_hdf5_attribute(file, "qsite", H5T_NATIVE_INT, qsite) < 0) {
		return "reading physical quantum numbers from disk failed";
	}

	// MPO representation of Hamiltonian
	struct mpo hamiltonian;
	{
		ct_long* dim_bonds = ct_malloc((nsites + 1) * sizeof(ct_long));
		qnumber** qbonds   = ct_calloc(nsites + 1, sizeof(qnumber*));
		if (read_qbonds(file, "h", nsites, dim_bonds, qbonds) < 0) {
			return "reading virtual bond quantum numbers of Hamiltonian from disk failed";
		}
		allocate_mpo(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, nsites, d, symm, qsite, dim_bonds, (const qnumber**)qbonds, &hamiltonian);
		for (int i = 0; i < nsites + 1; i++) {
			ct_free(qbonds[i]);
		}
		ct_free(qbonds);
		ct_free(dim_bonds);

		for (int i = 0; i < nsites; i++)
		{
			char varname[1024];
			sprintf(varname, "h_a%i", i);
			if (read_hdf5_block_sparse_tensor_data(file, varname, &hamiltonian.a[i]) < 0) {
				return "reading MPO tensor entries from disk failed";
			}
		}
		if (!mpo_is_consistent(&hamiltonian)) {
			return "internal MPO consistency check failed";
		}
	}

	// initial state vector as MPS
	struct mps psi;
	{
		ct_long* dim_bonds = ct_malloc((nsites + 1) * sizeof(ct_long));
		qnumber** qbonds   = ct_calloc(nsites + 1, sizeof(qnumber*));
		if (read_qbonds(file, "psi_start", nsites, dim_bonds, qbonds) < 0) {
			return "reading initial MPS from disk failed";
		}
		allocate_mps(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, nsites, d, symm, qsite, dim_bonds, (const qnumber**)qbonds, &psi);
		for (int i = 0; i < nsites + 1; i++) {
			ct_free(qbonds[i]);
		}
		ct_free(qbonds);
		ct_free(dim_bonds);

		for (int i = 0; i < nsites; i++)
		{
			char varname[1024];
			sprintf(varname, "psi_start_a%i", i);
			if (read_hdf5_block_sparse_tensor_data(file, varname, &psi.a[i]) < 0) {
				return "reading MPS tensor entries from disk failed";
			}
		}
		if (!mps_is_consistent(&psi)) {
			return "internal MPS consistency check failed";
		}
	}

	// time step and parameters
	dcomplex dt;
	if (read_hdf5_attribute(file, "dt", hdf5_dcomplex_id, &dt) < 0) {
		return "reading time step from disk failed";
	}
	int num_steps;
	if (read_hdf5_attribute(file, "num_steps", H5T_NATIVE_INT, &num_steps) < 0) {
		return "reading number of time steps from disk failed";
	}
	int numiter_lanczos;
	if (read_hdf5_attribute(file, "numiter_lanczos", H5T_NATIVE_INT, &numiter_lanczos) < 0) {
		return "reading number of Lanczos iterations from disk failed";
	}

	// run TDVP
	if (tdvp_singlesite(&hamiltonian, &dt, num_steps, numiter_lanczos, &psi) < 0) {
		return "'tdvp_singlesite' failed internally";
	}

	if (!mps_is_consistent(&psi)) {
		return "internal MPS consistency check failed";
	}

	// compare with reference data

	// time-evolved reference state
	struct mps psi_ref;
	{
		ct_long* dim_bonds = ct_malloc((nsites + 1) * sizeof(ct_long));
		qnumber** qbonds   = ct_calloc(nsites + 1, sizeof(qnumber*));
		if (read_qbonds(file, "psi", nsites, dim_bonds, qbonds) < 0) {
			return "reading time-evolved reference MPS from disk failed";
		}
		allocate_mps(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, nsites, d, symm, qsite, dim_bonds, (const qnumber**)qbonds, &psi_ref);
		for (int i = 0; i < nsites + 1; i++) {
			ct_free(qbonds[i]);
		}
		ct_free(qbonds);
		ct_free(dim_bonds);

		for (int i = 0; i < nsites; i++)
		{
			char varname[1024];
			sprintf(varname, "psi_a%i", i);
			if (read_hdf5_block_sparse_tensor_data(file, varname, &psi_ref.a[i]) < 0) {
				return "reading MPS tensor entries from disk failed";
			}
		}
		if (!mps_is_consistent(&psi_ref)) {
			return "internal MPS consistency check failed";
		}
	}

	// normalized overlap with reference state must be 1 (including the complex phase)
	dcomplex overlap;
	mps_vdot(&psi, &psi_ref, &overlap);
	if (cabs(overlap / square(mps_norm(&psi_ref)) - 1) > 1e-12) {
		return "time-evolved state does not match reference";
	}

	delete_mps(&psi_ref);
	delete_mps(&psi);
	delete_mpo(&hamiltonian);
	ct_free(qsite);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Tclose(hdf5_dcomplex_id);
	H5Fclose(file);

	return 0;
}


char* test_tdvp_twosite()
{
	hid_t file = H5Fopen("../test/algorithm/data/test_tdvp_twosite.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_tdvp_twosite failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const hid_t hdf5_dcomplex_id = construct_hdf5_double_complex_dtype(false);

	// number of lattice sites
	const int nsites = 5;
	// local physical dimension
	const ct_long d = 4;

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	// physical quantum numbers
	qnumber* qsite = ct_malloc(d * sizeof(qnumber));
	if (read_hdf5_attribute(file, "qsite", H5T_NATIVE_INT, qsite) < 0) {
		return "reading physical quantum numbers from disk failed";
	}

	// MPO representation of Hamiltonian
	struct mpo hamiltonian;
	{
		ct_long* dim_bonds = ct_malloc((nsites + 1) * sizeof(ct_long));
		qnumber** qbonds   = ct_calloc(nsites + 1, sizeof(qnumber*));
		if (read_qbonds(file, "h", nsites, dim_bonds, qbonds) < 0) {
			return "reading virtual bond quantum numbers of Hamiltonian from disk failed";
		}
		allocate_mpo(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, nsites, d, symm, qsite, dim_bonds, (const qnumber**)qbonds, &hamiltonian);
		for (int i = 0; i < nsites + 1; i++) {
			ct_free(qbonds[i]);
		}
		ct_free(qbonds);
		ct_free(dim_bonds);

		for (int i = 0; i < nsites; i++)
		{
			char varname[1024];
			sprintf(varname, "h_a%i", i);
			if (read_hdf5_block_sparse_tensor_data(file, varname, &hamiltonian.a[i]) < 0) {
				return "reading MPO tensor entries from disk failed";
			}
		}
		if (!mpo_is_consistent(&hamiltonian)) {
			return "internal MPO consistency check failed";
		}
	}

	// initial state vector as MPS
	struct mps psi;
	{
		ct_long* dim_bonds = ct_malloc((nsites + 1) * sizeof(ct_long));
		qnumber** qbonds   = ct_calloc(nsites + 1, sizeof(qnumber*));
		if (read_qbonds(file, "psi_start", nsites, dim_bonds, qbonds) < 0) {
			return "reading initial MPS from disk failed";
		}
		allocate_mps(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, nsites, d, symm, qsite, dim_bonds, (const qnumber**)qbonds, &psi);
		for (int i = 0; i < nsites + 1; i++) {
			ct_free(qbonds[i]);
		}
		ct_free(qbonds);
		ct_free(dim_bonds);

		for (int i = 0; i < nsites; i++)
		{
			char varname[1024];
			sprintf(varname, "psi_start_a%i", i);
			if (read_hdf5_block_sparse_tensor_data(file, varname, &psi.a[i]) < 0) {
				return "reading MPS tensor entries from disk failed";
			}
		}
		if (!mps_is_consistent(&psi)) {
			return "internal MPS consistency check failed";
		}
	}

	// time step and parameters
	dcomplex dt;
	if (read_hdf5_attribute(file, "dt", hdf5_dcomplex_id, &dt) < 0) {
		return "reading time step from disk failed";
	}
	int num_steps;
	if (read_hdf5_attribute(file, "num_steps", H5T_NATIVE_INT, &num_steps) < 0) {
		return "reading number of time steps from disk failed";
	}
	struct tdvp_twosite_options options;
	tdvp_twosite_default_options(&options);
	if (read_hdf5_attribute(file, "numiter_lanczos", H5T_NATIVE_INT, &options.numiter_lanczos) < 0) {
		return "reading number of Lanczos iterations from disk failed";
	}
	if (read_hdf5_attribute(file, "tol_split", H5T_NATIVE_DOUBLE, &options.tol_split) < 0) {
		return "reading splitting tolerance from disk failed";
	}
	// no truncation based on bond dimension (as in the reference calculation)
	options.max_vdim = 1024;

	// run TDVP
	if (tdvp_twosite(&hamiltonian, &dt, num_steps, &options, &psi) < 0) {
		return "'tdvp_twosite' failed internally";
	}

	if (!mps_is_consistent(&psi)) {
		return "internal MPS consistency check failed";
	}

	// compare with reference data

	// time-evolved reference state
	struct mps psi_ref;
	{
		ct_long* dim_bonds = ct_malloc((nsites + 1) * sizeof(ct_long));
		qnumber** qbonds   = ct_calloc(nsites + 1, sizeof(qnumber*));
		if (read_qbonds(file, "psi", nsites, dim_bonds, qbonds) < 0) {
			return "reading time-evolved reference MPS from disk failed";
		}
		allocate_mps(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, nsites, d, symm, qsite, dim_bonds, (const qnumber**)qbonds, &psi_ref);
		for (int i = 0; i < nsites + 1; i++) {
			ct_free(qbonds[i]);
		}
		ct_free(qbonds);
		ct_free(dim_bonds);

		for (int i = 0; i < nsites; i++)
		{
			char varname[1024];
			sprintf(varname, "psi_a%i", i);
			if (read_hdf5_block_sparse_tensor_data(file, varname, &psi_ref.a[i]) < 0) {
				return "reading MPS tensor entries from disk failed";
			}
		}
		if (!mps_is_consistent(&psi_ref)) {
			return "internal MPS consistency check failed";
		}
	}

	// normalized overlap with reference state must be 1 (including the complex phase)
	dcomplex overlap;
	mps_vdot(&psi, &psi_ref, &overlap);
	if (cabs(overlap / square(mps_norm(&psi_ref)) - 1) > 1e-12) {
		return "time-evolved state does not match reference";
	}

	delete_mps(&psi_ref);
	delete_mps(&psi);
	delete_mpo(&hamiltonian);
	ct_free(qsite);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Tclose(hdf5_dcomplex_id);
	H5Fclose(file);

	return 0;
}
