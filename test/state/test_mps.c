#include <math.h>
#include <complex.h>
#include "mps.h"
#include "aligned_memory.h"
#include "hdf5_util.h"
#include "hdf5_tensor_util.h"


#define ARRLEN(a) (sizeof(a) / sizeof(a[0]))


char* test_copy_mps()
{
	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// number of lattice sites
	const ct_long nsites = 7;
	// local physical dimension
	const ct_long d = 4;

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	const qnumber qsite[4] = { 0, 2, 0, -1 };

	struct rng_state rng_state;
	seed_rng_state(41, &rng_state);

	struct mps src;
	const ct_long max_vdim = 16;
	const qnumber qnum_sector = 1;
	construct_random_mps(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, nsites, d, symm, qsite, qnum_sector, max_vdim, &rng_state, &src);

	struct mps dst;
	copy_mps(&src, &dst);

	if (!mps_allclose(&src, &dst, 0)) {
		return "MPS tensor of copy does not match original MPS tensor";
	}

	delete_mps(&dst);
	delete_mps(&src);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	return 0;
}


char* test_mps_vdot()
{
	hid_t file = H5Fopen("../test/state/data/test_mps_vdot.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_mps_vdot failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const hid_t hdf5_dcomplex_id = construct_hdf5_double_complex_dtype(false);

	// number of lattice sites
	const int nsites = 4;
	// local physical dimension
	const ct_long d = 3;

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	// physical quantum numbers
	qnumber* qsite = ct_malloc(d * sizeof(qnumber));
	if (read_hdf5_attribute(file, "qsite", H5T_NATIVE_INT, qsite) < 0) {
		return "reading physical quantum numbers from disk failed";
	}

	// virtual bond quantum numbers for 'psi'
	const ct_long dim_bonds_psi[5] = { 1, 13, 17, 8, 1 };
	qnumber** qbonds_psi = ct_malloc((nsites + 1) * sizeof(qnumber*));
	for (int i = 0; i < nsites + 1; i++)
	{
		qbonds_psi[i] = ct_malloc(dim_bonds_psi[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qbond_psi_%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qbonds_psi[i]) < 0) {
			return "reading virtual bond quantum numbers from disk failed";
		}
	}

	// virtual bond quantum numbers for 'chi'
	const ct_long dim_bonds_chi[5] = { 1, 15, 20, 11, 1 };
	qnumber** qbonds_chi = ct_malloc((nsites + 1) * sizeof(qnumber*));
	for (int i = 0; i < nsites + 1; i++)
	{
		qbonds_chi[i] = ct_malloc(dim_bonds_chi[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qbond_chi_%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qbonds_chi[i]) < 0) {
			return "reading virtual bond quantum numbers from disk failed";
		}
	}

	struct mps psi;
	allocate_mps(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, nsites, d, symm, qsite, dim_bonds_psi, (const qnumber**)qbonds_psi, &psi);

	// read MPS tensors from disk
	for (int i = 0; i < nsites; i++)
	{
		char varname[1024];
		sprintf(varname, "psi_a%i", i);
		if (read_hdf5_block_sparse_tensor_data(file, varname, &psi.a[i]) < 0) {
			return "reading tensor entries from disk failed";
		}
	}

	if (!mps_is_consistent(&psi)) {
		return "internal MPS consistency check failed";
	}

	struct mps chi;
	allocate_mps(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, nsites, d, symm, qsite, dim_bonds_chi, (const qnumber**)qbonds_chi, &chi);

	// read MPS tensors from disk
	for (int i = 0; i < nsites; i++)
	{
		char varname[1024];
		sprintf(varname, "chi_a%i", i);
		if (read_hdf5_block_sparse_tensor_data(file, varname, &chi.a[i]) < 0) {
			return "reading tensor entries from disk failed";
		}
	}

	if (!mps_is_consistent(&chi)) {
		return "internal MPS consistency check failed";
	}

	// compute inner product
	dcomplex s;
	mps_vdot(&chi, &psi, &s);

	dcomplex s_ref;
	if (read_hdf5_dataset(file, "s", hdf5_dcomplex_id, &s_ref) < 0) {
		return "reading dot product reference value from disk failed";
	}

	// compare
	if (cabs(s - s_ref) / cabs(s_ref) > 1e-12) {
		return "inner product does not match reference value";
	}

	delete_mps(&chi);
	delete_mps(&psi);
	for (int i = 0; i < nsites + 1; i++)
	{
		ct_free(qbonds_chi[i]);
		ct_free(qbonds_psi[i]);
	}
	ct_free(qbonds_chi);
	ct_free(qbonds_psi);
	ct_free(qsite);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Tclose(hdf5_dcomplex_id);
	H5Fclose(file);

	return 0;
}


char* test_mps_add()
{
	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	const ct_long d = 3;
	const int nsites_list[] = { 1, 3, 5, 8, 12 };

	struct rng_state rng_state;
	seed_rng_state(42, &rng_state);

	for (int i = 0; i < (int)ARRLEN(nsites_list); i++)
	{
		const int nsites = nsites_list[i];

		for (int isymm = 0; isymm < NUM_ABELIAN_SYMMETRIES; isymm++)
		{
			qnumber qsite[3] = { 0 };
			qnumber qnum_sector = 0;
			if (isymm == ABELIAN_SYMMETRY_NONE)
			{
				// entries are already zero
			}
			else if (isymm == ABELIAN_SYMMETRY_U1)
			{
				qsite[0] =  1;
				qsite[1] =  0;
				qsite[2] = -2;
				qnum_sector = (i % 4);
			}
			else if (isymm == ABELIAN_SYMMETRY_Z2)
			{
				qsite[0] = 1;
				qsite[1] = 0;
				qsite[2] = 1;
				qnum_sector = (i + 1) % 2;
			}
			else if (isymm == ABELIAN_SYMMETRY_U1_U1)
			{
				qsite[0] = encode_quantum_number_pair( 0, -2);
				qsite[1] = encode_quantum_number_pair( 1,  1);
				qsite[2] = encode_quantum_number_pair(-1,  1);
				qnum_sector = encode_quantum_number_pair(-1,  1);
			}
			else
			{
				// unknown symmetry
				assert(false);
			}

			struct mps chi, psi;
			const ct_long max_vdim = 16;
			construct_random_mps(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, nsites, d, isymm, qsite, qnum_sector, max_vdim, &rng_state, &chi);
			construct_random_mps(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, nsites, d, isymm, qsite, qnum_sector, max_vdim, &rng_state, &psi);

			// perform logical addition
			struct mps res;
			mps_add(&chi, &psi, &res);

			struct block_sparse_tensor chi_vec, psi_vec, res_vec;
			mps_to_statevector(&chi, &chi_vec);
			mps_to_statevector(&psi, &psi_vec);
			mps_to_statevector(&res, &res_vec);

			struct dense_tensor chi_vec_dns, psi_vec_dns, res_vec_dns;
			block_sparse_to_dense_tensor(&chi_vec, &chi_vec_dns);
			block_sparse_to_dense_tensor(&psi_vec, &psi_vec_dns);
			block_sparse_to_dense_tensor(&res_vec, &res_vec_dns);

			dense_tensor_scalar_multiply_add(numeric_one(chi_vec.dtype), &psi_vec_dns, &chi_vec_dns);

			// compare dense tensors
			if (!dense_tensor_allclose(&res_vec_dns, &chi_vec_dns, 1e-13)) {
				return "logical addition of two MPS does not match reference";
			}

			// free memory
			delete_dense_tensor(&res_vec_dns);
			delete_dense_tensor(&psi_vec_dns);
			delete_dense_tensor(&chi_vec_dns);

			delete_block_sparse_tensor(&res_vec);
			delete_block_sparse_tensor(&psi_vec);
			delete_block_sparse_tensor(&chi_vec);
			
			delete_mps(&res);
			delete_mps(&psi);
			delete_mps(&chi);
		}
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	return 0;
}


char* test_mps_orthonormalize_qr()
{
	hid_t file = H5Fopen("../test/state/data/test_mps_orthonormalize_qr.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_mps_orthonormalize_qr failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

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

	// virtual bond quantum numbers
	const ct_long dim_bonds[7] = { 1, 4, 11, 9, 7, 3, 1 };
	qnumber** qbonds = ct_malloc((nsites + 1) * sizeof(qnumber*));
	for (int i = 0; i < nsites + 1; i++)
	{
		qbonds[i] = ct_malloc(dim_bonds[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qbond%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qbonds[i]) < 0) {
			return "reading virtual bond quantum numbers from disk failed";
		}
	}

	for (int m = 0; m < 2; m++)
	{
		struct mps mps;
		allocate_mps(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, nsites, d, symm, qsite, dim_bonds, (const qnumber**)qbonds, &mps);

		// read MPS tensors from disk
		for (int i = 0; i < nsites; i++)
		{
			char varname[1024];
			sprintf(varname, "a%i", i);
			if (read_hdf5_block_sparse_tensor_data(file, varname, &mps.a[i]) < 0) {
				return "reading tensor entries from disk failed";
			}
		}

		if (!mps_is_consistent(&mps)) {
			return "internal MPS consistency check failed";
		}

		for (int i = 0; i < nsites + 1; i++) {
			if (mps_bond_dim(&mps, i) != dim_bonds[i]) {
				return "MPS virtual bond dimension does not match reference";
			}
		}

		// convert original MPS to state vector
		struct block_sparse_tensor vec_ref;
		mps_to_statevector(&mps, &vec_ref);

		double norm = mps_orthonormalize_qr(&mps, m == 0 ? MPS_ORTHONORMAL_LEFT : MPS_ORTHONORMAL_RIGHT);

		if (!mps_is_consistent(&mps)) {
			return "internal MPS consistency check failed";
		}

		// convert normalized MPS to state vector
		struct block_sparse_tensor vec;
		mps_to_statevector(&mps, &vec);

		// must be normalized
		if (fabs(block_sparse_tensor_norm2(&vec) - 1) > 1e-6) {
			return "vector representation of MPS after orthonormalization does not have norm 1";
		}

		// scaled vector representation must agree with original vector
		float normf = (float)norm;
		rscale_block_sparse_tensor(&normf, &vec);
		if (!block_sparse_tensor_allclose(&vec, &vec_ref, norm * 1e-6)) {
			return "vector representation of MPS after orthonormalization does not match reference";
		}

		if (m == 0)
		{
			for (int i = 0; i < nsites; i++)
			{
				// mps.a[i] must be an isometry
				struct block_sparse_tensor a_mat;
				block_sparse_tensor_flatten_axes(&mps.a[i], 0, TENSOR_AXIS_OUT, &a_mat);
				if (!block_sparse_tensor_is_isometry(&a_mat, 5e-6, false)) {
					return "MPS tensor is not isometric";
				}
				delete_block_sparse_tensor(&a_mat);
			}
		}
		else
		{
			for (int i = 0; i < nsites; i++)
			{
				// mps.a[i] must be an isometry
				struct block_sparse_tensor a_mat;
				block_sparse_tensor_flatten_axes(&mps.a[i], 1, TENSOR_AXIS_IN, &a_mat);
				if (!block_sparse_tensor_is_isometry(&a_mat, 5e-6, true)) {
					return "MPS tensor is not isometric";
				}
				delete_block_sparse_tensor(&a_mat);
			}
		}

		delete_block_sparse_tensor(&vec_ref);
		delete_block_sparse_tensor(&vec);
		delete_mps(&mps);
	}

	for (int i = 0; i < nsites + 1; i++)
	{
		ct_free(qbonds[i]);
	}
	ct_free(qbonds);
	ct_free(qsite);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_mps_compress()
{
	hid_t file = H5Fopen("../test/state/data/test_mps_compress.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_mps_compress failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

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

	// virtual bond quantum numbers
	const ct_long dim_bonds[7] = { 1, 23, 75, 102, 83, 30, 1 };
	qnumber** qbonds = ct_malloc((nsites + 1) * sizeof(qnumber*));
	for (int i = 0; i < nsites + 1; i++)
	{
		qbonds[i] = ct_malloc(dim_bonds[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qbond%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qbonds[i]) < 0) {
			return "reading virtual bond quantum numbers from disk failed";
		}
	}

	const ct_long max_vdim = 1024;

	for (int j = 0; j < 2; j++)  // determines compression tolerance
	{
		for (int m = 0; m < 2; m++)
		{
			struct mps mps;
			allocate_mps(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, nsites, d, symm, qsite, dim_bonds, (const qnumber**)qbonds, &mps);

			// read MPS tensors from disk
			for (int i = 0; i < nsites; i++)
			{
				char varname[1024];
				sprintf(varname, "a%i", i);
				if (read_hdf5_block_sparse_tensor_data(file, varname, &mps.a[i]) < 0) {
					return "reading tensor entries from disk failed";
				}
			}

			if (!mps_is_consistent(&mps)) {
				return "internal MPS consistency check failed";
			}

			for (int i = 0; i < nsites + 1; i++) {
				if (mps_bond_dim(&mps, i) != dim_bonds[i]) {
					return "MPS virtual bond dimension does not match reference";
				}
			}

			// convert original MPS to state vector
			struct block_sparse_tensor vec_ref;
			mps_to_statevector(&mps, &vec_ref);

			// perform compression
			const double tol_compress = (j == 0 ? 0. : 1e-4);
			double norm;
			double scale;
			struct trunc_info* info = ct_calloc(nsites, sizeof(struct trunc_info));
			if (mps_compress(tol_compress, max_vdim, m == 0 ? MPS_ORTHONORMAL_LEFT : MPS_ORTHONORMAL_RIGHT, &mps, &norm, &scale, info) < 0) {
				return "'mps_compress' failed internally";
			}

			if (!mps_is_consistent(&mps)) {
				return "internal MPS consistency check failed";
			}

			if (fabs(scale - 1.) > (tol_compress == 0. ? 1e-6 : 1e-4)) {
				return "scaling factor due to truncated SVD in MPS compression not close to 1";
			}

			// must be normalized after compression
			if (fabs(mps_norm(&mps) - 1.) > 1e-6) {
				return "MPS is not normalized after compression";
			}

			if (m == 0)
			{
				for (int i = 0; i < nsites; i++)
				{
					// mps.a[i] must be an isometry
					struct block_sparse_tensor a_mat;
					block_sparse_tensor_flatten_axes(&mps.a[i], 0, TENSOR_AXIS_OUT, &a_mat);
					if (!block_sparse_tensor_is_isometry(&a_mat, 5e-6, false)) {
						return "MPS tensor is not isometric";
					}
					delete_block_sparse_tensor(&a_mat);
				}
			}
			else
			{
				for (int i = 0; i < nsites; i++)
				{
					// mps.a[i] must be an isometry
					struct block_sparse_tensor a_mat;
					block_sparse_tensor_flatten_axes(&mps.a[i], 1, TENSOR_AXIS_IN, &a_mat);
					if (!block_sparse_tensor_is_isometry(&a_mat, 5e-6, true)) {
						return "MPS tensor is not isometric";
					}
					delete_block_sparse_tensor(&a_mat);
				}
			}

			// convert compressed MPS to state vector
			struct block_sparse_tensor vec;
			mps_to_statevector(&mps, &vec);

			// compare with original state vector
			float normf = (float)norm;
			rscale_block_sparse_tensor(&normf, &vec);
			if (!block_sparse_tensor_allclose(&vec, &vec_ref, tol_compress == 0. ? 1e-6 : 0.05)) {
				return "vector representation of MPS after compression is not close to original state vector";
			}

			ct_free(info);
			delete_block_sparse_tensor(&vec_ref);
			delete_block_sparse_tensor(&vec);
			delete_mps(&mps);
		}
	}

	for (int i = 0; i < nsites + 1; i++)
	{
		ct_free(qbonds[i]);
	}
	ct_free(qbonds);
	ct_free(qsite);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_mps_split_tensor_svd()
{
	hid_t file = H5Fopen("../test/state/data/test_mps_split_tensor_svd.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_mps_split_tensor_svd failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// local physical dimensions
	const ct_long d[2] = { 4, 5 };
	// virtual bond dimensions
	const ct_long dim_bonds[2] = { 13, 17 };
	const ct_long max_vdim = 100;

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	// physical quantum numbers
	qnumber* qsite[2];
	for (int i = 0; i < 2; i++)
	{
		qsite[i] = ct_malloc(d[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qsite%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qsite[i]) < 0) {
			return "reading physical quantum numbers from disk failed";
		}
	}
	// flattened quantum numbers
	qnumber* qsite_flat = ct_malloc(d[0] * d[1] * sizeof(qnumber));
	for (ct_long i = 0; i < d[0]; i++)
	{
		for (ct_long j = 0; j < d[1]; j++)
		{
			qsite_flat[i*d[1] + j] = qsite[0][i] + qsite[1][j];
		}
	}

	// outer virtual bond quantum numbers
	qnumber* qbonds[2];
	for (int i = 0; i < 2; i++)
	{
		qbonds[i] = ct_malloc(dim_bonds[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qbonds%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qbonds[i]) < 0) {
			return "reading virtual bond quantum numbers from disk failed";
		}
	}

	const ct_long dim[3] = { dim_bonds[0], d[0]*d[1], dim_bonds[1] };

	// read dense tensor from disk
	struct dense_tensor a_pair_dns;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_REAL, 3, dim, &a_pair_dns);
	if (read_hdf5_dense_tensor_data(file, "a_pair", &a_pair_dns) < 0) {
		return "reading tensor entries from disk failed";
	}

	const enum tensor_axis_direction axis_dir[3] = { TENSOR_AXIS_OUT, TENSOR_AXIS_OUT, TENSOR_AXIS_IN };
	const qnumber* qnums[3] = { qbonds[0], qsite_flat, qbonds[1] };

	// convert dense to block-sparse tensor
	struct block_sparse_tensor a_pair;
	dense_to_block_sparse_tensor(&a_pair_dns, symm, axis_dir, qnums, &a_pair);

	delete_dense_tensor(&a_pair_dns);

	double tol;
	if (read_hdf5_attribute(file, "tol", H5T_NATIVE_DOUBLE, &tol) < 0) {
		return "reading tolerance from disk failed";
	}

	struct dense_tensor a_mrg_ref;
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_REAL, 3, dim, &a_mrg_ref);
	if (read_hdf5_dense_tensor_data(file, "a_mrg", &a_mrg_ref) < 0) {
		return "reading tensor entries from disk failed";
	}

	// without or with truncation
	for (int i = 0; i < 2; i++)
	{
		// singular value distribution mode
		for (int j = 0; j < 2; j++)
		{
			const enum singular_value_distr svd_distr = (j == 0 ? SVD_DISTR_LEFT : SVD_DISTR_RIGHT);

			struct trunc_info info;
			struct block_sparse_tensor a0, a1;
			if (mps_split_tensor_svd(&a_pair, d, (const qnumber**)qsite, i == 0 ? 0. : tol, max_vdim, false, svd_distr, &a0, &a1, &info) < 0) {
				return "'mps_split_tensor_svd' failed internally";
			}

			struct block_sparse_tensor a_mrg;
			mps_merge_tensor_pair(&a0, &a1, &a_mrg);

			if (i == 0)
			{
				// merged tensor must agree with the original tensor
				if (!block_sparse_tensor_allclose(&a_mrg, &a_pair, 1e-13)) {
					return "merged MPS tensor after splitting does not match original pair tensor";
				}
			}
			else
			{
				// compare
				if (!dense_block_sparse_tensor_allclose(&a_mrg_ref, &a_mrg, 1e-13)) {
					return "merged tensor after splitting does not match reference";
				}
			}

			delete_block_sparse_tensor(&a_mrg);
			delete_block_sparse_tensor(&a1);
			delete_block_sparse_tensor(&a0);
		}
	}

	delete_dense_tensor(&a_mrg_ref);
	delete_block_sparse_tensor(&a_pair);
	for (int i = 0; i < 2; i++)
	{
		ct_free(qbonds[i]);
		ct_free(qsite[i]);
	}
	ct_free(qsite_flat);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_mps_to_statevector()
{
	hid_t file = H5Fopen("../test/state/data/test_mps_to_statevector.hdf5", H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file < 0) {
		return "'H5Fopen' in test_mps_to_statevector failed";
	}

	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	// number of lattice sites
	const int nsites = 5;
	// local physical dimension
	const ct_long d = 3;

	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;

	// physical quantum numbers
	qnumber* qsite = ct_malloc(d * sizeof(qnumber));
	if (read_hdf5_attribute(file, "qsite", H5T_NATIVE_INT, qsite) < 0) {
		return "reading physical quantum numbers from disk failed";
	}

	// virtual bond quantum numbers
	const ct_long dim_bonds[6] = { 1, 7, 10, 11, 5, 1 };
	qnumber** qbonds = ct_malloc((nsites + 1) * sizeof(qnumber*));
	for (int i = 0; i < nsites + 1; i++)
	{
		qbonds[i] = ct_malloc(dim_bonds[i] * sizeof(qnumber));
		char varname[1024];
		sprintf(varname, "qbond%i", i);
		if (read_hdf5_attribute(file, varname, H5T_NATIVE_INT, qbonds[i]) < 0) {
			return "reading virtual bond quantum numbers from disk failed";
		}
	}

	struct mps mps;
	allocate_mps(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, nsites, d, symm, qsite, dim_bonds, (const qnumber**)qbonds, &mps);

	// read MPS tensors from disk
	for (int i = 0; i < nsites; i++)
	{
		char varname[1024];
		sprintf(varname, "a%i", i);
		if (read_hdf5_block_sparse_tensor_data(file, varname, &mps.a[i]) < 0) {
			return "reading tensor entries from disk failed";
		}
	}

	if (!mps_is_consistent(&mps)) {
		return "internal MPS consistency check failed";
	}

	for (int i = 0; i < nsites + 1; i++) {
		if (mps_bond_dim(&mps, i) != dim_bonds[i]) {
			return "MPS virtual bond dimension does not match reference";
		}
	}

	// convert to state vector
	struct block_sparse_tensor vec;
	mps_to_statevector(&mps, &vec);

	// read reference state vector from disk
	struct dense_tensor vec_ref;
	const ct_long dim_vec_ref[3] = { 1, ipow(d, nsites), 1 };  // include dummy virtual bond dimensions
	allocate_dense_tensor(CT_GPU_CTX_ARG(ctx) CT_DOUBLE_COMPLEX, 3, dim_vec_ref, &vec_ref);
	if (read_hdf5_dense_tensor_data(file, "vec", &vec_ref) < 0) {
		return "reading state vector entries from disk failed";
	}

	// compare
	if (!dense_block_sparse_tensor_allclose(&vec_ref, &vec, 1e-13)) {
		return "state vector obtained from MPS does not match reference";
	}

	delete_dense_tensor(&vec_ref);
	delete_block_sparse_tensor(&vec);
	delete_mps(&mps);
	for (int i = 0; i < nsites + 1; i++)
	{
		ct_free(qbonds[i]);
	}
	ct_free(qbonds);
	ct_free(qsite);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	H5Fclose(file);

	return 0;
}


char* test_save_mps()
{
	#ifdef CT_ENABLE_GPU
	mojo_gpu_context* ctx = mojo_gpu_create_context();
	if (ctx == NULL) {
		return "creating GPU context failed";
	}
	#endif

	 // number of lattice sites
	const ct_long nsites = 7;
	// local physical dimension
	const ct_long d = 4;
	// symmetry
	const enum abelian_symmetry symm = ABELIAN_SYMMETRY_U1;
	// local quantum numbers at each physical site
	const qnumber qsite[4] = { 0, 2, 0, -1 };

	struct rng_state rng_state;
	seed_rng_state(43, &rng_state);

	struct mps mps;
	const ct_long max_vdim = 14;
	const qnumber qnum_sector = 1;
	construct_random_mps(CT_GPU_CTX_ARG(ctx) CT_SINGLE_COMPLEX, nsites, d, symm, qsite, qnum_sector, max_vdim, &rng_state, &mps);
	if (mps_norm(&mps) == 0) {
		return "requiring a non-zero MPS";
	}

	const char* filename = "../test/state/data/test_save_mps.hdf5";

	if (save_mps(filename, &mps) < 0) {
		return "storing MPS in an HDF5 file failed";
	}

	struct mps loaded;
	if (load_mps(CT_GPU_CTX_ARG(ctx) filename, &loaded) < 0) {
		return "loading MPS from an HDF5 file failed";
	}

	if (!mps_allclose(&mps, &loaded, 0)) {
		return "MPS loaded from a file does not agree with original MPS stored in this file";
	}

	delete_mps(&mps);
	delete_mps(&loaded);

	#ifdef CT_ENABLE_GPU
	mojo_gpu_destroy_context(ctx);
	#endif

	return 0;
}
