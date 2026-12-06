/// \file gradient.c
/// \brief Gradient computation for operators.

#include <string.h>
#include <assert.h>
#include "gradient.h"
#include "chain_ops.h"
#include "aligned_memory.h"


//________________________________________________________________________________________________________________________
///
/// \brief Compute the value and gradient of `<chi | op | psi>` with respect to the internal MPO coefficients.
///
void operator_average_coefficient_gradient(const struct mpo_assembly* assembly, const struct mps* psi, const struct mps* chi, void* avr, void* dcoeff)
{
	assert(assembly->d == psi->d);
	assert(assembly->d == chi->d);
	assert(qnumber_all_equal(assembly->d, assembly->qsite, psi->qsite));
	assert(qnumber_all_equal(assembly->d, assembly->qsite, chi->qsite));

	assert(assembly->dtype == psi->a[0].dtype);
	assert(assembly->dtype == chi->a[0].dtype);

	const int nsites = assembly->graph.nsites;
	assert(chi->nsites == nsites);
	assert(psi->nsites == nsites);
	assert(nsites >= 1);

	// set gradients initially to zero
	memset(dcoeff, 0, assembly->num_coeffs * sizeof_numeric_type(assembly->dtype));

	// construct MPO corresponding to MPO graph
	struct mpo mpo;
	mpo_from_assembly(assembly, &mpo);

	// right operator blocks
	struct block_sparse_tensor* rblocks = ct_malloc(nsites * sizeof(struct block_sparse_tensor));
	compute_right_operator_blocks(psi, chi, &mpo, rblocks);
	struct block_sparse_tensor lblock;
	create_dummy_operator_block_left(&psi->a[0], &chi->a[0], &mpo.a[0], &lblock);

	// compute expectation value
	{
		struct block_sparse_tensor r;
		contraction_operator_step_right(&psi->a[0], &chi->a[0], &mpo.a[0], &rblocks[0], &r);

		// flatten left virtual bonds
		struct block_sparse_tensor t;
		block_sparse_tensor_flatten_axes(&r, 0, TENSOR_AXIS_OUT, &t);
		delete_block_sparse_tensor(&r);
		block_sparse_tensor_flatten_axes(&t, 0, TENSOR_AXIS_OUT, &r);
		delete_block_sparse_tensor(&t);

		// 'r' should now be a 1 x 1 tensor
		assert(r.ndim == 2);
		assert(r.dim_logical[0] == 1 && r.dim_logical[1] == 1);

		// 'r' is logically zero in case quantum numbers do not match
		if (r.nblocks == 0)
		{
			memset(avr, 0, sizeof_numeric_type(assembly->dtype));

			// clean up and fast return
			delete_block_sparse_tensor(&r);
			delete_block_sparse_tensor(&lblock);
			for (int l = 0; l < nsites; l++) {
				delete_block_sparse_tensor(&rblocks[l]);
			}
			ct_free(rblocks);
			delete_mpo(&mpo);
			return;
		}

		assert(r.nelem == 1);
		assert(r.nblocks == 1);
		assert(r.dtype == assembly->dtype);
		block_sparse_tensor_copy_to_host(&r, avr);

		delete_block_sparse_tensor(&r);
	}

	#ifdef CT_ENABLE_GPU
	// download the local operators to host memory once (they are small, and their entries are accessed individually)
	void** opmap_host = ct_malloc(assembly->num_local_ops * sizeof(void*));
	for (int i = 0; i < assembly->num_local_ops; i++)
	{
		opmap_host[i] = ct_malloc(dense_tensor_num_elements(&assembly->opmap[i]) * sizeof_numeric_type(assembly->opmap[i].dtype));
		dense_tensor_copy_to_host(&assembly->opmap[i], opmap_host[i]);
	}
	#endif

	for (int l = 0; l < nsites; l++)
	{
		struct block_sparse_tensor dw;
		compute_local_hamiltonian_environment(&psi->a[l], &chi->a[l], &lblock, &rblocks[l], &dw);
		assert(dw.ndim == 4);
		// physical dimensions
		assert(dw.dim_logical[1] == psi->d);
		assert(dw.dim_logical[2] == psi->d);
		assert(qnumber_all_equal(psi->d, dw.axis_qnums_logical[1], psi->qsite));
		assert(qnumber_all_equal(psi->d, dw.axis_qnums_logical[2], psi->qsite));
		for (int i = 0; i < 4; i++)
		{
			assert(dw.dim_logical[i] == mpo.a[l].dim_logical[i]);
			assert(qnumber_all_equal(dw.dim_logical[i], dw.axis_qnums_logical[i], mpo.a[l].axis_qnums_logical[i]));
			assert(dw.axis_dir[i] == -mpo.a[l].axis_dir[i]);
		}

		// entry accessor
		struct block_sparse_tensor_entry_accessor acc;
		create_block_sparse_tensor_entry_accessor(&dw, &acc);

		for (int i = 0; i < assembly->graph.num_edges[l]; i++)
		{
			const struct mpo_graph_edge* edge = &assembly->graph.edges[l][i];
			assert(assembly->graph.verts[l    ][edge->vids[0]].qnum == dw.axis_qnums_logical[0][edge->vids[0]]);
			assert(assembly->graph.verts[l + 1][edge->vids[1]].qnum == dw.axis_qnums_logical[3][edge->vids[1]]);

			for (int j = 0; j < edge->nopics; j++)
			{
				const int cid = edge->opics[j].cid;
				assert(cid < assembly->num_coeffs);

				const struct dense_tensor* op = &assembly->opmap[edge->opics[j].oid];
				assert(op->dtype == assembly->dtype);
				assert(op->ndim == 2);
				assert(op->dim[0] == psi->d);
				assert(op->dim[1] == psi->d);
				// entries of the local operator in host memory
				#ifndef CT_ENABLE_GPU
				const void* op_data = op->data;
				#else
				const void* op_data = opmap_host[edge->opics[j].oid];
				#endif

				// explicitly contract physical axes
				switch (assembly->dtype)
				{
					case CT_SINGLE_REAL:
					{
						float* dc = dcoeff;
						const float* opdata = op_data;
						for (ct_long x = 0; x < op->dim[0]; x++)
						{
							for (ct_long y = 0; y < op->dim[1]; y++)
							{
								if (opdata[x*op->dim[1] + y] == 0) {
									continue;
								}
								ct_long index_dw[4] = { edge->vids[0], x, y, edge->vids[1] };
								float* pentry = block_sparse_tensor_get_entry(&acc, index_dw);
								if (pentry != NULL) {
									// accumulate gradient
									dc[cid] += opdata[x*op->dim[1] + y] * (*pentry);
								}
							}
						}
						break;
					}
					case CT_DOUBLE_REAL:
					{
						double* dc = dcoeff;
						const double* opdata = op_data;
						for (ct_long x = 0; x < op->dim[0]; x++)
						{
							for (ct_long y = 0; y < op->dim[1]; y++)
							{
								if (opdata[x*op->dim[1] + y] == 0) {
									continue;
								}
								ct_long index_dw[4] = { edge->vids[0], x, y, edge->vids[1] };
								double* pentry = block_sparse_tensor_get_entry(&acc, index_dw);
								if (pentry != NULL) {
									// accumulate gradient
									dc[cid] += opdata[x*op->dim[1] + y] * (*pentry);
								}
							}
						}
						break;
					}
					case CT_SINGLE_COMPLEX:
					{
						scomplex* dc = dcoeff;
						const scomplex* opdata = op_data;
						for (ct_long x = 0; x < op->dim[0]; x++)
						{
							for (ct_long y = 0; y < op->dim[1]; y++)
							{
								if (opdata[x*op->dim[1] + y] == 0) {
									continue;
								}
								ct_long index_dw[4] = { edge->vids[0], x, y, edge->vids[1] };
								scomplex* pentry = block_sparse_tensor_get_entry(&acc, index_dw);
								if (pentry != NULL) {
									// accumulate gradient
									dc[cid] += opdata[x*op->dim[1] + y] * (*pentry);
								}
							}
						}
						break;
					}
					case CT_DOUBLE_COMPLEX:
					{
						dcomplex* dc = dcoeff;
						const dcomplex* opdata = op_data;
						for (ct_long x = 0; x < op->dim[0]; x++)
						{
							for (ct_long y = 0; y < op->dim[1]; y++)
							{
								if (opdata[x*op->dim[1] + y] == 0) {
									continue;
								}
								ct_long index_dw[4] = { edge->vids[0], x, y, edge->vids[1] };
								dcomplex* pentry = block_sparse_tensor_get_entry(&acc, index_dw);
								if (pentry != NULL) {
									// accumulate gradient
									dc[cid] += opdata[x*op->dim[1] + y] * (*pentry);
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
		}

		delete_block_sparse_tensor_entry_accessor(&acc);
		delete_block_sparse_tensor(&dw);
		delete_block_sparse_tensor(&rblocks[l]);

		// left block for next step
		struct block_sparse_tensor lblock_next;
		contraction_operator_step_left(&psi->a[l], &chi->a[l], &mpo.a[l], &lblock, &lblock_next);
		delete_block_sparse_tensor(&lblock);
		lblock = lblock_next;  // copy internal data pointers
	}

	#ifdef CT_ENABLE_GPU
	for (int i = 0; i < assembly->num_local_ops; i++) {
		ct_free(opmap_host[i]);
	}
	ct_free(opmap_host);
	#endif

	ct_free(rblocks);
	delete_block_sparse_tensor(&lblock);
	delete_mpo(&mpo);
}
