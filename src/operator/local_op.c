/// \file local_op.c
/// \brief (Site-)local operators.

#include "local_op.h"
#include "aligned_memory.h"
#include "logging.h"


//________________________________________________________________________________________________________________________
///
/// \brief Test whether a coefficient map is valid, i.e., contains 0 and 1 as first two entries
///
bool coefficient_map_is_valid(const enum numeric_type dtype, const void* coeffmap)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			const float* cmap = coeffmap;
			return (cmap[0] == 0) && (cmap[1] == 1);
		}
		case CT_DOUBLE_REAL:
		{
			const double* cmap = coeffmap;
			return (cmap[0] == 0) && (cmap[1] == 1);
		}
		case CT_SINGLE_COMPLEX:
		{
			const scomplex* cmap = coeffmap;
			return (cmap[0] == 0) && (cmap[1] == 1);
		}
		case CT_DOUBLE_COMPLEX:
		{
			const dcomplex* cmap = coeffmap;
			return (cmap[0] == 0) && (cmap[1] == 1);
		}
		default:
		{
			// unknown data type
			assert(false);
			return false;
		}
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Create a host memory view of the entries of the local operator map 'opmap'.
///
/// Without GPU support, the pointers refer to the operator entries directly; with GPU support, the entries of all
/// operators are downloaded once into a contiguous host array.
///
void create_local_op_map_host(const struct dense_tensor* opmap, const int num_local_ops, struct local_op_map_host* map)
{
	assert(num_local_ops >= 1);

	map->opmap = opmap;
	map->num_local_ops = num_local_ops;
	map->data = ct_malloc(num_local_ops * sizeof(void*));

	#ifndef CT_ENABLE_GPU

	for (int k = 0; k < num_local_ops; k++) {
		map->data[k] = opmap[k].data;
	}

	#else

	const size_t dtype_size = sizeof_numeric_type(opmap[0].dtype);
	ct_long nelem_total = 0;
	for (int k = 0; k < num_local_ops; k++) {
		assert(opmap[k].dtype == opmap[0].dtype);
		nelem_total += dense_tensor_num_elements(&opmap[k]);
	}
	map->buffer = ct_malloc(nelem_total * dtype_size);
	// casting to int8_t* to ensure that pointer arithmetic is performed in terms of bytes
	int8_t* ptr = map->buffer;
	for (int k = 0; k < num_local_ops; k++)
	{
		if (dense_tensor_copy_to_host(&opmap[k], ptr) < 0) {
			logerror("copying local operator %i to host memory failed\n", k);
		}
		map->data[k] = ptr;
		ptr += dense_tensor_num_elements(&opmap[k]) * dtype_size;
	}

	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Delete a host memory view of a local operator map (free memory).
///
void delete_local_op_map_host(struct local_op_map_host* map)
{
	#ifdef CT_ENABLE_GPU
	ct_free(map->buffer);
	map->buffer = NULL;
	#endif
	ct_free(map->data);
	map->data = NULL;
	map->opmap = NULL;
	map->num_local_ops = 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Construct the local operator as dense matrix in host memory, analogous to 'construct_local_operator'.
///
/// The entries are written to 'op_data' (host memory, sufficiently large for a matrix of the size of the operators in 'opmap_host'),
/// and the dimension of the (square) operator matrix is returned, which is 1 for a dummy identity operator (OID_NOP).
///
ct_long construct_local_operator_host(const struct local_op_ref* opics, const int nopics, const struct local_op_map_host* opmap_host, const void* coeffmap, void* op_data)
{
	assert(nopics > 0);

	const enum numeric_type dtype = opmap_host->opmap[0].dtype;

	if (opics[0].oid == OID_NOP)
	{
		// dummy identity operator scaled by the summed weight factors
		switch (dtype)
		{
			case CT_SINGLE_REAL:
			{
				const float* cmap = coeffmap;
				float weight = 0;
				for (int i = 0; i < nopics; i++) {
					// operators must be consistent
					assert(opics[i].oid == OID_NOP);
					weight += cmap[opics[i].cid];
				}
				*((float*)op_data) = weight;
				break;
			}
			case CT_DOUBLE_REAL:
			{
				const double* cmap = coeffmap;
				double weight = 0;
				for (int i = 0; i < nopics; i++) {
					// operators must be consistent
					assert(opics[i].oid == OID_NOP);
					weight += cmap[opics[i].cid];
				}
				*((double*)op_data) = weight;
				break;
			}
			case CT_SINGLE_COMPLEX:
			{
				const scomplex* cmap = coeffmap;
				scomplex weight = 0;
				for (int i = 0; i < nopics; i++) {
					// operators must be consistent
					assert(opics[i].oid == OID_NOP);
					weight += cmap[opics[i].cid];
				}
				*((scomplex*)op_data) = weight;
				break;
			}
			case CT_DOUBLE_COMPLEX:
			{
				const dcomplex* cmap = coeffmap;
				dcomplex weight = 0;
				for (int i = 0; i < nopics; i++) {
					// operators must be consistent
					assert(opics[i].oid == OID_NOP);
					weight += cmap[opics[i].cid];
				}
				*((dcomplex*)op_data) = weight;
				break;
			}
			default:
			{
				// unknown data type
				assert(false);
			}
		}

		return 1;
	}

	const struct dense_tensor* op0 = &opmap_host->opmap[opics[0].oid];
	assert(op0->ndim == 2 && op0->dim[0] == op0->dim[1]);
	const ct_long d = op0->dim[0];
	const ct_long nelem = d * d;

	// weighted sum of the local operators, in the same order as in 'construct_local_operator'
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			const float* cmap = coeffmap;
			float* op = op_data;
			for (int i = 0; i < nopics; i++)
			{
				assert(0 <= opics[i].oid && opics[i].oid < opmap_host->num_local_ops);
				assert(dense_tensor_num_elements(&opmap_host->opmap[opics[i].oid]) == nelem);
				const float* a = opmap_host->data[opics[i].oid];
				const float c = cmap[opics[i].cid];
				for (ct_long j = 0; j < nelem; j++) {
					op[j] = (i == 0 ? c * a[j] : op[j] + c * a[j]);
				}
			}
			break;
		}
		case CT_DOUBLE_REAL:
		{
			const double* cmap = coeffmap;
			double* op = op_data;
			for (int i = 0; i < nopics; i++)
			{
				assert(0 <= opics[i].oid && opics[i].oid < opmap_host->num_local_ops);
				assert(dense_tensor_num_elements(&opmap_host->opmap[opics[i].oid]) == nelem);
				const double* a = opmap_host->data[opics[i].oid];
				const double c = cmap[opics[i].cid];
				for (ct_long j = 0; j < nelem; j++) {
					op[j] = (i == 0 ? c * a[j] : op[j] + c * a[j]);
				}
			}
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			const scomplex* cmap = coeffmap;
			scomplex* op = op_data;
			for (int i = 0; i < nopics; i++)
			{
				assert(0 <= opics[i].oid && opics[i].oid < opmap_host->num_local_ops);
				assert(dense_tensor_num_elements(&opmap_host->opmap[opics[i].oid]) == nelem);
				const scomplex* a = opmap_host->data[opics[i].oid];
				const scomplex c = cmap[opics[i].cid];
				for (ct_long j = 0; j < nelem; j++) {
					op[j] = (i == 0 ? c * a[j] : op[j] + c * a[j]);
				}
			}
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			const dcomplex* cmap = coeffmap;
			dcomplex* op = op_data;
			for (int i = 0; i < nopics; i++)
			{
				assert(0 <= opics[i].oid && opics[i].oid < opmap_host->num_local_ops);
				assert(dense_tensor_num_elements(&opmap_host->opmap[opics[i].oid]) == nelem);
				const dcomplex* a = opmap_host->data[opics[i].oid];
				const dcomplex c = cmap[opics[i].cid];
				for (ct_long j = 0; j < nelem; j++) {
					op[j] = (i == 0 ? c * a[j] : op[j] + c * a[j]);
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

	return d;
}


//________________________________________________________________________________________________________________________
///
/// \brief Construct the local operator as dense matrix (allocated in GPU memory if GPU support is enabled),
/// using the host memory view 'opmap_host' of the local operator map. The dummy identity operator (OID_NOP) results in a 1 x 1 matrix.
///
void construct_local_operator(const struct local_op_ref* opics, const int nopics, const struct local_op_map_host* opmap_host, const void* coeffmap, struct dense_tensor* op)
{
	assert(nopics > 0);

	const ct_long d = (opics[0].oid == OID_NOP ? 1 : opmap_host->opmap[opics[0].oid].dim[0]);
	const ct_long dim[2] = { d, d };
	allocate_dense_tensor(CT_GPU_CTX_ARG(opmap_host->opmap[0].ctx) opmap_host->opmap[0].dtype, 2, dim, op);

	#ifndef CT_ENABLE_GPU

	const ct_long d_op = construct_local_operator_host(opics, nopics, opmap_host, coeffmap, op->data);

	#else

	void* op_host = ct_malloc(d * d * sizeof_numeric_type(op->dtype));
	const ct_long d_op = construct_local_operator_host(opics, nopics, opmap_host, coeffmap, op_host);
	if (dense_tensor_copy_from_host(op_host, op) < 0) {
		logerror("copying local operator to GPU memory in 'construct_local_operator' failed\n");
	}
	ct_free(op_host);

	#endif

	// suppress unused variable warning
	#ifdef NDEBUG
	(void)d_op;
	#endif
	assert(d_op == d);
}
