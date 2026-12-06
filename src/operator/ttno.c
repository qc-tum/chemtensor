/// \file ttno.c
/// \brief Tree tensor network operator (TTNO) data structure and functions.

#include <math.h>
#include "ttno.h"
#include "abstract_graph.h"
#include "aligned_memory.h"
#include "logging.h"


//________________________________________________________________________________________________________________________
///
/// \brief Delete a tensor network operator assembly (free memory).
///
void delete_ttno_assembly(struct ttno_assembly* assembly)
{
	delete_ttno_graph(&assembly->graph);
	for (int i = 0; i < assembly->num_local_ops; i++) {
		delete_dense_tensor(&assembly->opmap[i]);
	}
	ct_free(assembly->opmap);
	ct_free(assembly->coeffmap);
	ct_free(assembly->qsite);

	assembly->opmap    = NULL;
	assembly->coeffmap = NULL;
	assembly->qsite    = NULL;
}


//________________________________________________________________________________________________________________________
///
/// \brief Type-cast the local operators and coefficients of the tensor network operator assembly.
///
void ttno_assembly_cast_dtype(struct ttno_assembly* assembly, const enum numeric_type target_dtype)
{
	if (target_dtype == assembly->dtype) {
		return;
	}

	// local operator map
	for (int i = 0; i < assembly->num_local_ops; i++)
	{
		struct dense_tensor new_op;
		dense_tensor_cast_dtype(&assembly->opmap[i], target_dtype, &new_op);
		delete_dense_tensor(&assembly->opmap[i]);
		assembly->opmap[i] = new_op;  // copy internal data pointers
	}

	// coefficient map
	void* new_coeffmap = ct_malloc(assembly->num_coeffs * sizeof_numeric_type(target_dtype));
	memcast_dtype(new_coeffmap, target_dtype, assembly->coeffmap, assembly->dtype, assembly->num_coeffs);
	ct_free(assembly->coeffmap);
	assembly->coeffmap = new_coeffmap;

	assembly->dtype = target_dtype;
}


//________________________________________________________________________________________________________________________
///
/// \brief Allocate memory for a tree tensor network operator. 'dim_bonds' and 'qbonds' are indexed by site index tuples (i, j) with i < j.
///
void allocate_ttno(CT_GPU_CTX_PARAM(ctx) const enum numeric_type dtype, const int nsites_physical, const struct abstract_graph* topology, const ct_long d, const enum abelian_symmetry symm, const qnumber* qsite, const ct_long* dim_bonds, const qnumber** qbonds, struct ttno* ttno)
{
	assert(nsites_physical >= 1);
	assert(nsites_physical <= topology->num_nodes);
	const int nsites = topology->num_nodes;
	ttno->nsites_physical  = nsites_physical;
	ttno->nsites_branching = nsites - nsites_physical;

	assert(d >= 1);
	ttno->d = d;
	ttno->symm = symm;
	ttno->qsite = ct_malloc(d * sizeof(qnumber));
	memcpy(ttno->qsite, qsite, d * sizeof(qnumber));

	// tree topology
	copy_abstract_graph(topology, &ttno->topology);

	// allocate tensors at each site
	ttno->a = ct_calloc(nsites, sizeof(struct block_sparse_tensor));
	for (int l = 0; l < nsites; l++)
	{
		const int offset_phys = 2;
		const int ndim = ttno->topology.num_neighbors[l] + offset_phys;

		ct_long* dim = ct_calloc(ndim, sizeof(ct_long));
		enum tensor_axis_direction* axis_dir = ct_calloc(ndim, sizeof(enum tensor_axis_direction));
		const qnumber** qnums = ct_calloc(ndim, sizeof(qnumber*));

		// virtual bonds
		for (int i = 0; i < ttno->topology.num_neighbors[l]; i++)
		{
			if (i > 0) {
				assert(ttno->topology.neighbor_map[l][i - 1] < ttno->topology.neighbor_map[l][i]);
			}
			int k = ttno->topology.neighbor_map[l][i];
			assert(k != l);
			if (k < l)
			{
				assert(dim_bonds[k*nsites + l] > 0);
				dim[i]      = dim_bonds[k*nsites + l];
				axis_dir[i] = TENSOR_AXIS_OUT;
				qnums[i]    = qbonds[k*nsites + l];  // copy the pointer
			}
			else  // l < k
			{
				assert(dim_bonds[l*nsites + k] > 0);
				dim[i + offset_phys]      = dim_bonds[l*nsites + k];
				axis_dir[i + offset_phys] = TENSOR_AXIS_IN;
				qnums[i + offset_phys]    = qbonds[l*nsites + k];  // copy the pointer
			}
		}
		// physical axes
		const qnumber qzero[1] = { 0 };
		{
			#ifndef NDEBUG
			bool site_info_set = false;
			#endif
			for (int i = 0; i < ndim; i++)
			{
				if (dim[i] == 0)
				{
					assert(dim[i + 1] == 0);
					// use dummy physical axes for branching tensors
					dim[i]       = (l < ttno->nsites_physical ? d : 1);
					dim[i + 1]   = dim[i];
					qnums[i]     = (l < ttno->nsites_physical ? qsite : qzero);
					qnums[i + 1] = qnums[i];
					axis_dir[i]     = TENSOR_AXIS_OUT;
					axis_dir[i + 1] = TENSOR_AXIS_IN;
					#ifndef NDEBUG
					site_info_set = true;
					#endif
					break;
				}
			}
			assert(site_info_set);
		}

		allocate_block_sparse_tensor(CT_GPU_CTX_ARG(ctx) dtype, ndim, dim, symm, axis_dir, qnums, &ttno->a[l]);

		ct_free(qnums);
		ct_free(axis_dir);
		ct_free(dim);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Add the 'nentries' entries of the local operator 'op_data' to the array 'al_data', starting at 'offset'
/// and advancing by 'stride' for each entry. Both arrays reside in host memory.
///
static void ttno_add_local_operator_entries(const enum numeric_type dtype, const ct_long nentries, const void* restrict op_data, const ct_long stride, ct_long offset, void* restrict al_data)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			float* al = al_data;
			const float* op = op_data;
			for (ct_long j = 0; j < nentries; j++, offset += stride)
			{
				al[offset] += op[j];
			}
			break;
		}
		case CT_DOUBLE_REAL:
		{
			double* al = al_data;
			const double* op = op_data;
			for (ct_long j = 0; j < nentries; j++, offset += stride)
			{
				al[offset] += op[j];
			}
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			scomplex* al = al_data;
			const scomplex* op = op_data;
			for (ct_long j = 0; j < nentries; j++, offset += stride)
			{
				al[offset] += op[j];
			}
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			dcomplex* al = al_data;
			const dcomplex* op = op_data;
			for (ct_long j = 0; j < nentries; j++, offset += stride)
			{
				al[offset] += op[j];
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


//________________________________________________________________________________________________________________________
///
/// \brief Construct a TTNO from a TTNO assembly.
///
void ttno_from_assembly(const struct ttno_assembly* assembly, struct ttno* ttno)
{
	assert(assembly->graph.nsites_physical  >= 1);
	assert(assembly->graph.nsites_branching >= 0);
	assert(assembly->d >= 1);
	const ct_long d = assembly->d;
	ttno->d = d;
	ttno->symm = assembly->symm;
	ttno->nsites_physical  = assembly->graph.nsites_physical;
	ttno->nsites_branching = assembly->graph.nsites_branching;

	assert(coefficient_map_is_valid(assembly->dtype, assembly->coeffmap));

	// overall number of sites
	const int nsites = assembly->graph.nsites_physical + assembly->graph.nsites_branching;

	// tree topology
	copy_abstract_graph(&assembly->graph.topology, &ttno->topology);

	ttno->qsite = ct_malloc(d * sizeof(qnumber));
	memcpy(ttno->qsite, assembly->qsite, d * sizeof(qnumber));

	ttno->a = ct_calloc(nsites, sizeof(struct block_sparse_tensor));

	const int offset_phys = 2;

	for (int l = 0; l < nsites; l++)
	{
		// accumulate entries in a dense tensor first
		const int ndim_a_loc = assembly->graph.topology.num_neighbors[l] + offset_phys;
		ct_long* dim_a_loc = ct_malloc(ndim_a_loc * sizeof(ct_long));
		for (int i = 0; i < ndim_a_loc; i++) {
			dim_a_loc[i] = (l < ttno->nsites_physical ? d : 1);
		}
		ct_long stride_trail = 1;
		// overwrite with actual virtual bond dimensions
		for (int i = 0; i < assembly->graph.topology.num_neighbors[l]; i++)
		{
			int k = assembly->graph.topology.neighbor_map[l][i];
			assert(k != l);
			if (i > 0) {
				assert(assembly->graph.topology.neighbor_map[l][i - 1] < k);
			}
			if (k < l) {
				dim_a_loc[i] = assembly->graph.num_verts[k*nsites + l];
			}
			else {
				dim_a_loc[i + offset_phys] = assembly->graph.num_verts[l*nsites + k];
				stride_trail *= dim_a_loc[i + offset_phys];
			}
		}
		struct dense_tensor a_loc;
		allocate_zero_dense_tensor(CT_GPU_CTX_ARG(assembly->opmap[0].ctx) assembly->dtype, ndim_a_loc, dim_a_loc, &a_loc);
		ct_free(dim_a_loc);
		#ifdef CT_ENABLE_GPU
		// accumulate entries in host memory and upload them once afterwards
		void* al_host = ct_calloc(dense_tensor_num_elements(&a_loc), sizeof_numeric_type(a_loc.dtype));
		void* op_host = ct_malloc(d * d * sizeof_numeric_type(a_loc.dtype));
		#endif

		for (int n = 0; n < assembly->graph.num_edges[l]; n++)
		{
			const struct ttno_graph_hyperedge* edge = &assembly->graph.edges[l][n];
			assert(edge->order == assembly->graph.topology.num_neighbors[l]);
			struct dense_tensor op;
			construct_local_operator(edge->opics, edge->nopics, assembly->opmap, assembly->coeffmap, &op);

			assert(op.ndim == 2);
			assert(op.dim[0] == op.dim[1]);
			assert(op.dim[0] == (l < assembly->graph.nsites_physical ? d : 1));
			assert(op.dtype == a_loc.dtype);

			// add entries of local operator 'op' to 'a_loc' (supporting multiple hyperedges between same nodes)
			ct_long* index_start = ct_calloc(a_loc.ndim, sizeof(ct_long));
			for (int i = 0; i < edge->order; i++) {
				int k = assembly->graph.topology.neighbor_map[l][i];
				assert(k != l);
				index_start[k < l ? i : i + offset_phys] = edge->vids[i];
				assert(0 <= edge->vids[i] && edge->vids[i] < a_loc.dim[k < l ? i : i + offset_phys]);
			}
			const ct_long offset = tensor_index_to_offset(a_loc.ndim, a_loc.dim, index_start);
			ct_free(index_start);
			#ifndef CT_ENABLE_GPU
			ttno_add_local_operator_entries(a_loc.dtype, op.dim[0]*op.dim[1], op.data, stride_trail, offset, a_loc.data);
			#else
			if (dense_tensor_copy_to_host(&op, op_host) < 0) {
				logerror("copying local operator to host memory in 'ttno_from_assembly' failed\n");
			}
			ttno_add_local_operator_entries(a_loc.dtype, op.dim[0]*op.dim[1], op_host, stride_trail, offset, al_host);
			#endif

			delete_dense_tensor(&op);
		}

		#ifdef CT_ENABLE_GPU
		if (dense_tensor_copy_from_host(al_host, &a_loc) < 0) {
			logerror("copying TTNO tensor entries to GPU memory in 'ttno_from_assembly' failed\n");
		}
		ct_free(op_host);
		ct_free(al_host);
		#endif

		// note: entries not adhering to the quantum number sparsity pattern are ignored
		qnumber** qnums = ct_calloc(assembly->graph.topology.num_neighbors[l] + offset_phys, sizeof(qnumber*));
		// virtual bond axis is oriented towards smaller site index
		enum tensor_axis_direction* axis_dir = ct_malloc((assembly->graph.topology.num_neighbors[l] + offset_phys) * sizeof(enum tensor_axis_direction));
		for (int i = 0; i < assembly->graph.topology.num_neighbors[l]; i++)
		{
			int k = assembly->graph.topology.neighbor_map[l][i];
			if (k < l) {
				const int iv = k*nsites + l;
				qnums[i] = ct_malloc(assembly->graph.num_verts[iv] * sizeof(qnumber));
				for (int n = 0; n < assembly->graph.num_verts[iv]; n++)
				{
					qnums[i][n] = assembly->graph.verts[iv][n].qnum;
				}
				axis_dir[i] = TENSOR_AXIS_OUT;
			}
			else {
				const int iv = l*nsites + k;
				qnums[i + offset_phys] = ct_malloc(assembly->graph.num_verts[iv] * sizeof(qnumber));
				for (int n = 0; n < assembly->graph.num_verts[iv]; n++)
				{
					qnums[i + offset_phys][n] = assembly->graph.verts[iv][n].qnum;
				}
				axis_dir[i + offset_phys] = TENSOR_AXIS_IN;
			}
		}
		// physical axes at current site
		qnumber qzero[1] = { 0 };
		{
			#ifndef NDEBUG
			bool site_info_set = false;
			#endif
			for (int i = 0; i < assembly->graph.topology.num_neighbors[l] + offset_phys; i++)
			{
				if (qnums[i] == NULL) {
					assert(qnums[i + 1] == NULL);
					qnums[i]     = (l < assembly->graph.nsites_physical ? assembly->qsite : qzero);
					qnums[i + 1] = qnums[i];
					axis_dir[i]     = TENSOR_AXIS_OUT;
					axis_dir[i + 1] = TENSOR_AXIS_IN;
					#ifndef NDEBUG
					site_info_set = true;
					#endif
					break;
				}
			}
			assert(site_info_set);
		}
		dense_to_block_sparse_tensor(&a_loc, assembly->symm, axis_dir, (const qnumber**)qnums, &ttno->a[l]);
		for (int i = 0; i < assembly->graph.topology.num_neighbors[l]; i++)
		{
			int k = assembly->graph.topology.neighbor_map[l][i];
			ct_free(qnums[k < l ? i : i + offset_phys]);
		}
		ct_free(qnums);
		ct_free(axis_dir);

		#ifndef NDEBUG
		if (!dense_block_sparse_tensor_allclose(&a_loc, &ttno->a[l], 0.)) {
			logprint("Warning: ignoring non-zero tensor entries due to the quantum number sparsity pattern in 'ttno_from_graph', site %i\n", l);
		}
		#endif

		delete_dense_tensor(&a_loc);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Convert an edge tuple index (i, j) to a linear virtual bond array index.
///
static inline int edge_to_bond_index(const int nsites, const int i, const int j)
{
	assert(i != j);
	return i < j ? (i*nsites + j) : (j*nsites + i);
}


//________________________________________________________________________________________________________________________
///
/// \brief Construct a tree tensor network operator with random normal tensor entries, given a maximum virtual bond dimension.
///
void construct_random_ttno(CT_GPU_CTX_PARAM(ctx) const enum numeric_type dtype, const int nsites_physical, const struct abstract_graph* topology, const ct_long d, const enum abelian_symmetry symm, const qnumber* qsite, const ct_long max_vdim, struct rng_state* rng_state, struct ttno* ttno)
{
	assert(nsites_physical >= 1);
	assert(nsites_physical <= topology->num_nodes);
	const int nsites = topology->num_nodes;
	assert(d >= 1);

	// select site with maximum number of neighbors as root
	int i_root = 0;
	for (int l = 1; l < topology->num_nodes; l++) {
		if (topology->num_neighbors[l] > topology->num_neighbors[i_root]) {
			i_root = l;
		}
	}
	struct graph_node_distance_tuple* sd = ct_malloc(nsites * sizeof(struct graph_node_distance_tuple));
	enumerate_graph_node_distance_tuples(topology, i_root, sd);
	assert(sd[0].i_node == i_root);

	// virtual bond dimensions and quantum numbers
	ct_long* dim_bonds = ct_calloc(nsites * nsites, sizeof(ct_long));
	qnumber** qbonds   = ct_calloc(nsites * nsites, sizeof(qnumber*));

	// iterate over sites by decreasing distance from root (omitting the root node itself)
	for (int l = nsites - 1; l > 0; l--)
	{
		assert(sd[l - 1].distance <= sd[l].distance);

		const int i_site   = sd[l].i_node;
		const int i_parent = sd[l].i_parent;

		// enumerate all combinations of bond quantum numbers to more distant nodes and local physical quantum numbers
		ct_long dim_full = (i_site < nsites_physical ? d*d : 1);
		qnumber* qnums_full = ct_calloc(dim_full, sizeof(qnumber));
		if (i_site < nsites_physical) {
			qnumber_outer_sum(symm, TENSOR_AXIS_OUT, qsite, d, TENSOR_AXIS_IN, qsite, d, qnums_full);
		}
		for (int n = 0; n < topology->num_neighbors[i_site]; n++)
		{
			const int k = topology->neighbor_map[i_site][n];
			if (k == i_parent) {
				continue;
			}

			const int ib = edge_to_bond_index(nsites, i_site, k);
			assert(dim_bonds[ib] > 0);
			assert(qbonds[ib] != NULL);
			qnumber* qnums_full_next = ct_malloc(dim_full * dim_bonds[ib] * sizeof(qnumber));
			// outer sum
			qnumber_outer_sum(symm, 1, qnums_full, dim_full, k < i_site ? TENSOR_AXIS_OUT : TENSOR_AXIS_IN, qbonds[ib], dim_bonds[ib], qnums_full_next);
			ct_free(qnums_full);
			qnums_full = qnums_full_next;
			dim_full *= dim_bonds[ib];
			if (dim_full > max_vdim)
			{
				// randomly select quantum numbers
				qnumber* qnums_select = ct_malloc(max_vdim * sizeof(qnumber));
				uint64_t* idx = ct_malloc(max_vdim * sizeof(uint64_t));
				rand_choice(dim_full, max_vdim, rng_state, idx);
				for (ct_long i = 0; i < max_vdim; i++) {
					qnums_select[i] = qnums_full[idx[i]];
				}
				ct_free(idx);
				ct_free(qnums_full);
				qnums_full = qnums_select;
				dim_full = max_vdim;
			}
		}

		// define virtual bond quantum numbers on bond connected to parent node
		const int ib = edge_to_bond_index(nsites, i_site, i_parent);
		assert(dim_bonds[ib] == 0);
		assert(qbonds[ib] == NULL);
		if (i_parent < i_site) {
			// tensor axis direction points outwards -> flip sign
			for (ct_long i = 0; i < dim_full; i++) {
				qnums_full[i] *= -1;
			}
		}
		qbonds[ib] = qnums_full;
		dim_bonds[ib] = dim_full;
	}

	ct_free(sd);

	allocate_ttno(CT_GPU_CTX_ARG(ctx) dtype, nsites_physical, topology, d, symm, qsite, dim_bonds, (const qnumber**)qbonds, ttno);

	for (int l = 0; l < nsites * nsites; l++) {
		if (qbonds[l] != NULL) {
			assert(dim_bonds[l] > 0);
			ct_free(qbonds[l]);
		}
		else {
			assert(dim_bonds[l] == 0);
		}
	}
	ct_free(qbonds);
	ct_free(dim_bonds);

	// fill TTNS tensor entries with pseudo-random numbers, scaled by 1 / sqrt("number of entries")
	for (int l = 0; l < nsites; l++)
	{
		// logical number of entries in TTNS tensor
		const ct_long nelem = integer_product(ttno->a[l].dim_logical, ttno->a[l].ndim);
		ct_numeric alpha;
		assert(ttno->a[l].dtype == dtype);
		numeric_from_double(1.0 / sqrt(nelem), dtype, alpha);
		block_sparse_tensor_fill_random_normal(alpha, numeric_zero(dtype), rng_state, &ttno->a[l]);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Delete a tree tensor network operator (free memory).
///
void delete_ttno(struct ttno* ttno)
{
	// overall number of sites
	const int nsites = ttno->nsites_physical + ttno->nsites_branching;

	for (int l = 0; l < nsites; l++)
	{
		delete_block_sparse_tensor(&ttno->a[l]);
	}
	ct_free(ttno->a);
	ttno->a = NULL;

	delete_abstract_graph(&ttno->topology);

	ttno->nsites_physical  = 0;
	ttno->nsites_branching = 0;

	ct_free(ttno->qsite);
	ttno->qsite = NULL;
	ttno->d = 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Fill the axis descriptions of a TTNO tensor; 'desc' must point to an array of the same length as the degree of the tensor at 'i_site'.
///
void ttno_tensor_get_axis_desc(const struct abstract_graph* topology, const int i_site, struct ttno_tensor_axis_desc* desc)
{
	assert(0 <= i_site && i_site < topology->num_nodes);

	const int offset_phys = 2;
	const int ndim = topology->num_neighbors[i_site] + offset_phys;

	// set to default type
	for (int i = 0; i < ndim; i++) {
		desc[i].type = TTNO_TENSOR_AXIS_PHYS_OUT;
	}

	// virtual bonds to neighbors
	for (int i = 0; i < topology->num_neighbors[i_site]; i++)
	{
		if (i > 0) {
			assert(topology->neighbor_map[i_site][i - 1] < topology->neighbor_map[i_site][i]);
		}
		int k = topology->neighbor_map[i_site][i];
		assert(k != i_site);
		desc[k < i_site ? i : i + offset_phys].type  = TTNO_TENSOR_AXIS_VIRTUAL;
		desc[k < i_site ? i : i + offset_phys].index = k;
	}
	// physical axes at current site
	{
		#ifndef NDEBUG
		bool site_info_set = false;
		#endif
		for (int i = 0; i < ndim - 1; i++)
		{
			if (desc[i].type == TTNO_TENSOR_AXIS_PHYS_OUT) {
				assert(desc[i + 1].type == TTNO_TENSOR_AXIS_PHYS_OUT);
				desc[i + 1].type = TTNO_TENSOR_AXIS_PHYS_IN;
				desc[i    ].index = i_site;
				desc[i + 1].index = i_site;
				#ifndef NDEBUG
				site_info_set = true;
				#endif
				break;
			}
		}
		assert(site_info_set);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Internal consistency check of the TTNO data structure.
///
bool ttno_is_consistent(const struct ttno* ttno)
{
	if (ttno->nsites_physical <= 0) {
		return false;
	}
	if (ttno->nsites_branching < 0) {
		return false;
	}
	// overall number of sites
	const int nsites = ttno->nsites_physical + ttno->nsites_branching;

	if (ttno->d <= 0) {
		return false;
	}

	// topology
	if (ttno->topology.num_nodes != nsites) {
		return false;
	}
	if (!abstract_graph_is_consistent(&ttno->topology)) {
		return false;
	}
	// verify tree topology
	if (!abstract_graph_is_connected_tree(&ttno->topology)) {
		return false;
	}

	// individual tensors must be internally consistent
	for (int l = 0; l < nsites; l++)
	{
		if (!block_sparse_tensor_is_consistent(&ttno->a[l])) {
			return false;
		}
	}

	struct ttno_tensor_axis_desc** axis_desc = ct_malloc(nsites * sizeof(struct ttno_tensor_axis_desc*));
	for (int l = 0; l < nsites; l++)
	{
		axis_desc[l] = ct_malloc(ttno->a[l].ndim * sizeof(struct ttno_tensor_axis_desc));
		ttno_tensor_get_axis_desc(&ttno->topology, l, axis_desc[l]);
	}

	const int offset_phys = 2;

	// symmetry descriptions must match
	for (int l = 0; l < nsites; l++)
	{
		if (ttno->symm != ttno->a[l].symm) {
			return false;
		}
	}

	for (int l = 0; l < nsites; l++)
	{
		if (ttno->a[l].ndim != ttno->topology.num_neighbors[l] + offset_phys) {
			return false;
		}

		const qnumber qzero[1] = { 0 };
		const ct_long  d_loc = (l < ttno->nsites_physical ? ttno->d : 1);
		const qnumber* q_loc = (l < ttno->nsites_physical ? ttno->qsite : qzero);

		// quantum numbers for physical legs of individual tensors must agree with 'q_loc'
		for (int i = 0; i < ttno->a[l].ndim; i++)
		{
			if (axis_desc[l][i].type == TTNO_TENSOR_AXIS_PHYS_OUT || axis_desc[l][i].type == TTNO_TENSOR_AXIS_PHYS_IN)
			{
				if (ttno->a[l].dim_logical[i] != d_loc) {
					return false;
				}
				if (!qnumber_all_equal(d_loc, ttno->a[l].axis_qnums_logical[i], q_loc)) {
					return false;
				}
				if (ttno->a[l].axis_dir[i] != (axis_desc[l][i].type == TTNO_TENSOR_AXIS_PHYS_OUT ? TENSOR_AXIS_OUT : TENSOR_AXIS_IN)) {
					return false;
				}
			}
		}

		// virtual bond quantum numbers and axis directions must match
		for (int n = 0; n < ttno->topology.num_neighbors[l]; n++)
		{
			const int k = ttno->topology.neighbor_map[l][n];
			assert(k != l);

			// find respective axis indices
			int i_ax_neigh_lk = -1;
			for (int i = 0; i < ttno->a[l].ndim; i++) {
				if (axis_desc[l][i].type == TTNO_TENSOR_AXIS_VIRTUAL && axis_desc[l][i].index == k) {
					i_ax_neigh_lk = i;
					break;
				}
			}
			if (i_ax_neigh_lk == -1) {
				return false;
			}
			int i_ax_neigh_kl = -1;
			for (int i = 0; i < ttno->a[k].ndim; i++) {
				if (axis_desc[k][i].type == TTNO_TENSOR_AXIS_VIRTUAL && axis_desc[k][i].index == l) {
					i_ax_neigh_kl = i;
					break;
				}
			}
			if (i_ax_neigh_kl == -1) {
				return false;
			}

			if (ttno->a[l].dim_logical[i_ax_neigh_lk] != ttno->a[k].dim_logical[i_ax_neigh_kl]) {
				return false;
			}
			if (!qnumber_all_equal(ttno->a[l].dim_logical[i_ax_neigh_lk],
					ttno->a[l].axis_qnums_logical[i_ax_neigh_lk],
					ttno->a[k].axis_qnums_logical[i_ax_neigh_kl])) {
				return false;
			}
			if (ttno->a[l].axis_dir[i_ax_neigh_lk] != (k < l ? TENSOR_AXIS_OUT : TENSOR_AXIS_IN)) {
				return false;
			}
			if (ttno->a[k].axis_dir[i_ax_neigh_kl] != (l < k ? TENSOR_AXIS_OUT : TENSOR_AXIS_IN)) {
				return false;
			}
		}
	}

	for (int l = 0; l < nsites; l++)
	{
		ct_free(axis_desc[l]);
	}
	ct_free(axis_desc);

	return true;
}


//________________________________________________________________________________________________________________________
///
/// \brief Type-cast the TTNO tensor entries.
///
void ttno_cast_dtype(struct ttno* ttno, const enum numeric_type target_dtype)
{
	// overall number of sites
	const int nsites = ttno->nsites_physical + ttno->nsites_branching;

	for (int l = 0; l < nsites; l++)
	{
		block_sparse_tensor_cast_dtype(&ttno->a[l], target_dtype);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Contracted subtree of a TTNO (auxiliary data structure used for contraction).
///
struct ttno_contracted_subtree
{
	struct block_sparse_tensor tensor;        //!< subtree tensor
	struct ttno_tensor_axis_desc* axis_desc;  //!< axis descriptions
};


//________________________________________________________________________________________________________________________
///
/// \brief In-place transpose (permute) tensor axes of a contracted subtree.
///
static void transpose_ttno_contracted_subtree(const int* perm, struct ttno_contracted_subtree* subtree)
{
	struct block_sparse_tensor t;
	block_sparse_tensor_transpose(perm, &subtree->tensor, &t);
	delete_block_sparse_tensor(&subtree->tensor);
	subtree->tensor = t;  // copy internal data pointers

	// update axis descriptions
	struct ttno_tensor_axis_desc* new_axis_desc = ct_malloc(subtree->tensor.ndim * sizeof(struct ttno_tensor_axis_desc));
	for (int i = 0; i < subtree->tensor.ndim; i++) {
		new_axis_desc[i] = subtree->axis_desc[perm[i]];
	}
	ct_free(subtree->axis_desc);
	subtree->axis_desc = new_axis_desc;
}


//________________________________________________________________________________________________________________________
///
/// \brief Delete a contracted subtree (free memory).
///
static void delete_ttno_contracted_subtree(struct ttno_contracted_subtree* subtree)
{
	delete_block_sparse_tensor(&subtree->tensor);
	ct_free(subtree->axis_desc);
}


//________________________________________________________________________________________________________________________
///
/// \brief Temporary data structure for sorting axis descriptions by site index and type.
///
struct ttno_indexed_tensor_axis_desc
{
	struct ttno_tensor_axis_desc axis_desc;
	int index;
};

//________________________________________________________________________________________________________________________
///
/// \brief Comparison function for sorting.
///
static int compare_ttno_indexed_tensor_axis_desc(const void* a, const void* b)
{
	const struct ttno_indexed_tensor_axis_desc* x = (const struct ttno_indexed_tensor_axis_desc*)a;
	const struct ttno_indexed_tensor_axis_desc* y = (const struct ttno_indexed_tensor_axis_desc*)b;

	if (x->axis_desc.index < y->axis_desc.index) {
		return -1;
	}
	if (x->axis_desc.index > y->axis_desc.index) {
		return 1;
	}
	// x->axis_desc.index == y->axis_desc.index

	if (x->axis_desc.type < y->axis_desc.type) {
		return -1;
	}
	if (x->axis_desc.type > y->axis_desc.type) {
		return 1;
	}
	// x->axis_desc.type == y->axis_desc.type

	return 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Recursively contract a subtree of a TTNO starting from 'i_site'.
///
static void ttno_contract_subtree(const struct ttno* ttno, const int i_site, const int i_parent, struct ttno_contracted_subtree* contracted)
{
	copy_block_sparse_tensor(&ttno->a[i_site], &contracted->tensor);
	contracted->axis_desc = ct_malloc(contracted->tensor.ndim * sizeof(struct ttno_tensor_axis_desc));
	ttno_tensor_get_axis_desc(&ttno->topology, i_site, contracted->axis_desc);

	// merge child subtrees into current subtree
	for (int i = 0; i < ttno->topology.num_neighbors[i_site]; i++)
	{
		const int k = ttno->topology.neighbor_map[i_site][i];

		if (k == i_parent) {
			continue;
		}

		// recursive function call
		struct ttno_contracted_subtree child;
		ttno_contract_subtree(ttno, k, i_site, &child);

		// find axis index of 'contracted' connecting to 'child'
		int i_ax_c = -1;
		for (int j = 0; j < contracted->tensor.ndim; j++)
		{
			if (contracted->axis_desc[j].type  == TTNO_TENSOR_AXIS_VIRTUAL &&
			    contracted->axis_desc[j].index == k) {
				i_ax_c = j;
				break;
			}
		}
		assert(i_ax_c != -1);

		// find axis index of 'child' connecting to 'contracted'
		int i_ax_p = -1;
		for (int j = 0; j < child.tensor.ndim; j++)
		{
			if (child.axis_desc[j].type  == TTNO_TENSOR_AXIS_VIRTUAL &&
			    child.axis_desc[j].index == i_site) {
				i_ax_p = j;
				break;
			}
		}
		assert(i_ax_p != -1);

		enum tensor_axis_range axrange_c;
		if (i_ax_p == 0) {
			axrange_c = TENSOR_AXIS_RANGE_LEADING;
		}
		else if (i_ax_p == child.tensor.ndim - 1) {
			axrange_c = TENSOR_AXIS_RANGE_TRAILING;
		}
		else {
			axrange_c = TENSOR_AXIS_RANGE_TRAILING;

			// transpose child tensor such that to-be contracted axis is the trailing axis
			int* perm = ct_malloc(child.tensor.ndim * sizeof(int));
			for (int j = 0; j < child.tensor.ndim - 1; j++)
			{
				perm[j] = (j < i_ax_p ? j : j + 1);
			}
			perm[child.tensor.ndim - 1] = i_ax_p;

			transpose_ttno_contracted_subtree(perm, &child);

			ct_free(perm);
		}

		// contract current tensor with child
		struct block_sparse_tensor t;
		block_sparse_tensor_multiply_axes(&contracted->tensor, i_ax_c, &child.tensor, axrange_c, 1, &t);

		// update axis descriptions
		struct ttno_tensor_axis_desc* new_axis_desc = ct_malloc(t.ndim * sizeof(struct ttno_tensor_axis_desc));
		memcpy( new_axis_desc, contracted->axis_desc, i_ax_c * sizeof(struct ttno_tensor_axis_desc));
		memcpy(&new_axis_desc[i_ax_c], &child.axis_desc[axrange_c == TENSOR_AXIS_RANGE_LEADING ? 1 : 0], (child.tensor.ndim - 1) * sizeof(struct ttno_tensor_axis_desc));
		memcpy(&new_axis_desc[i_ax_c + child.tensor.ndim - 1], &contracted->axis_desc[i_ax_c + 1], (contracted->tensor.ndim - i_ax_c - 1) * sizeof(struct ttno_tensor_axis_desc));

		delete_block_sparse_tensor(&contracted->tensor);
		contracted->tensor = t;  // copy internal data pointers
		ct_free(contracted->axis_desc);
		contracted->axis_desc = new_axis_desc;

		delete_ttno_contracted_subtree(&child);

		// sort new axes
		// determine corresponding permutation
		struct ttno_indexed_tensor_axis_desc* indexed_axis_desc = ct_malloc(contracted->tensor.ndim * sizeof(struct ttno_indexed_tensor_axis_desc));
		for (int j = 0; j < contracted->tensor.ndim; j++) {
			indexed_axis_desc[j].axis_desc = contracted->axis_desc[j];
			indexed_axis_desc[j].index = j;
		}
		qsort(indexed_axis_desc, contracted->tensor.ndim, sizeof(struct ttno_indexed_tensor_axis_desc), compare_ttno_indexed_tensor_axis_desc);
		int* perm = ct_malloc(contracted->tensor.ndim * sizeof(int));
		for (int j = 0; j < contracted->tensor.ndim; j++) {
			perm[j] = indexed_axis_desc[j].index;
		}
		ct_free(indexed_axis_desc);
		// skip permutation operations in case of an identity permutation
		if (!is_identity_permutation(perm, contracted->tensor.ndim)) {
			transpose_ttno_contracted_subtree(perm, contracted);
		}
		ct_free(perm);
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Merge all tensors of a TTNO to obtain the matrix representation on the full Hilbert space.
///
void ttno_to_matrix(const struct ttno* ttno, struct block_sparse_tensor* mat)
{
	assert(ttno->nsites_physical  >= 1);
	assert(ttno->nsites_branching >= 0);

	// overall number of sites
	const int nsites = ttno->nsites_physical + ttno->nsites_branching;

	// select site with maximum number of neighbors as root for contraction
	int i_root = 0;
	for (int l = 1; l < nsites; l++) {
		if (ttno->topology.num_neighbors[l] > ttno->topology.num_neighbors[i_root]) {
			i_root = l;
		}
	}

	// contract full tree
	// set parent index to -1 for root node
	struct ttno_contracted_subtree contracted;
	ttno_contract_subtree(ttno, i_root, -1, &contracted);
	assert(contracted.tensor.ndim == 2 * nsites);
	for (int l = 0; l < nsites; l++) {
		// sites must be ordered after subtree contraction
		assert(contracted.axis_desc[2*l    ].index == l && contracted.axis_desc[2*l    ].type == TTNO_TENSOR_AXIS_PHYS_OUT);
		assert(contracted.axis_desc[2*l + 1].index == l && contracted.axis_desc[2*l + 1].type == TTNO_TENSOR_AXIS_PHYS_IN);
	}
	ct_free(contracted.axis_desc);

	// iteratively merge physical axes
	int* perm = ct_malloc(contracted.tensor.ndim * sizeof(int));
	for (int i = 0; i < contracted.tensor.ndim; i++) {
		perm[i] = i;
	}
	if (contracted.tensor.ndim > 2) {
		perm[1] = 2;
		perm[2] = 1;
	}
	while (contracted.tensor.ndim > 2)
	{
		// group input and output axes together
		struct block_sparse_tensor t;
		block_sparse_tensor_transpose(perm, &contracted.tensor, &t);
		delete_block_sparse_tensor(&contracted.tensor);

		// flatten pairs of physical input and output axes
		struct block_sparse_tensor s;
		block_sparse_tensor_flatten_axes(&t, 0, TENSOR_AXIS_OUT, &s);
		delete_block_sparse_tensor(&t);
		block_sparse_tensor_flatten_axes(&s, 1, TENSOR_AXIS_IN, &contracted.tensor);
		delete_block_sparse_tensor(&s);
	}
	assert(contracted.tensor.ndim == 2);
	ct_free(perm);

	// copy internal data pointers
	*mat = contracted.tensor;
}
