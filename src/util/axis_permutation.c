/// \file axis_permutation.c
/// \brief Utility functions for (tensor axis) permutations.

#include "axis_permutation.h"
#include "aligned_memory.h"


//________________________________________________________________________________________________________________________
///
/// \brief "Squeeze" dimensions by removing dimensions equal to one.
///
void squeeze_dimensions(const struct dimension_permutation* restrict dp, struct dimension_permutation* restrict dp_eff)
{
	assert(dp->ndim >= 1);

	// map from original to effective axis
	int* axis_map = ct_malloc(dp->ndim * sizeof(int));
	dp_eff->ndim = 0;
	for (int i = 0; i < dp->ndim; i++)
	{
		assert(dp->dim[i] >= 1);
		if (dp->dim[i] == 1) {
			axis_map[i] = -1;
		}
		else {
			axis_map[i] = dp_eff->ndim;
			dp_eff->ndim++;
		}
	}
	if (dp_eff->ndim == 0) {
		// special case: all dimensions are 1
		ct_free(axis_map);
		return;
	}

	// effective dimensions
	dp_eff->dim = ct_malloc(dp_eff->ndim * sizeof(ct_long));
	for (int i = 0; i < dp->ndim; i++) {
		if (dp->dim[i] != 1) {
			dp_eff->dim[axis_map[i]] = dp->dim[i];
		}
	}

	// effective permutation
	dp_eff->perm = ct_malloc(dp_eff->ndim * sizeof(int));
	int c = 0;
	for (int i = 0; i < dp->ndim; i++) {
		if (dp->dim[dp->perm[i]] != 1) {
			dp_eff->perm[c] = axis_map[dp->perm[i]];
			c++;
		}
	}
	assert(c == dp_eff->ndim);

	ct_free(axis_map);
}


//________________________________________________________________________________________________________________________
///
/// \brief Fuse axes which remain neighbors after a permutation.
///
void fuse_permutation_axes(const struct dimension_permutation* restrict dp, struct dimension_permutation* restrict dp_eff)
{
	assert(dp->ndim >= 1);

	// whether to fuse with previous axis
	int* fuse_map = ct_calloc(dp->ndim, sizeof(int));
	for (int i = 1; i < dp->ndim; i++) {
		if (dp->perm[i] == dp->perm[i - 1] + 1) {
			fuse_map[dp->perm[i]] = true;
		}
	}

	// map from original to effective axis
	int* axis_map = ct_malloc(dp->ndim * sizeof(int));
	dp_eff->ndim = 0;
	for (int i = 0; i < dp->ndim; i++) {
		if (fuse_map[i]) {
			axis_map[i] = axis_map[i - 1];
		}
		else {
			axis_map[i] = dp_eff->ndim;
			dp_eff->ndim++;
		}
	}
	assert(dp_eff->ndim >= 1);

	// effective dimensions
	dp_eff->dim = ct_malloc(dp_eff->ndim * sizeof(ct_long));
	for (int i = 0; i < dp_eff->ndim; i++) {
		dp_eff->dim[i] = 1;
	}
	for (int i = 0; i < dp->ndim; i++) {
		assert(dp->dim[i] >= 1);
		dp_eff->dim[axis_map[i]] *= dp->dim[i];
	}

	// effective permutation
	dp_eff->perm = ct_malloc(dp_eff->ndim * sizeof(int));
	int c = 0;
	for (int i = 0; i < dp->ndim; i++) {
		if (!fuse_map[dp->perm[i]]) {
			dp_eff->perm[c] = axis_map[dp->perm[i]];
			c++;
		}
	}
	assert(c == dp_eff->ndim);

	ct_free(fuse_map);
	ct_free(axis_map);
}
