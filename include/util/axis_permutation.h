/// \file axis_permutation.h
/// \brief Utility functions for (tensor axis) permutations.

#pragma once

#include "util.h"


//________________________________________________________________________________________________________________________
///
/// \brief Temporary data structure storing tensor dimensions and a permutation of them.
///
struct dimension_permutation
{
	ct_long* dim;  //!< dimensions
	int* perm;     //!< permutation
	int ndim;      //!< number of dimensions (degree)
};


void squeeze_dimensions(const struct dimension_permutation* dp, struct dimension_permutation* dp_eff);

void fuse_permutation_axes(const struct dimension_permutation* dp, struct dimension_permutation* dp_eff);
