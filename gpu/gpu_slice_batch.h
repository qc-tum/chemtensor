/// \file gpu_slice_batch.h
/// \brief Collection of slicing operations for a batched execution on the GPU.

#pragma once

#include <stdbool.h>
#include "numeric.h"
#include "gpu_linalg.h"


//________________________________________________________________________________________________________________________
///
/// \brief Temporary data structure collecting the slicing operations on the dense blocks of a block-sparse tensor,
/// for executing them as a single batched operation on the GPU.
///
/// Each item slices a source of dimensions ld x n x td at an element offset within a common source array along its middle axis,
/// writing a destination of dimensions ld x nind x td at an element offset within a common destination array
/// (or the reverse for a scatter operation). The indices of all items are stored in a single array.
///
struct gpu_slice_batch
{
	ct_long* item_info;  //!< for each item: offset in source, offset in destination, ld, n, td, nind, start of indices (or -1 for the identity map), start of scaling indices (or -1)
	ct_long* ind;        //!< indices of all items
	ct_long num_items;   //!< number of items
	ct_long num_ind;     //!< number of indices
	ct_long cap_items;   //!< capacity of 'item_info' (in units of items)
	ct_long cap_ind;     //!< capacity of 'ind'
};


void gpu_slice_batch_init(struct gpu_slice_batch* b);

void gpu_slice_batch_delete(struct gpu_slice_batch* b);

void gpu_slice_batch_add(struct gpu_slice_batch* b, const ct_long t_offset, const ct_long r_offset,
	const ct_long ld, const ct_long n, const ct_long td, const ct_long nind, const ct_long* ind, const ct_long* sind);

int gpu_slice_batch_execute(const struct gpu_slice_batch* b, mojo_gpu_context* ctx, const enum numeric_type dtype, const bool scatter,
	const mojo_gpu_tensor* t, mojo_gpu_tensor* r);

int gpu_slice_batch_execute_scale(const struct gpu_slice_batch* b, mojo_gpu_context* ctx, const enum numeric_type dtype, const enum numeric_type sdtype,
	const ct_long ns, const mojo_gpu_tensor* s, const mojo_gpu_tensor* t, mojo_gpu_tensor* r);
