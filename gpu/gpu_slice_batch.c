/// \file gpu_slice_batch.c
/// \brief Collection of slicing operations for a batched execution on the GPU.

#include <string.h>
#include <assert.h>
#include "gpu_slice_batch.h"
#include "aligned_memory.h"


// number of entries per item in 'item_info'
#define GPU_SLICE_BATCH_ITEM_WIDTH 8


//________________________________________________________________________________________________________________________
///
/// \brief Initialize an empty batch.
///
void gpu_slice_batch_init(struct gpu_slice_batch* b)
{
	b->cap_items = 16;
	b->cap_ind   = 64;
	b->item_info = ct_malloc(GPU_SLICE_BATCH_ITEM_WIDTH * b->cap_items * sizeof(ct_long));
	b->ind       = ct_malloc(b->cap_ind * sizeof(ct_long));
	b->num_items = 0;
	b->num_ind   = 0;
}


//________________________________________________________________________________________________________________________
///
/// \brief Delete a batch (free memory).
///
void gpu_slice_batch_delete(struct gpu_slice_batch* b)
{
	ct_free(b->ind);
	ct_free(b->item_info);
}


//________________________________________________________________________________________________________________________
///
/// \brief Ensure that 'array' (consisting of 'num' entries of 'width' integers each) can hold at least 'required' entries, doubling its capacity as needed.
///
static ct_long* gpu_slice_batch_reserve(ct_long* array, const ct_long num, const int width, const ct_long required, ct_long* cap)
{
	if (required <= *cap) {
		return array;
	}
	while (*cap < required) {
		(*cap) *= 2;
	}
	ct_long* new_array = ct_malloc(width * (*cap) * sizeof(ct_long));
	memcpy(new_array, array, width * num * sizeof(ct_long));
	ct_free(array);
	return new_array;
}


//________________________________________________________________________________________________________________________
///
/// \brief Add a slicing operation: source of dimensions ld x n x td at element offset 't_offset', destination of dimensions ld x nind x td
/// at element offset 'r_offset' (reversed for a scatter operation), with indices 'ind' (array of length 'nind', or NULL for the identity map)
/// and optional scaling indices 'sind' (array of length 'nind', or NULL).
///
void gpu_slice_batch_add(struct gpu_slice_batch* b, const ct_long t_offset, const ct_long r_offset,
	const ct_long ld, const ct_long n, const ct_long td, const ct_long nind, const ct_long* ind, const ct_long* sind)
{
	assert(t_offset >= 0 && r_offset >= 0);
	assert(ld >= 1 && n >= 1 && td >= 1 && nind >= 0);

	b->item_info = gpu_slice_batch_reserve(b->item_info, b->num_items, GPU_SLICE_BATCH_ITEM_WIDTH, b->num_items + 1, &b->cap_items);
	const ct_long num_new_ind = (ind != NULL ? nind : 0) + (sind != NULL ? nind : 0);
	b->ind = gpu_slice_batch_reserve(b->ind, b->num_ind, 1, b->num_ind + num_new_ind, &b->cap_ind);

	ct_long* info = &b->item_info[GPU_SLICE_BATCH_ITEM_WIDTH * b->num_items];
	info[0] = t_offset;
	info[1] = r_offset;
	info[2] = ld;
	info[3] = n;
	info[4] = td;
	info[5] = nind;
	info[6] = -1;
	info[7] = -1;
	if (ind != NULL) {
		info[6] = b->num_ind;
		memcpy(&b->ind[b->num_ind], ind, nind * sizeof(ct_long));
		b->num_ind += nind;
	}
	if (sind != NULL) {
		info[7] = b->num_ind;
		memcpy(&b->ind[b->num_ind], sind, nind * sizeof(ct_long));
		b->num_ind += nind;
	}
	b->num_items++;
}


//________________________________________________________________________________________________________________________
///
/// \brief Execute the collected slicing operations (gather, or scatter if 'scatter' is true), with source and destination
/// referring to the contiguous data arrays 't' and 'r'. The scaling indices are ignored.
///
int gpu_slice_batch_execute(const struct gpu_slice_batch* b, mojo_gpu_context* ctx, const enum numeric_type dtype, const bool scatter,
	const mojo_gpu_tensor* t, mojo_gpu_tensor* r)
{
	if (b->num_items == 0) {
		return 0;
	}

	// the GPU function expects 7 entries per item (without the start of the scaling indices)
	ct_long* info7 = ct_malloc(7 * b->num_items * sizeof(ct_long));
	for (ct_long q = 0; q < b->num_items; q++) {
		memcpy(&info7[7 * q], &b->item_info[GPU_SLICE_BATCH_ITEM_WIDTH * q], 7 * sizeof(ct_long));
	}
	const int ret = mojo_gpu_slice_batched(ctx, dtype, scatter ? 1 : 0, b->num_items, info7, b->num_ind, b->ind, t, r);
	ct_free(info7);

	return ret;
}


//________________________________________________________________________________________________________________________
///
/// \brief Execute the collected slicing operations with scaling, r[j, k, c] = s[sind[k]] t[j, ind[k], c],
/// with 's' a vector of length 'ns' of numeric data type 'sdtype' (either 'dtype' or the corresponding real type).
///
int gpu_slice_batch_execute_scale(const struct gpu_slice_batch* b, mojo_gpu_context* ctx, const enum numeric_type dtype, const enum numeric_type sdtype,
	const ct_long ns, const mojo_gpu_tensor* s, const mojo_gpu_tensor* t, mojo_gpu_tensor* r)
{
	if (b->num_items == 0) {
		return 0;
	}

	return mojo_gpu_slice_scale_batched(ctx, dtype, sdtype, b->num_items, b->item_info, b->num_ind, b->ind, ns, s, t, r);
}
