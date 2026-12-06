/// \file gpu_gemm_group.c
/// \brief Collection of matrix products for a grouped matrix multiplication on the GPU.

#include <stdint.h>
#include <string.h>
#include <assert.h>
#include "gpu_gemm_group.h"
#include "aligned_memory.h"


//________________________________________________________________________________________________________________________
///
/// \brief Initialize an empty group for the numeric data type 'dtype'.
///
void gpu_gemm_group_init(const enum numeric_type dtype, struct gpu_gemm_group* g)
{
	g->cap_out     = 16;
	g->cap_contrib = 16;
	g->out_info     = ct_malloc(5 * g->cap_out     * sizeof(ct_long));
	g->contrib_info = ct_malloc(3 * g->cap_contrib * sizeof(ct_long));
	g->num_out     = 0;
	g->num_contrib = 0;
	g->max_size = mojo_gpu_gemm_grouped_max_size(dtype);
	g->large_issued = false;
}


//________________________________________________________________________________________________________________________
///
/// \brief Delete a group (free memory).
///
void gpu_gemm_group_delete(struct gpu_gemm_group* g)
{
	ct_free(g->contrib_info);
	ct_free(g->out_info);
}


//________________________________________________________________________________________________________________________
///
/// \brief Grow an array of 'num' entries (each consisting of 'width' integers) to twice its capacity.
///
static ct_long* gpu_gemm_group_grow(ct_long* array, const ct_long num, const int width, ct_long* cap)
{
	(*cap) *= 2;
	ct_long* new_array = ct_malloc(width * (*cap) * sizeof(ct_long));
	memcpy(new_array, array, width * num * sizeof(ct_long));
	ct_free(array);
	return new_array;
}


//________________________________________________________________________________________________________________________
///
/// \brief Start a new output matrix of dimensions m x n at element offset 'offset'.
///
void gpu_gemm_group_add_output(struct gpu_gemm_group* g, const ct_long offset, const ct_long m, const ct_long n)
{
	if (g->num_out == g->cap_out) {
		g->out_info = gpu_gemm_group_grow(g->out_info, g->num_out, 5, &g->cap_out);
	}
	ct_long* info = &g->out_info[5 * g->num_out];
	info[0] = offset;
	info[1] = m;
	info[2] = n;
	info[3] = g->num_contrib;
	info[4] = 0;
	g->num_out++;
}


//________________________________________________________________________________________________________________________
///
/// \brief Add a contribution op(A) op(B) to the current output matrix, with 'a_offset' and 'b_offset' the element offsets of A and B.
///
void gpu_gemm_group_add_contribution(struct gpu_gemm_group* g, const ct_long a_offset, const ct_long b_offset, const ct_long k)
{
	assert(g->num_out > 0);
	if (g->num_contrib == g->cap_contrib) {
		g->contrib_info = gpu_gemm_group_grow(g->contrib_info, g->num_contrib, 3, &g->cap_contrib);
	}
	ct_long* info = &g->contrib_info[3 * g->num_contrib];
	info[0] = a_offset;
	info[1] = b_offset;
	info[2] = k;
	g->num_contrib++;
	g->out_info[5 * (g->num_out - 1) + 4]++;
}


//________________________________________________________________________________________________________________________
///
/// \brief Finish the current output matrix (removing it again if it has no contributions, such that its entries are not modified).
///
void gpu_gemm_group_finalize_output(struct gpu_gemm_group* g)
{
	assert(g->num_out > 0);
	if (g->out_info[5 * (g->num_out - 1) + 4] == 0) {
		g->num_out--;
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Execute the collected products C_p <- sum_q op(A_q) op(B_q) (+ C_p if large products have been performed separately),
/// with A, B and C referring to the contiguous data arrays 'a', 'b' and 'c'.
///
int gpu_gemm_group_execute(const struct gpu_gemm_group* g, mojo_gpu_context* ctx, const enum numeric_type dtype,
	const int trans_a, const int trans_b, const mojo_gpu_tensor* a, const mojo_gpu_tensor* b, mojo_gpu_tensor* c)
{
	if (g->num_out == 0) {
		return 0;
	}

	const void* alpha = numeric_one(dtype);
	// accumulate into the output blocks if large products have already been added to them
	const void* beta = (g->large_issued ? numeric_one(dtype) : numeric_zero(dtype));

	if (g->num_out == 1 && g->num_contrib == 1)
	{
		// single product: a regular matrix multiplication avoids the overhead of the grouped variant
		const size_t dtype_size = sizeof_numeric_type(dtype);
		const ct_long* oi = g->out_info;
		const ct_long* ci = g->contrib_info;
		return mojo_gpu_gemm(ctx, dtype, trans_a, trans_b, oi[1], oi[2], ci[2], alpha,
			(const mojo_gpu_tensor*)((const int8_t*)a + ci[0] * dtype_size),
			(const mojo_gpu_tensor*)((const int8_t*)b + ci[1] * dtype_size), beta,
			(mojo_gpu_tensor*)((int8_t*)c + oi[0] * dtype_size));
	}

	return mojo_gpu_gemm_grouped(ctx, dtype, trans_a, trans_b, g->num_out, g->out_info, g->num_contrib, g->contrib_info, alpha, a, b, beta, c);
}

