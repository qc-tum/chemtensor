/// \file gpu_gemm_group.h
/// \brief Collection of matrix products for a grouped matrix multiplication on the GPU.

#pragma once

#include <stdbool.h>
#include "numeric.h"
#include "gpu_linalg.h"


//________________________________________________________________________________________________________________________
///
/// \brief Temporary data structure collecting the dense block products of a block-sparse tensor contraction,
/// for executing them as a single grouped matrix multiplication on the GPU.
///
/// Matrices are described by their element offsets within the contiguous data arrays of the block-sparse tensors.
/// Products exceeding the size returned by 'mojo_gpu_gemm_grouped_max_size' are not collected, but performed
/// immediately by the caller (accumulating into the output block), as recorded by 'large_issued'.
///
struct gpu_gemm_group
{
	ct_long* out_info;      //!< for each output matrix: offset, m, n, index of first contribution, number of contributions
	ct_long* contrib_info;  //!< for each contribution: offset of A, offset of B, k
	ct_long num_out;        //!< number of output matrices
	ct_long num_contrib;    //!< number of contributions
	ct_long cap_out;        //!< capacity of 'out_info' (in units of output matrices)
	ct_long cap_contrib;    //!< capacity of 'contrib_info' (in units of contributions)
	ct_long max_size;       //!< maximum size m n k of a product included in the group
	bool large_issued;      //!< whether a large product has been performed separately (accumulating into an output block)
};


void gpu_gemm_group_init(const enum numeric_type dtype, struct gpu_gemm_group* g);

void gpu_gemm_group_delete(struct gpu_gemm_group* g);

void gpu_gemm_group_add_output(struct gpu_gemm_group* g, const ct_long offset, const ct_long m, const ct_long n);

void gpu_gemm_group_add_contribution(struct gpu_gemm_group* g, const ct_long a_offset, const ct_long b_offset, const ct_long k);

void gpu_gemm_group_finalize_output(struct gpu_gemm_group* g);

int gpu_gemm_group_execute(const struct gpu_gemm_group* g, mojo_gpu_context* ctx, const enum numeric_type dtype,
	const int trans_a, const int trans_b, const mojo_gpu_tensor* a, const mojo_gpu_tensor* b, mojo_gpu_tensor* c);
