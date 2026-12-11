/// \file gpu_linalg.h
/// \brief C interface of the Mojo GPU linear algebra library (vector operations, reductions, index manipulations of tensors and matrix multiplication; implemented in gpu_linalg.mojo).
///
/// The GPU device context and tensors in GPU memory are represented by opaque handles,
/// which stay alive until explicitly destroyed or freed. Tensor handles are raw device pointers
/// with a single generic type for all numeric data types. Memory operations (allocation, deallocation,
/// upload, download) work on raw bytes, while the numerical operations receive the numeric data type
/// ('enum numeric_type' from 'numeric.h') as argument and interpret the memory accordingly.
/// Tensor data is transferred between host and GPU only by explicit upload/download calls,
/// such that intermediate results can remain in GPU memory. Matrices are stored in row-major order,
/// and complex numbers as interleaved (real, imaginary) pairs, as for C99 complex arrays.
///
/// Functions returning 'int' return 0 on success and -1 on failure;
/// functions returning a handle return NULL on failure.

#pragma once

#include "util.h"


/// \brief Opaque handle of a GPU device context.
typedef struct mojo_gpu_context mojo_gpu_context;

/// \brief Opaque handle of a tensor in GPU memory, for any numeric data type
/// (the raw device pointer; the size is not stored and must be passed in each call).
typedef struct mojo_gpu_tensor mojo_gpu_tensor;


//________________________________________________________________________________________________________________________
//
// device context
//

/// \brief Create a GPU device context, to be reused for all subsequent GPU calls.
mojo_gpu_context* mojo_gpu_create_context(void);

/// \brief Destroy a GPU device context (passing NULL is allowed). Free all tensors first.
void mojo_gpu_destroy_context(mojo_gpu_context* ctx);

/// \brief Wait until all enqueued GPU operations (e.g., matrix multiplications) have completed.
int mojo_gpu_synchronize(mojo_gpu_context* ctx);


//________________________________________________________________________________________________________________________
//
// memory operations (sizes in bytes)
//

/// \brief Allocate (uninitialized) GPU memory of 'num_bytes' bytes.
mojo_gpu_tensor* mojo_gpu_tensor_malloc(mojo_gpu_context* ctx, ct_long num_bytes);

/// \brief Allocate GPU memory of 'num_bytes' bytes, initialized with zeros (representing zero entries for all numeric data types).
mojo_gpu_tensor* mojo_gpu_tensor_calloc(mojo_gpu_context* ctx, ct_long num_bytes);

/// \brief Free the GPU memory of a tensor (passing NULL is allowed);
/// 'num_bytes' must agree with the number of bytes used for allocation.
void mojo_gpu_tensor_free(mojo_gpu_context* ctx, mojo_gpu_tensor* t, ct_long num_bytes);

/// \brief Copy 'num_bytes' bytes from host memory to the GPU tensor; returns after the copy has completed.
int mojo_gpu_tensor_upload(mojo_gpu_context* ctx, mojo_gpu_tensor* t, ct_long num_bytes, const void* data);

/// \brief Copy 'num_bytes' bytes of the GPU tensor to host memory; waits for all preceding GPU operations to complete.
int mojo_gpu_tensor_download(mojo_gpu_context* ctx, const mojo_gpu_tensor* t, ct_long num_bytes, void* data);

/// \brief Enqueue a copy of 'num_bytes' bytes from the GPU tensor 'src' to the GPU tensor 'dst' (asynchronous, as 'memcpy'; the memory regions must not overlap).
int mojo_gpu_tensor_memcpy(mojo_gpu_context* ctx, mojo_gpu_tensor* dst, const mojo_gpu_tensor* src, ct_long num_bytes);


//________________________________________________________________________________________________________________________
//
// numerical operations
//
// The numeric data type 'dtype' specifies how the tensor entries are interpreted, and 'alpha' and 'beta'
// point to scalars of type 'dtype' in host memory. The operations are enqueued on the GPU and run asynchronously.
//

/// \brief Enqueue y <- alpha x + y (as BLAS ?axpy with unit strides) for vectors of length n.
/// As in BLAS, the function returns immediately (without accessing the vectors) if n <= 0 or alpha = 0.
int mojo_gpu_axpy(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long n, const void* alpha, const mojo_gpu_tensor* x, mojo_gpu_tensor* y);

/// \brief Enqueue x <- alpha x (as BLAS ?scal with unit stride) for a vector of length n, where 'alpha' points to a scalar of type 'dtype'.
/// As in BLAS, the function returns immediately (without accessing the vector) if n <= 0 or alpha = 1.
int mojo_gpu_scal(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long n, const void* alpha, mojo_gpu_tensor* x);

/// \brief Enqueue x <- alpha x for a real factor 'alpha', which points to a real scalar of the same precision as 'dtype'
/// (as BLAS ?scal for real and ?sscal / ?dscal for complex vectors).
int mojo_gpu_rscal(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long n, const void* alpha, mojo_gpu_tensor* x);

/// \brief Enqueue the elementwise complex conjugation of the vector x of length n (no effect for real data types).
int mojo_gpu_conj(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long n, mojo_gpu_tensor* x);

/// \brief Enqueue x <- alpha max(0, x) elementwise (ReLU activation function) for the vector x of length n, with 'alpha'
/// pointing to a scalar of type 'dtype'. For complex data types, ReLU is applied separately to the real and imaginary parts.
int mojo_gpu_relu(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long n, const void* alpha, mojo_gpu_tensor* x);

/// \brief Enqueue x <- alpha x / (1 + exp(-x)) elementwise (SiLU activation function) for the vector x of length n, with 'alpha'
/// pointing to a scalar of type 'dtype'. Only real data types are supported (returns -1 for complex data types).
int mojo_gpu_silu(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long n, const void* alpha, mojo_gpu_tensor* x);

/// \brief Compute the Euclidean norm of the vector x of length n (as BLAS ?nrm2 with unit stride), and store it as double in host memory 'result'.
/// Overflow and underflow are avoided by the scaling algorithm of reference BLAS/LAPACK (Blue's algorithm, as in LAPACK 3.10 and later).
/// Complex vectors are treated as real vectors of twice the length. In contrast to the other numerical operations,
/// this function waits for the computation to complete (since the result is returned in host memory). For n <= 0, the result is zero.
int mojo_gpu_nrm2(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long n, const mojo_gpu_tensor* x, double* result);

/// \brief Compute the inner product <x, y> = sum_i conj(x_i) y_i of the vectors x and y of length n (as BLAS ?dot for real
/// and ?dotc for complex vectors, with unit strides), and store it as scalar of type 'dtype' in host memory 'result'.
/// The partial sums are combined in double precision. As 'mojo_gpu_nrm2', this function waits for the computation to complete.
/// For n <= 0, the result is zero.
int mojo_gpu_dot(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long n, const mojo_gpu_tensor* x, const mojo_gpu_tensor* y, void* result);

/// \brief Count the non-zero entries of the vector x of length n, and store the count in host memory 'result'.
/// A complex entry is non-zero if its real or imaginary part is non-zero; NaN entries count as non-zero.
/// As for 'mojo_gpu_nrm2', this function waits for the computation to complete. For n <= 0, the result is zero.
int mojo_gpu_count_nonzero(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long n, const mojo_gpu_tensor* x, ct_long* result);

/// \brief Count the entries of the vector x of length n with absolute value greater than 'tol', and store the count in host memory 'result'
/// (e.g., for testing whether a tensor is zero within a tolerance). The absolute value of an entry is computed in its precision (as 'fabs' or 'cabs')
/// and compared with 'tol' in double precision; as for this comparison in C, NaN entries are not counted.
/// As for 'mojo_gpu_nrm2', this function waits for the computation to complete. For n <= 0, the result is zero.
int mojo_gpu_count_abs_greater(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long n, const mojo_gpu_tensor* x, const double tol, ct_long* result);

/// \brief Count the indices i with |x[i] - y[i]| > tol for the vectors x and y of length n, and store the count in host memory 'result'
/// (e.g., for testing whether two tensors agree within a tolerance). Same conventions as for 'mojo_gpu_count_abs_greater';
/// in particular, NaN differences are not counted.
int mojo_gpu_count_abs_diff_greater(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long n, const mojo_gpu_tensor* x, const mojo_gpu_tensor* y,
	const double tol, ct_long* result);

/// \brief Count the entries of the n x n matrix x deviating from the identity matrix by more than 'tol' in absolute value (i.e., |x[i, j] - delta_{ij}| > tol),
/// and store the count in host memory 'result' (e.g., for testing whether a matrix is the identity within a tolerance).
/// Same conventions as for 'mojo_gpu_count_abs_greater'; in particular, NaN entries are not counted.
int mojo_gpu_count_identity_deviation(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long n, const mojo_gpu_tensor* x, const double tol, ct_long* result);

/// \brief Count the entries x[i, j] with i <= j of the n x n matrix x deviating from conj(x[j, i]) by more than 'tol' in absolute value
/// (no conjugation for real data types), and store the count in host memory 'result' (e.g., for testing whether a matrix is self-adjoint within a tolerance).
/// Same conventions as for 'mojo_gpu_count_abs_greater'; in particular, NaN deviations are not counted.
int mojo_gpu_count_adjoint_deviation(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long n, const mojo_gpu_tensor* x, const double tol, ct_long* result);

/// \brief Compute the generalized trace (sum of the diagonal entries t[i, i, ..., i]) of a tensor of degree 'ndim' (between 1 and 16),
/// whose dimensions 'dim' (array of length 'ndim' in host memory) must all agree, and store it as scalar of type 'dtype' in host memory 'result'.
/// As for 'mojo_gpu_nrm2', this function waits for the computation to complete.
int mojo_gpu_trace(mojo_gpu_context* ctx, const enum numeric_type dtype, const int ndim, const ct_long* dim, const mojo_gpu_tensor* t, void* result);

/// \brief Enqueue setting the tensor 't' of degree 'ndim' (between 1 and 16), whose dimensions 'dim' (array of length 'ndim' in host memory)
/// must all agree, to the identity operator: the diagonal entries t[i, i, ..., i] are set to one and all other entries to zero.
int mojo_gpu_set_identity(mojo_gpu_context* ctx, const enum numeric_type dtype, const int ndim, const ct_long* dim, mojo_gpu_tensor* t);

/// \brief Enqueue the "cyclic" partial trace r[j] = sum_k t[k, j, k], with the tensor 't' interpreted as row-major array of dimensions m x n x m
/// and 'r' as vector of length n, overwriting 'r'. For tracing out the 'ndim_trace' leading with the 'ndim_trace' trailing axes of a tensor,
/// m is the product of the traced dimensions and n the product of the remaining ones.
/// 'r' does not need to be initialized, and must not overlap with 't'.
int mojo_gpu_cyclic_partial_trace(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long m, ct_long n, const mojo_gpu_tensor* t, mojo_gpu_tensor* r);

/// \brief Enqueue the "cyclic" partial trace as for 'mojo_gpu_cyclic_partial_trace', and add the result to 'r': r[j] += sum_k t[k, j, k].
int mojo_gpu_cyclic_partial_trace_update(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long m, ct_long n, const mojo_gpu_tensor* t, mojo_gpu_tensor* r);

/// \brief Enqueue the generalized transpose of the tensor 't' of degree 'ndim' with dimensions 'dim' (array of length 'ndim' in host memory):
/// the i-th axis of the output tensor 'r' is the perm[i]-th axis of 't';
/// 'perm' is an array of length 'ndim' in host memory. Axes of dimension 1 are removed and input axes which remain consecutive in the output
/// are fused; the resulting effective degree must not exceed 16. 'r' must provide space for the same number of entries as 't' and must not overlap with it.
int mojo_gpu_transpose(mojo_gpu_context* ctx, const enum numeric_type dtype, const int ndim, const int* perm, const ct_long* dim, const mojo_gpu_tensor* t, mojo_gpu_tensor* r);

/// \brief Enqueue the generalized conjugate transpose of the tensor 't', as 'mojo_gpu_transpose', with complex entries additionally conjugated
/// in the same pass (equivalent to 'mojo_gpu_transpose' for real data types).
int mojo_gpu_conjugate_transpose(mojo_gpu_context* ctx, const enum numeric_type dtype, const int ndim, const int* perm, const ct_long* dim, const mojo_gpu_tensor* t, mojo_gpu_tensor* r);

/// \brief Enqueue slicing an axis of the tensor 't' by selecting the indices 'ind' (array of length 'nind' in host memory) along this axis:
/// with 't' interpreted as row-major array of dimensions ld x n x td and 'r' as ld x nind x td, r[j, k, c] = t[j, ind[k], c]
/// (e.g., for slicing the axis of dimension n of a tensor). The indices can be duplicate and need not be sorted, but must satisfy 0 <= ind[k] < n;
/// 'ind' may be modified or freed after the function returns. 'r' must not overlap with 't'.
int mojo_gpu_slice(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long ld, ct_long n, ct_long td, ct_long nind, const ct_long* ind, const mojo_gpu_tensor* t, mojo_gpu_tensor* r);

/// \brief Enqueue the inverse of 'mojo_gpu_slice' (scatter): with 't' interpreted as row-major array of dimensions ld x nind x td and 'r' as ld x n x td,
/// write r[j, ind[k], c] = t[j, k, c], leaving all other entries of 'r' unchanged. The indices 'ind' (array of length 'nind' in host memory) must be
/// pairwise different and satisfy 0 <= ind[k] < n; 'ind' may be modified or freed after the function returns. 'r' must not overlap with 't'.
int mojo_gpu_slice_scatter(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long ld, ct_long n, ct_long td, ct_long nind, const ct_long* ind, const mojo_gpu_tensor* t, mojo_gpu_tensor* r);

/// \brief Enqueue slicing an axis of the tensor 't' as for 'mojo_gpu_slice', and multiply the entries along this axis by the vector 's' of length 'nind':
/// r[j, k, c] = s[k] t[j, ind[k], c]. 'dtype' is the numeric data type of 't' and 'r',
/// and 'sdtype' that of 's', which must be either 'dtype' or the corresponding real type.
int mojo_gpu_slice_scale(mojo_gpu_context* ctx, const enum numeric_type dtype, const enum numeric_type sdtype, ct_long ld, ct_long n, ct_long td, ct_long nind,
	const ct_long* ind, const mojo_gpu_tensor* s, const mojo_gpu_tensor* t, mojo_gpu_tensor* r);

/// \brief Enqueue a batch of slicing operations within the arrays 't' and 'r' as a single kernel launch (e.g., for all dense blocks of a block-sparse tensor).
/// 'item_info' (host array of length 7 * num_items) contains for each item the tuple (offset in 't', offset in 'r', ld, n, td, nind, start of its indices),
/// with offsets in units of entries of the numeric data type 'dtype'. For 'scatter' = 0, the item selects r[j, k, c] = t[j, ind[k], c] as for 'mojo_gpu_slice',
/// with the source interpreted as ld x n x td and the destination as ld x nind x td array at the respective offsets; for 'scatter' != 0, it writes
/// r[j, ind[k], c] = t[j, k, c] as for 'mojo_gpu_slice_scatter' (source ld x nind x td, destination ld x n x td). The indices ind[0], ..., ind[nind - 1]
/// of an item are the entries 'start', ..., 'start + nind - 1' of the host array 'ind' of length 'num_ind', or the identity map ind[k] = k for a negative start.
/// The regions written by different items must not overlap, and 'r' must not overlap with 't'. The host arrays may be modified or released once the function returns.
int mojo_gpu_slice_batched(mojo_gpu_context* ctx, const enum numeric_type dtype, const int scatter, ct_long num_items, const ct_long* item_info,
	ct_long num_ind, const ct_long* ind, const mojo_gpu_tensor* t, mojo_gpu_tensor* r);

/// \brief Enqueue a batch of slicing operations with scaling, r[j, k, c] = s[sind[k]] t[j, ind[k], c], as a single kernel launch.
/// 'item_info' (host array of length 8 * num_items) contains for each item the tuple of 'mojo_gpu_slice_batched' (gather) followed by the start of its
/// scaling indices sind[0], ..., sind[nind - 1] within the host array 'ind' (entries in [0, ns)). 'dtype' is the numeric data type of 't' and 'r',
/// and 'sdtype' that of the vector 's' of length 'ns', which must be either 'dtype' or the corresponding real type.
int mojo_gpu_slice_scale_batched(mojo_gpu_context* ctx, const enum numeric_type dtype, const enum numeric_type sdtype, ct_long num_items, const ct_long* item_info,
	ct_long num_ind, const ct_long* ind, ct_long ns, const mojo_gpu_tensor* s, const mojo_gpu_tensor* t, mojo_gpu_tensor* r);

/// \brief Enqueue inserting the tensor 't' of degree 'ndim' with dimensions 'tdim' as sub-block into the tensor 'r' of the same degree with dimensions 'rdim',
/// starting at the multi-index 'offset': r[offset[0] + i_0, ...] = t[i_0, ...], with all other entries of 'r' left unchanged ('tdim', 'rdim' and 'offset' are
/// arrays of length 'ndim' in host memory, and offset[i] + tdim[i] <= rdim[i] is required). Used, e.g., for composing block-diagonal tensors.
/// 'r' must not overlap with 't'. After fusing each axis along which 't' and 'r' have the same dimension with the preceding axis,
/// the effective degree must not exceed 16.
int mojo_gpu_insert_block(mojo_gpu_context* ctx, const enum numeric_type dtype, const int ndim, const ct_long* tdim, const ct_long* rdim, const ct_long* offset,
	const mojo_gpu_tensor* t, mojo_gpu_tensor* r);

/// \brief Enqueue extracting the sub-block with dimensions 'bdim' of the tensor 't' of degree 'ndim' with dimensions 'tdim', by selecting the indices
/// idx[k][0], ..., idx[k][bdim[k] - 1] along each axis k: b[i_0, ..., i_{ndim-1}] = t[idx[0][i_0], ..., idx[ndim-1][i_{ndim-1}]] (the degree of 'b' is the same as of 't').
/// 'tdim' and 'bdim' are arrays of length 'ndim' in host memory, and 'idx' is an array of 'ndim' pointers to index arrays in host memory, which may be modified
/// or freed after the function returns. The indices can be duplicate and need not be sorted, but must satisfy 0 <= idx[k][i] < tdim[k].
/// At most 8 dimensions of 'b' may be larger than 1. 'b' must not overlap with 't'.
int mojo_gpu_block(mojo_gpu_context* ctx, const enum numeric_type dtype, const int ndim, const ct_long* tdim, const ct_long* bdim, const ct_long* const* idx,
	const mojo_gpu_tensor* t, mojo_gpu_tensor* b);

/// \brief Enqueue the inverse of 'mojo_gpu_block' (scatter): write the block 'b' with dimensions 'bdim' into the tensor 't' of degree 'ndim' with dimensions 'tdim',
/// t[idx[0][i_0], ..., idx[ndim-1][i_{ndim-1}]] = b[i_0, ..., i_{ndim-1}], leaving all other entries of 't' unchanged. The indices along each axis must be pairwise
/// different and satisfy 0 <= idx[k][i] < tdim[k]; same conventions as for 'mojo_gpu_block' otherwise. 't' must not overlap with 'b'.
int mojo_gpu_block_scatter(mojo_gpu_context* ctx, const enum numeric_type dtype, const int ndim, const ct_long* tdim, const ct_long* bdim, const ct_long* const* idx,
	const mojo_gpu_tensor* b, mojo_gpu_tensor* t);

/// \brief Enqueue padding the tensor 't' of degree 'ndim' with dimensions 'dim' with zeros according to the leading and trailing padding widths
/// 'pad_before' and 'pad_after' ('dim', 'pad_before' and 'pad_after' are arrays of length 'ndim' in host memory):
/// the output tensor 'r' has dimensions pad_before[i] + dim[i] + pad_after[i], and r[pad_before[0] + i_0, ...] = t[i_0, ...], with all other entries set to zero.
/// 'r' does not need to be initialized, and must not overlap with 't'. After fusing each axis without padding with the preceding axis,
/// the effective degree must not exceed 16.
int mojo_gpu_pad_zeros(mojo_gpu_context* ctx, const enum numeric_type dtype, const int ndim, const ct_long* dim, const ct_long* pad_before, const ct_long* pad_after,
	const mojo_gpu_tensor* t, mojo_gpu_tensor* r);

/// \brief Enqueue the elementwise type cast of the vector 'src' of length n and numeric data type 'src_dtype' to the vector 'dst' of numeric data type 'dst_dtype'
/// (with the semantics of C assignments: the imaginary part is discarded when casting from complex to real,
/// and set to zero when casting from real to complex). 'dst' must not overlap with 'src'.
int mojo_gpu_cast_dtype(mojo_gpu_context* ctx, const enum numeric_type dst_dtype, const enum numeric_type src_dtype, ct_long n, const mojo_gpu_tensor* src, mojo_gpu_tensor* dst);

/// \brief Enqueue broadcasting the tensor 't' of n entries to 'r', which consists of m copies of 't': r[j, i] = t[i], with 'r' interpreted as row-major
/// m x n array (for broadcasting along additional leading axes, m is the product of their dimensions). 'r' must not overlap with 't'.
int mojo_gpu_broadcast(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long m, ct_long n, const mojo_gpu_tensor* t, mojo_gpu_tensor* r);

/// \brief Enqueue the pointwise multiplication r[i, j, l] = s[i, j, l] t[j] of the tensor 's', interpreted as row-major m x n x k array, by the vector 't'
/// of length n broadcast along the leading and trailing axes (with m = 1 for a tensor 't' matching the leading axes of 's',
/// and k = 1 for the trailing axes). 'sdtype' is the numeric data type of 's' and 'r', and 'tdtype' that of 't',
/// which must be either 'sdtype' or the corresponding real type. 'r' must not overlap with 's' or 't'.
int mojo_gpu_multiply_pointwise(mojo_gpu_context* ctx, const enum numeric_type sdtype, const enum numeric_type tdtype, ct_long m, ct_long n, ct_long k,
	const mojo_gpu_tensor* s, const mojo_gpu_tensor* t, mojo_gpu_tensor* r);

/// \brief Enqueue copying a 'rows' x 'cols' block of entries between matrices with arbitrary row strides:
/// dst[dst_offset + i * dst_stride + j] = src[src_offset + i * src_stride + j] for 0 <= i < rows and 0 <= j < cols,
/// with offsets and strides in units of entries of numeric data type 'dtype' (e.g., for concatenating tensors along an axis).
/// The source and destination regions must not overlap.
int mojo_gpu_copy_2d(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long rows, ct_long cols,
	const mojo_gpu_tensor* src, ct_long src_offset, ct_long src_stride, mojo_gpu_tensor* dst, ct_long dst_offset, ct_long dst_stride);

/// \brief Enqueue the Kronecker product r = s (x) t of two tensors of the same degree 'ndim' (at most 8):
/// 'r' has dimensions r.dim[k] = sdim[k] * tdim[k], and r[..., i_k * tdim[k] + j_k, ...] = s[..., i_k, ...] * t[..., j_k, ...].
/// 'sdim' and 'tdim' are arrays of length 'ndim' in host memory (may be NULL for ndim = 0);
/// 'r' must provide space for (product of all sdim[k] * tdim[k]) entries.
int mojo_gpu_kronecker(mojo_gpu_context* ctx, const enum numeric_type dtype, const int ndim, const ct_long* sdim, const ct_long* tdim,
	const mojo_gpu_tensor* s, const mojo_gpu_tensor* t, mojo_gpu_tensor* r);

/// \brief Enqueue the summation over the incoming edges of each node of a graph (as in the interaction layer of equivariant message-passing neural networks):
/// phi[j, l^2 C + k (2l + 1) + m] = sum_{edges e into j} r[e, l C + k] y[e, l^2 + m] h[src(e), k]
/// for nodes 0 <= j < num_nodes, channels 0 <= k < C = 'num_channels', angular quantum numbers 0 <= l < L = 'dim_l' and 0 <= m < 2l + 1,
/// with the row-major matrices r: num_edges x (L C), y: num_edges x L^2, h: num_nodes x C, and phi: num_nodes x (C L^2), which is overwritten.
/// The incoming edges of node j are given in compressed sparse row format by the host arrays 'node_offsets' (length num_nodes + 1, with node_offsets[0] = 0),
/// 'edge_ids' and 'edge_sources' (length node_offsets[num_nodes] each): the entries p = node_offsets[j], ..., node_offsets[j + 1] - 1 specify the edge index e
/// (row of r and y) and the source node src(e) (row of h). The contributions are accumulated in this order, without atomic operations.
/// Only real data types are supported. The host arrays may be modified or released once the function returns.
int mojo_gpu_neighbor_sum(mojo_gpu_context* ctx, const enum numeric_type dtype, ct_long num_nodes, ct_long num_edges, ct_long num_channels, ct_long dim_l,
	const ct_long* node_offsets, const ct_long* edge_ids, const ct_long* edge_sources,
	const mojo_gpu_tensor* r, const mojo_gpu_tensor* y, const mojo_gpu_tensor* h, mojo_gpu_tensor* phi);

/// \brief Enqueue the matrix multiplication C <- alpha op(A) op(B) + beta C, with op(A): m x k, op(B): k x n, C: m x n
/// (tensors interpreted as row-major matrices), where op(A) = A^T if 'trans_a' is non-zero (A stored as k x m matrix)
/// and op(A) = A otherwise, and likewise for B (stored as n x k matrix if 'trans_b' is non-zero), as for BLAS ?gemm.
/// As in BLAS, the previous entries of C are not accessed for beta = 0.
///
/// For real data types, a temporary GPU buffer of the size of C is used if beta != 0, and a transposed A is transposed
/// explicitly into a temporary GPU buffer, whereas a transposed B does not require additional memory.
/// Single precision variants may use reduced-precision matrix units of the GPU for larger matrices (such as TF32 tensor cores on NVIDIA GPUs),
/// resulting in a relative error around 1e-3.
/// Complex matrix products are computed by a native complex kernel (a single kernel launch without temporary memory),
/// except for single precision products with m n k > 2^25, which are mapped to a single real matrix product of size m x 2k x 2n
/// (using temporary GPU memory, which also absorbs the transpositions), i.e., the same number of floating-point operations as four real products.
int mojo_gpu_gemm(mojo_gpu_context* ctx, const enum numeric_type dtype, const int trans_a, const int trans_b, ct_long m, ct_long n, ct_long k,
	const void* alpha, const mojo_gpu_tensor* a, const mojo_gpu_tensor* b, const void* beta, mojo_gpu_tensor* c);

/// \brief Enqueue a group of matrix multiplications C_p <- alpha sum_q op(A_q) op(B_q) + beta C_p, p = 0, ..., num_out - 1, as a single kernel launch,
/// where the sum runs over the contributions q assigned to output matrix p. All matrices are stored contiguously (row-major) at element offsets
/// within the arrays 'a', 'b' and 'c' (offsets in units of entries of the numeric data type 'dtype').
///
/// 'out_info' (host array of length 5 * num_out) contains for each output matrix p the tuple
/// (offset of C_p, m_p, n_p, index of its first contribution, number of contributions), with C_p: m_p x n_p and its contributions stored consecutively.
/// 'contrib_info' (host array of length 3 * num_contrib) contains for each contribution q the tuple (offset of A_q, offset of B_q, k_q),
/// with op(A_q): m_p x k_q, op(B_q): k_q x n_p, where op(X) = X^T if the corresponding flag 'trans_a' or 'trans_b' is non-zero
/// (A_q then stored as k_q x m_p and B_q as n_p x k_q matrix). The contributions are accumulated in a fixed order without atomic operations;
/// the output matrices must not overlap. As in BLAS, the previous entries of C_p are not accessed for beta = 0. Output matrices without contributions
/// are set to beta C_p. The host arrays may be modified or released once the function returns.
///
/// The kernel is optimized for many small matrices; see 'mojo_gpu_gemm_grouped_max_size' for the size of products beyond which 'mojo_gpu_gemm' is preferable.
int mojo_gpu_gemm_grouped(mojo_gpu_context* ctx, const enum numeric_type dtype, const int trans_a, const int trans_b,
	ct_long num_out, const ct_long* out_info, ct_long num_contrib, const ct_long* contrib_info,
	const void* alpha, const mojo_gpu_tensor* a, const mojo_gpu_tensor* b, const void* beta, mojo_gpu_tensor* c);

/// \brief Size m n k of a matrix product beyond which 'mojo_gpu_gemm' is expected to be faster than including the product
/// in 'mojo_gpu_gemm_grouped', for the numeric data type 'dtype' (negative for an invalid data type).
ct_long mojo_gpu_gemm_grouped_max_size(const enum numeric_type dtype);

//
// QR decomposition
//

/// \brief Enqueue the QR decompositions A_p = Q_p R_p, p = 0, ..., num - 1, of independent matrices as a single kernel launch,
/// with A_p: m_p x n_p, Q_p: m_p x l_p and R_p: l_p x n_p, where l_p = min(m_p, n_p) if 'complete' is zero (reduced decomposition)
/// and l_p = m_p otherwise (Q_p is then a square unitary matrix). All matrices are stored contiguously (row-major) at element offsets
/// within the arrays 'a', 'q' and 'r' (offsets in units of entries of the numeric data type 'dtype').
///
/// 'info' (host array of length 5 * num) contains for each matrix p the tuple (offset of A_p, offset of Q_p, offset of R_p, m_p, n_p).
/// The output matrices must not overlap. The host array may be modified or released once the function returns.
///
/// The decompositions use Householder reflections with the same conventions as the LAPACK routines ?geqrf and ?orgqr / ?ungqr
/// (in particular, the diagonal entries of R_p are real), such that the results agree with LAPACK up to rounding errors.
/// Each matrix is decomposed by a single thread block, using temporary GPU memory of the size of A_p;
/// the kernel is intended for small to medium-sized matrices.
int mojo_gpu_qr_batched(mojo_gpu_context* ctx, const enum numeric_type dtype, const int complete,
	ct_long num, const ct_long* info, const mojo_gpu_tensor* a, mojo_gpu_tensor* q, mojo_gpu_tensor* r);

/// \brief Enqueue the QR decomposition A = Q R of a single m x n matrix (row-major), with Q: m x l and R: l x n,
/// where l = min(m, n) if 'complete' is zero (reduced decomposition) and l = m otherwise (Q is then a square unitary matrix).
///
/// Uses the blocked Householder algorithm: panels of 32 columns are factorized (by multiple thread blocks for tall panels), and
/// the trailing matrix as well as Q are updated using the compact WY representation of the reflectors by tiled matrix multiplication
/// kernels, such that most of the floating-point operations use all of the GPU. The conventions agree with 'mojo_gpu_qr_batched'
/// and LAPACK (real diagonal entries of R). Uses temporary GPU memory of about the size of A.
int mojo_gpu_qr(mojo_gpu_context* ctx, const enum numeric_type dtype, const int complete,
	ct_long m, ct_long n, const mojo_gpu_tensor* a, mojo_gpu_tensor* q, mojo_gpu_tensor* r);

//
// RQ decomposition
//

/// \brief Enqueue the RQ decompositions A_p = R_p Q_p, p = 0, ..., num - 1, of independent matrices as a single kernel launch,
/// with A_p: m_p x n_p, R_p: m_p x l_p and Q_p: l_p x n_p, where l_p = min(m_p, n_p) if 'complete' is zero (reduced decomposition)
/// and l_p = n_p otherwise (Q_p is then a square unitary matrix). All matrices are stored contiguously (row-major) at element offsets
/// within the arrays 'a', 'r' and 'q' (offsets in units of entries of the numeric data type 'dtype').
///
/// 'info' (host array of length 5 * num) contains for each matrix p the tuple (offset of A_p, offset of R_p, offset of Q_p, m_p, n_p).
/// The output matrices must not overlap. The host array may be modified or released once the function returns.
///
/// The results agree with the LAPACK routines ?gerqf and ?orgrq / ?ungrq up to rounding errors: the diagonal entries of the
/// triangular part of R_p are real, and R_p is upper trapezoidal with R_p[i, c] = 0 for c - i < l_p - m_p.
/// The decompositions are computed as QR decompositions of the reversed adjoint matrices (see 'mojo_gpu_qr_batched'),
/// using temporary GPU memory of about twice the size of A_p.
int mojo_gpu_rq_batched(mojo_gpu_context* ctx, const enum numeric_type dtype, const int complete,
	ct_long num, const ct_long* info, const mojo_gpu_tensor* a, mojo_gpu_tensor* r, mojo_gpu_tensor* q);

/// \brief Enqueue the RQ decomposition A = R Q of a single m x n matrix (row-major), with R: m x l and Q: l x n,
/// where l = min(m, n) if 'complete' is zero (reduced decomposition) and l = n otherwise (Q is then a square unitary matrix).
///
/// Computed as blocked QR decomposition of the reversed adjoint matrix (see 'mojo_gpu_qr'), with the same conventions
/// as 'mojo_gpu_rq_batched' and LAPACK. Uses temporary GPU memory of about twice the size of A.
int mojo_gpu_rq(mojo_gpu_context* ctx, const enum numeric_type dtype, const int complete,
	ct_long m, ct_long n, const mojo_gpu_tensor* a, mojo_gpu_tensor* r, mojo_gpu_tensor* q);
