/// \file block_sparse_tensor.h
/// \brief Block-sparse tensor structure.

#pragma once

#include <assert.h>
#include "dense_tensor.h"
#include "qnumber.h"
#include "abelian_symmetry.h"
#include "tensor_axis.h"
#include "util.h"


//________________________________________________________________________________________________________________________
///
/// \brief Block-sparse tensor structure.
///
/// Sparsity structure is imposed by additive quantum numbers.
/// The data of all blocks is stored in a single contiguous array (initially in the order of 'block_list';
/// operations such as inverting axis quantum numbers may reorder the blocks without moving their data).
/// The start of each block within the array is aligned to 'CT_BLOCK_DATA_ALIGN' bytes (defined in block_sparse_tensor.c),
/// i.e., there can be zero padding entries between consecutive blocks (but not before the first or after the last block).
///
struct block_sparse_tensor
{
	#ifndef CT_ENABLE_GPU
	void* data;                            //!< data entries of the dense blocks (contiguous array, including the zero padding entries between blocks)
	#else
	mojo_gpu_tensor* data;                 //!< opaque pointer to the data entries of the dense blocks in GPU memory (contiguous array, including the zero padding entries between blocks)
	mojo_gpu_context* ctx;                 //!< GPU device context of 'data' (not owned by the tensor)
	#endif
	struct dense_tensor** block_table;     //!< table of block pointers, array of size dim_sorted[0] x ... x dim_sorted[ndim-1]; contains NULL pointers for non-conserved quantum numbers
	struct dense_tensor** block_list;      //!< linear array of non-zero block pointers
	ct_long* table_index_list;             //!< table indices for each non-zero block (determining its quantum numbers); array of size nblocks x ndim
	ct_long* dim_logical;                  //!< logical dimensions of the overall tensor
	ct_long* dim_sorted;                   //!< number of unique quantum numbers along each axis, specifying the block table dimensions
	enum tensor_axis_direction* axis_dir;  //!< tensor axis directions
	qnumber** axis_qnums_logical;          //!< logical quantum numbers along each axis (not necessarily sorted, can be duplicate)
	qnumber** axis_qnums_sorted;           //!< unique quantum numbers along each axis (must be sorted and pairwise different)
	ct_long nelem;                         //!< length of the 'data' array in units of entries, including the zero padding entries between blocks
	ct_long nblocks;                       //!< number of non-zero blocks (length of 'block_list' array)
	enum abelian_symmetry symm;            //!< abelian symmetry
	enum numeric_type dtype;               //!< numeric data type
	int ndim;                              //!< number of dimensions (degree)
};


//________________________________________________________________________________________________________________________
//

// allocation and construction

void allocate_block_sparse_tensor(CT_GPU_CTX_PARAM(ctx) const enum numeric_type dtype, const int ndim, const ct_long* dim, const enum abelian_symmetry symm, const enum tensor_axis_direction* axis_dir, const qnumber** qnums, struct block_sparse_tensor* t);

void allocate_block_sparse_tensor_like(const struct block_sparse_tensor* s, struct block_sparse_tensor* t);

void delete_block_sparse_tensor(struct block_sparse_tensor* t);

void copy_block_sparse_tensor(const struct block_sparse_tensor* src, struct block_sparse_tensor* dst);

int block_sparse_tensor_copy_to_host(const struct block_sparse_tensor* t, void* data);

int block_sparse_tensor_copy_from_host(const void* data, struct block_sparse_tensor* t);


//________________________________________________________________________________________________________________________
//

// internal consistency checking

bool block_sparse_tensor_is_consistent(const struct block_sparse_tensor* t);


//________________________________________________________________________________________________________________________
//


struct dense_tensor* block_sparse_tensor_get_block(const struct block_sparse_tensor* t, const qnumber* qnums);


//________________________________________________________________________________________________________________________
//

// trace and norm

void block_sparse_tensor_cyclic_partial_trace(const struct block_sparse_tensor* t, const int ndim_trace, struct block_sparse_tensor* r);

double block_sparse_tensor_norm2(const struct block_sparse_tensor* t);


//________________________________________________________________________________________________________________________
//

// in-place manipulation

void block_sparse_tensor_reverse_axis_directions(struct block_sparse_tensor* t);

void block_sparse_tensor_invert_axis_quantum_numbers(struct block_sparse_tensor* t, const int i_ax);

void scale_block_sparse_tensor(const void* alpha, struct block_sparse_tensor* t);

void rscale_block_sparse_tensor(const void* alpha, struct block_sparse_tensor* t);

void conjugate_block_sparse_tensor(struct block_sparse_tensor* t);

void block_sparse_tensor_set_identity_blocks(struct block_sparse_tensor* t);

void block_sparse_tensor_fill_random_normal(const void* alpha, const void* shift, struct rng_state* rng_state, struct block_sparse_tensor* t);

void block_sparse_tensor_redirect_data_pointer(struct block_sparse_tensor* t, void* new_root);


//________________________________________________________________________________________________________________________
//

// conversion between dense and block-sparse tensors

void block_sparse_to_dense_tensor(const struct block_sparse_tensor* s, struct dense_tensor* t);

void dense_to_block_sparse_tensor(const struct dense_tensor* t, const enum abelian_symmetry symm, const enum tensor_axis_direction* axis_dir, const qnumber** qnums, struct block_sparse_tensor* s);

void dense_to_block_sparse_tensor_entries(const struct dense_tensor* t, struct block_sparse_tensor* s);


//________________________________________________________________________________________________________________________
//

// transposition

void block_sparse_tensor_transpose(const int* perm, const struct block_sparse_tensor* t, struct block_sparse_tensor* r);

void block_sparse_tensor_conjugate_transpose(const int* perm, const struct block_sparse_tensor* t, struct block_sparse_tensor* r);

void block_sparse_tensor_dummy_transpose(const int* perm, struct block_sparse_tensor* t);


//________________________________________________________________________________________________________________________
//

// reshaping

void block_sparse_tensor_flatten_axes(const struct block_sparse_tensor* t, const int i_ax, const enum tensor_axis_direction new_axis_dir, struct block_sparse_tensor* r);

void block_sparse_tensor_split_axis(const struct block_sparse_tensor* t, const int i_ax, const ct_long new_dim_logical[2], const enum tensor_axis_direction new_axis_dir[2], const qnumber* new_qnums_logical[2], struct block_sparse_tensor* r);


//________________________________________________________________________________________________________________________
///
/// \brief Temporary data structure for recording the dimensions and quantum numbers before flattening two axes.
///
struct block_sparse_tensor_flatten_axes_record
{
	ct_long dim_logical[2];                  //!< logical dimensions
	enum tensor_axis_direction axis_dir[2];  //!< tensor axis directions
	qnumber* qnums_logical[2];               //!< logical quantum numbers
};

//________________________________________________________________________________________________________________________
///
/// \brief Dimension, quantum number and axis ordering information describing the axis matricization of a tensor.
/// This information is required to undo the matricization.
///
struct block_sparse_tensor_axis_matricization_info
{
	struct block_sparse_tensor_flatten_axes_record* records;  //!< axes flattening records; array of length 'ndim - 2'
	int i_ax_tns;                                             //!< isolated axis index of the original tensor
	int i_ax_mat;                                             //!< corresponding axis index of the matrix (whether 'i_ax' becomes the leading or trailing dimension)
	int ndim;                                                 //!< number of dimensions (degree) of the original tensor
};

void delete_block_sparse_tensor_axis_matricization_info(struct block_sparse_tensor_axis_matricization_info* info);


void block_sparse_tensor_matricize_axis(const struct block_sparse_tensor* t, const int i_ax_tns,
	const int i_ax_mat, const enum tensor_axis_direction flattened_axes_dir,
	struct block_sparse_tensor* mat, struct block_sparse_tensor_axis_matricization_info* info);

void block_sparse_tensor_dematricize_axis(const struct block_sparse_tensor* mat, const struct block_sparse_tensor_axis_matricization_info* info, struct block_sparse_tensor* t);


//________________________________________________________________________________________________________________________
//

// slicing

void block_sparse_tensor_slice(const struct block_sparse_tensor* t, const int i_ax, const ct_long* ind, const ct_long nind, struct block_sparse_tensor* r);


//________________________________________________________________________________________________________________________
//

// numeric type casting

void block_sparse_tensor_cast_dtype(struct block_sparse_tensor* t, const enum numeric_type target_dtype);


//________________________________________________________________________________________________________________________
//

// binary operations

void block_sparse_tensor_scalar_multiply_add(const void* alpha, const struct block_sparse_tensor* s, struct block_sparse_tensor* t);

void block_sparse_tensor_multiply_pointwise_vector(const struct block_sparse_tensor* s, const struct dense_tensor* t, const enum tensor_axis_range axrange, struct block_sparse_tensor* r);

void block_sparse_tensor_multiply_axes(const struct block_sparse_tensor* s, const int i_ax_start, const struct block_sparse_tensor* t, const enum tensor_axis_range axrange_t, const int ndim_mult, struct block_sparse_tensor* r);

void block_sparse_tensor_dot(const struct block_sparse_tensor* s, const enum tensor_axis_range axrange_s, const struct block_sparse_tensor* t, const enum tensor_axis_range axrange_t, const int ndim_mult, struct block_sparse_tensor* r);

void block_sparse_tensor_concatenate(const struct block_sparse_tensor* tlist, const int num_tensors, const int i_ax, struct block_sparse_tensor* r);

void block_sparse_tensor_block_diag(const struct block_sparse_tensor* tlist, const int num_tensors, const int* i_ax, const int ndim_block, struct block_sparse_tensor* r);


//________________________________________________________________________________________________________________________
//

// QR and RQ decomposition

int block_sparse_tensor_qr(const struct block_sparse_tensor* a, const enum qr_mode mode, struct block_sparse_tensor* q, struct block_sparse_tensor* r);

int block_sparse_tensor_rq(const struct block_sparse_tensor* a, const enum qr_mode mode, struct block_sparse_tensor* r, struct block_sparse_tensor* q);


//________________________________________________________________________________________________________________________
//

// singular value decomposition

int block_sparse_tensor_svd(const struct block_sparse_tensor* a, struct block_sparse_tensor* u, struct dense_tensor* s, struct block_sparse_tensor* vh);


//________________________________________________________________________________________________________________________
//

// comparison

bool block_sparse_tensor_allclose(const struct block_sparse_tensor* s, const struct block_sparse_tensor* t, const double tol);
bool dense_block_sparse_tensor_allclose(const struct dense_tensor* s, const struct block_sparse_tensor* t, const double tol);

bool block_sparse_tensor_is_identity(const struct block_sparse_tensor* t, const double tol);

bool block_sparse_tensor_is_isometry(const struct block_sparse_tensor* t, const double tol, const bool transpose);


//________________________________________________________________________________________________________________________
//

// augmentation

void block_sparse_tensor_augment_identity_blocks(const struct block_sparse_tensor* t, const bool transpose, struct block_sparse_tensor* ret);


//________________________________________________________________________________________________________________________
///
/// \brief Entry access utility data structure for a block-sparse tensor.
///
/// Entry-wise access is comparatively slow.
///
/// If GPU support is enabled, the data entries of the tensor are downloaded to host memory once when creating the accessor,
/// and the retrieved entry pointers refer to this snapshot in host memory: modifications of the entries via these pointers
/// do not affect the tensor, and later modifications of the tensor are not reflected by the accessor.
///
struct block_sparse_tensor_entry_accessor
{
	const struct block_sparse_tensor* tensor;  //!< reference to tensor
	ct_long** index_map_blocks;                //!< map from logical index to corresponding block index
	ct_long** index_map_block_entries;         //!< map from logical index to corresponding block entry index
	#ifdef CT_ENABLE_GPU
	void* host_data;                           //!< snapshot of the contiguous data array of the tensor in host memory
	#endif
};


void create_block_sparse_tensor_entry_accessor(const struct block_sparse_tensor* t, struct block_sparse_tensor_entry_accessor* acc);

void delete_block_sparse_tensor_entry_accessor(struct block_sparse_tensor_entry_accessor* acc);

void* block_sparse_tensor_get_entry(const struct block_sparse_tensor_entry_accessor* acc, const ct_long* index);
