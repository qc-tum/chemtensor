/// \file local_op.h
/// \brief (Site-)local operators.

#pragma once

#include "dense_tensor.h"


//________________________________________________________________________________________________________________________
///
/// \brief Convention for operator indices.
///
enum
{
	OID_NOP      = -1,  //!< index corresponding to no operation
	OID_IDENTITY =  0,  //!< index corresponding to identity operation
};


//________________________________________________________________________________________________________________________
///
/// \brief Convention for coefficient indices.
///
enum
{
	CID_ZERO = 0,  //!< index corresponding to numerical value zero
	CID_ONE  = 1,  //!< index corresponding to numerical value one
};


bool coefficient_map_is_valid(const enum numeric_type dtype, const void* coeffmap);


//________________________________________________________________________________________________________________________
///
/// \brief Local operator ID and corresponding coefficient.
///
struct local_op_ref
{
	int oid;   //!< operator index
	int cid;   //!< coefficient index
};


//________________________________________________________________________________________________________________________
///
/// \brief Host memory view of the entries of a local operator map, for constructing many local operators on the host.
///
struct local_op_map_host
{
	const struct dense_tensor* opmap;  //!< local operator map (look-up table), referenced
	const void** data;                 //!< pointers to the entries of each local operator in host memory
	#ifdef CT_ENABLE_GPU
	void* buffer;                      //!< contiguous host copy of all local operators
	#endif
	int num_local_ops;                 //!< number of local operators (length of 'opmap' and 'data' arrays)
};

void create_local_op_map_host(const struct dense_tensor* opmap, const int num_local_ops, struct local_op_map_host* map);

void delete_local_op_map_host(struct local_op_map_host* map);

ct_long construct_local_operator_host(const struct local_op_ref* opics, const int nopics, const struct local_op_map_host* opmap_host, const void* coeffmap, void* op_data);

void construct_local_operator(const struct local_op_ref* opics, const int nopics, const struct local_op_map_host* opmap_host, const void* coeffmap, struct dense_tensor* op);
