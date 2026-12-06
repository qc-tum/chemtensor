/// \file hdf5_tensor_util.h
/// \brief Utility functions for reading tensors from HDF5 files.

#pragma once

#include "dense_tensor.h"
#include "block_sparse_tensor.h"
#include "hdf5_util.h"


herr_t read_hdf5_dense_tensor_data(const hid_t file, const char* name, struct dense_tensor* t);

herr_t read_hdf5_block_sparse_tensor_data(const hid_t file, const char* name, struct block_sparse_tensor* a);
