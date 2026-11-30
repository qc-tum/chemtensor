/// \file test_util.h
/// \brief Utility functions shared by the unit tests.

#pragma once

#include "dense_tensor.h"
#include "hdf5_util.h"


herr_t read_hdf5_dense_tensor_data(const hid_t file, const char* name, struct dense_tensor* t);

#ifdef CT_ENABLE_GPU

void* dense_tensor_copy_data_to_host(const struct dense_tensor* t);

#endif
