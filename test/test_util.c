/// \file test_util.c
/// \brief Utility functions shared by the unit tests.

#include "test_util.h"
#include "aligned_memory.h"


//________________________________________________________________________________________________________________________
///
/// \brief Read the entries of the (already allocated) dense tensor 't' from the HDF5 dataset 'name',
/// interpreting them according to the numeric data type of 't'. If GPU support is enabled,
/// the entries are read into a temporary host buffer and then uploaded to GPU memory.
///
herr_t read_hdf5_dense_tensor_data(const hid_t file, const char* name, struct dense_tensor* t)
{
	const ct_long nelem = dense_tensor_num_elements(t);

	// verify that the dataset has the expected number of entries (otherwise the buffer would overflow)
	int ndims;
	if (get_hdf5_dataset_ndims(file, name, &ndims) < 0) {
		return -1;
	}
	hsize_t* dims = ct_malloc((ndims > 0 ? ndims : 1) * sizeof(hsize_t));
	if (get_hdf5_dataset_dims(file, name, dims) < 0) {
		ct_free(dims);
		return -1;
	}
	ct_long nelem_file = 1;
	for (int i = 0; i < ndims; i++) {
		nelem_file *= (ct_long)dims[i];
	}
	ct_free(dims);
	if (nelem_file != nelem) {
		return -1;
	}

	// HDF5 memory data type corresponding to the numeric data type of the tensor
	const hid_t mem_type = numeric_to_hdf5_dtype(t->dtype, false);
	if (mem_type < 0) {
		return -1;
	}

	#ifndef CT_ENABLE_GPU
	herr_t status = read_hdf5_dataset(file, name, mem_type, t->data);
	#else
	const ct_long num_bytes = nelem * sizeof_numeric_type(t->dtype);
	void* host_data = ct_malloc(num_bytes);
	herr_t status = read_hdf5_dataset(file, name, mem_type, host_data);
	if (status >= 0 && mojo_gpu_tensor_upload(t->ctx, t->data, num_bytes, host_data) != 0) {
		status = -1;
	}
	ct_free(host_data);
	#endif

	// complex memory data types are constructed on the fly and must be closed (the real ones are predefined)
	if (t->dtype == CT_SINGLE_COMPLEX || t->dtype == CT_DOUBLE_COMPLEX) {
		H5Tclose(mem_type);
	}

	return status;
}


#ifdef CT_ENABLE_GPU

//________________________________________________________________________________________________________________________
///
/// \brief Download the entries of the dense tensor 't' from GPU memory into a newly allocated host memory buffer.
/// Returns NULL on failure.
///
void* dense_tensor_copy_data_to_host(const struct dense_tensor* t)
{
	const ct_long num_bytes = dense_tensor_num_elements(t) * sizeof_numeric_type(t->dtype);
	void* host_data = ct_malloc(num_bytes);
	if (mojo_gpu_tensor_download(t->ctx, t->data, num_bytes, host_data) != 0) {
		ct_free(host_data);
		return NULL;
	}
	return host_data;
}

#endif
