/// \file dense_layer.c
/// \brief Transformation effected by a dense neural network layer.

#include <string.h>
#include <math.h>
#include "dense_layer.h"
#include "activation_function.h"
#include "logging.h"


//________________________________________________________________________________________________________________________
///
/// \brief Delete the dense layer specification (free memory).
///
void delete_dense_layer_spec(struct dense_layer_spec* spec)
{
	delete_dense_tensor(&spec->weight);
}


#ifndef CT_ENABLE_GPU

//________________________________________________________________________________________________________________________
///
/// \brief Apply the activation function 'func', scaled by 'prefactor', elementwise to the array 'data' of length 'nelem' in host memory.
///
static void apply_activation_function_host(const enum activation_function_type func, const void* prefactor,
	const enum numeric_type dtype, const ct_long nelem, void* data)
{
	switch (func)
	{
		case ACTIVATION_IDENTITY:
		{
			// nothing to do
			break;
		}
		case ACTIVATION_RELU:
		{
			switch (dtype)
			{
				case CT_SINGLE_REAL:
				{
					float* x = data;
					float coeff = *((float*)prefactor);
					for (ct_long j = 0; j < nelem; j++)
					{
						x[j] = coeff * reluf(x[j]);
					}
					break;
				}
				case CT_DOUBLE_REAL:
				{
					double* x = data;
					double coeff = *((double*)prefactor);
					for (ct_long j = 0; j < nelem; j++)
					{
						x[j] = coeff * relu(x[j]);
					}
					break;
				}
				case CT_SINGLE_COMPLEX:
				{
					scomplex* x = data;
					scomplex coeff = *((scomplex*)prefactor);
					for (ct_long j = 0; j < nelem; j++)
					{
						x[j] = coeff * creluf(x[j]);
					}
					break;
				}
				case CT_DOUBLE_COMPLEX:
				{
					dcomplex* x = data;
					dcomplex coeff = *((dcomplex*)prefactor);
					for (ct_long j = 0; j < nelem; j++)
					{
						x[j] = coeff * crelu(x[j]);
					}
					break;
				}
				default:
				{
					// unknown data type
					assert(false);
				}
			}
			break;
		}
		case ACTIVATION_SILU:
		{
			switch (dtype)
			{
				case CT_SINGLE_REAL:
				{
					float* x = data;
					float coeff = *((float*)prefactor);
					for (ct_long j = 0; j < nelem; j++)
					{
						x[j] = coeff * siluf(x[j]);
					}
					break;
				}
				case CT_DOUBLE_REAL:
				{
					double* x = data;
					double coeff = *((double*)prefactor);
					for (ct_long j = 0; j < nelem; j++)
					{
						x[j] = coeff * silu(x[j]);
					}
					break;
				}
				case CT_SINGLE_COMPLEX:
				{
					scomplex* x = data;
					scomplex coeff = *((scomplex*)prefactor);
					for (ct_long j = 0; j < nelem; j++)
					{
						x[j] = coeff * csiluf(x[j]);
					}
					break;
				}
				case CT_DOUBLE_COMPLEX:
				{
					dcomplex* x = data;
					dcomplex coeff = *((dcomplex*)prefactor);
					for (ct_long j = 0; j < nelem; j++)
					{
						x[j] = coeff * csilu(x[j]);
					}
					break;
				}
				default:
				{
					// unknown data type
					assert(false);
				}
			}
			break;
		}
		default:
		{
			// unknown activation function
			assert(false);
			break;
		}
	}
}
#endif


//________________________________________________________________________________________________________________________
///
/// \brief Forward pass of a dense neural network layer.
///
/// The input 'x' is a matrix of dimension "batch size" x "feature dimension".
///
/// If GPU support is enabled, the SiLU activation function is not supported for complex data types.
///
void dense_layer_forward(const struct dense_layer_spec* spec, const struct dense_tensor* restrict x, struct dense_tensor* restrict out)
{
	const enum numeric_type dtype = spec->weight.dtype;

	assert(x->ndim == 2);
	assert(x->dtype == dtype);

	ct_numeric alpha;
	if (spec->normalize)
	{
		// scale by 1 / sqrt(num_features)
		numeric_from_double(1.0 / sqrt(x->dim[1]), dtype, alpha);
	}
	else
	{
		memcpy(alpha, numeric_one(dtype), sizeof_numeric_type(dtype));
	}

	dense_tensor_dot(alpha, x, TENSOR_AXIS_RANGE_TRAILING, &spec->weight, TENSOR_AXIS_RANGE_TRAILING, 1, out);

	// TODO: fuse linear transformation with activation function evaluation

	if (spec->activation_func == ACTIVATION_IDENTITY) {
		// nothing to do
		return;
	}

	#ifndef CT_ENABLE_GPU
	apply_activation_function_host(spec->activation_func, spec->activation_prefactor, out->dtype, dense_tensor_num_elements(out), out->data);
	#else
	if (spec->activation_func == ACTIVATION_RELU)
	{
		const int ret = mojo_gpu_relu(out->ctx, out->dtype, dense_tensor_num_elements(out), spec->activation_prefactor, out->data);
		if (ret < 0) {
			logerror("GPU function for evaluating the ReLU activation function failed, return value: %i\n", ret);
		}
	}
	else
	{
		assert(spec->activation_func == ACTIVATION_SILU);
		// SiLU of complex numbers is not supported on GPUs
		assert(!is_complex_numeric_type(out->dtype));
		const int ret = mojo_gpu_silu(out->ctx, out->dtype, dense_tensor_num_elements(out), spec->activation_prefactor, out->data);
		if (ret < 0) {
			logerror("GPU function for evaluating the SiLU activation function failed, return value: %i\n", ret);
		}
	}
	#endif
}
