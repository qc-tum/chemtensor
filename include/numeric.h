/// \file numeric.h
/// \brief Numeric data types.

#pragma once

#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <assert.h>


//________________________________________________________________________________________________________________________
///
/// \brief Numeric data type identifiers.
///
enum numeric_type
{
	CT_SINGLE_REAL       = 0,  //!< float
	CT_DOUBLE_REAL       = 1,  //!< double
	CT_SINGLE_COMPLEX    = 2,  //!< float complex
	CT_DOUBLE_COMPLEX    = 3,  //!< double complex
	CT_NUM_NUMERIC_TYPES = 4,  //!< number of numeric data types
};


/// \brief Single-precision complex data type.
typedef float _Complex scomplex;

/// \brief Double-precision complex data type.
typedef double _Complex dcomplex;


//________________________________________________________________________________________________________________________
///
/// \brief Numeric data type size in bytes.
///
static inline size_t sizeof_numeric_type(const enum numeric_type dtype)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			return sizeof(float);
		}
		case CT_DOUBLE_REAL:
		{
			return sizeof(double);
		}
		case CT_SINGLE_COMPLEX:
		{
			return sizeof(scomplex);
		}
		case CT_DOUBLE_COMPLEX:
		{
			return sizeof(dcomplex);
		}
		default:
		{
			// unknown data type
			assert(false);
			return 0;
		}
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Real numeric data type of the same precision.
///
static inline enum numeric_type numeric_real_type(const enum numeric_type dtype)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			return CT_SINGLE_REAL;
		}
		case CT_DOUBLE_REAL:
		{
			return CT_DOUBLE_REAL;
		}
		case CT_SINGLE_COMPLEX:
		{
			return CT_SINGLE_REAL;
		}
		case CT_DOUBLE_COMPLEX:
		{
			return CT_DOUBLE_REAL;
		}
		default:
		{
			// unknown data type
			assert(false);
			return CT_DOUBLE_REAL;
		}
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Whether the numeric data type is real-valued.
///
static inline bool is_real_numeric_type(const enum numeric_type dtype)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		case CT_DOUBLE_REAL:
		{
			return true;
		}
		case CT_SINGLE_COMPLEX:
		case CT_DOUBLE_COMPLEX:
		{
			return false;
		}
		default:
		{
			// unknown data type
			assert(false);
			return false;
		}
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Whether the numeric data type is complex-valued.
///
static inline bool is_complex_numeric_type(const enum numeric_type dtype)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		case CT_DOUBLE_REAL:
		{
			return false;
		}
		case CT_SINGLE_COMPLEX:
		case CT_DOUBLE_COMPLEX:
		{
			return true;
		}
		default:
		{
			// unknown data type
			assert(false);
			return false;
		}
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Return a pointer to a static constant variable of the provided data type representing one.
///
static inline const void* numeric_one(const enum numeric_type dtype)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			static const float one = 1;
			return &one;
		}
		case CT_DOUBLE_REAL:
		{
			static const double one = 1;
			return &one;
		}
		case CT_SINGLE_COMPLEX:
		{
			static const scomplex one = 1;
			return &one;
		}
		case CT_DOUBLE_COMPLEX:
		{
			static const dcomplex one = 1;
			return &one;
		}
		default:
		{
			// unknown data type
			assert(false);
			return NULL;
		}
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Return a pointer to a static constant variable of the provided data type representing zero.
///
static inline const void* numeric_zero(const enum numeric_type dtype)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			static const float zero = 0;
			return &zero;
		}
		case CT_DOUBLE_REAL:
		{
			static const double zero = 0;
			return &zero;
		}
		case CT_SINGLE_COMPLEX:
		{
			static const scomplex zero = 0;
			return &zero;
		}
		case CT_DOUBLE_COMPLEX:
		{
			static const dcomplex zero = 0;
			return &zero;
		}
		default:
		{
			// unknown data type
			assert(false);
			return NULL;
		}
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Return a pointer to a static constant variable of the provided data type representing -1.
///
static inline const void* numeric_neg_one(const enum numeric_type dtype)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			static const float neg_one = -1;
			return &neg_one;
		}
		case CT_DOUBLE_REAL:
		{
			static const double neg_one = -1;
			return &neg_one;
		}
		case CT_SINGLE_COMPLEX:
		{
			static const scomplex neg_one = -1;
			return &neg_one;
		}
		case CT_DOUBLE_COMPLEX:
		{
			static const dcomplex neg_one = -1;
			return &neg_one;
		}
		default:
		{
			// unknown data type
			assert(false);
			return NULL;
		}
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Return a pointer to a static constant variable of the provided data type representing 0.5.
///
static inline const void* numeric_one_half(const enum numeric_type dtype)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			static const float one_half = 0.5;
			return &one_half;
		}
		case CT_DOUBLE_REAL:
		{
			static const double one_half = 0.5;
			return &one_half;
		}
		case CT_SINGLE_COMPLEX:
		{
			static const scomplex one_half = 0.5;
			return &one_half;
		}
		case CT_DOUBLE_COMPLEX:
		{
			static const dcomplex one_half = 0.5;
			return &one_half;
		}
		default:
		{
			// unknown data type
			assert(false);
			return NULL;
		}
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Convert the double number 'x' to the specified type and store result in 'alpha'.
///
static inline void numeric_from_double(const double x, const enum numeric_type dtype, void* alpha)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			*((float*)alpha) = (float)x;
			break;
		}
		case CT_DOUBLE_REAL:
		{
			*((double*)alpha) = x;
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			*((scomplex*)alpha) = (scomplex)x;
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			*((dcomplex*)alpha) = (dcomplex)x;
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Convert the double complex number 'x' to the specified type and store result in 'alpha'.
/// For real data types, only the real part of 'x' is retained (conversion of a complex to a real type discards the imaginary part).
///
static inline void numeric_from_dcomplex(const dcomplex x, const enum numeric_type dtype, void* alpha)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			*((float*)alpha) = (float)x;
			break;
		}
		case CT_DOUBLE_REAL:
		{
			*((double*)alpha) = (double)x;
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			*((scomplex*)alpha) = (scomplex)x;
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			*((dcomplex*)alpha) = x;
			break;
		}
		default:
		{
			// unknown data type
			assert(false);
		}
	}
}


//________________________________________________________________________________________________________________________
///
/// \brief Test whether a numeric value is exactly zero.
///
static inline bool numeric_is_zero(const enum numeric_type dtype, const void* alpha)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			return *((float*)alpha) == 0;
		}
		case CT_DOUBLE_REAL:
		{
			return *((double*)alpha) == 0;
		}
		case CT_SINGLE_COMPLEX:
		{
			return *((scomplex*)alpha) == 0;
		}
		case CT_DOUBLE_COMPLEX:
		{
			return *((dcomplex*)alpha) == 0;
		}
		default:
		{
			// unknown data type
			assert(false);
			return false;
		}
	}
}


/// \brief Generic real numeric scalar type large enough to store any concrete real type,
/// intended for scalar prefactors and coefficients.
typedef union
{
	float  s;
	double d;
}
ct_realnum[1];

/// \brief Generic numeric scalar type large enough to store any concrete type,
/// intended for scalar prefactors and coefficients.
typedef union
{
	float    s;
	double   d;
	scomplex c;
	dcomplex z;
}
ct_numeric[1];
