#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdint.h>
#include <complex.h>
#include "mps.h"
#include "op_chain.h"
#include "mpo.h"
#include "ttns.h"
#include "ttno.h"
#include "hamiltonian.h"
#include "dmrg.h"
#include "tdvp.h"
#include "gradient.h"
#include "bug.h"
#include "aligned_memory.h"
#include "logging.h"


static inline enum NPY_TYPES numeric_to_numpy_type(const enum numeric_type dtype)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			return NPY_FLOAT;
		}
		case CT_DOUBLE_REAL:
		{
			return NPY_DOUBLE;
		}
		case CT_SINGLE_COMPLEX:
		{
			return NPY_CFLOAT;
		}
		case CT_DOUBLE_COMPLEX:
		{
			return NPY_CDOUBLE;
		}
		default:
		{
			// unknown data type
			assert(false);
			return NPY_VOID;
		}
	}
}


static inline int parse_data_type(const char* dtype_string, const char* err_string, enum numeric_type* dtype)
{
	if ((strcmp(dtype_string, "float32") == 0)
	 || (strcmp(dtype_string, "float") == 0))
	{
		*dtype = CT_SINGLE_REAL;
		return 0;
	}
	if ((strcmp(dtype_string, "float64") == 0)
	 || (strcmp(dtype_string, "double") == 0))
	{
		*dtype = CT_DOUBLE_REAL;
		return 0;
	}
	if ((strcmp(dtype_string, "complex64") == 0)
	 || (strcmp(dtype_string, "float complex") == 0))
	{
		*dtype = CT_SINGLE_COMPLEX;
		return 0;
	}
	if ((strcmp(dtype_string, "complex128") == 0)
	 || (strcmp(dtype_string, "double complex") == 0))
	{
		*dtype = CT_DOUBLE_COMPLEX;
		return 0;
	}

	char msg[1024];
	sprintf(msg, "%s; use \"float32\", \"float64\", \"complex64\" or \"complex128\"", err_string);
	PyErr_SetString(PyExc_ValueError, msg);
	return -1;
}


//________________________________________________________________________________________________________________________
///
/// \brief Convert a Python number to a scalar of numeric data type 'dtype', stored in 'ret'.
///
static int parse_numeric_scalar(PyObject* py_scalar, const enum numeric_type dtype, const char* name, void* ret)
{
	switch (dtype)
	{
		case CT_SINGLE_REAL:
		{
			double x = PyFloat_AsDouble(py_scalar);
			if (PyErr_Occurred())
			{
				char msg[1024];
				sprintf(msg, "cannot interpret '%s' as a real number", name);
				PyErr_SetString(PyExc_ValueError, msg);
				return -1;
			}
			*((float*)ret) = (float)x;
			return 0;
		}
		case CT_DOUBLE_REAL:
		{
			double x = PyFloat_AsDouble(py_scalar);
			if (PyErr_Occurred())
			{
				char msg[1024];
				sprintf(msg, "cannot interpret '%s' as a real number", name);
				PyErr_SetString(PyExc_ValueError, msg);
				return -1;
			}
			*((double*)ret) = x;
			return 0;
		}
		case CT_SINGLE_COMPLEX:
		{
			Py_complex x = PyComplex_AsCComplex(py_scalar);
			if (PyErr_Occurred())
			{
				char msg[1024];
				sprintf(msg, "cannot interpret '%s' as a complex number", name);
				PyErr_SetString(PyExc_ValueError, msg);
				return -1;
			}
			*((scomplex*)ret) = CMPLXF((float)x.real, (float)x.imag);
			return 0;
		}
		case CT_DOUBLE_COMPLEX:
		{
			Py_complex x = PyComplex_AsCComplex(py_scalar);
			if (PyErr_Occurred())
			{
				char msg[1024];
				sprintf(msg, "cannot interpret '%s' as a complex number", name);
				PyErr_SetString(PyExc_ValueError, msg);
				return -1;
			}
			*((dcomplex*)ret) = CMPLX(x.real, x.imag);
			return 0;
		}
		default:
		{
			// unknown data type
			PyErr_SetString(PyExc_RuntimeError, "internal data type error");
			return -1;
		}
	}
}


static inline int parse_verbosity_level(const char* level_string, const char* err_string, enum verbosity_level* level)
{
	if ((strcmp(level_string, "none") == 0)
	 || (strcmp(level_string, "None") == 0))
	{
		*level = CT_VERBOSITY_NONE;
		return 0;
	}
	if ((strcmp(level_string, "basic") == 0)
	 || (strcmp(level_string, "Basic") == 0))
	{
		*level = CT_VERBOSITY_BASIC;
		return 0;
	}
	if ((strcmp(level_string, "timing") == 0)
	 || (strcmp(level_string, "Timing") == 0))
	{
		*level = CT_VERBOSITY_TIMING;
		return 0;
	}

	char msg[1024];
	sprintf(msg, "%s; use \"none\", \"basic\" or \"timing\"", err_string);
	PyErr_SetString(PyExc_ValueError, msg);
	return -1;
}


static inline int parse_abelian_symmetry(const char* symm_string, const char* err_string, enum abelian_symmetry* symm)
{
	if ((strcmp(symm_string, "none") == 0)
	 || (strcmp(symm_string, "None") == 0))
	{
		*symm = ABELIAN_SYMMETRY_NONE;
		return 0;
	}
	if ((strcmp(symm_string, "U1") == 0)
	 || (strcmp(symm_string, "U(1)") == 0))
	{
		*symm = ABELIAN_SYMMETRY_U1;
		return 0;
	}
	if ((strcmp(symm_string, "Z2") == 0)
	 || (strcmp(symm_string, "Z_2") == 0))
	{
		*symm = ABELIAN_SYMMETRY_Z2;
		return 0;
	}
	if ((strcmp(symm_string, "U1xU1") == 0) || (strcmp(symm_string, "U1 x U1") == 0)
	 || (strcmp(symm_string, "U(1)xU(1)") == 0) || (strcmp(symm_string, "U(1) x U(1)") == 0))
	{
		*symm = ABELIAN_SYMMETRY_U1_U1;
		return 0;
	}

	char msg[1024];
	sprintf(msg, "%s; use \"None\", \"U(1)\", \"Z_2\" or \"U(1) x U(1)\"", err_string);
	PyErr_SetString(PyExc_ValueError, msg);
	return -1;
}


static const char* abelian_symmetry_strings[NUM_ABELIAN_SYMMETRIES] = {
	"None",
	"U(1)",
	"Z_2",
	"U(1) x U(1)",
};


//________________________________________________________________________________________________________________________
///
/// \brief Issue a Python warning if a type-cast from 'src_dtype' to 'dst_dtype' discards imaginary parts.
/// Returns -1 if the warning has been turned into an exception, and 0 otherwise.
///
static inline int warn_complex_to_real_cast(const enum numeric_type src_dtype, const enum numeric_type dst_dtype)
{
	if (is_complex_numeric_type(src_dtype) && is_real_numeric_type(dst_dtype)) {
		return PyErr_WarnEx(PyExc_RuntimeWarning, "casting from a complex to a real data type discards the imaginary parts", 1);
	}
	return 0;
}


//________________________________________________________________________________________________________________________
//


#ifdef CT_ENABLE_GPU

/// \brief Global GPU context used by the Python interface.
static mojo_gpu_context* global_gpu_ctx = NULL;


//________________________________________________________________________________________________________________________
///
/// \brief Destroy the global GPU context of the Python interface (registered via 'Py_AtExit').
///
static void destroy_global_gpu_ctx(void)
{
	if (global_gpu_ctx != NULL)
	{
		mojo_gpu_destroy_context(global_gpu_ctx);
		global_gpu_ctx = NULL;
	}
}

#endif


//________________________________________________________________________________________________________________________
///
/// \brief Python MPS object.
///
typedef struct
{
	PyObject_HEAD
	struct mps mps;
}
PyMPSObject;


static PyObject* PyMPS_new(PyTypeObject* type, PyObject* Py_UNUSED(args), PyObject* Py_UNUSED(kwds))
{
	PyMPSObject* self = (PyMPSObject*)type->tp_alloc(type, 0);
	if (self != NULL) {
		memset(&self->mps, 0, sizeof(self->mps));
	}
	return (PyObject*)self;
}


static void PyMPS_dealloc(PyMPSObject* self)
{
	if (self->mps.a != NULL) {
		// assuming that the MPS has been initialized
		delete_mps(&self->mps);
	}
	Py_TYPE(self)->tp_free((PyObject*)self);
}


static PyObject* PyMPS_bond_quantum_numbers(PyMPSObject* self, PyObject* args)
{
	if (self->mps.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPS has not been initialized yet");
		return NULL;
	}

	// bond index
	int i;
	if (!PyArg_ParseTuple(args, "i", &i)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: bond_quantum_numbers(i: int)");
		return NULL;
	}

	if (i < 0 || i >= self->mps.nsites + 1) {
		char msg[1024];
		sprintf(msg, "invalid bond index i = %i, must be in the range 0 <= i < nsites + 1 with nsites = %i", i, self->mps.nsites);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	const ct_long bond_dim = mps_bond_dim(&self->mps, i);
	const qnumber* qnums = (i < self->mps.nsites) ? self->mps.a[i].axis_qnums_logical[0] : self->mps.a[self->mps.nsites - 1].axis_qnums_logical[2];

	PyObject* list = PyList_New(bond_dim);
	if (list == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create list");
		return NULL;
	}
	for (ct_long j = 0; j < bond_dim; j++) {
		if (PyList_SetItem(list, j, PyLong_FromLong(qnums[j])) < 0) {
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "set list item");
			return NULL;
		}
	}

	return list;
}


static PyObject* PyMPS_cast_dtype(PyMPSObject* self, PyObject* args)
{
	if (self->mps.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPS has not been initialized yet");
		return NULL;
	}

	const char* dtype_string;
	if (!PyArg_ParseTuple(args, "s", &dtype_string)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: cast_dtype(dtype)");
		return NULL;
	}
	enum numeric_type dtype;
	if (parse_data_type(dtype_string, "unrecognized 'dtype' argument", &dtype) < 0) {
		return NULL;
	}

	if (warn_complex_to_real_cast(self->mps.a[0].dtype, dtype) < 0) {
		return NULL;
	}

	mps_cast_dtype(&self->mps, dtype);

	Py_RETURN_NONE;
}


static PyObject* PyMPS_to_statevector(PyMPSObject* self, PyObject* Py_UNUSED(args))
{
	if (self->mps.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPS has not been initialized yet");
		return NULL;
	}

	// return vector representation of MPS as dense NumPy array
	struct block_sparse_tensor vsparse;
	mps_to_statevector(&self->mps, &vsparse);
	// convert to dense tensor
	struct dense_tensor v;
	block_sparse_to_dense_tensor(&vsparse, &v);
	delete_block_sparse_tensor(&vsparse);

	// dummy virtual bond dimensions are retained
	assert(v.ndim == 3);
	assert(v.dim[0] == 1 && v.dim[2] == 1);

	npy_intp dims[1] = { v.dim[1] };
	PyArrayObject* py_v = (PyArrayObject*)PyArray_SimpleNew(1, dims, numeric_to_numpy_type(v.dtype));
	if (py_v == NULL) {
		delete_dense_tensor(&v);
		PyErr_SetString(PyExc_RuntimeError, "error creating NumPy vector");
		return NULL;
	}
	if (dense_tensor_copy_to_host(&v, PyArray_DATA(py_v)) < 0) {
		delete_dense_tensor(&v);
		Py_DECREF(py_v);
		PyErr_SetString(PyExc_RuntimeError, "error copying tensor entries to host memory");
		return NULL;
	}

	delete_dense_tensor(&v);

	return (PyObject*)py_v;
}


static PyMethodDef PyMPS_methods[] = {
	{
		.ml_name  = "bond_quantum_numbers",
		.ml_meth  = (PyCFunction)PyMPS_bond_quantum_numbers,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Return the quantum numbers of the i-th virtual bond.",
	},
	{
		.ml_name  = "cast_dtype",
		.ml_meth  = (PyCFunction)PyMPS_cast_dtype,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Type-cast the matrix product state tensor entries in-place.\nSyntax: cast_dtype(dtype: str), with dtype one of \"float32\", \"float64\", \"complex64\" or \"complex128\"",
	},
	{
		.ml_name  = "to_statevector",
		.ml_meth  = (PyCFunction)PyMPS_to_statevector,
		.ml_flags = METH_NOARGS,
		.ml_doc   = "Construct the vector representation of the matrix product state on the full Hilbert space.",
	},
	{
		0  // sentinel
	},
};


static PyObject* PyMPS_d(PyMPSObject* self, void* Py_UNUSED(closure))
{
	if (self->mps.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPS has not been initialized yet");
		return NULL;
	}

	return PyLong_FromLong(self->mps.d);
}


static PyObject* PyMPS_symm(PyMPSObject* self, void* Py_UNUSED(closure))
{
	if (self->mps.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPS has not been initialized yet");
		return NULL;
	}

	return PyUnicode_FromString(abelian_symmetry_strings[self->mps.symm]);
}


static PyObject* PyMPS_qsite(PyMPSObject* self, void* Py_UNUSED(closure))
{
	if (self->mps.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPS has not been initialized yet");
		return NULL;
	}

	PyObject* list = PyList_New(self->mps.d);
	if (list == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create list");
		return NULL;
	}
	for (ct_long i = 0; i < self->mps.d; i++) {
		if (PyList_SetItem(list, i, PyLong_FromLong(self->mps.qsite[i])) < 0) {
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "set list item");
			return NULL;
		}
	}

	return list;
}


static PyObject* PyMPS_nsites(PyMPSObject* self, void* Py_UNUSED(closure))
{
	if (self->mps.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPS has not been initialized yet");
		return NULL;
	}

	return PyLong_FromLong(self->mps.nsites);
}


static PyObject* PyMPS_bond_dims(PyMPSObject* self, void* Py_UNUSED(closure))
{
	if (self->mps.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPS has not been initialized yet");
		return NULL;
	}

	PyObject* list = PyList_New(self->mps.nsites + 1);
	if (list == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create list");
		return NULL;
	}
	for (int i = 0; i < self->mps.nsites + 1; i++) {
		if (PyList_SetItem(list, i, PyLong_FromLong(mps_bond_dim(&self->mps, i))) < 0) {
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "set list item");
			return NULL;
		}
	}

	return list;
}


static PyObject* PyMPS_a(PyMPSObject* self, void* Py_UNUSED(closure))
{
	if (self->mps.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPS has not been initialized yet");
		return NULL;
	}

	PyObject* list = PyList_New(self->mps.nsites);
	if (list == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create list");
		return NULL;
	}

	for (int i = 0; i < self->mps.nsites; i++)
	{
		struct dense_tensor ai;
		block_sparse_to_dense_tensor(&self->mps.a[i], &ai);
		assert(ai.ndim == 3);

		npy_intp dims[3] = { ai.dim[0], ai.dim[1], ai.dim[2] };
		PyArrayObject* py_ai = (PyArrayObject*)PyArray_SimpleNew(3, dims, numeric_to_numpy_type(ai.dtype));
		if (py_ai == NULL) {
			delete_dense_tensor(&ai);
			PyErr_SetString(PyExc_RuntimeError, "error creating NumPy array");
			return NULL;
		}
		if (dense_tensor_copy_to_host(&ai, PyArray_DATA(py_ai)) < 0) {
			delete_dense_tensor(&ai);
			Py_DECREF(py_ai);
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "error copying tensor entries to host memory");
			return NULL;
		}

		delete_dense_tensor(&ai);

		if (PyList_SetItem(list, i, (PyObject*)py_ai) < 0) {
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "set list item");
			return NULL;
		}
	}

	return list;
}


static struct PyGetSetDef PyMPS_getset[] = {
	{
		.name    = "d",
		.get     = (getter)PyMPS_d,
		.set     = NULL,
		.doc     = "local physical dimension of each site",
		.closure = NULL,
	},
	{
		.name    = "symm",
		.get     = (getter)PyMPS_symm,
		.set     = NULL,
		.doc     = "symmetry description",
		.closure = NULL,
	},
	{
		.name    = "qsite",
		.get     = (getter)PyMPS_qsite,
		.set     = NULL,
		.doc     = "physical quantum numbers at each site",
		.closure = NULL,
	},
	{
		.name    = "nsites",
		.get     = (getter)PyMPS_nsites,
		.set     = NULL,
		.doc     = "number of sites",
		.closure = NULL,
	},
	{
		.name    = "bond_dims",
		.get     = (getter)PyMPS_bond_dims,
		.set     = NULL,
		.doc     = "virtual bond dimensions",
		.closure = NULL,
	},
	{
		.name    = "a",
		.get     = (getter)PyMPS_a,
		.set     = NULL,
		.doc     = "local tensors",
		.closure = NULL,
	},
	{
		0  // sentinel
	},
};


static PyTypeObject PyMPSType = {
	.ob_base      = PyVarObject_HEAD_INIT(NULL, 0)
	.tp_name      = "chemtensor.MPS",
	.tp_doc       = PyDoc_STR("MPS object"),
	.tp_basicsize = sizeof(PyMPSObject),
	.tp_itemsize  = 0,
	.tp_flags     = Py_TPFLAGS_DEFAULT,
	.tp_new       = PyMPS_new,
	.tp_init      = NULL,
	.tp_dealloc   = (destructor)PyMPS_dealloc,
	.tp_methods   = PyMPS_methods,
	.tp_getset    = PyMPS_getset,
};


//________________________________________________________________________________________________________________________
///
/// \brief Python operator chain object.
///
typedef struct
{
	PyObject_HEAD
	struct op_chain chain;
}
PyOpChainObject;


static PyObject* PyOpChain_new(PyTypeObject* type, PyObject* Py_UNUSED(args), PyObject* Py_UNUSED(kwds))
{
	PyOpChainObject* self = (PyOpChainObject*)type->tp_alloc(type, 0);
	if (self != NULL) {
		memset(&self->chain, 0, sizeof(self->chain));
	}
	return (PyObject*)self;
}


static int PyOpChain_init(PyOpChainObject* self, PyObject* args, PyObject* kwargs)
{
	// list of local operator IDs
	PyObject* py_obj_oids;
	// interleaved bond quantum numbers, including a leading and trailing quantum number
	PyObject* py_obj_qnums;
	// coefficient index
	int cid;
	// first lattice site the operator chain acts on
	int istart = 0;

	// parse input arguments
	char* kwlist[] = { "", "", "", "istart", NULL };
	if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOi|i", kwlist,
			&py_obj_oids,
			&py_obj_qnums,
			&cid,
			&istart)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: OpChain(oids, qnums, cid, istart=0)");
		return -1;
	}

	if (!PySequence_Check(py_obj_oids)) {
		PyErr_SetString(PyExc_SyntaxError, "cannot interpret 'oids' as sequence; syntax: OpChain(oids, qnums, cid, istart=0)");
		return -1;
	}
	if (!PySequence_Check(py_obj_qnums)) {
		PyErr_SetString(PyExc_SyntaxError, "cannot interpret 'qnums' as sequence; syntax: OpChain(oids, qnums, cid, istart=0)");
		return -1;
	}

	const int length = (int)PySequence_Length(py_obj_oids);
	if (length == 0) {
		PyErr_SetString(PyExc_ValueError, "'oids' cannot be an empty sequence; syntax: OpChain(oids, qnums, cid, istart=0)");
		return -1;
	}
	if (PySequence_Length(py_obj_qnums) != length + 1) {
		PyErr_SetString(PyExc_ValueError, "'qnums' must contain one more entry than 'oids' (due to leading and trailing quantum numbers)");
		return -1;
	}

	if (cid < 0) {
		PyErr_SetString(PyExc_ValueError, "'cid' cannot be negative");
		return -1;
	}

	if (istart < 0) {
		PyErr_SetString(PyExc_ValueError, "'istart' cannot be negative");
		return -1;
	}

	allocate_op_chain(length, &self->chain);

	self->chain.cid = cid;
	self->chain.istart = istart;

	for (int i = 0; i < length; i++)
	{
		PyObject* item = PySequence_GetItem(py_obj_oids, i);

		self->chain.oids[i] = (int)PyLong_AsLong(item);
		if (PyErr_Occurred()) {
			PyErr_SetString(PyExc_ValueError, "cannot interpret entry in 'oids' as an integer");
			Py_DECREF(item);
			return -1;
		}

		Py_DECREF(item);
	}

	for (int i = 0; i < length + 1; i++)
	{
		PyObject* item = PySequence_GetItem(py_obj_qnums, i);

		self->chain.qnums[i] = (int)PyLong_AsLong(item);
		if (PyErr_Occurred()) {
			PyErr_SetString(PyExc_ValueError, "cannot interpret entry in 'qnums' as an integer");
			Py_DECREF(item);
			return -1;
		}

		Py_DECREF(item);
	}

	return 0;
}


static void PyOpChain_dealloc(PyOpChainObject* self)
{
	if (self->chain.length > 0) {
		// assuming that the op_chain has been initialized
		delete_op_chain(&self->chain);
	}
	Py_TYPE(self)->tp_free((PyObject*)self);
}


static PyMethodDef PyOpChain_methods[] = {
	{
		0  // sentinel
	},
};


static PyObject* PyOpChain_oids(PyOpChainObject* self, void* Py_UNUSED(closure))
{
	if (self->chain.length == 0) {
		PyErr_SetString(PyExc_ValueError, "OpChain has not been initialized yet");
		return NULL;
	}

	PyObject* list = PyList_New(self->chain.length);
	if (list == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create list");
		return NULL;
	}
	for (int i = 0; i < self->chain.length; i++) {
		if (PyList_SetItem(list, i, PyLong_FromLong(self->chain.oids[i])) < 0) {
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "set list item");
			return NULL;
		}
	}
	return list;
}


static PyObject* PyOpChain_qnums(PyOpChainObject* self, void* Py_UNUSED(closure))
{
	if (self->chain.length == 0) {
		PyErr_SetString(PyExc_ValueError, "OpChain has not been initialized yet");
		return NULL;
	}

	PyObject* list = PyList_New(self->chain.length + 1);
	if (list == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create list");
		return NULL;
	}
	for (int i = 0; i < self->chain.length + 1; i++) {
		if (PyList_SetItem(list, i, PyLong_FromLong(self->chain.qnums[i])) < 0) {
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "set list item");
			return NULL;
		}
	}
	return list;
}


static PyObject* PyOpChain_cid(PyOpChainObject* self, void* Py_UNUSED(closure))
{
	if (self->chain.length == 0) {
		PyErr_SetString(PyExc_ValueError, "OpChain has not been initialized yet");
		return NULL;
	}

	return PyLong_FromLong(self->chain.cid);
}


static PyObject* PyOpChain_length(PyOpChainObject* self, void* Py_UNUSED(closure))
{
	if (self->chain.length == 0) {
		PyErr_SetString(PyExc_ValueError, "OpChain has not been initialized yet");
		return NULL;
	}

	return PyLong_FromLong(self->chain.length);
}


static PyObject* PyOpChain_istart(PyOpChainObject* self, void* Py_UNUSED(closure))
{
	if (self->chain.length == 0) {
		PyErr_SetString(PyExc_ValueError, "OpChain has not been initialized yet");
		return NULL;
	}

	return PyLong_FromLong(self->chain.istart);
}


static struct PyGetSetDef PyOpChain_getset[] = {
	{
		.name    = "oids",
		.get     = (getter)PyOpChain_oids,
		.set     = NULL,
		.doc     = "list of local operator IDs",
		.closure = NULL,
	},
	{
		.name    = "qnums",
		.get     = (getter)PyOpChain_qnums,
		.set     = NULL,
		.doc     = "interleaved bond quantum numbers, including a leading and trailing quantum number",
		.closure = NULL,
	},
	{
		.name    = "cid",
		.get     = (getter)PyOpChain_cid,
		.set     = NULL,
		.doc     = "coefficient index",
		.closure = NULL,
	},
	{
		.name    = "length",
		.get     = (getter)PyOpChain_length,
		.set     = NULL,
		.doc     = "length of the operator chain (number of local operators)",
		.closure = NULL,
	},
	{
		.name    = "istart",
		.get     = (getter)PyOpChain_istart,
		.set     = NULL,
		.doc     = "first lattice site the operator chain acts on",
		.closure = NULL,
	},
	{
		0  // sentinel
	},
};


static PyTypeObject PyOpChainType = {
	.ob_base      = PyVarObject_HEAD_INIT(NULL, 0)
	.tp_name      = "chemtensor.OpChain",
	.tp_doc       = PyDoc_STR("OpChain object"),
	.tp_basicsize = sizeof(PyOpChainObject),
	.tp_itemsize  = 0,
	.tp_flags     = Py_TPFLAGS_DEFAULT,
	.tp_new       = PyOpChain_new,
	.tp_init      = (initproc)PyOpChain_init,
	.tp_dealloc   = (destructor)PyOpChain_dealloc,
	.tp_methods   = PyOpChain_methods,
	.tp_getset    = PyOpChain_getset,
};


//________________________________________________________________________________________________________________________
///
/// \brief Python MPO object.
///
typedef struct
{
	PyObject_HEAD
	// storing both an MPO assembly and the corresponding MPO
	struct mpo_assembly assembly;
	struct mpo mpo;
}
PyMPOObject;


static PyObject* PyMPO_new(PyTypeObject* type, PyObject* Py_UNUSED(args), PyObject* Py_UNUSED(kwds))
{
	PyMPOObject* self = (PyMPOObject*)type->tp_alloc(type, 0);
	if (self != NULL) {
		memset(&self->assembly, 0, sizeof(self->assembly));
		memset(&self->mpo,      0, sizeof(self->mpo));
	}
	return (PyObject*)self;
}


static void PyMPO_dealloc(PyMPOObject* self)
{
	if (self->mpo.a != NULL) {
		// assuming that the MPO has been initialized
		delete_mpo(&self->mpo);
	}
	if (self->assembly.d != 0) {
		// assuming that the MPO assembly has been initialized
		delete_mpo_assembly(&self->assembly);
	}
	Py_TYPE(self)->tp_free((PyObject*)self);
}


static PyObject* PyMPO_bond_quantum_numbers(PyMPOObject* self, PyObject* args)
{
	if (self->mpo.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPO has not been initialized yet");
		return NULL;
	}

	// bond index
	int i;
	if (!PyArg_ParseTuple(args, "i", &i)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: bond_quantum_numbers(i: int)");
		return NULL;
	}

	if (i < 0 || i >= self->mpo.nsites + 1) {
		char msg[1024];
		sprintf(msg, "invalid bond index i = %i, must be in the range 0 <= i < nsites + 1 with nsites = %i", i, self->mpo.nsites);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	const ct_long bond_dim = mpo_bond_dim(&self->mpo, i);
	const qnumber* qnums = (i < self->mpo.nsites) ? self->mpo.a[i].axis_qnums_logical[0] : self->mpo.a[self->mpo.nsites - 1].axis_qnums_logical[3];

	PyObject* list = PyList_New(bond_dim);
	if (list == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create list");
		return NULL;
	}
	for (ct_long j = 0; j < bond_dim; j++) {
		if (PyList_SetItem(list, j, PyLong_FromLong(qnums[j])) < 0) {
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "set list item");
			return NULL;
		}
	}

	return list;
}


static PyObject* PyMPO_cast_dtype(PyMPOObject* self, PyObject* args)
{
	if (self->mpo.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPO has not been initialized yet");
		return NULL;
	}

	const char* dtype_string;
	if (!PyArg_ParseTuple(args, "s", &dtype_string)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: cast_dtype(dtype)");
		return NULL;
	}
	enum numeric_type dtype;
	if (parse_data_type(dtype_string, "unrecognized 'dtype' argument", &dtype) < 0) {
		return NULL;
	}

	if (warn_complex_to_real_cast(self->mpo.a[0].dtype, dtype) < 0) {
		return NULL;
	}

	mpo_assembly_cast_dtype(&self->assembly, dtype);
	mpo_cast_dtype(&self->mpo, dtype);

	Py_RETURN_NONE;
}


static PyObject* PyMPO_to_matrix(PyMPOObject* self, PyObject* Py_UNUSED(args))
{
	if (self->mpo.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPO has not been initialized yet");
		return NULL;
	}

	// return matrix representation of MPO as dense NumPy array (not using sparsity structure for simplicity)
	struct block_sparse_tensor msparse;
	mpo_to_matrix(&self->mpo, &msparse);
	// convert to dense tensor
	struct dense_tensor mat;
	block_sparse_to_dense_tensor(&msparse, &mat);
	delete_block_sparse_tensor(&msparse);

	// dummy virtual bond dimensions are retained
	assert(mat.ndim == 4);
	assert(mat.dim[0] == 1 && mat.dim[3] == 1);

	npy_intp dims[2] = { mat.dim[1], mat.dim[2] };
	PyArrayObject* py_mat = (PyArrayObject*)PyArray_SimpleNew(2, dims, numeric_to_numpy_type(mat.dtype));
	if (py_mat == NULL) {
		delete_dense_tensor(&mat);
		PyErr_SetString(PyExc_RuntimeError, "error creating NumPy matrix");
		return NULL;
	}
	if (dense_tensor_copy_to_host(&mat, PyArray_DATA(py_mat)) < 0) {
		delete_dense_tensor(&mat);
		Py_DECREF(py_mat);
		PyErr_SetString(PyExc_RuntimeError, "error copying tensor entries to host memory");
		return NULL;
	}

	delete_dense_tensor(&mat);

	return (PyObject*)py_mat;
}


static PyMethodDef PyMPO_methods[] = {
	{
		.ml_name  = "bond_quantum_numbers",
		.ml_meth  = (PyCFunction)PyMPO_bond_quantum_numbers,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Return the quantum numbers of the i-th virtual bond.",
	},
	{
		.ml_name  = "cast_dtype",
		.ml_meth  = (PyCFunction)PyMPO_cast_dtype,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Type-cast the matrix product operator tensor entries and coefficients in-place.\nSyntax: cast_dtype(dtype: str), with dtype one of \"float32\", \"float64\", \"complex64\" or \"complex128\"",
	},
	{
		.ml_name  = "to_matrix",
		.ml_meth  = (PyCFunction)PyMPO_to_matrix,
		.ml_flags = METH_NOARGS,
		.ml_doc   = "Construct the (dense) matrix representation of the matrix product operator on the full Hilbert space.",
	},
	{
		0  // sentinel
	},
};


static PyObject* PyMPO_d(PyMPOObject* self, void* Py_UNUSED(closure))
{
	if (self->mpo.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPO has not been initialized yet");
		return NULL;
	}

	return PyLong_FromLong(self->mpo.d);
}


static PyObject* PyMPO_symm(PyMPOObject* self, void* Py_UNUSED(closure))
{
	if (self->mpo.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPO has not been initialized yet");
		return NULL;
	}

	return PyUnicode_FromString(abelian_symmetry_strings[self->mpo.symm]);
}


static PyObject* PyMPO_qsite(PyMPOObject* self, void* Py_UNUSED(closure))
{
	if (self->mpo.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPO has not been initialized yet");
		return NULL;
	}

	PyObject* list = PyList_New(self->mpo.d);
	if (list == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create list");
		return NULL;
	}
	for (ct_long i = 0; i < self->mpo.d; i++) {
		if (PyList_SetItem(list, i, PyLong_FromLong(self->mpo.qsite[i])) < 0) {
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "set list item");
			return NULL;
		}
	}

	return list;
}


static PyObject* PyMPO_nsites(PyMPOObject* self, void* Py_UNUSED(closure))
{
	if (self->mpo.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPO has not been initialized yet");
		return NULL;
	}

	return PyLong_FromLong(self->mpo.nsites);
}


static PyObject* PyMPO_bond_dims(PyMPOObject* self, void* Py_UNUSED(closure))
{
	if (self->mpo.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPO has not been initialized yet");
		return NULL;
	}

	PyObject* list = PyList_New(self->mpo.nsites + 1);
	if (list == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create list");
		return NULL;
	}
	for (int i = 0; i < self->mpo.nsites + 1; i++) {
		if (PyList_SetItem(list, i, PyLong_FromLong(mpo_bond_dim(&self->mpo, i))) < 0) {
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "set list item");
			return NULL;
		}
	}

	return list;
}


static PyObject* PyMPO_a(PyMPOObject* self, void* Py_UNUSED(closure))
{
	if (self->mpo.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPO has not been initialized yet");
		return NULL;
	}

	PyObject* list = PyList_New(self->mpo.nsites);
	if (list == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create list");
		return NULL;
	}

	for (int i = 0; i < self->mpo.nsites; i++)
	{
		struct dense_tensor ai;
		block_sparse_to_dense_tensor(&self->mpo.a[i], &ai);
		assert(ai.ndim == 4);

		npy_intp dims[4] = { ai.dim[0], ai.dim[1], ai.dim[2], ai.dim[3] };
		PyArrayObject* py_ai = (PyArrayObject*)PyArray_SimpleNew(4, dims, numeric_to_numpy_type(ai.dtype));
		if (py_ai == NULL) {
			delete_dense_tensor(&ai);
			PyErr_SetString(PyExc_RuntimeError, "error creating NumPy array");
			return NULL;
		}
		if (dense_tensor_copy_to_host(&ai, PyArray_DATA(py_ai)) < 0) {
			delete_dense_tensor(&ai);
			Py_DECREF(py_ai);
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "error copying tensor entries to host memory");
			return NULL;
		}

		delete_dense_tensor(&ai);

		if (PyList_SetItem(list, i, (PyObject*)py_ai) < 0) {
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "set list item");
			return NULL;
		}
	}

	return list;
}


static PyObject* PyMPO_coeffmap(PyMPOObject* self, void* Py_UNUSED(closure))
{
	if (self->assembly.d == 0) {
		PyErr_SetString(PyExc_ValueError, "MPO has not been initialized yet");
		return NULL;
	}
	if ((self->assembly.num_coeffs < 2) || (self->assembly.coeffmap == NULL)) {
		PyErr_SetString(PyExc_RuntimeError, "PyMPO object is internally inconsistent");
		return NULL;
	}

	npy_intp dims[1] = { self->assembly.num_coeffs };
	PyArrayObject* py_coeffmap = (PyArrayObject*)PyArray_SimpleNew(1, dims, numeric_to_numpy_type(self->assembly.dtype));
	if (py_coeffmap == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "error creating NumPy vector");
		return NULL;
	}
	memcpy(PyArray_DATA(py_coeffmap), self->assembly.coeffmap, self->assembly.num_coeffs * sizeof_numeric_type(self->assembly.dtype));

	return (PyObject*)py_coeffmap;
}


static int PyMPO_set_coeffmap(PyMPOObject* self, PyObject* arg, void* Py_UNUSED(closure))
{
	if (self->assembly.d == 0) {
		PyErr_SetString(PyExc_ValueError, "MPO has not been initialized yet");
		return -1;
	}
	if ((self->assembly.num_coeffs < 2) || (self->assembly.coeffmap == NULL)) {
		PyErr_SetString(PyExc_RuntimeError, "PyMPO object is internally inconsistent");
		return -1;
	}

	// convert input argument to NumPy array
	PyArrayObject* py_coeffmap = (PyArrayObject*)PyArray_ContiguousFromObject(arg, numeric_to_numpy_type(self->assembly.dtype), 1, 1);
	if (py_coeffmap == NULL) {
		PyErr_SetString(PyExc_ValueError, "converting input argument to a NumPy array with appropriate data type failed");
		return -1;
	}
	if (PyArray_NDIM(py_coeffmap) != 1) {
		PyErr_SetString(PyExc_ValueError, "expecting a one-dimensional NumPy array");
		Py_DECREF(py_coeffmap);
		return -1;
	}
	if (PyArray_DIM(py_coeffmap, 0) != self->assembly.num_coeffs) {
		char msg[1024];
		sprintf(msg, "number of coefficients cannot change: expecting %i coefficients, received %li", self->assembly.num_coeffs, PyArray_DIM(py_coeffmap, 0));
		PyErr_SetString(PyExc_ValueError, msg);
		Py_DECREF(py_coeffmap);
		return -1;
	}

	// first two entries must always be 0 and 1
	switch (self->assembly.dtype)
	{
		case CT_SINGLE_REAL:
		{
			const float* data = (float*)PyArray_DATA(py_coeffmap);
			if ((data[0] != 0) || (data[1] != 1)) {
				char msg[1024];
				sprintf(msg, "first two coefficients must always be 0 and 1, received %g and %g", data[0], data[1]);
				PyErr_SetString(PyExc_ValueError, msg);
				Py_DECREF(py_coeffmap);
				return -1;
			}
			break;
		}
		case CT_DOUBLE_REAL:
		{
			const double* data = (double*)PyArray_DATA(py_coeffmap);
			if ((data[0] != 0) || (data[1] != 1)) {
				char msg[1024];
				sprintf(msg, "first two coefficients must always be 0 and 1, received %g and %g", data[0], data[1]);
				PyErr_SetString(PyExc_ValueError, msg);
				Py_DECREF(py_coeffmap);
				return -1;
			}
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			const scomplex* data = (scomplex*)PyArray_DATA(py_coeffmap);
			if ((data[0] != 0) || (data[1] != 1)) {
				char msg[1024];
				sprintf(msg, "first two coefficients must always be 0 and 1, received %g%+gi and %g%+gi", crealf(data[0]), cimagf(data[0]), crealf(data[1]), cimagf(data[1]));
				PyErr_SetString(PyExc_ValueError, msg);
				Py_DECREF(py_coeffmap);
				return -1;
			}
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			const dcomplex* data = (dcomplex*)PyArray_DATA(py_coeffmap);
			if ((data[0] != 0) || (data[1] != 1)) {
				char msg[1024];
				sprintf(msg, "first two coefficients must always be 0 and 1, received %g%+gi and %g%+gi", creal(data[0]), cimag(data[0]), creal(data[1]), cimag(data[1]));
				PyErr_SetString(PyExc_ValueError, msg);
				Py_DECREF(py_coeffmap);
				return -1;
			}
			break;
		}
		default:
		{
			// unknown data type
			PyErr_SetString(PyExc_RuntimeError, "PyMPO object has an unknown internal data type");
			return -1;
		}
	}

	// actually copy the new coefficients
	memcpy(self->assembly.coeffmap, PyArray_DATA(py_coeffmap), self->assembly.num_coeffs * sizeof_numeric_type(self->assembly.dtype));
	// regenerate the MPO
	mpo_from_assembly(&self->assembly, &self->mpo);

	Py_DECREF(py_coeffmap);

	return 0;
}


static struct PyGetSetDef PyMPO_getset[] = {
	{
		.name    = "d",
		.get     = (getter)PyMPO_d,
		.set     = NULL,
		.doc     = "local physical dimension of each site",
		.closure = NULL,
	},
	{
		.name    = "symm",
		.get     = (getter)PyMPO_symm,
		.set     = NULL,
		.doc     = "symmetry description",
		.closure = NULL,
	},
	{
		.name    = "qsite",
		.get     = (getter)PyMPO_qsite,
		.set     = NULL,
		.doc     = "physical quantum numbers at each site",
		.closure = NULL,
	},
	{
		.name    = "nsites",
		.get     = (getter)PyMPO_nsites,
		.set     = NULL,
		.doc     = "number of sites",
		.closure = NULL,
	},
	{
		.name    = "bond_dims",
		.get     = (getter)PyMPO_bond_dims,
		.set     = NULL,
		.doc     = "virtual bond dimensions",
		.closure = NULL,
	},
	{
		.name    = "a",
		.get     = (getter)PyMPO_a,
		.set     = NULL,
		.doc     = "local tensors",
		.closure = NULL,
	},
	{
		.name    = "coeffmap",
		.get     = (getter)PyMPO_coeffmap,
		.set     = (setter)PyMPO_set_coeffmap,
		.doc     = "internal coefficient map of the MPO",
		.closure = NULL,
	},
	{
		0  // sentinel
	},
};


static PyTypeObject PyMPOType = {
	.ob_base      = PyVarObject_HEAD_INIT(NULL, 0)
	.tp_name      = "chemtensor.MPO",
	.tp_doc       = PyDoc_STR("MPO object"),
	.tp_basicsize = sizeof(PyMPOObject),
	.tp_itemsize  = 0,
	.tp_flags     = Py_TPFLAGS_DEFAULT,
	.tp_new       = PyMPO_new,
	.tp_init      = NULL,
	.tp_dealloc   = (destructor)PyMPO_dealloc,
	.tp_methods   = PyMPO_methods,
	.tp_getset    = PyMPO_getset,
};


//________________________________________________________________________________________________________________________
///
/// \brief Python TTNS object.
///
typedef struct
{
	PyObject_HEAD
	struct ttns ttns;
}
PyTTNSObject;


static PyObject* PyTTNS_new(PyTypeObject* type, PyObject* Py_UNUSED(args), PyObject* Py_UNUSED(kwds))
{
	PyTTNSObject* self = (PyTTNSObject*)type->tp_alloc(type, 0);
	if (self != NULL) {
		memset(&self->ttns, 0, sizeof(self->ttns));
	}
	return (PyObject*)self;
}


static void PyTTNS_dealloc(PyTTNSObject* self)
{
	if (self->ttns.a != NULL) {
		// assuming that the TTNS has been initialized
		delete_ttns(&self->ttns);
	}
	Py_TYPE(self)->tp_free((PyObject*)self);
}


static PyObject* PyTTNS_local_dimension(PyTTNSObject* self, PyObject* args)
{
	if (self->ttns.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNS has not been initialized yet");
		return NULL;
	}

	const int nsites = self->ttns.topology.num_nodes;

	int i;
	if (!PyArg_ParseTuple(args, "i", &i)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: local_dimension(i: int)");
		return NULL;
	}
	if (i < 0 || i >= nsites) {
		PyErr_SetString(PyExc_ValueError, "site index 'i' is out of range");
		return NULL;
	}

	return PyLong_FromLong(ttns_local_dimension(&self->ttns, i));
}


static PyObject* PyTTNS_bond_dim(PyTTNSObject* self, PyObject* args)
{
	if (self->ttns.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNS has not been initialized yet");
		return NULL;
	}

	const int nsites = self->ttns.topology.num_nodes;

	int i, j;
	if (!PyArg_ParseTuple(args, "ii", &i, &j)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: bond_dim(i: int, j: int)");
		return NULL;
	}
	if (i == j) {
		PyErr_SetString(PyExc_ValueError, "site indices cannot be equal");
		return NULL;
	}
	if (i < 0 || i >= nsites) {
		PyErr_SetString(PyExc_ValueError, "site index 'i' is out of range");
		return NULL;
	}
	if (j < 0 || j >= nsites) {
		PyErr_SetString(PyExc_ValueError, "site index 'j' is out of range");
		return NULL;
	}
	bool is_neighbor = false;
	for (int n = 0; n < self->ttns.topology.num_neighbors[i]; n++) {
		if (self->ttns.topology.neighbor_map[i][n] == j) {
			is_neighbor = true;
			break;
		}
	}
	if (!is_neighbor) {
		char msg[1024];
		sprintf(msg, "sites '%i' and '%i' are not neighbors in the tree topology", i, j);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	const int i_ax = ttns_tensor_bond_axis_index(&self->ttns.topology, i, j);
	if (i_ax == -1) {
		PyErr_SetString(PyExc_ValueError, "internal error finding bond axis index");
		return NULL;
	}
	assert(0 <= i_ax && i_ax < self->ttns.a[i].ndim);

	return PyLong_FromLong(self->ttns.a[i].dim_logical[i_ax]);
}


static PyObject* PyTTNS_bond_quantum_numbers(PyTTNSObject* self, PyObject* args)
{
	if (self->ttns.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNS has not been initialized yet");
		return NULL;
	}

	const int nsites = self->ttns.topology.num_nodes;

	int i, j;
	if (!PyArg_ParseTuple(args, "ii", &i, &j)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: bond_quantum_numbers(i: int, j: int)");
		return NULL;
	}
	if (i == j) {
		PyErr_SetString(PyExc_ValueError, "site indices cannot be equal");
		return NULL;
	}
	if (i < 0 || i >= nsites) {
		PyErr_SetString(PyExc_ValueError, "site index 'i' is out of range");
		return NULL;
	}
	if (j < 0 || j >= nsites) {
		PyErr_SetString(PyExc_ValueError, "site index 'j' is out of range");
		return NULL;
	}
	bool is_neighbor = false;
	for (int n = 0; n < self->ttns.topology.num_neighbors[i]; n++) {
		if (self->ttns.topology.neighbor_map[i][n] == j) {
			is_neighbor = true;
			break;
		}
	}
	if (!is_neighbor) {
		char msg[1024];
		sprintf(msg, "sites '%i' and '%i' are not neighbors in the tree topology", i, j);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	const int i_ax = ttns_tensor_bond_axis_index(&self->ttns.topology, i, j);
	if (i_ax == -1) {
		PyErr_SetString(PyExc_ValueError, "internal error finding bond axis index");
		return NULL;
	}
	assert(0 <= i_ax && i_ax < self->ttns.a[i].ndim);

	const ct_long bond_dim = self->ttns.a[i].dim_logical[i_ax];
	PyObject* list = PyList_New(bond_dim);
	if (list == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create list");
		return NULL;
	}
	const qnumber* qnums = self->ttns.a[i].axis_qnums_logical[i_ax];
	for (ct_long k = 0; k < bond_dim; k++) {
		if (PyList_SetItem(list, k, PyLong_FromLong(qnums[k])) < 0) {
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "set list item");
			return NULL;
		}
	}

	return list;
}


static PyObject* PyTTNS_cast_dtype(PyTTNSObject* self, PyObject* args)
{
	if (self->ttns.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNS has not been initialized yet");
		return NULL;
	}

	const char* dtype_string;
	if (!PyArg_ParseTuple(args, "s", &dtype_string)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: cast_dtype(dtype)");
		return NULL;
	}
	enum numeric_type dtype;
	if (parse_data_type(dtype_string, "unrecognized 'dtype' argument", &dtype) < 0) {
		return NULL;
	}

	if (warn_complex_to_real_cast(self->ttns.a[0].dtype, dtype) < 0) {
		return NULL;
	}

	ttns_cast_dtype(&self->ttns, dtype);

	Py_RETURN_NONE;
}


static PyObject* PyTTNS_to_statevector(PyTTNSObject* self, PyObject* Py_UNUSED(args))
{
	if (self->ttns.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNS has not been initialized yet");
		return NULL;
	}

	// return vector representation of TTNS as dense NumPy array
	struct block_sparse_tensor vsparse;
	ttns_to_statevector(&self->ttns, &vsparse);
	// convert to dense tensor
	struct dense_tensor v;
	block_sparse_to_dense_tensor(&vsparse, &v);
	delete_block_sparse_tensor(&vsparse);

	// dummy virtual bond dimension is retained
	assert(v.ndim == 2);
	assert(v.dim[1] == 1);

	npy_intp dims[1] = { v.dim[0] };
	PyArrayObject* py_v = (PyArrayObject*)PyArray_SimpleNew(1, dims, numeric_to_numpy_type(v.dtype));
	if (py_v == NULL) {
		delete_dense_tensor(&v);
		PyErr_SetString(PyExc_RuntimeError, "error creating NumPy vector");
		return NULL;
	}
	if (dense_tensor_copy_to_host(&v, PyArray_DATA(py_v)) < 0) {
		delete_dense_tensor(&v);
		Py_DECREF(py_v);
		PyErr_SetString(PyExc_RuntimeError, "error copying tensor entries to host memory");
		return NULL;
	}

	delete_dense_tensor(&v);

	return (PyObject*)py_v;
}


static PyMethodDef PyTTNS_methods[] = {
	{
		.ml_name  = "local_dimension",
		.ml_meth  = (PyCFunction)PyTTNS_local_dimension,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Return the local physical dimension at a site.",
	},
	{
		.ml_name  = "bond_dim",
		.ml_meth  = (PyCFunction)PyTTNS_bond_dim,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Return the dimension of the virtual bond between two neighboring sites.",
	},
	{
		.ml_name  = "bond_quantum_numbers",
		.ml_meth  = (PyCFunction)PyTTNS_bond_quantum_numbers,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Return the quantum numbers of the virtual bond between two neighboring sites.",
	},
	{
		.ml_name  = "cast_dtype",
		.ml_meth  = (PyCFunction)PyTTNS_cast_dtype,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Type-cast the tree tensor network state tensor entries in-place.\nSyntax: cast_dtype(dtype: str), with dtype one of \"float32\", \"float64\", \"complex64\" or \"complex128\"",
	},
	{
		.ml_name  = "to_statevector",
		.ml_meth  = (PyCFunction)PyTTNS_to_statevector,
		.ml_flags = METH_NOARGS,
		.ml_doc   = "Construct the vector representation of the tree tensor networks state on the full Hilbert space.",
	},
	{
		0  // sentinel
	},
};


static PyObject* PyTTNS_symm(PyTTNSObject* self, void* Py_UNUSED(closure))
{
	if (self->ttns.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNS has not been initialized yet");
		return NULL;
	}

	return PyUnicode_FromString(abelian_symmetry_strings[self->ttns.symm]);
}


static PyObject* PyTTNS_quantum_number_sector(PyTTNSObject* self, void* Py_UNUSED(closure))
{
	if (self->ttns.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNS has not been initialized yet");
		return NULL;
	}

	return PyLong_FromLong(ttns_quantum_number_sector(&self->ttns));
}


static PyObject* PyTTNS_nsites(PyTTNSObject* self, void* Py_UNUSED(closure))
{
	if (self->ttns.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNS has not been initialized yet");
		return NULL;
	}

	return PyLong_FromLong(self->ttns.nsites_physical + self->ttns.nsites_branching);
}


static PyObject* PyTTNS_nsites_physical(PyTTNSObject* self, void* Py_UNUSED(closure))
{
	if (self->ttns.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNS has not been initialized yet");
		return NULL;
	}

	return PyLong_FromLong(self->ttns.nsites_physical);
}


static PyObject* PyTTNS_nsites_branching(PyTTNSObject* self, void* Py_UNUSED(closure))
{
	if (self->ttns.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNS has not been initialized yet");
		return NULL;
	}

	return PyLong_FromLong(self->ttns.nsites_branching);
}


static PyObject* PyTTNS_max_bond_dim(PyTTNSObject* self, void* Py_UNUSED(closure))
{
	if (self->ttns.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNS has not been initialized yet");
		return NULL;
	}

	return PyLong_FromLong(ttns_maximum_bond_dimension(&self->ttns));
}


static PyObject* PyTTNS_a(PyTTNSObject* self, void* Py_UNUSED(closure))
{
	if (self->ttns.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNS has not been initialized yet");
		return NULL;
	}

	const int nsites = self->ttns.topology.num_nodes;

	PyObject* list = PyList_New(nsites);
	if (list == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create list");
		return NULL;
	}

	for (int i = 0; i < nsites; i++)
	{
		struct dense_tensor ai;
		block_sparse_to_dense_tensor(&self->ttns.a[i], &ai);

		npy_intp* dims = ct_malloc(ai.ndim * sizeof(npy_intp));
		for (int j = 0; j < ai.ndim; j++) {
			dims[j] = ai.dim[j];
		}
		PyArrayObject* py_ai = (PyArrayObject*)PyArray_SimpleNew(ai.ndim, dims, numeric_to_numpy_type(ai.dtype));
		ct_free(dims);
		if (py_ai == NULL) {
			delete_dense_tensor(&ai);
			PyErr_SetString(PyExc_RuntimeError, "error creating NumPy array");
			return NULL;
		}
		if (dense_tensor_copy_to_host(&ai, PyArray_DATA(py_ai)) < 0) {
			delete_dense_tensor(&ai);
			Py_DECREF(py_ai);
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "error copying tensor entries to host memory");
			return NULL;
		}

		delete_dense_tensor(&ai);

		if (PyList_SetItem(list, i, (PyObject*)py_ai) < 0) {
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "set list item");
			return NULL;
		}
	}

	return list;
}


static struct PyGetSetDef PyTTNS_getset[] = {
	{
		.name    = "symm",
		.get     = (getter)PyTTNS_symm,
		.set     = NULL,
		.doc     = "symmetry description",
		.closure = NULL,
	},
	{
		.name    = "quantum_number_sector",
		.get     = (getter)PyTTNS_quantum_number_sector,
		.set     = NULL,
		.doc     = "quantum number sector",
		.closure = NULL,
	},
	{
		.name    = "nsites",
		.get     = (getter)PyTTNS_nsites,
		.set     = NULL,
		.doc     = "number of sites",
		.closure = NULL,
	},
	{
		.name    = "nsites_physical",
		.get     = (getter)PyTTNS_nsites_physical,
		.set     = NULL,
		.doc     = "number of physical sites",
		.closure = NULL,
	},
	{
		.name    = "nsites_branching",
		.get     = (getter)PyTTNS_nsites_branching,
		.set     = NULL,
		.doc     = "number of branching sites",
		.closure = NULL,
	},
	{
		.name    = "max_bond_dim",
		.get     = (getter)PyTTNS_max_bond_dim,
		.set     = NULL,
		.doc     = "maximum virtual bond dimension",
		.closure = NULL,
	},
	{
		.name    = "a",
		.get     = (getter)PyTTNS_a,
		.set     = NULL,
		.doc     = "local tensors",
		.closure = NULL,
	},
	{
		0  // sentinel
	},
};


static PyTypeObject PyTTNSType = {
	.ob_base      = PyVarObject_HEAD_INIT(NULL, 0)
	.tp_name      = "chemtensor.TTNS",
	.tp_doc       = PyDoc_STR("TTNS object"),
	.tp_basicsize = sizeof(PyTTNSObject),
	.tp_itemsize  = 0,
	.tp_flags     = Py_TPFLAGS_DEFAULT,
	.tp_new       = PyTTNS_new,
	.tp_init      = NULL,
	.tp_dealloc   = (destructor)PyTTNS_dealloc,
	.tp_methods   = PyTTNS_methods,
	.tp_getset    = PyTTNS_getset,
};


//________________________________________________________________________________________________________________________
///
/// \brief Python TTNO object.
///
typedef struct
{
	PyObject_HEAD
	// storing both a TTNO assembly and the corresponding TTNO
	struct ttno_assembly assembly;
	struct ttno ttno;
}
PyTTNOObject;


static PyObject* PyTTNO_new(PyTypeObject* type, PyObject* Py_UNUSED(args), PyObject* Py_UNUSED(kwds))
{
	PyTTNOObject* self = (PyTTNOObject*)type->tp_alloc(type, 0);
	if (self != NULL) {
		memset(&self->assembly, 0, sizeof(self->assembly));
		memset(&self->ttno,     0, sizeof(self->ttno));
	}
	return (PyObject*)self;
}


static void PyTTNO_dealloc(PyTTNOObject* self)
{
	if (self->ttno.a != NULL) {
		// assuming that the TTNO has been initialized
		delete_ttno(&self->ttno);
	}
	if (self->assembly.d != 0) {
		// assuming that the TTNO assembly has been initialized
		delete_ttno_assembly(&self->assembly);
	}
	Py_TYPE(self)->tp_free((PyObject*)self);
}


static PyObject* PyTTNO_bond_dim(PyTTNOObject* self, PyObject* args)
{
	if (self->ttno.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNO has not been initialized yet");
		return NULL;
	}

	const int nsites = self->ttno.topology.num_nodes;

	int i, j;
	if (!PyArg_ParseTuple(args, "ii", &i, &j)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: bond_dim(i: int, j: int)");
		return NULL;
	}
	if (i == j) {
		PyErr_SetString(PyExc_ValueError, "site indices cannot be equal");
		return NULL;
	}
	if (i < 0 || i >= nsites) {
		PyErr_SetString(PyExc_ValueError, "site index 'i' is out of range");
		return NULL;
	}
	if (j < 0 || j >= nsites) {
		PyErr_SetString(PyExc_ValueError, "site index 'j' is out of range");
		return NULL;
	}
	bool is_neighbor = false;
	for (int n = 0; n < self->ttno.topology.num_neighbors[i]; n++) {
		if (self->ttno.topology.neighbor_map[i][n] == j) {
			is_neighbor = true;
			break;
		}
	}
	if (!is_neighbor) {
		char msg[1024];
		sprintf(msg, "sites '%i' and '%i' are not neighbors in the tree topology", i, j);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	// bond index
	const int iv = (i < j ? (i*nsites + j) : (j*nsites + i));

	return PyLong_FromLong(self->assembly.graph.num_verts[iv]);
}


static PyObject* PyTTNO_bond_quantum_numbers(PyTTNOObject* self, PyObject* args)
{
	if (self->ttno.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNO has not been initialized yet");
		return NULL;
	}

	const int nsites = self->ttno.topology.num_nodes;

	int i, j;
	if (!PyArg_ParseTuple(args, "ii", &i, &j)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: bond_quantum_numbers(i: int, j: int)");
		return NULL;
	}
	if (i == j) {
		PyErr_SetString(PyExc_ValueError, "site indices cannot be equal");
		return NULL;
	}
	if (i < 0 || i >= nsites) {
		PyErr_SetString(PyExc_ValueError, "site index 'i' is out of range");
		return NULL;
	}
	if (j < 0 || j >= nsites) {
		PyErr_SetString(PyExc_ValueError, "site index 'j' is out of range");
		return NULL;
	}
	bool is_neighbor = false;
	for (int n = 0; n < self->ttno.topology.num_neighbors[i]; n++) {
		if (self->ttno.topology.neighbor_map[i][n] == j) {
			is_neighbor = true;
			break;
		}
	}
	if (!is_neighbor) {
		char msg[1024];
		sprintf(msg, "sites '%i' and '%i' are not neighbors in the tree topology", i, j);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	// bond index
	const int iv = (i < j ? (i*nsites + j) : (j*nsites + i));

	PyObject* list = PyList_New(self->assembly.graph.num_verts[iv]);
	if (list == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create list");
		return NULL;
	}
	for (int n = 0; n < self->assembly.graph.num_verts[iv]; n++) {
		if (PyList_SetItem(list, n, PyLong_FromLong(self->assembly.graph.verts[iv][n].qnum)) < 0) {
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "set list item");
			return NULL;
		}
	}

	return list;
}


static PyObject* PyTTNO_cast_dtype(PyTTNOObject* self, PyObject* args)
{
	if (self->ttno.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNO has not been initialized yet");
		return NULL;
	}

	const char* dtype_string;
	if (!PyArg_ParseTuple(args, "s", &dtype_string)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: cast_dtype(dtype)");
		return NULL;
	}
	enum numeric_type dtype;
	if (parse_data_type(dtype_string, "unrecognized 'dtype' argument", &dtype) < 0) {
		return NULL;
	}

	if (warn_complex_to_real_cast(self->ttno.a[0].dtype, dtype) < 0) {
		return NULL;
	}

	ttno_assembly_cast_dtype(&self->assembly, dtype);
	ttno_cast_dtype(&self->ttno, dtype);

	Py_RETURN_NONE;
}


static PyObject* PyTTNO_to_matrix(PyTTNOObject* self, PyObject* Py_UNUSED(args))
{
	if (self->ttno.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNO has not been initialized yet");
		return NULL;
	}

	// return matrix representation of TTNO as dense NumPy array (not using sparsity structure for simplicity)
	struct block_sparse_tensor msparse;
	ttno_to_matrix(&self->ttno, &msparse);
	// convert to dense tensor
	struct dense_tensor mat;
	block_sparse_to_dense_tensor(&msparse, &mat);
	delete_block_sparse_tensor(&msparse);

	npy_intp* dims = ct_malloc(mat.ndim * sizeof(npy_intp));
	for (int i = 0; i < mat.ndim; i++) {
		dims[i] = mat.dim[i];  // not using memcpy here since integer sizes can be different
	}
	PyArrayObject* py_mat = (PyArrayObject*)PyArray_SimpleNew(mat.ndim, dims, numeric_to_numpy_type(mat.dtype));
	if (py_mat == NULL) {
		delete_dense_tensor(&mat);
		PyErr_SetString(PyExc_RuntimeError, "error creating NumPy matrix");
		return NULL;
	}
	if (dense_tensor_copy_to_host(&mat, PyArray_DATA(py_mat)) < 0) {
		delete_dense_tensor(&mat);
		Py_DECREF(py_mat);
		ct_free(dims);
		PyErr_SetString(PyExc_RuntimeError, "error copying tensor entries to host memory");
		return NULL;
	}

	ct_free(dims);
	delete_dense_tensor(&mat);

	return (PyObject*)py_mat;
}


static PyMethodDef PyTTNO_methods[] = {
	{
		.ml_name  = "bond_dim",
		.ml_meth  = (PyCFunction)PyTTNO_bond_dim,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Return the dimension of the virtual bond between two neighboring sites.",
	},
	{
		.ml_name  = "bond_quantum_numbers",
		.ml_meth  = (PyCFunction)PyTTNO_bond_quantum_numbers,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Return the quantum numbers of the virtual bond between two neighboring sites.",
	},
	{
		.ml_name  = "cast_dtype",
		.ml_meth  = (PyCFunction)PyTTNO_cast_dtype,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Type-cast the tree tensor network operator tensor entries and coefficients in-place.\nSyntax: cast_dtype(dtype: str), with dtype one of \"float32\", \"float64\", \"complex64\" or \"complex128\"",
	},
	{
		.ml_name  = "to_matrix",
		.ml_meth  = (PyCFunction)PyTTNO_to_matrix,
		.ml_flags = METH_NOARGS,
		.ml_doc   = "Construct the (dense) matrix representation of the matrix product operator on the full Hilbert space.",
	},
	{
		0  // sentinel
	},
};


static PyObject* PyTTNO_d(PyTTNOObject* self, void* Py_UNUSED(closure))
{
	if (self->ttno.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNO has not been initialized yet");
		return NULL;
	}

	return PyLong_FromLong(self->ttno.d);
}


static PyObject* PyTTNO_symm(PyTTNOObject* self, void* Py_UNUSED(closure))
{
	if (self->ttno.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNO has not been initialized yet");
		return NULL;
	}

	return PyUnicode_FromString(abelian_symmetry_strings[self->ttno.symm]);
}


static PyObject* PyTTNO_qsite(PyTTNOObject* self, void* Py_UNUSED(closure))
{
	if (self->ttno.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNO has not been initialized yet");
		return NULL;
	}

	PyObject* list = PyList_New(self->ttno.d);
	if (list == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create list");
		return NULL;
	}
	for (ct_long i = 0; i < self->ttno.d; i++) {
		if (PyList_SetItem(list, i, PyLong_FromLong(self->ttno.qsite[i])) < 0) {
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "set list item");
			return NULL;
		}
	}

	return list;
}


static PyObject* PyTTNO_nsites(PyTTNOObject* self, void* Py_UNUSED(closure))
{
	if (self->ttno.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNO has not been initialized yet");
		return NULL;
	}

	return PyLong_FromLong(self->ttno.topology.num_nodes);
}


static PyObject* PyTTNO_nsites_physical(PyTTNOObject* self, void* Py_UNUSED(closure))
{
	if (self->ttno.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNO has not been initialized yet");
		return NULL;
	}

	return PyLong_FromLong(self->ttno.nsites_physical);
}


static PyObject* PyTTNO_nsites_branching(PyTTNOObject* self, void* Py_UNUSED(closure))
{
	if (self->ttno.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNO has not been initialized yet");
		return NULL;
	}

	return PyLong_FromLong(self->ttno.nsites_branching);
}


static PyObject* PyTTNO_a(PyTTNOObject* self, void* Py_UNUSED(closure))
{
	if (self->ttno.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNO has not been initialized yet");
		return NULL;
	}

	const int nsites = self->ttno.nsites_physical + self->ttno.nsites_branching;

	PyObject* list = PyList_New(nsites);
	if (list == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create list");
		return NULL;
	}

	for (int i = 0; i < nsites; i++)
	{
		struct dense_tensor ai;
		block_sparse_to_dense_tensor(&self->ttno.a[i], &ai);

		npy_intp* dims = ct_malloc(ai.ndim * sizeof(npy_intp));
		for (int j = 0; j < ai.ndim; j++) {
			dims[j] = ai.dim[j];
		}
		PyArrayObject* py_ai = (PyArrayObject*)PyArray_SimpleNew(ai.ndim, dims, numeric_to_numpy_type(ai.dtype));
		ct_free(dims);
		if (py_ai == NULL) {
			delete_dense_tensor(&ai);
			PyErr_SetString(PyExc_RuntimeError, "error creating NumPy array");
			return NULL;
		}
		if (dense_tensor_copy_to_host(&ai, PyArray_DATA(py_ai)) < 0) {
			delete_dense_tensor(&ai);
			Py_DECREF(py_ai);
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "error copying tensor entries to host memory");
			return NULL;
		}

		delete_dense_tensor(&ai);

		if (PyList_SetItem(list, i, (PyObject*)py_ai) < 0) {
			Py_DECREF(list);
			PyErr_SetString(PyExc_RuntimeError, "set list item");
			return NULL;
		}
	}

	return list;
}


static PyObject* PyTTNO_coeffmap(PyTTNOObject* self, void* Py_UNUSED(closure))
{
	if (self->assembly.d == 0) {
		PyErr_SetString(PyExc_ValueError, "TTNO has not been initialized yet");
		return NULL;
	}
	if ((self->assembly.num_coeffs < 2) || (self->assembly.coeffmap == NULL)) {
		PyErr_SetString(PyExc_RuntimeError, "PyTTNO object is internally inconsistent");
		return NULL;
	}

	npy_intp dims[1] = { self->assembly.num_coeffs };
	PyArrayObject* py_coeffmap = (PyArrayObject*)PyArray_SimpleNew(1, dims, numeric_to_numpy_type(self->assembly.dtype));
	if (py_coeffmap == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "error creating NumPy vector");
		return NULL;
	}
	memcpy(PyArray_DATA(py_coeffmap), self->assembly.coeffmap, self->assembly.num_coeffs * sizeof_numeric_type(self->assembly.dtype));

	return (PyObject*)py_coeffmap;
}


static int PyTTNO_set_coeffmap(PyTTNOObject* self, PyObject* arg, void* Py_UNUSED(closure))
{
	if (self->assembly.d == 0) {
		PyErr_SetString(PyExc_ValueError, "TTNO has not been initialized yet");
		return -1;
	}
	if ((self->assembly.num_coeffs < 2) || (self->assembly.coeffmap == NULL)) {
		PyErr_SetString(PyExc_RuntimeError, "PyTTNO object is internally inconsistent");
		return -1;
	}

	// convert input argument to NumPy array
	PyArrayObject* py_coeffmap = (PyArrayObject*)PyArray_ContiguousFromObject(arg, numeric_to_numpy_type(self->assembly.dtype), 1, 1);
	if (py_coeffmap == NULL) {
		PyErr_SetString(PyExc_ValueError, "converting input argument to a NumPy array with appropriate data type failed");
		return -1;
	}
	if (PyArray_NDIM(py_coeffmap) != 1) {
		PyErr_SetString(PyExc_ValueError, "expecting a one-dimensional NumPy array");
		Py_DECREF(py_coeffmap);
		return -1;
	}
	if (PyArray_DIM(py_coeffmap, 0) != self->assembly.num_coeffs) {
		char msg[1024];
		sprintf(msg, "number of coefficients cannot change: expecting %i coefficients, received %li", self->assembly.num_coeffs, PyArray_DIM(py_coeffmap, 0));
		PyErr_SetString(PyExc_ValueError, msg);
		Py_DECREF(py_coeffmap);
		return -1;
	}

	// first two entries must always be 0 and 1
	switch (self->assembly.dtype)
	{
		case CT_SINGLE_REAL:
		{
			const float* data = (float*)PyArray_DATA(py_coeffmap);
			if ((data[0] != 0) || (data[1] != 1)) {
				char msg[1024];
				sprintf(msg, "first two coefficients must always be 0 and 1, received %g and %g", data[0], data[1]);
				PyErr_SetString(PyExc_ValueError, msg);
				Py_DECREF(py_coeffmap);
				return -1;
			}
			break;
		}
		case CT_DOUBLE_REAL:
		{
			const double* data = (double*)PyArray_DATA(py_coeffmap);
			if ((data[0] != 0) || (data[1] != 1)) {
				char msg[1024];
				sprintf(msg, "first two coefficients must always be 0 and 1, received %g and %g", data[0], data[1]);
				PyErr_SetString(PyExc_ValueError, msg);
				Py_DECREF(py_coeffmap);
				return -1;
			}
			break;
		}
		case CT_SINGLE_COMPLEX:
		{
			const scomplex* data = (scomplex*)PyArray_DATA(py_coeffmap);
			if ((data[0] != 0) || (data[1] != 1)) {
				char msg[1024];
				sprintf(msg, "first two coefficients must always be 0 and 1, received %g%+gi and %g%+gi", crealf(data[0]), cimagf(data[0]), crealf(data[1]), cimagf(data[1]));
				PyErr_SetString(PyExc_ValueError, msg);
				Py_DECREF(py_coeffmap);
				return -1;
			}
			break;
		}
		case CT_DOUBLE_COMPLEX:
		{
			const dcomplex* data = (dcomplex*)PyArray_DATA(py_coeffmap);
			if ((data[0] != 0) || (data[1] != 1)) {
				char msg[1024];
				sprintf(msg, "first two coefficients must always be 0 and 1, received %g%+gi and %g%+gi", creal(data[0]), cimag(data[0]), creal(data[1]), cimag(data[1]));
				PyErr_SetString(PyExc_ValueError, msg);
				Py_DECREF(py_coeffmap);
				return -1;
			}
			break;
		}
		default:
		{
			// unknown data type
			PyErr_SetString(PyExc_RuntimeError, "PyTTNO object has an unknown internal data type");
			return -1;
		}
	}

	// actually copy the new coefficients
	memcpy(self->assembly.coeffmap, PyArray_DATA(py_coeffmap), self->assembly.num_coeffs * sizeof_numeric_type(self->assembly.dtype));
	// regenerate the TTNO
	ttno_from_assembly(&self->assembly, &self->ttno);

	Py_DECREF(py_coeffmap);

	return 0;
}


static struct PyGetSetDef PyTTNO_getset[] = {
	{
		.name    = "d",
		.get     = (getter)PyTTNO_d,
		.set     = NULL,
		.doc     = "local physical dimension of each site",
		.closure = NULL,
	},
	{
		.name    = "symm",
		.get     = (getter)PyTTNO_symm,
		.set     = NULL,
		.doc     = "symmetry description",
		.closure = NULL,
	},
	{
		.name    = "qsite",
		.get     = (getter)PyTTNO_qsite,
		.set     = NULL,
		.doc     = "physical quantum numbers at each site",
		.closure = NULL,
	},
	{
		.name    = "nsites",
		.get     = (getter)PyTTNO_nsites,
		.set     = NULL,
		.doc     = "number of sites",
		.closure = NULL,
	},
	{
		.name    = "nsites_physical",
		.get     = (getter)PyTTNO_nsites_physical,
		.set     = NULL,
		.doc     = "number of physical sites",
		.closure = NULL,
	},
	{
		.name    = "nsites_branching",
		.get     = (getter)PyTTNO_nsites_branching,
		.set     = NULL,
		.doc     = "number of branching sites",
		.closure = NULL,
	},
	{
		.name    = "a",
		.get     = (getter)PyTTNO_a,
		.set     = NULL,
		.doc     = "local tensors",
		.closure = NULL,
	},
	{
		.name    = "coeffmap",
		.get     = (getter)PyTTNO_coeffmap,
		.set     = (setter)PyTTNO_set_coeffmap,
		.doc     = "internal coefficient map of the TTNO",
		.closure = NULL,
	},
	{
		0  // sentinel
	},
};


static PyTypeObject PyTTNOType = {
	.ob_base      = PyVarObject_HEAD_INIT(NULL, 0)
	.tp_name      = "chemtensor.TTNO",
	.tp_doc       = PyDoc_STR("TTNO object"),
	.tp_basicsize = sizeof(PyTTNOObject),
	.tp_itemsize  = 0,
	.tp_flags     = Py_TPFLAGS_DEFAULT,
	.tp_new       = PyTTNO_new,
	.tp_init      = NULL,
	.tp_dealloc   = (destructor)PyTTNO_dealloc,
	.tp_methods   = PyTTNO_methods,
	.tp_getset    = PyTTNO_getset,
};


//________________________________________________________________________________________________________________________
//


static PyObject* Py_encode_quantum_number_pair(PyObject* Py_UNUSED(self), PyObject* args)
{
	// individual quantum numbers
	qnumber qa, qb;

	// parse input arguments
	if (!PyArg_ParseTuple(args, "ii", &qa, &qb)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: encode_quantum_number_pair(qa: int, qb: int)");
		return NULL;
	}

	qnumber qnum = encode_quantum_number_pair(qa, qb);

	return PyLong_FromLong(qnum);
}


static PyObject* Py_decode_quantum_number_pair(PyObject* Py_UNUSED(self), PyObject* args)
{
	qnumber qnum;

	// parse input arguments
	if (!PyArg_ParseTuple(args, "i", &qnum)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: decode_quantum_number_pair(qnum: int)");
		return NULL;
	}

	// decode quantum numbers
	qnumber qa, qb;
	decode_quantum_number_pair(qnum, &qa, &qb);

	return PyTuple_Pack(2, PyLong_FromLong(qa), PyLong_FromLong(qb));
}


static PyObject* Py_construct_random_mps(PyObject* Py_UNUSED(self), PyObject* args, PyObject* kwargs)
{
	// data type
	const char* dtype_string;
	// number of lattice sites
	int nsites;
	// symmetry
	const char* symm_string;
	// physical quantum numbers at each site
	PyObject* py_obj_qsite;
	// quantum number sector
	qnumber qnum_sector;
	// maximum virtual bond dimension
	ct_long max_vdim = 256;
	// random number generator seed (for filling tensor entries)
	uint64_t rng_seed = 42;
	// whether to normalize the state
	int normalize = 1;

	// parse input arguments
	char* kwlist[] = { "", "", "", "", "", "max_vdim", "rng_seed", "normalize", NULL };
	if (!PyArg_ParseTupleAndKeywords(args, kwargs, "sisOi|llp", kwlist,
			&dtype_string,
			&nsites,
			&symm_string,
			&py_obj_qsite,
			&qnum_sector,
			&max_vdim,
			&rng_seed,
			&normalize)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: construct_random_mps(dtype, nsites, symm, qsite, qnum_sector, max_vdim=256, rng_seed=42, normalize=True)");
		return NULL;
	}

	// data type
	enum numeric_type dtype;
	if (parse_data_type(dtype_string, "unrecognized 'dtype' argument", &dtype) < 0) {
		return NULL;
	}

	// symmetry
	enum abelian_symmetry symm;
	if (parse_abelian_symmetry(symm_string, "unrecognized 'symm' argument", &symm) < 0) {
		return NULL;
	}

	if (nsites <= 0) {
		char msg[1024];
		sprintf(msg, "'nsites' must be a positive integer, received %i", nsites);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (max_vdim <= 0) {
		char msg[1024];
		sprintf(msg, "'max_vdim' must be a positive integer, received %li", max_vdim);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	// convert 'py_obj_qsite' to NumPy array
	PyArrayObject* py_qsite = (PyArrayObject*)PyArray_ContiguousFromObject(py_obj_qsite, NPY_INT, 1, 1);
	if (py_qsite == NULL) {
		PyErr_SetString(PyExc_ValueError, "converting 'qsite' input argument to a NumPy array with integer entries failed");
		return NULL;
	}
	if (PyArray_NDIM(py_qsite) != 1) {
		PyErr_SetString(PyExc_ValueError, "expecting a one-dimensional NumPy array");
		Py_DECREF(py_qsite);
		return NULL;
	}
	const ct_long d = PyArray_DIM(py_qsite, 0);
	if (d == 0) {
		PyErr_SetString(PyExc_ValueError, "'qsite' cannot be an empty list");
		Py_DECREF(py_qsite);
		return NULL;
	}
	const qnumber* qsite = PyArray_DATA(py_qsite);

	struct rng_state rng_state;
	seed_rng_state(rng_seed, &rng_state);

	PyMPSObject* py_psi = (PyMPSObject*)PyMPS_new(&PyMPSType, NULL, NULL);
	if (py_psi == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "error creating PyMPS object");
		Py_DECREF(py_qsite);
		return NULL;
	}
	// actually construct the random MPS
	construct_random_mps(CT_GPU_CTX_ARG(global_gpu_ctx) dtype, nsites, d, symm, qsite, qnum_sector, max_vdim, &rng_state, &py_psi->mps);

	if (normalize)
	{
		// perform a left and right normalization sweep to avoid superfluous bonds
		double nrm = mps_orthonormalize_qr(&py_psi->mps, MPS_ORTHONORMAL_LEFT);
		if (nrm == 0) {
			// initial norm zero indicates that quantum numbers are likely incompatible
			PyErr_SetString(PyExc_RuntimeError, "cannot normalize the MPS for the provided quantum numbers");
			Py_DECREF(py_qsite);
			return NULL;
		}
		mps_orthonormalize_qr(&py_psi->mps, MPS_ORTHONORMAL_RIGHT);
	}

	Py_DECREF(py_qsite);

	return (PyObject*)py_psi;
}


static PyObject* Py_construct_random_ttns(PyObject* Py_UNUSED(self), PyObject* args, PyObject* kwargs)
{
	// data type
	const char* dtype_string;
	// number of physical lattice sites
	int nsites_physical;
	// neighbor map for tree topology
	PyObject* py_obj_tree_neighbors;
	// symmetry
	const char* symm_string;
	// physical quantum numbers at each site
	PyObject* py_obj_qsites;
	// quantum number sector
	qnumber qnum_sector;
	// maximum virtual bond dimension
	ct_long max_vdim = 64;
	// random number generator seed (for filling tensor entries)
	uint64_t rng_seed = 42;
	// whether to normalize the state
	int normalize = 1;

	// parse input arguments
	char* kwlist[] = { "", "", "", "", "", "", "max_vdim", "rng_seed", "normalize", NULL };
	if (!PyArg_ParseTupleAndKeywords(args, kwargs, "siOsOi|llp", kwlist,
			&dtype_string,
			&nsites_physical,
			&py_obj_tree_neighbors,
			&symm_string,
			&py_obj_qsites,
			&qnum_sector,
			&max_vdim,
			&rng_seed,
			&normalize)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: construct_random_ttns(dtype, nsites_physical, tree_neighbors, symm, qsites, qnum_sector, max_vdim=256, rng_seed=42, normalize=True)");
		return NULL;
	}

	// data type
	enum numeric_type dtype;
	if (parse_data_type(dtype_string, "unrecognized 'dtype' argument", &dtype) < 0) {
		return NULL;
	}

	if (nsites_physical <= 0) {
		char msg[1024];
		sprintf(msg, "'nsites_physical' must be a positive integer, received %i", nsites_physical);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	// retrieve topology
	struct abstract_graph topology;
	if (!PySequence_Check(py_obj_tree_neighbors)) {
		PyErr_SetString(PyExc_SyntaxError, "cannot interpret 'tree_neighbors' as a sequence");
		return NULL;
	}
	topology.num_nodes = (int)PySequence_Length(py_obj_tree_neighbors);
	if (topology.num_nodes < nsites_physical) {
		PyErr_SetString(PyExc_ValueError, "length of 'tree_neighbors' must be the overall number of sites (physical and branching)");
		return NULL;
	}
	topology.neighbor_map  = ct_malloc(topology.num_nodes * sizeof(int*));
	topology.num_neighbors = ct_malloc(topology.num_nodes * sizeof(int));
	for (int l = 0; l < topology.num_nodes; l++)
	{
		PyObject* py_neighbors = PySequence_GetItem(py_obj_tree_neighbors, l);
		if (!PySequence_Check(py_neighbors)) {
			PyErr_SetString(PyExc_SyntaxError, "cannot interpret entry of 'tree_neighbors' as a sequence");
			return NULL;
		}

		topology.num_neighbors[l] = (int)PySequence_Length(py_neighbors);
		topology.neighbor_map[l]  = ct_malloc(topology.num_neighbors[l] * sizeof(int));

		for (int i = 0; i < topology.num_neighbors[l]; i++)
		{
			PyObject* py_neigh = PySequence_GetItem(py_neighbors, i);
			if (!PyLong_Check(py_neigh)) {
				PyErr_SetString(PyExc_SyntaxError, "cannot interpret item in neighbor list inside 'tree_neighbors' as an integer");
				return NULL;
			}
			topology.neighbor_map[l][i] = (int)PyLong_AsLong(py_neigh);

			Py_DECREF(py_neigh);
		}

		Py_DECREF(py_neighbors);
	}
	if (!abstract_graph_is_consistent(&topology)) {
		PyErr_SetString(PyExc_ValueError, "'tree_neighbors' does not define a consistent graph; note that list of neighbors must be sorted");
		return NULL;
	}
	if (!abstract_graph_is_connected_tree(&topology)) {
		PyErr_SetString(PyExc_ValueError, "'tree_neighbors' does not define a connected tree");
		return NULL;
	}

	// symmetry
	enum abelian_symmetry symm;
	if (parse_abelian_symmetry(symm_string, "unrecognized 'symm' argument", &symm) < 0) {
		return NULL;
	}

	// local physical dimensions and quantum numbers
	ct_long* d;
	qnumber** qsite;
	{
		if (!PySequence_Check(py_obj_qsites)) {
			PyErr_SetString(PyExc_SyntaxError, "cannot interpret 'qsites' as a sequence");
			return NULL;
		}

		const int nsites = (int)PySequence_Length(py_obj_qsites);
		if (nsites != topology.num_nodes) {
			PyErr_SetString(PyExc_SyntaxError, "length of 'qsites' must agree with number of nodes in tree topology");
			return NULL;
		}

		d     = ct_malloc(nsites * sizeof(ct_long));
		qsite = ct_malloc(nsites * sizeof(qnumber*));

		for (int l = 0; l < nsites; l++)
		{
			PyObject* py_obj_local_qsite = PySequence_GetItem(py_obj_qsites, l);

			// convert 'py_obj_local_qsite' to a NumPy array
			PyArrayObject* py_local_qsite = (PyArrayObject*)PyArray_ContiguousFromObject(py_obj_local_qsite, NPY_INT, 1, 1);
			if (py_local_qsite == NULL) {
				char msg[1024];
				sprintf(msg, "converting %i-th entry of 'qsites' to a NumPy array with integer entries failed", l);
				PyErr_SetString(PyExc_ValueError, msg);
				Py_DECREF(py_obj_local_qsite);
				return NULL;
			}

			d[l] = PyArray_DIM(py_local_qsite, 0);
			if (d[l] == 0) {
				char msg[1024];
				sprintf(msg, "%i-th entry of 'qsites' cannot be an empty list", l);
				PyErr_SetString(PyExc_ValueError, msg);
				Py_DECREF(py_local_qsite);
				Py_DECREF(py_obj_local_qsite);
				return NULL;
			}

			qsite[l] = ct_malloc(d[l] * sizeof(qnumber));
			memcpy(qsite[l], PyArray_DATA(py_local_qsite), d[l] * sizeof(qnumber));

			Py_DECREF(py_local_qsite);
			Py_DECREF(py_obj_local_qsite);

			// consistency checks for branching sites
			if (l >= nsites_physical)
			{
				if (d[l] != 1) {
					char msg[1024];
					sprintf(msg, "local dimension for branching sites must be 1 (dummy physical dimension), received %li for site %i", d[l], l);
					PyErr_SetString(PyExc_ValueError, msg);
					return NULL;
				}
				if (qsite[l][0] != 0) {
					char msg[1024];
					sprintf(msg, "local quantum number for branching sites must be 0, received an invalid number for site %i", l);
					PyErr_SetString(PyExc_ValueError, msg);
					return NULL;
				}
			}
		}
	}

	if (max_vdim <= 0) {
		char msg[1024];
		sprintf(msg, "'max_vdim' must be a positive integer, received %li", max_vdim);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	struct rng_state rng_state;
	seed_rng_state(rng_seed, &rng_state);

	PyTTNSObject* py_psi = (PyTTNSObject*)PyTTNS_new(&PyTTNSType, NULL, NULL);
	if (py_psi == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "error creating PyTTNS object");
		return NULL;
	}
	// actually construct the random TTNS
	construct_random_ttns(CT_GPU_CTX_ARG(global_gpu_ctx) dtype, nsites_physical, &topology, d, symm, (const qnumber**)qsite, qnum_sector, max_vdim, &rng_state, &py_psi->ttns);

	for (int l = 0; l < topology.num_nodes; l++) {
		ct_free(qsite[l]);
	}
	ct_free(qsite);
	ct_free(d);

	if (!ttns_is_consistent(&py_psi->ttns)) {
		PyErr_SetString(PyExc_RuntimeError, "internal consistency check of TTNS failed");
		return NULL;
	}

	if (normalize)
	{
		// select site with maximum number of neighbors as root for orthonormalization
		int i_root = 0;
		for (int l = 1; l < topology.num_nodes; l++) {
			if (topology.num_neighbors[l] > topology.num_neighbors[i_root]) {
				i_root = l;
			}
		}

		double nrm = ttns_orthonormalize_qr(i_root, &py_psi->ttns);
		if (nrm == 0) {
			// initial norm zero indicates that quantum numbers are likely incompatible
			PyErr_SetString(PyExc_RuntimeError, "cannot normalize the TTNS for the provided quantum numbers");
			return NULL;
		}
	}

	delete_abstract_graph(&topology);

	return (PyObject*)py_psi;
}


static PyObject* Py_construct_ising_1d_mpo(PyObject* Py_UNUSED(self), PyObject* args)
{
	// number of lattice sites
	int nsites;
	// Hamiltonian parameters
	double J, h, g;

	// parse input arguments
	if (!PyArg_ParseTuple(args, "iddd", &nsites, &J, &h, &g)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: construct_ising_1d_mpo(nsites: int, J: float, h: float, g: float)");
		return NULL;
	}
	if (nsites <= 0) {
		char msg[1024];
		sprintf(msg, "'nsites' must be a positive integer, received %i", nsites);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	PyMPOObject* py_mpo = (PyMPOObject*)PyMPO_new(&PyMPOType, NULL, NULL);
	if (py_mpo == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "error creating PyMPO object");
		return NULL;
	}

	// actually construct the assembly and MPO
	construct_ising_1d_mpo_assembly(CT_GPU_CTX_ARG(global_gpu_ctx) nsites, J, h, g, &py_mpo->assembly);
	mpo_from_assembly(&py_mpo->assembly, &py_mpo->mpo);

	return (PyObject*)py_mpo;
}


static PyObject* Py_construct_heisenberg_xxz_1d_mpo(PyObject* Py_UNUSED(self), PyObject* args)
{
	// number of lattice sites
	int nsites;
	// Hamiltonian parameters
	double J, D, h;

	// parse input arguments
	if (!PyArg_ParseTuple(args, "iddd", &nsites, &J, &D, &h)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: construct_heisenberg_xxz_1d_mpo(nsites: int, J: float, D: float, h: float)");
		return NULL;
	}
	if (nsites <= 0) {
		char msg[1024];
		sprintf(msg, "'nsites' must be a positive integer, received %i", nsites);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	PyMPOObject* py_mpo = (PyMPOObject*)PyMPO_new(&PyMPOType, NULL, NULL);
	if (py_mpo == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "error creating PyMPO object");
		return NULL;
	}

	// actually construct the assembly and MPO
	construct_heisenberg_xxz_1d_mpo_assembly(CT_GPU_CTX_ARG(global_gpu_ctx) nsites, J, D, h, &py_mpo->assembly);
	mpo_from_assembly(&py_mpo->assembly, &py_mpo->mpo);

	return (PyObject*)py_mpo;
}


static PyObject* Py_construct_bose_hubbard_1d_mpo(PyObject* Py_UNUSED(self), PyObject* args)
{
	// number of lattice sites
	int nsites;
	// physical dimension per site (maximal occupancy is d - 1)
	ct_long d;
	// Hamiltonian parameters
	double t, u, mu;

	// parse input arguments
	if (!PyArg_ParseTuple(args, "ilddd", &nsites, &d, &t, &u, &mu)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: construct_bose_hubbard_1d_mpo(nsites: int, d: int, t: float, u: float, mu: float)");
		return NULL;
	}
	if (nsites <= 0) {
		char msg[1024];
		sprintf(msg, "'nsites' must be a positive integer, received %i", nsites);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	PyMPOObject* py_mpo = (PyMPOObject*)PyMPO_new(&PyMPOType, NULL, NULL);
	if (py_mpo == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "error creating PyMPO object");
		return NULL;
	}

	// actually construct the assembly and MPO
	construct_bose_hubbard_1d_mpo_assembly(CT_GPU_CTX_ARG(global_gpu_ctx) nsites, d, t, u, mu, &py_mpo->assembly);
	mpo_from_assembly(&py_mpo->assembly, &py_mpo->mpo);

	return (PyObject*)py_mpo;
}


static PyObject* Py_construct_fermi_hubbard_1d_mpo(PyObject* Py_UNUSED(self), PyObject* args)
{
	// number of lattice sites
	int nsites;
	// Hamiltonian parameters
	double t, u, mu;

	// parse input arguments
	if (!PyArg_ParseTuple(args, "iddd", &nsites, &t, &u, &mu)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: construct_fermi_hubbard_1d_mpo(nsites: int, t: float, u: float, mu: float)");
		return NULL;
	}
	if (nsites <= 0) {
		char msg[1024];
		sprintf(msg, "'nsites' must be a positive integer, received %i", nsites);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	PyMPOObject* py_mpo = (PyMPOObject*)PyMPO_new(&PyMPOType, NULL, NULL);
	if (py_mpo == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "error creating PyMPO object");
		return NULL;
	}

	// actually construct the assembly and MPO
	construct_fermi_hubbard_1d_mpo_assembly(CT_GPU_CTX_ARG(global_gpu_ctx) nsites, t, u, mu, &py_mpo->assembly);
	mpo_from_assembly(&py_mpo->assembly, &py_mpo->mpo);

	return (PyObject*)py_mpo;
}


static PyObject* Py_construct_molecular_hamiltonian_mpo(PyObject* Py_UNUSED(self), PyObject* args, PyObject* kwargs)
{
	PyObject* py_obj_tkin;
	PyObject* py_obj_vint;
	int optimize = 0;

	// parse input arguments
	char* kwlist[] = { "", "", "optimize", NULL };
	if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|p", kwlist, &py_obj_tkin, &py_obj_vint, &optimize)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: construct_molecular_hamiltonian_mpo(tkin, vint, optimize=False)");
		return NULL;
	}

	PyArrayObject* py_tkin = (PyArrayObject*)PyArray_FromAny(py_obj_tkin, NULL, 2, 2, NPY_ARRAY_DEFAULT | NPY_ARRAY_ENSUREARRAY, NULL);
	if (py_tkin == NULL) {
		PyErr_SetString(PyExc_ValueError, "converting input argument 'tkin' to a NumPy array with degree 2 failed");
		return NULL;
	}
	PyArrayObject* py_vint = (PyArrayObject*)PyArray_FromAny(py_obj_vint, NULL, 4, 4, NPY_ARRAY_DEFAULT | NPY_ARRAY_ENSUREARRAY, NULL);
	if (py_vint == NULL) {
		PyErr_SetString(PyExc_ValueError, "converting input argument 'vint' to a NumPy array with degree 4 failed");
		return NULL;
	}

	// argument checks
	if (PyArray_TYPE(py_tkin) != PyArray_TYPE(py_vint)) {
		PyErr_SetString(PyExc_TypeError, "'tkin' and 'vint' must have entries of the same data type");
		return NULL;
	}
	if (PyArray_NDIM(py_tkin) != 2) {
		char msg[1024];
		sprintf(msg, "'tkin' must have degree 2, received %i", PyArray_NDIM(py_tkin));
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (PyArray_DIM(py_tkin, 0) != PyArray_DIM(py_tkin, 1)) {
		char msg[1024];
		sprintf(msg, "'tkin' must be a square matrix, received a %li x %li matrix", PyArray_DIM(py_tkin, 0), PyArray_DIM(py_tkin, 1));
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (PyArray_DIM(py_tkin, 0) == 0) {
		PyErr_SetString(PyExc_ValueError, "'tkin' cannot be an empty matrix");
		return NULL;
	}
	if (!(PyArray_FLAGS(py_tkin) & NPY_ARRAY_C_CONTIGUOUS)) {
		PyErr_SetString(PyExc_SyntaxError, "'tkin' does not have contiguous C storage format");
		return NULL;
	}
	if (PyArray_NDIM(py_vint) != 4) {
		char msg[1024];
		sprintf(msg, "'vint' must have degree 4, received %i", PyArray_NDIM(py_vint));
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if ((PyArray_DIM(py_vint, 0) != PyArray_DIM(py_vint, 1)) ||
	    (PyArray_DIM(py_vint, 0) != PyArray_DIM(py_vint, 2)) ||
	    (PyArray_DIM(py_vint, 0) != PyArray_DIM(py_vint, 3))) {
		char msg[1024];
		sprintf(msg, "all dimensions of 'vint' must agree, received a %li x %li x %li x %li tensor", PyArray_DIM(py_vint, 0), PyArray_DIM(py_vint, 1), PyArray_DIM(py_vint, 2), PyArray_DIM(py_vint, 3));
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (!(PyArray_FLAGS(py_vint) & NPY_ARRAY_C_CONTIGUOUS)) {
		PyErr_SetString(PyExc_SyntaxError, "'vint' does not have contiguous C storage format");
		return NULL;
	}
	if (PyArray_DIM(py_tkin, 0) != PyArray_DIM(py_vint, 0)) {
		PyErr_SetString(PyExc_SyntaxError, "'tkin' and 'vint' must have the same axis dimensions");
		return NULL;
	}

	enum numeric_type dtype;
	for (dtype = 0; dtype < CT_NUM_NUMERIC_TYPES; dtype++)
	{
		if ((enum NPY_TYPES)PyArray_TYPE(py_tkin) == numeric_to_numpy_type(dtype)) {
			break;
		}
	}
	if (dtype == CT_NUM_NUMERIC_TYPES) {
		PyErr_SetString(PyExc_SyntaxError, "numeric data type of 'tkin' and 'vint' not supported");
		return NULL;
	}

	const ct_long nsites = (ct_long)PyArray_DIM(py_tkin, 0);
	ct_long dim_tkin[2] = { nsites, nsites };
	ct_long dim_vint[4] = { nsites, nsites, nsites, nsites };
	#ifndef CT_ENABLE_GPU
	struct dense_tensor tkin = {
		.data  = PyArray_DATA(py_tkin),
		.dim   = dim_tkin,
		.dtype = dtype,
		.ndim  = 2,
	};
	struct dense_tensor vint = {
		.data  = PyArray_DATA(py_vint),
		.dim   = dim_vint,
		.dtype = dtype,
		.ndim  = 4,
	};
	#else
	// upload coefficients to GPU memory
	struct dense_tensor tkin;
	struct dense_tensor vint;
	allocate_dense_tensor(CT_GPU_CTX_ARG(global_gpu_ctx) dtype, 2, dim_tkin, &tkin);
	allocate_dense_tensor(CT_GPU_CTX_ARG(global_gpu_ctx) dtype, 4, dim_vint, &vint);
	if (dense_tensor_copy_from_host(PyArray_DATA(py_tkin), &tkin) < 0 ||
	    dense_tensor_copy_from_host(PyArray_DATA(py_vint), &vint) < 0) {
		delete_dense_tensor(&vint);
		delete_dense_tensor(&tkin);
		PyErr_SetString(PyExc_RuntimeError, "error copying 'tkin' and 'vint' to GPU memory");
		return NULL;
	}
	#endif

	PyMPOObject* py_mpo = (PyMPOObject*)PyMPO_new(&PyMPOType, NULL, NULL);
	if (py_mpo == NULL) {
		#ifdef CT_ENABLE_GPU
		delete_dense_tensor(&vint);
		delete_dense_tensor(&tkin);
		#endif
		PyErr_SetString(PyExc_RuntimeError, "error creating PyMPO object");
		return NULL;
	}

	// actually construct the assembly and MPO
	construct_molecular_hamiltonian_mpo_assembly(&tkin, &vint, (bool)optimize, &py_mpo->assembly);
	mpo_from_assembly(&py_mpo->assembly, &py_mpo->mpo);

	#ifdef CT_ENABLE_GPU
	delete_dense_tensor(&vint);
	delete_dense_tensor(&tkin);
	#endif

	Py_DECREF(py_tkin);
	Py_DECREF(py_vint);

	return (PyObject*)py_mpo;
}


static PyObject* Py_construct_spin_molecular_hamiltonian_mpo(PyObject* Py_UNUSED(self), PyObject* args, PyObject* kwargs)
{
	PyObject* py_obj_tkin;
	PyObject* py_obj_vint;
	int optimize = 0;

	// parse input arguments
	char* kwlist[] = { "", "", "optimize", NULL };
	if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|p", kwlist, &py_obj_tkin, &py_obj_vint, &optimize)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: construct_spin_molecular_hamiltonian_mpo(tkin, vint, optimize=False)");
		return NULL;
	}

	PyArrayObject* py_tkin = (PyArrayObject*)PyArray_FromAny(py_obj_tkin, NULL, 2, 2, NPY_ARRAY_DEFAULT | NPY_ARRAY_ENSUREARRAY, NULL);
	if (py_tkin == NULL) {
		PyErr_SetString(PyExc_ValueError, "converting input argument 'tkin' to a NumPy array with degree 2 failed");
		return NULL;
	}
	PyArrayObject* py_vint = (PyArrayObject*)PyArray_FromAny(py_obj_vint, NULL, 4, 4, NPY_ARRAY_DEFAULT | NPY_ARRAY_ENSUREARRAY, NULL);
	if (py_vint == NULL) {
		PyErr_SetString(PyExc_ValueError, "converting input argument 'vint' to a NumPy array with degree 4 failed");
		return NULL;
	}

	// argument checks
	if (PyArray_TYPE(py_tkin) != PyArray_TYPE(py_vint)) {
		PyErr_SetString(PyExc_TypeError, "'tkin' and 'vint' must have entries of the same data type");
		return NULL;
	}
	if (PyArray_NDIM(py_tkin) != 2) {
		char msg[1024];
		sprintf(msg, "'tkin' must have degree 2, received %i", PyArray_NDIM(py_tkin));
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (PyArray_DIM(py_tkin, 0) != PyArray_DIM(py_tkin, 1)) {
		char msg[1024];
		sprintf(msg, "'tkin' must be a square matrix, received a %li x %li matrix", PyArray_DIM(py_tkin, 0), PyArray_DIM(py_tkin, 1));
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (PyArray_DIM(py_tkin, 0) == 0) {
		PyErr_SetString(PyExc_ValueError, "'tkin' cannot be an empty matrix");
		return NULL;
	}
	if (!(PyArray_FLAGS(py_tkin) & NPY_ARRAY_C_CONTIGUOUS)) {
		PyErr_SetString(PyExc_SyntaxError, "'tkin' does not have contiguous C storage format");
		return NULL;
	}
	if (PyArray_NDIM(py_vint) != 4) {
		char msg[1024];
		sprintf(msg, "'vint' must have degree 4, received %i", PyArray_NDIM(py_vint));
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if ((PyArray_DIM(py_vint, 0) != PyArray_DIM(py_vint, 1)) ||
	    (PyArray_DIM(py_vint, 0) != PyArray_DIM(py_vint, 2)) ||
	    (PyArray_DIM(py_vint, 0) != PyArray_DIM(py_vint, 3))) {
		char msg[1024];
		sprintf(msg, "all dimensions of 'vint' must agree, received a %li x %li x %li x %li tensor", PyArray_DIM(py_vint, 0), PyArray_DIM(py_vint, 1), PyArray_DIM(py_vint, 2), PyArray_DIM(py_vint, 3));
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (!(PyArray_FLAGS(py_vint) & NPY_ARRAY_C_CONTIGUOUS)) {
		PyErr_SetString(PyExc_SyntaxError, "'vint' does not have contiguous C storage format");
		return NULL;
	}
	if (PyArray_DIM(py_tkin, 0) != PyArray_DIM(py_vint, 0)) {
		PyErr_SetString(PyExc_SyntaxError, "'tkin' and 'vint' must have the same axis dimensions");
		return NULL;
	}

	enum numeric_type dtype;
	for (dtype = 0; dtype < CT_NUM_NUMERIC_TYPES; dtype++)
	{
		if ((enum NPY_TYPES)PyArray_TYPE(py_tkin) == numeric_to_numpy_type(dtype)) {
			break;
		}
	}
	if (dtype == CT_NUM_NUMERIC_TYPES) {
		PyErr_SetString(PyExc_SyntaxError, "numeric data type of 'tkin' and 'vint' not supported");
		return NULL;
	}

	const ct_long nsites = (ct_long)PyArray_DIM(py_tkin, 0);
	ct_long dim_tkin[2] = { nsites, nsites };
	ct_long dim_vint[4] = { nsites, nsites, nsites, nsites };
	#ifndef CT_ENABLE_GPU
	struct dense_tensor tkin = {
		.data  = PyArray_DATA(py_tkin),
		.dim   = dim_tkin,
		.dtype = dtype,
		.ndim  = 2,
	};
	struct dense_tensor vint = {
		.data  = PyArray_DATA(py_vint),
		.dim   = dim_vint,
		.dtype = dtype,
		.ndim  = 4,
	};
	#else
	// upload coefficients to GPU memory
	struct dense_tensor tkin;
	struct dense_tensor vint;
	allocate_dense_tensor(CT_GPU_CTX_ARG(global_gpu_ctx) dtype, 2, dim_tkin, &tkin);
	allocate_dense_tensor(CT_GPU_CTX_ARG(global_gpu_ctx) dtype, 4, dim_vint, &vint);
	if (dense_tensor_copy_from_host(PyArray_DATA(py_tkin), &tkin) < 0 ||
	    dense_tensor_copy_from_host(PyArray_DATA(py_vint), &vint) < 0) {
		delete_dense_tensor(&vint);
		delete_dense_tensor(&tkin);
		PyErr_SetString(PyExc_RuntimeError, "error copying 'tkin' and 'vint' to GPU memory");
		return NULL;
	}
	#endif

	PyMPOObject* py_mpo = (PyMPOObject*)PyMPO_new(&PyMPOType, NULL, NULL);
	if (py_mpo == NULL) {
		#ifdef CT_ENABLE_GPU
		delete_dense_tensor(&vint);
		delete_dense_tensor(&tkin);
		#endif
		PyErr_SetString(PyExc_RuntimeError, "error creating PyMPO object");
		return NULL;
	}

	// actually construct the assembly and MPO
	construct_spin_molecular_hamiltonian_mpo_assembly(&tkin, &vint, (bool)optimize, &py_mpo->assembly);
	mpo_from_assembly(&py_mpo->assembly, &py_mpo->mpo);

	#ifdef CT_ENABLE_GPU
	delete_dense_tensor(&vint);
	delete_dense_tensor(&tkin);
	#endif

	Py_DECREF(py_tkin);
	Py_DECREF(py_vint);

	return (PyObject*)py_mpo;
}


static PyObject* Py_construct_mpo_from_opchains(PyObject* Py_UNUSED(self), PyObject* args)
{
	// data type
	const char* dtype_string;
	// number of lattice sites
	int nsites;
	// symmetry
	const char* symm_string;
	// operator chains
	PyObject* py_obj_chains;
	// local operator map (look-up table)
	PyObject* py_obj_opmap;
	// coefficient map (look-up table)
	PyObject* py_obj_coeffmap;
	// physical quantum numbers at each site
	PyObject* py_obj_qsite;

	// parse input arguments
	if (!PyArg_ParseTuple(args, "sisOOOO",
			&dtype_string,
			&nsites,
			&symm_string,
			&py_obj_chains,
			&py_obj_opmap,
			&py_obj_coeffmap,
			&py_obj_qsite)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: construct_mpo_from_opchains(dtype: str, nsites: int, symm: str, chains, opmap, coeffmap, qsite)");
		return NULL;
	}

	// data type
	enum numeric_type dtype;
	if (parse_data_type(dtype_string, "unrecognized 'dtype' argument", &dtype) < 0) {
		return NULL;
	}

	// number of lattice sites
	if (nsites <= 0) {
		char msg[1024];
		sprintf(msg, "'nsites' must be a positive integer, received %i", nsites);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	// symmetry
	enum abelian_symmetry symm;
	if (parse_abelian_symmetry(symm_string, "unrecognized 'symm' argument", &symm) < 0) {
		return NULL;
	}

	// local physical dimension and quantum numbers
	ct_long d;
	qnumber* qsite;
	{
		// convert 'py_obj_qsite' to a NumPy array
		PyArrayObject* py_qsite = (PyArrayObject*)PyArray_ContiguousFromObject(py_obj_qsite, NPY_INT, 1, 1);
		if (py_qsite == NULL) {
			PyErr_SetString(PyExc_ValueError, "converting 'qsite' input argument to a NumPy array with integer entries failed");
			return NULL;
		}
		if (PyArray_NDIM(py_qsite) != 1) {
			PyErr_SetString(PyExc_ValueError, "expecting a one-dimensional NumPy array for 'qsite'");
			Py_DECREF(py_qsite);
			return NULL;
		}

		d = PyArray_DIM(py_qsite, 0);
		if (d == 0) {
			PyErr_SetString(PyExc_ValueError, "'qsite' cannot be an empty list");
			Py_DECREF(py_qsite);
			return NULL;
		}

		qsite = ct_malloc(d * sizeof(qnumber));
		memcpy(qsite, PyArray_DATA(py_qsite), d * sizeof(qnumber));

		Py_DECREF(py_qsite);
	}

	// retrieve operator map
	int num_local_ops = (int)PySequence_Length(py_obj_opmap);
	if (num_local_ops == 0) {
		PyErr_SetString(PyExc_ValueError, "'opmap' cannot be an empty sequence");
		return NULL;
	}
	struct dense_tensor* opmap = ct_malloc(num_local_ops * sizeof(struct dense_tensor));
	for (int i = 0; i < num_local_ops; i++)
	{
		PyObject* item = PySequence_GetItem(py_obj_opmap, i);

		// convert 'item' to a NumPy array
		PyArrayObject* py_op = (PyArrayObject*)PyArray_ContiguousFromObject(item, numeric_to_numpy_type(dtype), 2, 2);
		if (py_op == NULL) {
			PyErr_SetString(PyExc_ValueError, "converting 'opmap' entry to a NumPy array failed");
			return NULL;
		}
		if (PyArray_NDIM(py_op) != 2) {
			PyErr_SetString(PyExc_ValueError, "expecting a two-dimensional NumPy array for each 'opmap' entry");
			Py_DECREF(py_op);
			return NULL;
		}
		if (PyArray_DIM(py_op, 0) != d || PyArray_DIM(py_op, 1) != d) {
			PyErr_SetString(PyExc_ValueError, "expecting a NumPy array of dimension 'd x d' for each 'opmap' entry, with 'd' the local physical dimension");
			Py_DECREF(py_op);
			return NULL;
		}

		const ct_long dim[2] = { d, d };
		allocate_dense_tensor(CT_GPU_CTX_ARG(global_gpu_ctx) dtype, 2, dim, &opmap[i]);
		if (dense_tensor_copy_from_host(PyArray_DATA(py_op), &opmap[i]) < 0) {
			PyErr_SetString(PyExc_RuntimeError, "error copying 'opmap' entry to dense tensor");
			Py_DECREF(py_op);
			return NULL;
		}

		Py_DECREF(py_op);
		Py_DECREF(item);
	}
	if (!dense_tensor_is_identity(&opmap[OID_IDENTITY], 0.)) {
		PyErr_SetString(PyExc_ValueError, "'opmap[0]' must be the identity");
		return NULL;
	}

	// retrieve coefficient map
	int num_coeffs = 0;
	void* coeffmap;
	{
		PyArrayObject* py_coeffmap = (PyArrayObject*)PyArray_ContiguousFromObject(py_obj_coeffmap, numeric_to_numpy_type(dtype), 1, 1);
		if (py_coeffmap == NULL) {
			PyErr_SetString(PyExc_ValueError, "converting 'coeffmap' to a NumPy array failed");
			return NULL;
		}
		if (PyArray_NDIM(py_coeffmap) != 1) {
			PyErr_SetString(PyExc_ValueError, "expecting a one-dimensional NumPy array for 'coeffmap'");
			Py_DECREF(py_coeffmap);
			return NULL;
		}
		num_coeffs = (int)PyArray_DIM(py_coeffmap, 0);
		if (num_coeffs < 2) {
			PyErr_SetString(PyExc_ValueError, "'coeffmap' must have at least two entries");
			Py_DECREF(py_coeffmap);
			return NULL;
		}

		coeffmap = ct_malloc(num_coeffs * sizeof_numeric_type(dtype));
		memcpy(coeffmap, PyArray_DATA(py_coeffmap), num_coeffs * sizeof_numeric_type(dtype));
		Py_DECREF(py_coeffmap);

		if (!coefficient_map_is_valid(dtype, coeffmap)) {
			PyErr_SetString(PyExc_ValueError, "'coeffmap' is invalid; first two entries must be 0 and 1, respectively");
			return NULL;
		}
	}

	// retrieve operator chains
	if (!PySequence_Check(py_obj_chains)) {
		PyErr_SetString(PyExc_SyntaxError, "cannot interpret 'chains' as a sequence");
		return NULL;
	}
	const int nchains = (int)PySequence_Length(py_obj_chains);
	if (nchains == 0) {
		PyErr_SetString(PyExc_ValueError, "'chains' cannot be an empty sequence");
		return NULL;
	}
	struct op_chain* chains = ct_malloc(nchains * sizeof(struct op_chain));
	for (int i = 0; i < nchains; i++)
	{
		PyObject* item = PySequence_GetItem(py_obj_chains, i);
		if (Py_TYPE(item) != &PyOpChainType) {
			PyErr_SetString(PyExc_ValueError, "cannot interpret entry in 'chains' as OpChain");
			Py_DECREF(item);
			return NULL;
		}
		copy_op_chain(&((PyOpChainObject*)item)->chain, &chains[i]);
		Py_DECREF(item);

		// consistency checks
		if (chains[i].istart < 0 || chains[i].istart + chains[i].length > nsites) {
			char msg[1024];
			sprintf(msg, "chain %i has an invalid overall extent for a system with %i sites", i, nsites);
			PyErr_SetString(PyExc_ValueError, msg);
			return NULL;
		}
		if (chains[i].cid < 0 || chains[i].cid >= num_coeffs) {
			char msg[1024];
			sprintf(msg, "in chain %i, coefficient ID '%i' is out of range", i, chains[i].cid);
			PyErr_SetString(PyExc_ValueError, msg);
			return NULL;
		}
		for (int l = 0; l < chains[i].length; l++) {
			if (chains[i].oids[l] < OID_NOP || chains[i].oids[l] >= num_local_ops) {
				char msg[1024];
				sprintf(msg, "in chain %i, operator ID '%i' is out of range", i, chains[i].oids[l]);
				PyErr_SetString(PyExc_ValueError, msg);
				return NULL;
			}
		}
	}

	PyMPOObject* py_mpo = (PyMPOObject*)PyMPO_new(&PyMPOType, NULL, NULL);
	if (py_mpo == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "error creating PyMPO object");
		return NULL;
	}

	// create and fill MPO assembly
	if (mpo_graph_from_opchains(chains, nchains, nsites, &py_mpo->assembly.graph) < 0) {
		PyErr_SetString(PyExc_RuntimeError, "'mpo_graph_from_opchains' failed internally");
		Py_DECREF(py_mpo);
		return NULL;
	}
	py_mpo->assembly.opmap         = opmap;
	py_mpo->assembly.coeffmap      = coeffmap;
	py_mpo->assembly.qsite         = qsite;
	py_mpo->assembly.d             = d;
	py_mpo->assembly.symm          = symm;
	py_mpo->assembly.dtype         = dtype;
	py_mpo->assembly.num_local_ops = num_local_ops;
	py_mpo->assembly.num_coeffs    = num_coeffs;

	// construct the MPO corresponding to the assembly
	mpo_from_assembly(&py_mpo->assembly, &py_mpo->mpo);

	// need to keep assembly data in memory

	for (int i = 0; i < nchains; i++) {
		delete_op_chain(&chains[i]);
	}
	ct_free(chains);

	return (PyObject*)py_mpo;
}


static PyObject* Py_construct_ttno_from_opchains(PyObject* Py_UNUSED(self), PyObject* args)
{
	// data type
	const char* dtype_string;
	// number of physical lattice sites
	int nsites_physical;
	// neighbor map for tree topology
	PyObject* py_obj_tree_neighbors;
	// symmetry
	const char* symm_string;
	// operator chains
	PyObject* py_obj_chains;
	// local operator map (look-up table)
	PyObject* py_obj_opmap;
	// coefficient map (look-up table)
	PyObject* py_obj_coeffmap;
	// physical quantum numbers at each site
	PyObject* py_obj_qsite;

	// parse input arguments
	if (!PyArg_ParseTuple(args, "siOsOOOO",
			&dtype_string,
			&nsites_physical,
			&py_obj_tree_neighbors,
			&symm_string,
			&py_obj_chains,
			&py_obj_opmap,
			&py_obj_coeffmap,
			&py_obj_qsite)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: construct_ttno_from_opchains(dtype: str, nsites_physical: int, tree_neighbors, symm: str, chains, opmap, coeffmap, qsite)");
		return NULL;
	}

	// data type
	enum numeric_type dtype;
	if (parse_data_type(dtype_string, "unrecognized 'dtype' argument", &dtype) < 0) {
		return NULL;
	}

	// number of physical lattice sites
	if (nsites_physical <= 0) {
		char msg[1024];
		sprintf(msg, "'nsites_physical' must be a positive integer, received %i", nsites_physical);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	// retrieve topology
	struct abstract_graph topology;
	if (!PySequence_Check(py_obj_tree_neighbors)) {
		PyErr_SetString(PyExc_SyntaxError, "cannot interpret 'tree_neighbors' as a sequence");
		return NULL;
	}
	topology.num_nodes = (int)PySequence_Length(py_obj_tree_neighbors);
	if (topology.num_nodes < nsites_physical) {
		PyErr_SetString(PyExc_ValueError, "length of 'tree_neighbors' must be the overall number of sites (physical and branching)");
		return NULL;
	}
	topology.neighbor_map  = ct_malloc(topology.num_nodes * sizeof(int*));
	topology.num_neighbors = ct_malloc(topology.num_nodes * sizeof(int));
	for (int l = 0; l < topology.num_nodes; l++)
	{
		PyObject* py_neighbors = PySequence_GetItem(py_obj_tree_neighbors, l);
		if (!PySequence_Check(py_neighbors)) {
			PyErr_SetString(PyExc_SyntaxError, "cannot interpret entry of 'tree_neighbors' as a sequence");
			return NULL;
		}

		topology.num_neighbors[l] = (int)PySequence_Length(py_neighbors);
		topology.neighbor_map[l]  = ct_malloc(topology.num_neighbors[l] * sizeof(int));

		for (int i = 0; i < topology.num_neighbors[l]; i++)
		{
			PyObject* py_neigh = PySequence_GetItem(py_neighbors, i);
			if (!PyLong_Check(py_neigh)) {
				PyErr_SetString(PyExc_SyntaxError, "cannot interpret item in neighbor list inside 'tree_neighbors' as an integer");
				return NULL;
			}
			topology.neighbor_map[l][i] = (int)PyLong_AsLong(py_neigh);

			Py_DECREF(py_neigh);
		}

		Py_DECREF(py_neighbors);
	}
	if (!abstract_graph_is_consistent(&topology)) {
		PyErr_SetString(PyExc_ValueError, "'tree_neighbors' does not define a consistent graph; note that list of neighbors must be sorted");
		return NULL;
	}
	if (!abstract_graph_is_connected_tree(&topology)) {
		PyErr_SetString(PyExc_ValueError, "'tree_neighbors' does not define a connected tree");
		return NULL;
	}

	// symmetry
	enum abelian_symmetry symm;
	if (parse_abelian_symmetry(symm_string, "unrecognized 'symm' argument", &symm) < 0) {
		return NULL;
	}

	// local physical dimension and quantum numbers
	ct_long d;
	qnumber* qsite;
	{
		// convert 'py_obj_qsite' to a NumPy array
		PyArrayObject* py_qsite = (PyArrayObject*)PyArray_ContiguousFromObject(py_obj_qsite, NPY_INT, 1, 1);
		if (py_qsite == NULL) {
			PyErr_SetString(PyExc_ValueError, "converting 'qsite' input argument to a NumPy array with integer entries failed");
			return NULL;
		}
		if (PyArray_NDIM(py_qsite) != 1) {
			PyErr_SetString(PyExc_ValueError, "expecting a one-dimensional NumPy array for 'qsite'");
			Py_DECREF(py_qsite);
			return NULL;
		}

		d = PyArray_DIM(py_qsite, 0);
		if (d == 0) {
			PyErr_SetString(PyExc_ValueError, "'qsite' cannot be an empty list");
			Py_DECREF(py_qsite);
			return NULL;
		}

		qsite = ct_malloc(d * sizeof(qnumber));
		memcpy(qsite, PyArray_DATA(py_qsite), d * sizeof(qnumber));

		Py_DECREF(py_qsite);
	}

	// retrieve operator map
	int num_local_ops = (int)PySequence_Length(py_obj_opmap);
	if (num_local_ops == 0) {
		PyErr_SetString(PyExc_ValueError, "'opmap' cannot be an empty sequence");
		return NULL;
	}
	struct dense_tensor* opmap = ct_malloc(num_local_ops * sizeof(struct dense_tensor));
	for (int i = 0; i < num_local_ops; i++)
	{
		PyObject* item = PySequence_GetItem(py_obj_opmap, i);

		// convert 'item' to a NumPy array
		PyArrayObject* py_op = (PyArrayObject*)PyArray_ContiguousFromObject(item, numeric_to_numpy_type(dtype), 2, 2);
		if (py_op == NULL) {
			PyErr_SetString(PyExc_ValueError, "converting 'opmap' entry to a NumPy array failed");
			return NULL;
		}
		if (PyArray_NDIM(py_op) != 2) {
			PyErr_SetString(PyExc_ValueError, "expecting a two-dimensional NumPy array for each 'opmap' entry");
			Py_DECREF(py_op);
			return NULL;
		}
		if (PyArray_DIM(py_op, 0) != d || PyArray_DIM(py_op, 1) != d) {
			PyErr_SetString(PyExc_ValueError, "expecting a NumPy array of dimension 'd x d' for each 'opmap' entry, with 'd' the local physical dimension");
			Py_DECREF(py_op);
			return NULL;
		}

		const ct_long dim[2] = { d, d };
		allocate_dense_tensor(CT_GPU_CTX_ARG(global_gpu_ctx) dtype, 2, dim, &opmap[i]);
		if (dense_tensor_copy_from_host(PyArray_DATA(py_op), &opmap[i]) < 0) {
			PyErr_SetString(PyExc_RuntimeError, "error copying 'opmap' entry to dense tensor");
			Py_DECREF(py_op);
			return NULL;
		}

		Py_DECREF(py_op);
		Py_DECREF(item);
	}
	if (!dense_tensor_is_identity(&opmap[OID_IDENTITY], 0.)) {
		PyErr_SetString(PyExc_ValueError, "'opmap[0]' must be the identity");
		return NULL;
	}

	// retrieve coefficient map
	int num_coeffs = 0;
	void* coeffmap;
	{
		PyArrayObject* py_coeffmap = (PyArrayObject*)PyArray_ContiguousFromObject(py_obj_coeffmap, numeric_to_numpy_type(dtype), 1, 1);
		if (py_coeffmap == NULL) {
			PyErr_SetString(PyExc_ValueError, "converting 'coeffmap' to a NumPy array failed");
			return NULL;
		}
		if (PyArray_NDIM(py_coeffmap) != 1) {
			PyErr_SetString(PyExc_ValueError, "expecting a one-dimensional NumPy array for 'coeffmap'");
			Py_DECREF(py_coeffmap);
			return NULL;
		}
		num_coeffs = (int)PyArray_DIM(py_coeffmap, 0);
		if (num_coeffs < 2) {
			PyErr_SetString(PyExc_ValueError, "'coeffmap' must have at least two entries");
			Py_DECREF(py_coeffmap);
			return NULL;
		}

		coeffmap = ct_malloc(num_coeffs * sizeof_numeric_type(dtype));
		memcpy(coeffmap, PyArray_DATA(py_coeffmap), num_coeffs * sizeof_numeric_type(dtype));
		Py_DECREF(py_coeffmap);

		if (!coefficient_map_is_valid(dtype, coeffmap)) {
			PyErr_SetString(PyExc_ValueError, "'coeffmap' is invalid; first two entries must be 0 and 1, respectively");
			return NULL;
		}
	}

	// retrieve operator chains
	if (!PySequence_Check(py_obj_chains)) {
		PyErr_SetString(PyExc_SyntaxError, "cannot interpret 'chains' as a sequence");
		return NULL;
	}
	const int nchains = (int)PySequence_Length(py_obj_chains);
	if (nchains == 0) {
		PyErr_SetString(PyExc_ValueError, "'chains' cannot be an empty sequence");
		return NULL;
	}
	struct op_chain* chains = ct_malloc(nchains * sizeof(struct op_chain));
	for (int i = 0; i < nchains; i++)
	{
		PyObject* item = PySequence_GetItem(py_obj_chains, i);
		if (Py_TYPE(item) != &PyOpChainType) {
			PyErr_SetString(PyExc_ValueError, "cannot interpret entry in 'chains' as OpChain");
			Py_DECREF(item);
			return NULL;
		}
		copy_op_chain(&((PyOpChainObject*)item)->chain, &chains[i]);
		Py_DECREF(item);

		// consistency checks
		if (chains[i].istart < 0 || chains[i].istart + chains[i].length > nsites_physical) {
			char msg[1024];
			sprintf(msg, "chain %i has an invalid overall extent for a system with %i physical sites", i, nsites_physical);
			PyErr_SetString(PyExc_ValueError, msg);
			return NULL;
		}
		if (chains[i].cid < 0 || chains[i].cid >= num_coeffs) {
			char msg[1024];
			sprintf(msg, "in chain %i, coefficient ID '%i' is out of range", i, chains[i].cid);
			PyErr_SetString(PyExc_ValueError, msg);
			return NULL;
		}
		for (int l = 0; l < chains[i].length; l++) {
			if (chains[i].oids[l] < OID_NOP || chains[i].oids[l] >= num_local_ops) {
				char msg[1024];
				sprintf(msg, "in chain %i, operator ID '%i' is out of range", i, chains[i].oids[l]);
				PyErr_SetString(PyExc_ValueError, msg);
				return NULL;
			}
		}
	}

	PyTTNOObject* py_ttno = (PyTTNOObject*)PyTTNO_new(&PyTTNOType, NULL, NULL);
	if (py_ttno == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "error creating PyTTNO object");
		return NULL;
	}

	// create and fill TTNO assembly
	if (ttno_graph_from_opchains(chains, nchains, nsites_physical, &topology, &py_ttno->assembly.graph) < 0) {
		PyErr_SetString(PyExc_RuntimeError, "'ttno_graph_from_opchains' failed internally");
		Py_DECREF(py_ttno);
		return NULL;
	}
	py_ttno->assembly.opmap         = opmap;
	py_ttno->assembly.coeffmap      = coeffmap;
	py_ttno->assembly.qsite         = qsite;
	py_ttno->assembly.d             = d;
	py_ttno->assembly.symm          = symm;
	py_ttno->assembly.dtype         = dtype;
	py_ttno->assembly.num_local_ops = num_local_ops;
	py_ttno->assembly.num_coeffs    = num_coeffs;

	// construct the TTNO corresponding to the assembly
	ttno_from_assembly(&py_ttno->assembly, &py_ttno->ttno);

	// need to keep assembly data in memory

	delete_abstract_graph(&topology);

	for (int i = 0; i < nchains; i++) {
		delete_op_chain(&chains[i]);
	}
	ct_free(chains);

	return (PyObject*)py_ttno;
}


//________________________________________________________________________________________________________________________
///
/// \brief Two-site DMRG algorithm.
///
static PyObject* Py_dmrg(PyObject* Py_UNUSED(self), PyObject* args, PyObject* kwargs)
{
	// MPO representing the Hamiltonian
	PyMPOObject* py_mpo;
	// DMRG options
	struct dmrg_twosite_options options;
	dmrg_twosite_default_options(&options);
	// quantum number sector of the to-be optimized MPS
	qnumber qnum_sector = 0;
	// random number generator seed (for filling tensor entries of initial MPS)
	uint64_t rng_seed = 42;

	// parse input arguments
	char* kwlist[] = { "", "delta_en_tol", "max_num_sweeps", "maxiter_lanczos", "tol_split", "max_vdim", "qnum_sector", "rng_seed", NULL };
	if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O!|diidlil", kwlist,
			&PyMPOType, &py_mpo,
			&options.delta_en_tol,
			&options.max_num_sweeps,
			&options.maxiter_lanczos,
			&options.tol_split,
			&options.max_vdim,
			&qnum_sector,
			&rng_seed)) {
		char msg[1024];
		sprintf(msg, "error parsing input; syntax: dmrg(mpo, delta_en_tol=%g, max_num_sweeps=%i, maxiter_lanczos=%i, tol_split=%g, max_vdim=%li, qnum_sector=%i, rng_seed=%li)",
			options.delta_en_tol,
			options.max_num_sweeps,
			options.maxiter_lanczos,
			options.tol_split,
			options.max_vdim,
			qnum_sector,
			rng_seed);
		PyErr_SetString(PyExc_SyntaxError, msg);
		return NULL;
	}
	if (py_mpo->mpo.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPO object has not been initialized yet");
		return NULL;
	}
	if (options.delta_en_tol < 0) {
		char msg[1024];
		sprintf(msg, "'delta_en_tol' must be non-negative, received %g", options.delta_en_tol);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (options.max_num_sweeps <= 0) {
		char msg[1024];
		sprintf(msg, "'max_num_sweeps' must be a positive integer, received %i", options.max_num_sweeps);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (options.maxiter_lanczos <= 0) {
		char msg[1024];
		sprintf(msg, "'maxiter_lanczos' must be a positive integer, received %i", options.maxiter_lanczos);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (options.tol_split < 0 || options.tol_split > 1) {
		char msg[1024];
		sprintf(msg, "'tol_split' must be in the interval [0, 1], received %g", options.tol_split);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (options.max_vdim <= 0) {
		char msg[1024];
		sprintf(msg, "'max_vdim' must be a positive integer, received %li", options.max_vdim);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	// number of lattice sites
	const int nsites = py_mpo->mpo.nsites;
	assert(nsites > 0);

	PyMPSObject* py_psi = (PyMPSObject*)PyMPS_new(&PyMPSType, NULL, NULL);
	if (py_psi == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "error creating PyMPS object");
		return NULL;
	}
	// initial state vector as MPS
	struct rng_state rng_state;
	seed_rng_state(rng_seed, &rng_state);
	construct_random_mps(CT_GPU_CTX_ARG(global_gpu_ctx) py_mpo->mpo.a[0].dtype, py_mpo->mpo.nsites, py_mpo->mpo.d, py_mpo->mpo.symm, py_mpo->mpo.qsite, qnum_sector, options.max_vdim, &rng_state, &py_psi->mps);
	if (mps_norm(&py_psi->mps) == 0) {
		PyErr_WarnEx(PyExc_RuntimeWarning, "initial random MPS has norm zero (possibly due to mismatching quantum numbers)", 1);
	}

	// run two-site DMRG
	struct dmrg_twosite_info info;
	int ret;
	// release the global interpreter lock (GIL) while running the C code (which does not access any Python objects),
	// such that, e.g., Jupyter can forward the progress output immediately
	Py_BEGIN_ALLOW_THREADS
	ret = dmrg_twosite(&py_mpo->mpo, &options, &py_psi->mps, &info);
	Py_END_ALLOW_THREADS
	if (ret < 0) {
		delete_dmrg_twosite_info(&info);
		PyMPS_dealloc(py_psi);
		PyErr_SetString(PyExc_RuntimeError, "two-site DMRG failed internally (likely since Krylov subspace method did not converge)");
		return NULL;
	}

	// store 'en_sweeps' in a Python list
	PyObject* py_en_sweeps = PyList_New(info.num_sweeps);
	if (py_en_sweeps == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create 'en_sweeps' return value list");
		return NULL;
	}
	for (int i = 0; i < info.num_sweeps; i++) {
		if (PyList_SetItem(py_en_sweeps, i, PyFloat_FromDouble(info.en_sweeps[i])) < 0) {
			Py_DECREF(py_en_sweeps);
			PyErr_SetString(PyExc_RuntimeError, "set 'en_sweeps' list item");
			return NULL;
		}
	}

	// store 'entropy' in a Python list
	PyObject* py_entropy = PyList_New(nsites - 1);
	if (py_entropy == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "create 'entropy' return value list");
		return NULL;
	}
	for (int i = 0; i < nsites - 1; i++) {
		if (PyList_SetItem(py_entropy, i, PyFloat_FromDouble(info.entropy[i])) < 0) {
			Py_DECREF(py_entropy);
			PyErr_SetString(PyExc_RuntimeError, "set 'entropy' list item");
			return NULL;
		}
	}

	// clean up
	delete_dmrg_twosite_info(&info);

	return PyTuple_Pack(3, py_psi, py_en_sweeps, py_entropy);
}


//________________________________________________________________________________________________________________________
///
/// \brief Two-site TDVP time evolution algorithm, updating the MPS 'psi' in-place.
///
static PyObject* Py_tdvp(PyObject* Py_UNUSED(self), PyObject* args, PyObject* kwargs)
{
	// MPO representing the Hamiltonian
	PyMPOObject* py_mpo;
	// MPS representing the state, will be updated in-place
	PyMPSObject* py_psi;
	// time step
	PyObject* py_dt;
	// number of time steps
	int num_steps;
	// TDVP options
	struct tdvp_twosite_options options;
	tdvp_twosite_default_options(&options);

	// parse input arguments
	char* kwlist[] = { "", "", "", "", "numiter_lanczos", "tol_split", "max_vdim", NULL };
	if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O!OiO!|idl", kwlist,
			&PyMPOType, &py_mpo,
			&py_dt,
			&num_steps,
			&PyMPSType, &py_psi,
			&options.numiter_lanczos,
			&options.tol_split,
			&options.max_vdim)) {
		char msg[1024];
		sprintf(msg, "error parsing input; syntax: tdvp(mpo: MPO, dt, num_steps: int, psi: MPS, numiter_lanczos=%i, tol_split=%g, max_vdim=%li)",
			options.numiter_lanczos,
			options.tol_split,
			options.max_vdim);
		PyErr_SetString(PyExc_SyntaxError, msg);
		return NULL;
	}
	if (py_mpo->mpo.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPO object has not been initialized yet");
		return NULL;
	}
	if (py_psi->mps.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPS object has not been initialized yet");
		return NULL;
	}
	if (py_mpo->mpo.nsites != py_psi->mps.nsites) {
		char msg[1024];
		sprintf(msg, "number of lattice sites of MPO (%i) and MPS (%i) do not agree", py_mpo->mpo.nsites, py_psi->mps.nsites);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (py_mpo->mpo.nsites < 2) {
		PyErr_SetString(PyExc_ValueError, "two-site TDVP requires at least two lattice sites");
		return NULL;
	}
	if (py_mpo->mpo.d != py_psi->mps.d) {
		char msg[1024];
		sprintf(msg, "local physical dimensions of MPO (%li) and MPS (%li) do not agree", py_mpo->mpo.d, py_psi->mps.d);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (py_mpo->mpo.symm != py_psi->mps.symm) {
		PyErr_SetString(PyExc_ValueError, "symmetries of MPO and MPS do not agree");
		return NULL;
	}
	if (!qnumber_all_equal(py_mpo->mpo.d, py_mpo->mpo.qsite, py_psi->mps.qsite)) {
		PyErr_SetString(PyExc_ValueError, "physical quantum numbers of MPO and MPS do not agree");
		return NULL;
	}
	if (py_mpo->mpo.a[0].dtype != py_psi->mps.a[0].dtype) {
		PyErr_SetString(PyExc_ValueError, "numeric data types of MPO and MPS do not agree");
		return NULL;
	}
	ct_numeric dt;
	if (parse_numeric_scalar(py_dt, py_psi->mps.a[0].dtype, "dt", dt) < 0) {
		return NULL;
	}
	if (num_steps < 0) {
		char msg[1024];
		sprintf(msg, "'num_steps' must be a non-negative integer, received %i", num_steps);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (options.numiter_lanczos <= 0) {
		char msg[1024];
		sprintf(msg, "'numiter_lanczos' must be a positive integer, received %i", options.numiter_lanczos);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (options.tol_split < 0 || options.tol_split > 1) {
		char msg[1024];
		sprintf(msg, "'tol_split' must be in the interval [0, 1], received %g", options.tol_split);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (options.max_vdim <= 0) {
		char msg[1024];
		sprintf(msg, "'max_vdim' must be a positive integer, received %li", options.max_vdim);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	// run two-site TDVP
	int ret;
	// release the global interpreter lock (GIL) while running the C code (which does not access any Python objects),
	// such that, e.g., Jupyter can forward the progress output immediately
	Py_BEGIN_ALLOW_THREADS
	ret = tdvp_twosite(&py_mpo->mpo, dt, num_steps, &options, &py_psi->mps);
	Py_END_ALLOW_THREADS
	if (ret < 0) {
		PyErr_SetString(PyExc_RuntimeError, "two-site TDVP failed internally");
		return NULL;
	}

	Py_RETURN_NONE;
}


//________________________________________________________________________________________________________________________
///
/// \brief Compute the value and gradient of `<chi | op | psi>` with respect to the internal MPO coefficients.
///
static PyObject* Py_operator_average_coefficient_gradient(PyObject* Py_UNUSED(self), PyObject* args)
{
	// MPO representing the operator
	PyMPOObject* py_op;
	PyMPSObject* py_psi;
	PyMPSObject* py_chi;

	// parse input arguments
	if (!PyArg_ParseTuple(args, "O!O!O!",
		&PyMPOType, &py_op,
		&PyMPSType, &py_psi,
		&PyMPSType, &py_chi)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: operator_average_coefficient_gradient(op: MPO, psi: MPS, chi: MPS)");
		return NULL;
	}

	if (py_op->mpo.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPO 'op' has not been initialized yet");
		return NULL;
	}
	if ((py_op->assembly.d != py_op->mpo.d) || (py_op->assembly.graph.nsites != py_op->mpo.nsites)) {
		PyErr_SetString(PyExc_RuntimeError, "PyMPO object is internally inconsistent");
		return NULL;
	}
	if (py_psi->mps.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPS 'psi' has not been initialized yet");
		return NULL;
	}
	if (py_chi->mps.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "MPS 'chi' has not been initialized yet");
		return NULL;
	}
	// compatibility checks
	if ((py_op->assembly.d != py_psi->mps.d) ||
	    (py_op->assembly.d != py_chi->mps.d)) {
		PyErr_SetString(PyExc_ValueError, "local Hilbert space dimensions of 'op', 'psi' and 'chi' do not agree");
		return NULL;
	}
	if ((py_op->assembly.symm != py_psi->mps.symm) ||
	    (py_op->assembly.symm != py_chi->mps.symm)) {
		PyErr_SetString(PyExc_ValueError, "abelian symmetries of 'op', 'psi' and 'chi' do not agree");
		return NULL;
	}
	if (!qnumber_all_equal(py_op->assembly.d, py_op->assembly.qsite, py_psi->mps.qsite) ||
	    !qnumber_all_equal(py_op->assembly.d, py_op->assembly.qsite, py_chi->mps.qsite)) {
		PyErr_SetString(PyExc_ValueError, "local Hilbert space quantum numbers of 'op', 'psi' and 'chi' do not agree");
		return NULL;
	}
	if ((py_op->assembly.dtype != py_psi->mps.a[0].dtype) ||
	    (py_op->assembly.dtype != py_chi->mps.a[0].dtype)) {
		PyErr_SetString(PyExc_ValueError, "numeric data types of 'op', 'psi' and 'chi' do not agree");
		return NULL;
	}
	if ((py_op->assembly.graph.nsites != py_psi->mps.nsites) ||
	    (py_op->assembly.graph.nsites != py_chi->mps.nsites)) {
		PyErr_SetString(PyExc_ValueError, "number of lattice sites of 'op', 'psi' and 'chi' do not agree");
		return NULL;
	}

	void* avr = ct_malloc(sizeof_numeric_type(py_op->assembly.dtype));
	void* dcoeff = ct_malloc(py_op->assembly.num_coeffs * sizeof_numeric_type(py_op->assembly.dtype));
	operator_average_coefficient_gradient(&py_op->assembly, &py_psi->mps, &py_chi->mps, avr, dcoeff);

	PyArrayObject* py_avr = (PyArrayObject*)PyArray_SimpleNew(0, NULL, numeric_to_numpy_type(py_op->assembly.dtype));
	if (py_avr == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "error creating NumPy scalar");
		return NULL;
	}
	memcpy(PyArray_DATA(py_avr), avr, sizeof_numeric_type(py_op->assembly.dtype));

	npy_intp dims[1] = { py_op->assembly.num_coeffs };
	PyArrayObject* py_dcoeff = (PyArrayObject*)PyArray_SimpleNew(1, dims, numeric_to_numpy_type(py_op->assembly.dtype));
	if (py_dcoeff == NULL) {
		PyErr_SetString(PyExc_RuntimeError, "error creating NumPy vector");
		return NULL;
	}
	memcpy(PyArray_DATA(py_dcoeff), dcoeff, py_op->assembly.num_coeffs * sizeof_numeric_type(py_op->assembly.dtype));

	ct_free(dcoeff);
	ct_free(avr);

	return PyTuple_Pack(2, py_avr, py_dcoeff);
}


//________________________________________________________________________________________________________________________
///
/// \brief Perform a Basis-Update and Galerkin (BUG) rank-adaptive tree tensor network integration step
/// for a Schrödinger differential equation with Hamiltonian given as TTNO.
/// The 'state' is updated in-place.
///
static PyObject* Py_bug_tree_time_step(PyObject* Py_UNUSED(self), PyObject* args, PyObject* kwargs)
{
	// TTNS representing the state, will be updated in-place
	PyTTNSObject* py_state;
	// TTNO representing the operator
	PyTTNOObject* py_op;
	// site index of the logical tree root node
	int i_root;
	// prefactor of the right side
	PyObject* py_prefactor;
	// time step
	double dt;
	// relative compression tolerance
	double rel_tol_compress = 1e-5;
	// maximum bond dimension
	ct_long max_vdim = INT64_MAX;

	// parse input arguments
	char* kwlist[] = { "", "", "", "", "", "rel_tol_compress", "max_vdim", NULL };
	if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O!O!iOd|dl", kwlist,
			&PyTTNSType, &py_state,
			&PyTTNOType, &py_op,
			&i_root,
			&py_prefactor,
			&dt,
			&rel_tol_compress,
			&max_vdim)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: bug_tree_time_step(state: TTNS, op: TTNO, i_root: int, prefactor, dt: float, rel_tol_compress=1e-5, max_vdim=int_max)");
		return NULL;
	}
	if (py_state->ttns.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNS 'state' has not been initialized yet");
		return NULL;
	}
	if (py_op->ttno.a == NULL) {
		PyErr_SetString(PyExc_ValueError, "TTNO 'op' has not been initialized yet");
		return NULL;
	}
	if (!abstract_graph_equal(&py_state->ttns.topology, &py_op->ttno.topology)) {
		PyErr_SetString(PyExc_ValueError, "site topologies of 'state' and 'op' do not agree");
		return NULL;
	}
	if (py_state->ttns.a[0].dtype != py_op->ttno.a[0].dtype) {
		PyErr_SetString(PyExc_ValueError, "numeric data types of 'state' and 'op' do not agree");
		return NULL;
	}
	if (i_root < 0 || i_root >= py_state->ttns.topology.num_nodes) {
		char msg[1024];
		sprintf(msg, "site index i_root = %i is out of range", i_root);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	ct_numeric prefactor;
	if (parse_numeric_scalar(py_prefactor, py_state->ttns.a[0].dtype, "prefactor", prefactor) < 0) {
		return NULL;
	}
	if (rel_tol_compress < 0) {
		char msg[1024];
		sprintf(msg, "'rel_tol_compress' must be non-negative, received %g", rel_tol_compress);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}
	if (max_vdim <= 0) {
		char msg[1024];
		sprintf(msg, "'max_vdim' must be a positive integer, received %li", max_vdim);
		PyErr_SetString(PyExc_ValueError, msg);
		return NULL;
	}

	int ret;
	// release the global interpreter lock (GIL) while running the C code (which does not access any Python objects),
	// such that, e.g., Jupyter can forward the progress output immediately
	Py_BEGIN_ALLOW_THREADS
	ret = bug_tree_time_step(&py_op->ttno, i_root, prefactor, dt, rel_tol_compress, max_vdim, &py_state->ttns);
	Py_END_ALLOW_THREADS
	if (ret < 0) {
		PyErr_SetString(PyExc_RuntimeError, "bug_tree_time_step failed internally");
		return NULL;
	}

	Py_RETURN_NONE;
}


//________________________________________________________________________________________________________________________
///
/// \brief Set the ChemTensor verbosity level.
///
static PyObject* Py_set_verbosity(PyObject* Py_UNUSED(self), PyObject* args)
{
	const char* level_string;
	if (!PyArg_ParseTuple(args, "s", &level_string)) {
		PyErr_SetString(PyExc_SyntaxError, "error parsing input; syntax: set_verbosity(level: str)");
		return NULL;
	}
	enum verbosity_level level;
	if (parse_verbosity_level(level_string, "unrecognized 'level' argument", &level) < 0) {
		return NULL;
	}

	// actually set the global verbosity variable
	ct_verbosity = level;

	Py_RETURN_NONE;
}


//________________________________________________________________________________________________________________________
///
/// \brief Indicate whether GPU support is enabled.
///
static PyObject* Py_gpu_enabled(PyObject* Py_UNUSED(self), PyObject* Py_UNUSED(args))
{
	#ifndef CT_ENABLE_GPU
	Py_RETURN_FALSE;
	#else
	Py_RETURN_TRUE;
	#endif
}


//________________________________________________________________________________________________________________________
///
/// \brief Get the maximum number of OpenMP threads, or 0 if OpenMP is not available.
///
static PyObject* Py_get_max_openmp_threads(PyObject* Py_UNUSED(self), PyObject* Py_UNUSED(args))
{
	#ifdef _OPENMP
	return PyLong_FromLong(omp_get_max_threads());
	#else
	return PyLong_FromLong(0);
	#endif
}


static PyMethodDef methods[] = {
	{
		.ml_name  = "encode_quantum_number_pair",
		.ml_meth  = Py_encode_quantum_number_pair,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Encode a pair of quantum numbers into a single quantum number.\nSyntax: encode_quantum_number_pair(qa: int, qb: int)",
	},
	{
		.ml_name  = "decode_quantum_number_pair",
		.ml_meth  = Py_decode_quantum_number_pair,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Decode a quantum number into two separate quantum numbers.\nSyntax: decode_quantum_number_pair(qnum: int)",
	},
	{
		.ml_name  = "construct_random_mps",
		.ml_meth  = (PyCFunction)Py_construct_random_mps,
		.ml_flags = METH_VARARGS | METH_KEYWORDS,
		.ml_doc   = "Construct a matrix product state with random normal tensor entries, given an overall quantum number sector and maximum virtual bond dimension.\nSyntax: construct_random_mps(dtype, nsites, symm, qsite, qnum_sector, max_vdim=256, rng_seed=42, normalize=True)",
	},
	{
		.ml_name  = "construct_random_ttns",
		.ml_meth  = (PyCFunction)Py_construct_random_ttns,
		.ml_flags = METH_VARARGS | METH_KEYWORDS,
		.ml_doc   = "Construct a tree tensor network state with random normal tensor entries, given the tree topology, an overall quantum number sector and maximum virtual bond dimension.\nSyntax: construct_random_ttns(dtype, nsites_physical, tree_neighbors, symm, qsites, qnum_sector, max_vdim=256, rng_seed=42, normalize=True)",
	},
	{
		.ml_name  = "construct_ising_1d_mpo",
		.ml_meth  = Py_construct_ising_1d_mpo,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Contruct an MPO representation of the Ising Hamiltonian 'sum J Z Z + h Z + g X' on a one-dimensional lattice.\nSyntax: construct_ising_1d_mpo(nsites: int, J: float, h: float, g: float)",
	},
	{
		.ml_name  = "construct_heisenberg_xxz_1d_mpo",
		.ml_meth  = Py_construct_heisenberg_xxz_1d_mpo,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Construct an MPO representation of the XXZ Heisenberg Hamiltonian 'sum J (X X + Y Y + D Z Z) - h Z' on a one-dimensional lattice.\nSyntax: construct_heisenberg_xxz_1d_mpo(nsites: int, J: float, D: float, h: float)",
	},
	{
		.ml_name  = "construct_bose_hubbard_1d_mpo",
		.ml_meth  = Py_construct_bose_hubbard_1d_mpo,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Construct an MPO representation of the Bose-Hubbard Hamiltonian with nearest-neighbor hopping on a one-dimensional lattice.\nSyntax: construct_bose_hubbard_1d_mpo(nsites: int, d: int, t: float, u: float, mu: float)",
	},
	{
		.ml_name  = "construct_fermi_hubbard_1d_mpo",
		.ml_meth  = Py_construct_fermi_hubbard_1d_mpo,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Construct an MPO representation of the Fermi-Hubbard Hamiltonian with nearest-neighbor hopping on a one-dimensional lattice.\nSyntax: construct_fermi_hubbard_1d_mpo(nsites: int, t: float, u: float, mu: float)",
	},
	{
		.ml_name  = "construct_molecular_hamiltonian_mpo",
		.ml_meth  = (PyCFunction)Py_construct_molecular_hamiltonian_mpo,
		.ml_flags = METH_VARARGS | METH_KEYWORDS,
		.ml_doc   = "Construct a molecular Hamiltonian as MPO, using physicists' convention for the interaction term:\nH = sum_{i,j} t_{i,j} ad_i a_j + 1/2 sum_{i,j,k,l} v_{i,j,k,l} ad_i ad_j a_l a_k\nSyntax: construct_molecular_hamiltonian_mpo(tkin, vint, optimize=False)",
	},
	{
		.ml_name  = "construct_spin_molecular_hamiltonian_mpo",
		.ml_meth  = (PyCFunction)Py_construct_spin_molecular_hamiltonian_mpo,
		.ml_flags = METH_VARARGS | METH_KEYWORDS,
		.ml_doc   = "Construct a molecular Hamiltonian as MPO assuming a spin orbital basis, using physicists' convention for the interaction term:\nH = sum_{i,j,sigma} t_{i,j} ad_{i,sigma} a_{j,sigma} + 1/2 sum_{i,j,k,l,sigma,tau} v_{i,j,k,l} ad_{i,sigma} ad_{j,tau} a_{l,tau} a_{k,sigma}\nSyntax: construct_spin_molecular_hamiltonian_mpo(tkin, vint, optimize=False)",
	},
	{
		.ml_name  = "construct_mpo_from_opchains",
		.ml_meth  = Py_construct_mpo_from_opchains,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Construct an MPO from a list of operator chains.\nSyntax: construct_mpo_from_opchains(dtype: str, nsites: int, symm: str, chains, opmap, coeffmap, qsite)",
	},
	{
		.ml_name  = "construct_ttno_from_opchains",
		.ml_meth  = Py_construct_ttno_from_opchains,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Construct a TTNO from a list of operator chains.\nSyntax: construct_ttno_from_opchains(dtype: str, nsites_physical: int, tree_neighbors, symm: str, chains, opmap, coeffmap, qsite)",
	},
	{
		.ml_name  = "dmrg",
		.ml_meth  = (PyCFunction)Py_dmrg,
		.ml_flags = METH_VARARGS | METH_KEYWORDS,
		.ml_doc   = "Run the two-site DMRG algorithm for the Hamiltonian provided as MPO.\nSyntax: dmrg(mpo, delta_en_tol=1e-8, max_num_sweeps=6, maxiter_lanczos=20, tol_split=1e-10, max_vdim=256, qnum_sector=0, rng_seed=42)",
	},
	{
		.ml_name  = "tdvp",
		.ml_meth  = (PyCFunction)Py_tdvp,
		.ml_flags = METH_VARARGS | METH_KEYWORDS,
		.ml_doc   = "Run the two-site TDVP algorithm for the Hamiltonian provided as MPO, updating the MPS 'psi' in-place by 'num_steps' time steps of size 'dt' (evolution operator exp(-dt H), i.e., use purely imaginary 'dt' for real-time evolution).\nSyntax: tdvp(mpo: MPO, dt, num_steps: int, psi: MPS, numiter_lanczos=20, tol_split=1e-10, max_vdim=256)",
	},
	{
		.ml_name  = "operator_average_coefficient_gradient",
		.ml_meth  = Py_operator_average_coefficient_gradient,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Compute the value and gradient of `<chi | op | psi>` with respect to the internal MPO coefficients.\nSyntax: operator_average_coefficient_gradient(op: MPO, psi: MPS: chi: MPS)",
	},
	{
		.ml_name  = "bug_tree_time_step",
		.ml_meth  = (PyCFunction)Py_bug_tree_time_step,
		.ml_flags = METH_VARARGS | METH_KEYWORDS,
		.ml_doc   = "Perform a Basis-Update and Galerkin (BUG) rank-adaptive tree tensor network integration step.\nSyntax: bug_tree_time_step(state: TTNS, op: TTNO, i_root: int, prefactor, dt: float, rel_tol_compress=1e-5, max_vdim=int_max)",
	},
	{
		.ml_name  = "set_verbosity",
		.ml_meth  = Py_set_verbosity,
		.ml_flags = METH_VARARGS,
		.ml_doc   = "Set the ChemTensor verbosity level.\nSyntax: set_verbosity(level: str), with level one of \"none\", \"basic\" or \"timing\"",
	},
	{
		.ml_name  = "gpu_enabled",
		.ml_meth  = Py_gpu_enabled,
		.ml_flags = METH_NOARGS,
		.ml_doc   = "Indicate whether GPU support is enabled.",
	},
	{
		.ml_name  = "get_max_openmp_threads",
		.ml_meth  = Py_get_max_openmp_threads,
		.ml_flags = METH_NOARGS,
		.ml_doc   = "Get the maximum number of OpenMP threads, or 0 if OpenMP is not available.",
	},
	{
		0  // sentinel
	},
};


static struct PyModuleDef module = {
	.m_base     = PyModuleDef_HEAD_INIT,
	.m_name     = "chemtensor",  // name of module
	.m_doc      = "chemtensor module for tensor network methods applied to chemical systems",  // module documentation, may be NULL
	.m_size     = -1,            // size of per-interpreter state of the module, or -1 if the module keeps state in global variables
	.m_methods  = methods,       // module methods
	.m_slots    = NULL,          // slot definitions for multi-phase initialization
	.m_traverse = NULL,          // traversal function to call during GC traversal of the module object, or NULL if not needed
	.m_clear    = NULL,          // a clear function to call during GC clearing of the module object, or NULL if not needed
	.m_free     = NULL,          // a function to call during deallocation of the module object, or NULL if not needed
};


PyMODINIT_FUNC PyInit_chemtensor_pymodule(void)
{
	// import NumPy array module (required)
	import_array();

	if (PyType_Ready(&PyMPSType) < 0) {
		return NULL;
	}
	if (PyType_Ready(&PyOpChainType) < 0) {
		return NULL;
	}
	if (PyType_Ready(&PyMPOType) < 0) {
		return NULL;
	}
	if (PyType_Ready(&PyTTNSType) < 0) {
		return NULL;
	}
	if (PyType_Ready(&PyTTNOType) < 0) {
		return NULL;
	}

	PyObject* m = PyModule_Create(&module);
	if (m == NULL) {
		return NULL;
	}

	// register MPS type
	Py_INCREF(&PyMPSType);
	if (PyModule_AddObject(m, "MPS", (PyObject*)&PyMPSType) < 0) {
		Py_DECREF(&PyMPSType);
		Py_DECREF(m);
		return NULL;
	}

	// register OpChain type
	Py_INCREF(&PyOpChainType);
	if (PyModule_AddObject(m, "OpChain", (PyObject*)&PyOpChainType) < 0) {
		Py_DECREF(&PyOpChainType);
		Py_DECREF(m);
		return NULL;
	}

	// register MPO type
	Py_INCREF(&PyMPOType);
	if (PyModule_AddObject(m, "MPO", (PyObject*)&PyMPOType) < 0) {
		Py_DECREF(&PyMPOType);
		Py_DECREF(m);
		return NULL;
	}

	// register TTNS type
	Py_INCREF(&PyTTNSType);
	if (PyModule_AddObject(m, "TTNS", (PyObject*)&PyTTNSType) < 0) {
		Py_DECREF(&PyTTNSType);
		Py_DECREF(m);
		return NULL;
	}

	// register TTNO type
	Py_INCREF(&PyTTNOType);
	if (PyModule_AddObject(m, "TTNO", (PyObject*)&PyTTNOType) < 0) {
		Py_DECREF(&PyTTNOType);
		Py_DECREF(m);
		return NULL;
	}

	#ifdef CT_ENABLE_GPU
	global_gpu_ctx = mojo_gpu_create_context();
	if (global_gpu_ctx == NULL) {
		Py_DECREF(m);
		PyErr_SetString(PyExc_RuntimeError, "error creating GPU device context");
		return NULL;
	}
	// destroy the context only at the very end of interpreter finalization, after all Python objects holding GPU tensors have been deallocated
	if (Py_AtExit(destroy_global_gpu_ctx) < 0) {
		mojo_gpu_destroy_context(global_gpu_ctx);
		global_gpu_ctx = NULL;
		Py_DECREF(m);
		PyErr_SetString(PyExc_RuntimeError, "error registering GPU device context cleanup function");
		return NULL;
	}
	#endif

	return m;
}
