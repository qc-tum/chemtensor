# Shared library written in Mojo and callable from C (see gpu_linalg.h): manages tensors in GPU memory and performs
# dense linear algebra and tensor operations on them, namely
#   - vector operations (BLAS-like ?axpy and ?scal, complex conjugation, activation functions) and elementwise type casting,
#   - reductions (Euclidean norm, inner product, counting of non-zero entries or of entries deviating by more than a tolerance, trace),
#   - index manipulations of tensors (generalized transposition, slicing, extraction and insertion of sub-blocks,
#     zero padding, broadcasting, pointwise multiplication, Kronecker product, cyclic partial trace),
#   - neighbor summation over the edges of a graph, with channels and angular (spherical harmonics) indices,
#   - matrix multiplications (BLAS-like ?gemm, using 'linalg.matmul' from the Mojo kernel library),
#   - QR and RQ decompositions (Householder reflections) of batches of small to medium-sized matrices,
#     and of single larger matrices (blocked algorithm, compact WY representation).
#
# The GPU device context is allocated on the heap and handed to C as an opaque
# pointer. A tensor in GPU memory is represented on the C side by its raw device
# pointer only, using a single generic handle type for all data types. Memory
# operations (allocation, deallocation, upload, download, copy) work on raw bytes, while
# the numerical operations receive the numeric data type as argument and interpret the memory accordingly.
# Tensor data only moves between host and GPU on explicit upload/download.
#
# Complex tensors are stored as interleaved (real, imaginary) pairs of real numbers,
# matching the memory layout of C99 complex arrays.
#
# The file is organized by functionality: each section contains the GPU kernels and host-side implementation
# of an operation, followed by the corresponding C functions exported by the library (declared in gpu_linalg.h),
# which dispatch according to the numeric data type where applicable.

from std.ffi import c_int
from std.math import exp, floor, hypot, isnan, sqrt
from std.memory import bitcast, unsafe_stack_allocation
from std.memory.alloc import unsafe_alloc
from std.sys import size_of, bit_width_of
from max.gpu import global_idx, block_idx, thread_idx, grid_dim
from max.gpu.primitives import block
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext, DeviceBuffer
from layout import TileTensor, Coord, row_major
from linalg.matmul import matmul


# opaque handle or untyped pointer ('void*') as seen from C; 'None' corresponds to a NULL pointer
# (sizes and dimensions are passed as 'Int64', corresponding to 'ct_long' in C)
comptime Handle = OptionalMutPointer[NoneType, MutUntrackedOrigin]

# numeric data type identifiers, matching 'enum numeric_type' in 'numeric.h'
comptime CT_SINGLE_REAL    = c_int(0)
comptime CT_DOUBLE_REAL    = c_int(1)
comptime CT_SINGLE_COMPLEX = c_int(2)
comptime CT_DOUBLE_COMPLEX = c_int(3)


# ________________________________________________________________________________________________________________________
#
# handle helpers
#

def _context(handle: Handle) raises -> ref[MutUntrackedOrigin] DeviceContext:
    """
    Access the device context referenced by 'handle', raising an error for a NULL pointer.
    """
    if not handle:
        raise Error("invalid device context (NULL pointer)")
    return handle.value().unsafe_bitcast[DeviceContext]()[]


def _num_elements(rows: Int64, cols: Int64) raises -> Int:
    if rows <= 0 or cols <= 0:
        raise Error("matrix dimensions must be positive")
    return Int(rows) * Int(cols)


def _check_num_bytes(num_bytes: Int64) raises -> Int:
    if num_bytes <= 0:
        raise Error("number of bytes must be positive")
    return Int(num_bytes)


def _read_scalar[dtype: DType](ptr: Handle, index: Int, name: StaticString) raises -> Scalar[dtype]:
    """
    Read entry 'index' of the host array of 'dtype' values referenced by the untyped pointer 'ptr'
    (index 0 and 1 are the real and imaginary parts of a complex scalar).
    """
    if not ptr:
        raise Error("invalid '", name, "' (NULL pointer)")
    return ptr.value().unsafe_bitcast[Scalar[dtype]]()[unsafe_offset=index]


def _borrow_buffer[dtype: DType](ctx: DeviceContext, t: Handle, size: Int) raises -> DeviceBuffer[dtype]:
    """
    Wrap the device pointer 't' as a non-owning buffer of 'size' elements (the memory stays allocated).
    """
    if not t:
        raise Error("invalid tensor (NULL pointer)")
    return DeviceBuffer[dtype](ctx, t.value().unsafe_bitcast[Scalar[dtype]](), size, owning=False)


# ________________________________________________________________________________________________________________________
#
# device context
#

@export("mojo_gpu_create_context")
def create_context() abi("C") -> Handle:
    """
    Create a GPU device context on the heap, returning NULL on failure.
    """
    try:
        var ctx = DeviceContext()
        var p = unsafe_alloc[DeviceContext](1)
        p.unsafe_write(ctx^)
        return p.unsafe_bitcast[NoneType]()
    except e:
        print("mojo_gpu_create_context failed:", e)
        return None


@export("mojo_gpu_destroy_context")
def destroy_context(ctx: Handle) abi("C"):
    """
    Destroy a GPU device context (NULL is ignored).
    """
    if not ctx:
        return
    var p = ctx.value().unsafe_bitcast[DeviceContext]()
    # run the destructor of the context, then free the heap memory
    p.unsafe_deinit_pointee()
    p.unsafe_free()


@export("mojo_gpu_synchronize")
def synchronize(ctx: Handle) abi("C") -> c_int:
    """
    Wait until all enqueued GPU operations have completed.
    """
    try:
        _context(ctx).synchronize()
    except e:
        print("mojo_gpu_synchronize failed:", e)
        return -1
    return 0


# ________________________________________________________________________________________________________________________
#
# memory operations
#
# Tensors are allocated as raw bytes; the numerical operations reinterpret the
# memory according to the numeric data type passed by the caller.
#

def _tensor_malloc(ctx: Handle, num_bytes: Int64) -> Handle:
    try:
        var buffer = _context(ctx).enqueue_create_buffer[DType.uint8](_check_num_bytes(num_bytes))
        # release ownership: from now on, the memory is only referenced by the raw device pointer
        return buffer^.take_ptr().unsafe_bitcast[NoneType]()
    except e:
        print("allocating GPU tensor failed:", e)
        return None


def _tensor_calloc(ctx: Handle, num_bytes: Int64) -> Handle:
    try:
        ref context = _context(ctx)
        var buffer = context.enqueue_create_buffer[DType.uint8](_check_num_bytes(num_bytes))
        # set all bytes to zero; an all-zero bit pattern represents 0 for all supported
        # numeric data types (IEEE floating-point numbers and interleaved complex numbers);
        # enqueued on the stream of the context, i.e., completed before any subsequent operation
        context.enqueue_memset(buffer, UInt8(0))
        # release ownership: from now on, the memory is only referenced by the raw device pointer
        return buffer^.take_ptr().unsafe_bitcast[NoneType]()
    except e:
        print("allocating GPU tensor failed:", e)
        return None


def _tensor_free(ctx: Handle, t: Handle, num_bytes: Int64):
    if not t:
        return
    try:
        ref context = _context(ctx)
        # re-wrap the device pointer as owning buffer, such that its destructor frees the memory
        # (asynchronously, after all enqueued operations using the tensor have completed)
        _ = DeviceBuffer[DType.uint8](context, t.value().unsafe_bitcast[UInt8](), _check_num_bytes(num_bytes), owning=True)
    except e:
        print("freeing GPU tensor failed:", e)


def _tensor_upload(ctx: Handle, t: Handle, num_bytes: Int64, data: Handle) -> c_int:
    try:
        ref context = _context(ctx)
        var buffer = _borrow_buffer[DType.uint8](context, t, _check_num_bytes(num_bytes))
        if not data:
            raise Error("invalid host data (NULL pointer)")
        context.enqueue_copy(buffer, data.value().unsafe_bitcast[UInt8]())
        # wait for completion, such that the caller may modify or free 'data' immediately
        context.synchronize()
    except e:
        print("uploading tensor to GPU failed:", e)
        return -1
    return 0


def _tensor_download(ctx: Handle, t: Handle, num_bytes: Int64, data: Handle) -> c_int:
    try:
        ref context = _context(ctx)
        var buffer = _borrow_buffer[DType.uint8](context, t, _check_num_bytes(num_bytes))
        if not data:
            raise Error("invalid host data (NULL pointer)")
        context.enqueue_copy(data.value().unsafe_bitcast[UInt8](), buffer)
        # wait for completion, such that the result is available in 'data'
        context.synchronize()
    except e:
        print("downloading tensor from GPU failed:", e)
        return -1
    return 0


def _tensor_memcpy(ctx: Handle, dst: Handle, src: Handle, num_bytes: Int64) -> c_int:
    try:
        ref context = _context(ctx)
        # copying zero bytes is a valid no-op (as for 'memcpy')
        if num_bytes == 0:
            return 0
        var n = _check_num_bytes(num_bytes)
        # wrap both device pointers as non-owning byte buffers of the same size,
        # such that exactly 'num_bytes' bytes are copied
        var dst_buf = _borrow_buffer[DType.uint8](context, dst, n)
        var src_buf = _borrow_buffer[DType.uint8](context, src, n)
        # enqueue the device-to-device copy (asynchronous, ordered with respect to other operations on the context)
        context.enqueue_copy(dst_buf, src_buf)
    except e:
        print("copying GPU tensor failed:", e)
        return -1
    return 0


@export("mojo_gpu_tensor_malloc")
def tensor_malloc(ctx: Handle, num_bytes: Int64) abi("C") -> Handle:
    return _tensor_malloc(ctx, num_bytes)


@export("mojo_gpu_tensor_calloc")
def tensor_calloc(ctx: Handle, num_bytes: Int64) abi("C") -> Handle:
    return _tensor_calloc(ctx, num_bytes)


@export("mojo_gpu_tensor_free")
def tensor_free(ctx: Handle, t: Handle, num_bytes: Int64) abi("C"):
    _tensor_free(ctx, t, num_bytes)


@export("mojo_gpu_tensor_upload")
def tensor_upload(ctx: Handle, t: Handle, num_bytes: Int64, data: Handle) abi("C") -> c_int:
    return _tensor_upload(ctx, t, num_bytes, data)


@export("mojo_gpu_tensor_download")
def tensor_download(ctx: Handle, t: Handle, num_bytes: Int64, data: Handle) abi("C") -> c_int:
    return _tensor_download(ctx, t, num_bytes, data)


@export("mojo_gpu_tensor_memcpy")
def tensor_memcpy(ctx: Handle, dst: Handle, src: Handle, num_bytes: Int64) abi("C") -> c_int:
    return _tensor_memcpy(ctx, dst, src, num_bytes)


# ________________________________________________________________________________________________________________________
#
# elementwise GPU kernels
#

comptime _block_dim = 256


def _num_blocks(count: Int) -> Int:
    return (count + _block_dim - 1) // _block_dim


def _axpby_kernel[dtype: DType](
    c: MutPointer[Scalar[dtype], MutAnyOrigin],
    t: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    beta: Scalar[dtype],
    size: Int64,
):
    """
    Compute c <- t + beta c entrywise, for real vectors of length 'size'.
    """
    var idx = global_idx.x
    # kernel arguments must have fixed-width types
    if idx >= Int(size):
        return
    c[unsafe_offset=idx] = t[unsafe_offset=idx] + beta * c[unsafe_offset=idx]


def _complex_axpby_kernel[dtype: DType](
    c: MutPointer[Scalar[dtype], MutAnyOrigin],
    t: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    beta_re: Scalar[dtype],
    beta_im: Scalar[dtype],
    size: Int64,
):
    """
    Compute c <- t + beta c entrywise, for interleaved complex vectors of length 'size'.
    """
    var idx = global_idx.x
    if idx >= Int(size):
        return
    var t_re = t[unsafe_offset=2 * idx]
    var t_im = t[unsafe_offset=2 * idx + 1]
    var c_re = c[unsafe_offset=2 * idx]
    var c_im = c[unsafe_offset=2 * idx + 1]
    c[unsafe_offset=2 * idx]     = t_re + beta_re * c_re - beta_im * c_im
    c[unsafe_offset=2 * idx + 1] = t_im + beta_re * c_im + beta_im * c_re


# ________________________________________________________________________________________________________________________
#
# vector operations
#
# y <- alpha x + y (as BLAS ?axpy with unit strides), x <- alpha x (as BLAS ?scal with unit stride),
# and elementwise complex conjugation.
#

def _axpy_kernel[dtype: DType](
    y: MutPointer[Scalar[dtype], MutAnyOrigin],
    x: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    alpha: Scalar[dtype],
    n: Int64,
):
    """
    Compute y <- alpha x + y for real vectors of length n.
    """
    var i = global_idx.x
    # kernel arguments must have fixed-width types
    if i >= Int(n):
        return
    y[unsafe_offset=i] = alpha * x[unsafe_offset=i] + y[unsafe_offset=i]


def _complex_axpy_kernel[dtype: DType](
    y: MutPointer[Scalar[dtype], MutAnyOrigin],
    x: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    alpha_re: Scalar[dtype],
    alpha_im: Scalar[dtype],
    n: Int64,
):
    """
    Compute y <- alpha x + y for interleaved complex vectors of length n.
    """
    var i = global_idx.x
    if i >= Int(n):
        return
    var x_re = x[unsafe_offset=2 * i]
    var x_im = x[unsafe_offset=2 * i + 1]
    y[unsafe_offset=2 * i]     = y[unsafe_offset=2 * i]     + alpha_re * x_re - alpha_im * x_im
    y[unsafe_offset=2 * i + 1] = y[unsafe_offset=2 * i + 1] + alpha_re * x_im + alpha_im * x_re


def _axpy_impl[dtype: DType, is_complex: Bool](
    ctx: Handle, n: Int64, alpha_re: Scalar[dtype], alpha_im: Scalar[dtype], x_vec: Handle, y_vec: Handle,
) -> c_int:
    """
    Shared implementation of the real and complex ?axpy functions.
    """
    try:
        ref context = _context(ctx)
        # quick return (as in BLAS)
        if n <= 0 or (alpha_re == 0 and alpha_im == 0):
            return 0
        comptime factor = 2 if is_complex else 1
        var x_buf = _borrow_buffer[dtype](context, x_vec, factor * Int(n))
        var y_buf = _borrow_buffer[dtype](context, y_vec, factor * Int(n))
        comptime if is_complex:
            context.enqueue_function[_complex_axpy_kernel[dtype]](
                y_buf, x_buf, alpha_re, alpha_im, n, grid_dim=_num_blocks(Int(n)), block_dim=_block_dim,
            )
        else:
            context.enqueue_function[_axpy_kernel[dtype]](
                y_buf, x_buf, alpha_re, n, grid_dim=_num_blocks(Int(n)), block_dim=_block_dim,
            )
    except e:
        print("GPU axpy failed:", e)
        return -1
    return 0


def _scal_kernel[dtype: DType](
    x: MutPointer[Scalar[dtype], MutAnyOrigin],
    alpha: Scalar[dtype],
    n: Int64,
):
    """
    Compute x <- alpha x for a real vector of length n.
    """
    var i = global_idx.x
    # kernel arguments must have fixed-width types
    if i >= Int(n):
        return
    x[unsafe_offset=i] = alpha * x[unsafe_offset=i]


def _complex_scal_kernel[dtype: DType](
    x: MutPointer[Scalar[dtype], MutAnyOrigin],
    alpha_re: Scalar[dtype],
    alpha_im: Scalar[dtype],
    n: Int64,
):
    """
    Compute x <- alpha x for an interleaved complex vector of length n and complex 'alpha'.
    """
    var i = global_idx.x
    if i >= Int(n):
        return
    var x_re = x[unsafe_offset=2 * i]
    var x_im = x[unsafe_offset=2 * i + 1]
    x[unsafe_offset=2 * i]     = alpha_re * x_re - alpha_im * x_im
    x[unsafe_offset=2 * i + 1] = alpha_re * x_im + alpha_im * x_re


def _scal_impl[dtype: DType, is_complex: Bool](
    ctx: Handle, n: Int64, alpha_re: Scalar[dtype], alpha_im: Scalar[dtype], x_vec: Handle,
) raises -> c_int:
    """
    Shared implementation of scaling a real or complex vector of length n by a real or complex factor 'alpha'.
    For a real factor, a complex vector is scaled as real vector of twice the length (pass 'is_complex' = False and 2 n).
    """
    ref context = _context(ctx)
    # quick return (as in BLAS)
    if n <= 0 or (alpha_re == 1 and alpha_im == 0):
        return 0
    comptime factor = 2 if is_complex else 1
    var x_buf = _borrow_buffer[dtype](context, x_vec, factor * Int(n))
    comptime if is_complex:
        context.enqueue_function[_complex_scal_kernel[dtype]](
            x_buf, alpha_re, alpha_im, n, grid_dim=_num_blocks(Int(n)), block_dim=_block_dim,
        )
    else:
        context.enqueue_function[_scal_kernel[dtype]](
            x_buf, alpha_re, n, grid_dim=_num_blocks(Int(n)), block_dim=_block_dim,
        )
    return 0


def _conj_kernel[dtype: DType](
    x: MutPointer[Scalar[dtype], MutAnyOrigin],
    n: Int64,
):
    """
    Complex conjugation of an interleaved complex vector of length n, i.e., negation of the imaginary parts.
    """
    var i = global_idx.x
    # kernel arguments must have fixed-width types
    if i >= Int(n):
        return
    x[unsafe_offset=2 * i + 1] = -x[unsafe_offset=2 * i + 1]


def _conj_impl[dtype: DType](ctx: Handle, n: Int64, x_vec: Handle) raises -> c_int:
    """
    Elementwise complex conjugation of the interleaved complex vector of length n referenced by 'x_vec'.
    """
    ref context = _context(ctx)
    if n <= 0:
        return 0
    var x_buf = _borrow_buffer[dtype](context, x_vec, 2 * Int(n))
    context.enqueue_function[_conj_kernel[dtype]](x_buf, n, grid_dim=_num_blocks(Int(n)), block_dim=_block_dim)
    return 0


@export("mojo_gpu_axpy")
def axpy(ctx: Handle, dtype: c_int, n: Int64, alpha: Handle, x: Handle, y: Handle) abi("C") -> c_int:
    """
    Compute y <- alpha x + y, dispatched according to the numeric data type 'dtype'; 'alpha' points to a scalar of type 'dtype'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _axpy_impl[DType.float32, False](ctx, n, _read_scalar[DType.float32](alpha, 0, "alpha"), 0, x, y)
        if dtype == CT_DOUBLE_REAL:
            return _axpy_impl[DType.float64, False](ctx, n, _read_scalar[DType.float64](alpha, 0, "alpha"), 0, x, y)
        if dtype == CT_SINGLE_COMPLEX:
            return _axpy_impl[DType.float32, True](ctx, n,
                _read_scalar[DType.float32](alpha, 0, "alpha"), _read_scalar[DType.float32](alpha, 1, "alpha"), x, y)
        if dtype == CT_DOUBLE_COMPLEX:
            return _axpy_impl[DType.float64, True](ctx, n,
                _read_scalar[DType.float64](alpha, 0, "alpha"), _read_scalar[DType.float64](alpha, 1, "alpha"), x, y)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU axpy failed:", e)
        return -1


@export("mojo_gpu_scal")
def scal(ctx: Handle, dtype: c_int, n: Int64, alpha: Handle, x: Handle) abi("C") -> c_int:
    """
    Compute x <- alpha x (as BLAS ?scal), dispatched according to the numeric data type 'dtype'; 'alpha' points to a scalar of type 'dtype'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _scal_impl[DType.float32, False](ctx, n, _read_scalar[DType.float32](alpha, 0, "alpha"), 0, x)
        if dtype == CT_DOUBLE_REAL:
            return _scal_impl[DType.float64, False](ctx, n, _read_scalar[DType.float64](alpha, 0, "alpha"), 0, x)
        if dtype == CT_SINGLE_COMPLEX:
            return _scal_impl[DType.float32, True](ctx, n,
                _read_scalar[DType.float32](alpha, 0, "alpha"), _read_scalar[DType.float32](alpha, 1, "alpha"), x)
        if dtype == CT_DOUBLE_COMPLEX:
            return _scal_impl[DType.float64, True](ctx, n,
                _read_scalar[DType.float64](alpha, 0, "alpha"), _read_scalar[DType.float64](alpha, 1, "alpha"), x)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU scal failed:", e)
        return -1


@export("mojo_gpu_rscal")
def rscal(ctx: Handle, dtype: c_int, n: Int64, alpha: Handle, x: Handle) abi("C") -> c_int:
    """
    Compute x <- alpha x for a real factor 'alpha' (as BLAS ?scal, ?sscal, ?dscal), dispatched according to the numeric data type 'dtype';
    'alpha' points to a real scalar of the same precision as 'dtype'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _scal_impl[DType.float32, False](ctx, n, _read_scalar[DType.float32](alpha, 0, "alpha"), 0, x)
        if dtype == CT_DOUBLE_REAL:
            return _scal_impl[DType.float64, False](ctx, n, _read_scalar[DType.float64](alpha, 0, "alpha"), 0, x)
        # a complex vector scaled by a real factor is equivalent to a real vector of twice the length
        if dtype == CT_SINGLE_COMPLEX:
            return _scal_impl[DType.float32, False](ctx, 2 * n, _read_scalar[DType.float32](alpha, 0, "alpha"), 0, x)
        if dtype == CT_DOUBLE_COMPLEX:
            return _scal_impl[DType.float64, False](ctx, 2 * n, _read_scalar[DType.float64](alpha, 0, "alpha"), 0, x)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU rscal failed:", e)
        return -1


@export("mojo_gpu_conj")
def conj(ctx: Handle, dtype: c_int, n: Int64, x: Handle) abi("C") -> c_int:
    """
    Elementwise complex conjugation of the vector 'x' of length n, dispatched according to the numeric data type 'dtype'
    (no effect for real data types).
    """
    try:
        _ = _context(ctx)
        if dtype == CT_SINGLE_REAL or dtype == CT_DOUBLE_REAL:
            # no effect for real entries
            return 0
        if dtype == CT_SINGLE_COMPLEX:
            return _conj_impl[DType.float32](ctx, n, x)
        if dtype == CT_DOUBLE_COMPLEX:
            return _conj_impl[DType.float64](ctx, n, x)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU conj failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# activation functions
#
# Elementwise scaled activation functions x <- alpha f(x): the ReLU function f(x) = max(0, x) (for complex vectors applied
# separately to the real and imaginary parts), and the SiLU function f(x) = x / (1 + exp(-x)) for real vectors.
# The kernels use one thread per entry.
#

def _relu_kernel[dtype: DType](
    x: MutPointer[Scalar[dtype], MutAnyOrigin],
    alpha: Scalar[dtype],
    n: Int64,
):
    """
    Compute x <- alpha f(x) elementwise for a real vector of length n, with f the ReLU function max(0, x).
    """
    var i = global_idx.x
    # kernel arguments must have fixed-width types
    if i >= Int(n):
        return
    x[unsafe_offset=i] = alpha * max(x[unsafe_offset=i], 0)


def _complex_relu_kernel[dtype: DType](
    x: MutPointer[Scalar[dtype], MutAnyOrigin],
    alpha_re: Scalar[dtype],
    alpha_im: Scalar[dtype],
    n: Int64,
):
    """
    Compute x <- alpha f(x) elementwise for an interleaved complex vector of length n and complex 'alpha',
    with f the ReLU function applied separately to the real and imaginary parts.
    """
    var i = global_idx.x
    if i >= Int(n):
        return
    var f_re = max(x[unsafe_offset=2 * i], 0)
    var f_im = max(x[unsafe_offset=2 * i + 1], 0)
    x[unsafe_offset=2 * i]     = alpha_re * f_re - alpha_im * f_im
    x[unsafe_offset=2 * i + 1] = alpha_re * f_im + alpha_im * f_re


def _relu_impl[dtype: DType, is_complex: Bool](
    ctx: Handle, n: Int64, alpha_re: Scalar[dtype], alpha_im: Scalar[dtype], x_vec: Handle,
) raises -> c_int:
    """
    Implementation of the scaled ReLU function x <- alpha max(0, x) for real and complex vectors of length n.
    """
    ref context = _context(ctx)
    if n <= 0:
        return 0
    comptime factor = 2 if is_complex else 1
    var x_buf = _borrow_buffer[dtype](context, x_vec, factor * Int(n))
    comptime if is_complex:
        context.enqueue_function[_complex_relu_kernel[dtype]](
            x_buf, alpha_re, alpha_im, n, grid_dim=_num_blocks(Int(n)), block_dim=_block_dim,
        )
    else:
        context.enqueue_function[_relu_kernel[dtype]](
            x_buf, alpha_re, n, grid_dim=_num_blocks(Int(n)), block_dim=_block_dim,
        )
    return 0


@export("mojo_gpu_relu")
def relu(ctx: Handle, dtype: c_int, n: Int64, alpha: Handle, x: Handle) abi("C") -> c_int:
    """
    Compute x <- alpha max(0, x) elementwise for the vector 'x' of length n (for complex data types separately for the real
    and imaginary parts), dispatched according to the numeric data type 'dtype'; 'alpha' points to a scalar of type 'dtype'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _relu_impl[DType.float32, False](ctx, n, _read_scalar[DType.float32](alpha, 0, "alpha"), 0, x)
        if dtype == CT_DOUBLE_REAL:
            return _relu_impl[DType.float64, False](ctx, n, _read_scalar[DType.float64](alpha, 0, "alpha"), 0, x)
        if dtype == CT_SINGLE_COMPLEX:
            return _relu_impl[DType.float32, True](ctx, n,
                _read_scalar[DType.float32](alpha, 0, "alpha"), _read_scalar[DType.float32](alpha, 1, "alpha"), x)
        if dtype == CT_DOUBLE_COMPLEX:
            return _relu_impl[DType.float64, True](ctx, n,
                _read_scalar[DType.float64](alpha, 0, "alpha"), _read_scalar[DType.float64](alpha, 1, "alpha"), x)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU ReLU failed:", e)
        return -1


def _pow2_f64(e: Int64) -> Float64:
    """
    Exact power of two 2^e for an integer exponent e in the range of normal double-precision numbers, [-1022, 1023].
    """
    return bitcast[DType.float64](UInt64(e + 1023) << 52)


def _exp_f64(x: Float64) -> Float64:
    """
    Exponential function in double precision, accurate to a few units in the last place.
    (The generic 'exp' of the standard library has a relative error growing with |x|, around 1e-12 for |x| = 10, on some GPU targets.)
    The argument is reduced as x = k ln(2) + r with integer k and |r| <= ln(2)/2 (Cody-Waite reduction with a two-part
    representation of ln(2)), exp(r) is evaluated by its Taylor polynomial of degree 13, and the result is scaled by 2^k exactly.
    """
    if isnan(x):
        return x
    # results beyond the largest double-precision number
    if x > 709.782712893384:
        return Float64.MAX * 2
    # results below the smallest subnormal double-precision number
    if x < -745.1332191019412:
        return 0
    comptime log2e  = 1.4426950408889634074
    comptime ln2_hi = 6.93147180369123816490e-01  # leading bits of ln(2), such that k ln2_hi is exact
    comptime ln2_lo = 1.90821492927058770002e-10  # ln(2) - ln2_hi
    var k = floor(x * log2e + 0.5)
    var r = (x - k * ln2_hi) - k * ln2_lo
    # Taylor polynomial of degree 13 in Horner form; truncation error below 1e-17 for |r| <= ln(2)/2
    var p: Float64 = 1.0 / 6227020800.0  # 1/13!
    p = p * r + 1.0 / 479001600.0        # 1/12!
    p = p * r + 1.0 / 39916800.0         # 1/11!
    p = p * r + 1.0 / 3628800.0          # 1/10!
    p = p * r + 1.0 / 362880.0           # 1/9!
    p = p * r + 1.0 / 40320.0            # 1/8!
    p = p * r + 1.0 / 5040.0             # 1/7!
    p = p * r + 1.0 / 720.0              # 1/6!
    p = p * r + 1.0 / 120.0              # 1/5!
    p = p * r + 1.0 / 24.0               # 1/4!
    p = p * r + 1.0 / 6.0                # 1/3!
    p = p * r + 0.5                      # 1/2!
    p = p * r + 1.0
    p = p * r + 1.0
    var ki = Int64(k)
    if ki > 1023:
        return (p * 2) * _pow2_f64(ki - 1)
    if ki < -1022:
        # subnormal result: scale in two steps
        return (p * _pow2_f64(ki + 54)) * _pow2_f64(-54)
    return p * _pow2_f64(ki)


def _silu_kernel[dtype: DType](
    x: MutPointer[Scalar[dtype], MutAnyOrigin],
    alpha: Scalar[dtype],
    n: Int64,
) where dtype.is_floating_point():
    """
    Compute x <- alpha f(x) elementwise for a real vector of length n, with f the SiLU function x / (1 + exp(-x)).
    """
    var i = global_idx.x
    # kernel arguments must have fixed-width types
    if i >= Int(n):
        return
    var v = x[unsafe_offset=i]
    comptime if dtype == DType.float64:
        x[unsafe_offset=i] = alpha * (v / (1 + _exp_f64(-v.cast[DType.float64]()).cast[dtype]()))
    else:
        x[unsafe_offset=i] = alpha * (v / (1 + exp(-v)))


def _silu_impl[dtype: DType](ctx: Handle, n: Int64, alpha: Scalar[dtype], x_vec: Handle) raises -> c_int where dtype.is_floating_point():
    """
    Implementation of the scaled SiLU function x <- alpha x / (1 + exp(-x)) for real vectors of length n.
    """
    ref context = _context(ctx)
    if n <= 0:
        return 0
    var x_buf = _borrow_buffer[dtype](context, x_vec, Int(n))
    context.enqueue_function[_silu_kernel[dtype]](
        x_buf, alpha, n, grid_dim=_num_blocks(Int(n)), block_dim=_block_dim,
    )
    return 0


@export("mojo_gpu_silu")
def silu(ctx: Handle, dtype: c_int, n: Int64, alpha: Handle, x: Handle) abi("C") -> c_int:
    """
    Compute x <- alpha x / (1 + exp(-x)) elementwise for the vector 'x' of length n, dispatched according to the real numeric
    data type 'dtype' (complex data types are not supported); 'alpha' points to a scalar of type 'dtype'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _silu_impl[DType.float32](ctx, n, _read_scalar[DType.float32](alpha, 0, "alpha"), x)
        if dtype == CT_DOUBLE_REAL:
            return _silu_impl[DType.float64](ctx, n, _read_scalar[DType.float64](alpha, 0, "alpha"), x)
        if dtype == CT_SINGLE_COMPLEX or dtype == CT_DOUBLE_COMPLEX:
            # SiLU for complex numbers requires trigonometric functions, which are not available
            # in double precision (and only as approximations in single precision) on all GPU targets
            raise Error("SiLU is not supported for complex data types")
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU SiLU failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# type casting
#
# Elementwise conversion of a vector between numeric data types, with the same semantics as assignments in C:
# the precision is converted by rounding to nearest, the imaginary part is discarded when casting from complex to real,
# and set to zero when casting from real to complex. Vectors of the same data type are copied directly. The kernel uses
# one thread per entry.
#

def _cast_kernel[stype: DType, s_complex: Bool, dtype: DType, d_complex: Bool](
    dst: MutPointer[Scalar[dtype], MutAnyOrigin],
    src: ImmPointer[Scalar[stype], ImmutAnyOrigin],
    n: Int64,
):
    """
    Cast the vector 'src' of length n to 'dst'; 'stype' and 'dtype' are the real component types,
    and complex entries are stored as interleaved pairs.
    """
    var i = global_idx.x
    # kernel arguments must have fixed-width types
    if i >= Int(n):
        return
    comptime sf = 2 if s_complex else 1
    var re = src[unsafe_offset=sf * i].cast[dtype]()
    comptime if d_complex:
        var im = Scalar[dtype](0)
        comptime if s_complex:
            im = src[unsafe_offset=2 * i + 1].cast[dtype]()
        dst[unsafe_offset=2 * i]     = re
        dst[unsafe_offset=2 * i + 1] = im
    else:
        dst[unsafe_offset=i] = re


def _cast_impl[stype: DType, s_complex: Bool, dtype: DType, d_complex: Bool](
    ctx: Handle, n: Int64, src_t: Handle, dst_t: Handle,
) raises -> c_int:
    """
    Cast the vector 'src_t' of length n with entries of real component type 'stype' (complex if 's_complex')
    to the vector 'dst_t' with entries of real component type 'dtype' (complex if 'd_complex').
    """
    ref context = _context(ctx)
    if n <= 0:
        return 0
    comptime sf = 2 if s_complex else 1
    comptime df = 2 if d_complex else 1
    comptime if stype == dtype and s_complex == d_complex:
        # same data type: plain copy
        var src_bytes = _borrow_buffer[DType.uint8](context, src_t, sf * Int(n) * size_of[Scalar[stype]]())
        var dst_bytes = _borrow_buffer[DType.uint8](context, dst_t, df * Int(n) * size_of[Scalar[dtype]]())
        context.enqueue_copy(dst_bytes, src_bytes)
    else:
        var src_buf = _borrow_buffer[stype](context, src_t, sf * Int(n))
        var dst_buf = _borrow_buffer[dtype](context, dst_t, df * Int(n))
        context.enqueue_function[_cast_kernel[stype, s_complex, dtype, d_complex]](
            dst_buf, src_buf, n, grid_dim=_num_blocks(Int(n)), block_dim=_block_dim,
        )
    return 0


def _cast_dispatch[stype: DType, s_complex: Bool](
    ctx: Handle, dst_dtype: c_int, n: Int64, src_t: Handle, dst_t: Handle,
) raises -> c_int:
    """
    Dispatch the type cast according to the numeric data type 'dst_dtype' of the destination vector.
    """
    if dst_dtype == CT_SINGLE_REAL:
        return _cast_impl[stype, s_complex, DType.float32, False](ctx, n, src_t, dst_t)
    if dst_dtype == CT_DOUBLE_REAL:
        return _cast_impl[stype, s_complex, DType.float64, False](ctx, n, src_t, dst_t)
    if dst_dtype == CT_SINGLE_COMPLEX:
        return _cast_impl[stype, s_complex, DType.float32, True](ctx, n, src_t, dst_t)
    if dst_dtype == CT_DOUBLE_COMPLEX:
        return _cast_impl[stype, s_complex, DType.float64, True](ctx, n, src_t, dst_t)
    raise Error("unsupported destination numeric data type ", dst_dtype)


@export("mojo_gpu_cast_dtype")
def cast_dtype(ctx: Handle, dst_dtype: c_int, src_dtype: c_int, n: Int64, src: Handle, dst: Handle) abi("C") -> c_int:
    """
    Cast the vector 'src' of length n and numeric data type 'src_dtype' elementwise to the vector 'dst' of numeric data type 'dst_dtype'.
    """
    try:
        if src_dtype == CT_SINGLE_REAL:
            return _cast_dispatch[DType.float32, False](ctx, dst_dtype, n, src, dst)
        if src_dtype == CT_DOUBLE_REAL:
            return _cast_dispatch[DType.float64, False](ctx, dst_dtype, n, src, dst)
        if src_dtype == CT_SINGLE_COMPLEX:
            return _cast_dispatch[DType.float32, True](ctx, dst_dtype, n, src, dst)
        if src_dtype == CT_DOUBLE_COMPLEX:
            return _cast_dispatch[DType.float64, True](ctx, dst_dtype, n, src, dst)
        raise Error("unsupported source numeric data type ", src_dtype)
    except e:
        print("GPU type cast failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# Euclidean norm
#
# Robust Euclidean norm ||x||_2 (as BLAS ?nrm2), avoiding overflow and underflow by the
# scaling algorithm of reference BLAS/LAPACK (dnrm2.f90 since LAPACK 3.10, following Blue's
# algorithm as described by E. Anderson, "Algorithm 978: Safe scaling in the Level 1 BLAS",
# ACM Trans. Math. Softw. 44, 12 (2017)): each entry contributes to one of three sums of squares,
# depending on its magnitude:
#
#   |x| > tbig:          abig += (|x| sbig)^2    (scaled down)
#   |x| < tsml:          asml += (|x| ssml)^2    (scaled up)
#   otherwise:           amed += |x|^2
#
# Since the sums are associative, they are accumulated in parallel: each GPU thread processes
# a strided subset of the entries, the threads of a block are combined by a block reduction,
# and the per-block partial sums are combined and evaluated on the host.
# Complex vectors are treated as real vectors of twice the length (as in BLAS).
#

def _nrm2_constants[dtype: DType]() -> Tuple[Scalar[dtype], Scalar[dtype], Scalar[dtype], Scalar[dtype]]:
    """
    Scaling thresholds and factors (tsml, tbig, ssml, sbig) for the data type, as in LAPACK's 'la_constants':
    tsml = 2^ceil((emin - 1)/2), tbig = 2^floor((emax - t + 1)/2), ssml = 2^(-floor((emin - t)/2)), sbig = 2^(-ceil((emax + t - 1)/2)),
    with t the number of mantissa digits and emin, emax the exponent range.
    """
    comptime if dtype == DType.float32:
        # t = 24, emin = -125, emax = 128
        return (Scalar[dtype](2.0) ** -63, Scalar[dtype](2.0) ** 52, Scalar[dtype](2.0) ** 75, Scalar[dtype](2.0) ** -76)
    else:
        comptime assert dtype == DType.float64, "unsupported data type for nrm2"
        # t = 53, emin = -1021, emax = 1024
        return (Scalar[dtype](2.0) ** -511, Scalar[dtype](2.0) ** 486, Scalar[dtype](2.0) ** 537, Scalar[dtype](2.0) ** -538)


def _nrm2_partial_kernel[dtype: DType](
    partial: MutPointer[Scalar[dtype], MutAnyOrigin],
    x: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    size: Int64,
    stride: Int64,
):
    """
    Accumulate the three scaled sums of squares (abig, amed, asml) of the real vector 'x' of length 'size'
    per thread block, and store them as partial[4*b], partial[4*b + 1], partial[4*b + 2] for block b.
    """
    comptime constants = _nrm2_constants[dtype]()
    comptime tsml = constants[0]
    comptime tbig = constants[1]
    comptime ssml = constants[2]
    comptime sbig = constants[3]
    var abig = Scalar[dtype](0)
    var amed = Scalar[dtype](0)
    var asml = Scalar[dtype](0)
    # grid-stride loop
    var i = global_idx.x
    while i < Int(size):
        var ax = abs(x[unsafe_offset=i])
        if ax > tbig:
            abig += (ax * sbig) * (ax * sbig)
        elif ax < tsml:
            asml += (ax * ssml) * (ax * ssml)
        else:
            # also receives NaN entries, which then propagate to the result (as in LAPACK)
            amed += ax * ax
        i += Int(stride)
    # reduce each of the three sums across the thread block (all threads must participate);
    # note that 'block.sum' also sums the lanes of a SIMD vector, hence the sums are reduced separately
    var abig_block = block.sum[block_size=_block_dim, broadcast=False](abig)
    var amed_block = block.sum[block_size=_block_dim, broadcast=False](amed)
    var asml_block = block.sum[block_size=_block_dim, broadcast=False](asml)
    if thread_idx.x == 0:
        partial[unsafe_offset=4 * block_idx.x]     = abig_block
        partial[unsafe_offset=4 * block_idx.x + 1] = amed_block
        partial[unsafe_offset=4 * block_idx.x + 2] = asml_block


def _nrm2_combine[dtype: DType](abig_in: Float64, amed_in: Float64, asml_in: Float64) -> Float64:
    """
    Combine the three scaled sums of squares into the norm, following LAPACK's dnrm2.f90.
    """
    comptime constants = _nrm2_constants[dtype]()
    var ssml = Float64(constants[2])
    var sbig = Float64(constants[3])
    var abig = abig_in
    var amed = amed_in
    var asml = asml_in
    var scl: Float64
    var sumsq: Float64
    if abig > 0:
        # combine abig and amed if abig > 0 (small values are negligible)
        if amed > 0 or isnan(amed):
            abig += (amed * sbig) * sbig
        scl = 1 / sbig
        sumsq = abig
    elif asml > 0:
        # combine amed and asml if asml > 0
        if amed > 0 or isnan(amed):
            amed = sqrt(amed)
            asml = sqrt(asml) / ssml
            var ymin = min(amed, asml)
            var ymax = max(amed, asml)
            scl = 1
            sumsq = ymax * ymax * (1 + (ymin / ymax) * (ymin / ymax))
        else:
            scl = 1 / ssml
            sumsq = asml
    else:
        # otherwise all values are mid-range or zero
        scl = 1
        sumsq = amed
    return scl * sqrt(sumsq)


comptime _nrm2_max_blocks = 1024


def _download_partials[dtype: DType](context: DeviceContext, buf: DeviceBuffer[dtype], count: Int) raises -> List[Scalar[dtype]]:
    """
    Copy the 'count' partial results of a reduction from the device buffer 'buf' to a host array, waiting for completion.
    A plain copy into pageable host memory is used instead of mapping the buffer to the host, since the latter allocates
    page-locked host memory, which can be very costly (a one-time cost of almost one second has been observed).
    """
    var h = List[Scalar[dtype]](length=count, fill=0)
    context.enqueue_copy(h.unsafe_ptr(), buf)
    context.synchronize()
    return h^


def _nrm2_impl[dtype: DType](ctx: Handle, size: Int, x_vec: Handle, result: Handle) raises -> c_int:
    """
    Euclidean norm of the real vector of length 'size' referenced by 'x_vec', stored as double in host memory 'result'.
    """
    ref context = _context(ctx)
    if not result:
        raise Error("invalid 'result' (NULL pointer)")
    var res = result.value().unsafe_bitcast[Float64]()
    # quick return (as in BLAS)
    if size <= 0:
        res[unsafe_offset=0] = 0
        return 0
    var x_buf = _borrow_buffer[dtype](context, x_vec, size)
    var num_blocks = min(_num_blocks(size), _nrm2_max_blocks)
    var partial_buf = context.enqueue_create_buffer[dtype](4 * num_blocks)
    context.enqueue_function[_nrm2_partial_kernel[dtype]](
        partial_buf, x_buf, Int64(size), Int64(num_blocks * _block_dim), grid_dim=num_blocks, block_dim=_block_dim,
    )
    # sum the per-block partial sums on the host (in double precision); downloading waits for completion
    var abig: Float64 = 0
    var amed: Float64 = 0
    var asml: Float64 = 0
    var h = _download_partials(context, partial_buf, 4 * num_blocks)
    for b in range(num_blocks):
        abig += Float64(h[4 * b])
        amed += Float64(h[4 * b + 1])
        asml += Float64(h[4 * b + 2])
    res[unsafe_offset=0] = _nrm2_combine[dtype](abig, amed, asml)
    return 0


@export("mojo_gpu_nrm2")
def nrm2(ctx: Handle, dtype: c_int, n: Int64, x: Handle, result: Handle) abi("C") -> c_int:
    """
    Compute the Euclidean norm of the vector 'x' of length n (as BLAS ?nrm2), dispatched according to the numeric data type 'dtype'.
    The result is stored as double in host memory 'result'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _nrm2_impl[DType.float32](ctx, Int(n), x, result)
        if dtype == CT_DOUBLE_REAL:
            return _nrm2_impl[DType.float64](ctx, Int(n), x, result)
        # complex vectors are treated as real vectors of twice the length
        if dtype == CT_SINGLE_COMPLEX:
            return _nrm2_impl[DType.float32](ctx, 2 * Int(n), x, result)
        if dtype == CT_DOUBLE_COMPLEX:
            return _nrm2_impl[DType.float64](ctx, 2 * Int(n), x, result)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU nrm2 failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# inner product
#
# Inner product <x, y> = sum_i conj(x_i) y_i of two vectors (as BLAS ?dot for real and ?dotc for complex vectors).
# Same reduction scheme as for the Euclidean norm: each thread sums a strided subset of the products,
# the threads of a block are combined by a block reduction, and the per-block partial sums are added on the host
# (in double precision).
#

def _dot_partial_kernel[dtype: DType, cplx: Bool](
    partial: MutPointer[Scalar[dtype], MutAnyOrigin],
    x: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    y: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    n: Int64,
    stride: Int64,
):
    """
    Partial sums of conj(x_i) y_i per thread block, stored as partial[2*b] (real part) and partial[2*b + 1] (imaginary part) for block b.
    """
    var acc_re = Scalar[dtype](0)
    var acc_im = Scalar[dtype](0)
    # grid-stride loop
    var i = global_idx.x
    while i < Int(n):
        comptime if cplx:
            var x_re = x[unsafe_offset=2 * i]
            var x_im = x[unsafe_offset=2 * i + 1]
            var y_re = y[unsafe_offset=2 * i]
            var y_im = y[unsafe_offset=2 * i + 1]
            acc_re += x_re * y_re + x_im * y_im
            acc_im += x_re * y_im - x_im * y_re
        else:
            acc_re += x[unsafe_offset=i] * y[unsafe_offset=i]
        i += Int(stride)
    var re_block = block.sum[block_size=_block_dim, broadcast=False](acc_re)
    var im_block = block.sum[block_size=_block_dim, broadcast=False](acc_im)
    if thread_idx.x == 0:
        partial[unsafe_offset=2 * block_idx.x]     = re_block
        partial[unsafe_offset=2 * block_idx.x + 1] = im_block


def _dot_impl[dtype: DType, cplx: Bool](ctx: Handle, n: Int, x_vec: Handle, y_vec: Handle, result: Handle) raises -> c_int:
    """
    Inner product of the vectors of length n referenced by 'x_vec' and 'y_vec', stored in host memory 'result'
    (as real scalar of type 'dtype', or as complex scalar with real and imaginary parts of type 'dtype' if 'cplx' is True).
    """
    comptime words = 2 if cplx else 1
    ref context = _context(ctx)
    if not result:
        raise Error("invalid 'result' (NULL pointer)")
    var res = result.value().unsafe_bitcast[Scalar[dtype]]()
    # quick return (as in BLAS)
    if n <= 0:
        comptime for c in range(words):
            res[unsafe_offset=c] = 0
        return 0
    var x_buf = _borrow_buffer[dtype](context, x_vec, words * n)
    var y_buf = _borrow_buffer[dtype](context, y_vec, words * n)
    var num_blocks = min(_num_blocks(n), _nrm2_max_blocks)
    var partial_buf = context.enqueue_create_buffer[dtype](2 * num_blocks)
    context.enqueue_function[_dot_partial_kernel[dtype, cplx]](
        partial_buf, x_buf, y_buf, Int64(n), Int64(num_blocks * _block_dim), grid_dim=num_blocks, block_dim=_block_dim,
    )
    # sum the per-block partial sums on the host (in double precision); downloading waits for completion
    var sum_re: Float64 = 0
    var sum_im: Float64 = 0
    var h = _download_partials(context, partial_buf, 2 * num_blocks)
    for b in range(num_blocks):
        sum_re += Float64(h[2 * b])
        sum_im += Float64(h[2 * b + 1])
    res[unsafe_offset=0] = Scalar[dtype](sum_re)
    comptime if cplx:
        res[unsafe_offset=1] = Scalar[dtype](sum_im)
    return 0


@export("mojo_gpu_dot")
def dot(ctx: Handle, dtype: c_int, n: Int64, x: Handle, y: Handle, result: Handle) abi("C") -> c_int:
    """
    Compute the inner product <x, y> = sum_i conj(x_i) y_i of the vectors 'x' and 'y' of length n, dispatched according to
    the numeric data type 'dtype'. The result is stored as scalar of type 'dtype' in host memory 'result'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _dot_impl[DType.float32, False](ctx, Int(n), x, y, result)
        if dtype == CT_DOUBLE_REAL:
            return _dot_impl[DType.float64, False](ctx, Int(n), x, y, result)
        if dtype == CT_SINGLE_COMPLEX:
            return _dot_impl[DType.float32, True](ctx, Int(n), x, y, result)
        if dtype == CT_DOUBLE_COMPLEX:
            return _dot_impl[DType.float64, True](ctx, Int(n), x, y, result)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU dot failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# number of non-zero entries
#
# Counts the entries x[i] != 0: a complex entry is
# non-zero if its real or imaginary part is non-zero, NaN entries count as non-zero, and -0.0 as zero.
# Same reduction scheme as for the Euclidean norm: each thread counts a strided subset of the entries,
# the threads of a block are combined by a block reduction, and the per-block counts are summed on the host.
# The variant with tolerance counts the entries with absolute value |x[i]| > tol (e.g., for testing whether a tensor
# is zero within a tolerance), the indices with |x[i] - y[i]| > tol for two vectors (e.g., for testing whether two tensors
# agree within a tolerance), or, for an n x n matrix, the entries deviating from the identity matrix by more than 'tol'.
# Similarly, for testing whether a matrix is self-adjoint, the entries x[i, j] with i <= j deviating from conj(x[j, i]) by
# more than 'tol' are counted (reading the transposed entries with strided access). As for the comparison in C, NaN
# entries are not counted.
#

def _count_nonzero_kernel[dtype: DType, is_complex: Bool](
    partial: MutPointer[Int64, MutAnyOrigin],
    x: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    n: Int64,
    stride: Int64,
):
    """
    Count the non-zero entries of the (real or interleaved complex) vector 'x' of length n per thread block,
    and store the count of block b as partial[b].
    """
    var count = Int64(0)
    # grid-stride loop
    var i = global_idx.x
    while i < Int(n):
        comptime if is_complex:
            if x[unsafe_offset=2 * i] != 0 or x[unsafe_offset=2 * i + 1] != 0:
                count += 1
        else:
            if x[unsafe_offset=i] != 0:
                count += 1
        i += Int(stride)
    # reduce across the thread block (all threads must participate)
    var block_count = block.sum[block_size=_block_dim, broadcast=False](count)
    if thread_idx.x == 0:
        partial[unsafe_offset=block_idx.x] = block_count


def _count_nonzero_impl[dtype: DType, is_complex: Bool](ctx: Handle, n: Int64, x_vec: Handle, result: Handle) raises -> c_int:
    """
    Number of non-zero entries of the vector of length n referenced by 'x_vec', stored as 'ct_long' (Int64) in host memory 'result'.
    """
    ref context = _context(ctx)
    if not result:
        raise Error("invalid 'result' (NULL pointer)")
    var res = result.value().unsafe_bitcast[Int64]()
    if n <= 0:
        res[unsafe_offset=0] = 0
        return 0
    comptime factor = 2 if is_complex else 1
    var x_buf = _borrow_buffer[dtype](context, x_vec, factor * Int(n))
    var num_blocks = min(_num_blocks(Int(n)), _nrm2_max_blocks)
    var partial_buf = context.enqueue_create_buffer[DType.int64](num_blocks)
    context.enqueue_function[_count_nonzero_kernel[dtype, is_complex]](
        partial_buf, x_buf, n, Int64(num_blocks * _block_dim), grid_dim=num_blocks, block_dim=_block_dim,
    )
    # sum the per-block counts on the host; downloading waits for completion
    var total = Int64(0)
    var h = _download_partials(context, partial_buf, num_blocks)
    for b in range(num_blocks):
        total += h[b]
    res[unsafe_offset=0] = total
    return 0


def _count_abs_greater_kernel[dtype: DType, is_complex: Bool, has_y: Bool](
    partial: MutPointer[Int64, MutAnyOrigin],
    x: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    y: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    tol: Float64,
    diag_stride: Int64,
    n: Int64,
    stride: Int64,
) where dtype.is_floating_point():
    """
    Count the entries of the (real or interleaved complex) vector 'x' of length n with absolute value greater than 'tol'
    per thread block, and store the count of block b as partial[b]. If 'has_y' is True, the entries of the vector 'y' are
    subtracted from those of 'x' (deviation between two vectors; 'y' is not accessed otherwise). If 'diag_stride' is positive, one is subtracted from the
    entries x[i] with i a multiple of 'diag_stride' before taking the absolute value (deviation from the identity matrix for
    'diag_stride' = dimension + 1). The absolute value is computed in the precision of 'dtype' (complex entries via 'hypot')
    and then compared with 'tol' in double precision; NaN entries are not counted.
    """
    var count = Int64(0)
    var ds = Int(diag_stride)
    # grid-stride loop
    var i = global_idx.x
    while i < Int(n):
        var shift = Scalar[dtype](1) if ds > 0 and i % ds == 0 else Scalar[dtype](0)
        var a: Scalar[dtype]
        comptime if is_complex:
            var re = x[unsafe_offset=2 * i] - shift
            var im = x[unsafe_offset=2 * i + 1]
            comptime if has_y:
                re = re - y[unsafe_offset=2 * i]
                im = im - y[unsafe_offset=2 * i + 1]
            a = hypot(re, im)
        else:
            var v = x[unsafe_offset=i] - shift
            comptime if has_y:
                v = v - y[unsafe_offset=i]
            a = abs(v)
        if a.cast[DType.float64]() > tol:
            count += 1
        i += Int(stride)
    # reduce across the thread block (all threads must participate)
    var block_count = block.sum[block_size=_block_dim, broadcast=False](count)
    if thread_idx.x == 0:
        partial[unsafe_offset=block_idx.x] = block_count


def _count_abs_greater_impl[dtype: DType, is_complex: Bool, has_y: Bool](ctx: Handle, n: Int64, x_vec: Handle, y_vec: Handle, tol: Float64, diag_stride: Int64, result: Handle) raises -> c_int where dtype.is_floating_point():
    """
    Number of entries of the vector of length n referenced by 'x_vec' with absolute value greater than 'tol' (after subtracting the
    vector 'y_vec' if 'has_y' is True, and one from every 'diag_stride'-th entry if 'diag_stride' is positive), stored as 'ct_long' (Int64)
    in host memory 'result'.
    """
    ref context = _context(ctx)
    if not result:
        raise Error("invalid 'result' (NULL pointer)")
    var res = result.value().unsafe_bitcast[Int64]()
    if n <= 0:
        res[unsafe_offset=0] = 0
        return 0
    comptime factor = 2 if is_complex else 1
    var x_buf = _borrow_buffer[dtype](context, x_vec, factor * Int(n))
    # 'y' is only accessed if 'has_y' is True (otherwise, 'x' is passed in its place)
    var y_buf = _borrow_buffer[dtype](context, y_vec if has_y else x_vec, factor * Int(n))
    var num_blocks = min(_num_blocks(Int(n)), _nrm2_max_blocks)
    var partial_buf = context.enqueue_create_buffer[DType.int64](num_blocks)
    context.enqueue_function[_count_abs_greater_kernel[dtype, is_complex, has_y]](
        partial_buf, x_buf, y_buf, tol, diag_stride, n, Int64(num_blocks * _block_dim), grid_dim=num_blocks, block_dim=_block_dim,
    )
    # sum the per-block counts on the host; downloading waits for completion
    var total = Int64(0)
    var h = _download_partials(context, partial_buf, num_blocks)
    for b in range(num_blocks):
        total += h[b]
    res[unsafe_offset=0] = total
    return 0


def _count_adjoint_deviation_kernel[dtype: DType, is_complex: Bool](
    partial: MutPointer[Int64, MutAnyOrigin],
    x: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    tol: Float64,
    n: Int64,
    stride: Int64,
) where dtype.is_floating_point():
    """
    Count the entries x[i, j] with i <= j of the (real or interleaved complex) n x n matrix 'x' satisfying
    |x[i, j] - conj(x[j, i])| > tol per thread block, and store the count of block b as partial[b]. The absolute value is
    computed in the precision of 'dtype' (complex entries via 'hypot') and then compared with 'tol' in double precision;
    NaN deviations are not counted.
    """
    var count = Int64(0)
    var nn = Int(n)
    # grid-stride loop over all entries, only the upper triangular part (including the diagonal) is tested
    var idx = global_idx.x
    while idx < nn * nn:
        var i = idx // nn
        var j = idx - i * nn
        if j >= i:
            var a: Scalar[dtype]
            comptime if is_complex:
                var o1 = i * nn + j
                var o2 = j * nn + i
                # x[i, j] - conj(x[j, i])
                a = hypot(x[unsafe_offset=2 * o1] - x[unsafe_offset=2 * o2], x[unsafe_offset=2 * o1 + 1] + x[unsafe_offset=2 * o2 + 1])
            else:
                a = abs(x[unsafe_offset=i * nn + j] - x[unsafe_offset=j * nn + i])
            if a.cast[DType.float64]() > tol:
                count += 1
        idx += Int(stride)
    # reduce across the thread block (all threads must participate)
    var block_count = block.sum[block_size=_block_dim, broadcast=False](count)
    if thread_idx.x == 0:
        partial[unsafe_offset=block_idx.x] = block_count


def _count_adjoint_deviation_impl[dtype: DType, is_complex: Bool](ctx: Handle, n: Int64, x_mat: Handle, tol: Float64, result: Handle) raises -> c_int where dtype.is_floating_point():
    """
    Number of entries x[i, j] with i <= j of the n x n matrix referenced by 'x_mat' deviating from conj(x[j, i]) by more than 'tol',
    stored as 'ct_long' (Int64) in host memory 'result'.
    """
    ref context = _context(ctx)
    if not result:
        raise Error("invalid 'result' (NULL pointer)")
    var res = result.value().unsafe_bitcast[Int64]()
    if n < 0:
        raise Error("matrix dimension must be non-negative, received ", n)
    if n == 0:
        res[unsafe_offset=0] = 0
        return 0
    comptime factor = 2 if is_complex else 1
    var nn = Int(n) * Int(n)
    var x_buf = _borrow_buffer[dtype](context, x_mat, factor * nn)
    var num_blocks = min(_num_blocks(nn), _nrm2_max_blocks)
    var partial_buf = context.enqueue_create_buffer[DType.int64](num_blocks)
    context.enqueue_function[_count_adjoint_deviation_kernel[dtype, is_complex]](
        partial_buf, x_buf, tol, n, Int64(num_blocks * _block_dim), grid_dim=num_blocks, block_dim=_block_dim,
    )
    # sum the per-block counts on the host; downloading waits for completion
    var total = Int64(0)
    var h = _download_partials(context, partial_buf, num_blocks)
    for b in range(num_blocks):
        total += h[b]
    res[unsafe_offset=0] = total
    return 0


@export("mojo_gpu_count_nonzero")
def count_nonzero(ctx: Handle, dtype: c_int, n: Int64, x: Handle, result: Handle) abi("C") -> c_int:
    """
    Count the non-zero entries of the vector 'x' of length n, dispatched according to the numeric data type 'dtype'.
    The result is stored as 'ct_long' in host memory 'result'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _count_nonzero_impl[DType.float32, False](ctx, n, x, result)
        if dtype == CT_DOUBLE_REAL:
            return _count_nonzero_impl[DType.float64, False](ctx, n, x, result)
        if dtype == CT_SINGLE_COMPLEX:
            return _count_nonzero_impl[DType.float32, True](ctx, n, x, result)
        if dtype == CT_DOUBLE_COMPLEX:
            return _count_nonzero_impl[DType.float64, True](ctx, n, x, result)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU count_nonzero failed:", e)
        return -1


@export("mojo_gpu_count_abs_greater")
def count_abs_greater(ctx: Handle, dtype: c_int, n: Int64, x: Handle, tol: Float64, result: Handle) abi("C") -> c_int:
    """
    Count the entries of the vector 'x' of length n with absolute value greater than 'tol', dispatched according to the numeric
    data type 'dtype'. The result is stored as 'ct_long' in host memory 'result'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _count_abs_greater_impl[DType.float32, False, False](ctx, n, x, x, tol, 0, result)
        if dtype == CT_DOUBLE_REAL:
            return _count_abs_greater_impl[DType.float64, False, False](ctx, n, x, x, tol, 0, result)
        if dtype == CT_SINGLE_COMPLEX:
            return _count_abs_greater_impl[DType.float32, True, False](ctx, n, x, x, tol, 0, result)
        if dtype == CT_DOUBLE_COMPLEX:
            return _count_abs_greater_impl[DType.float64, True, False](ctx, n, x, x, tol, 0, result)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU count_abs_greater failed:", e)
        return -1


@export("mojo_gpu_count_abs_diff_greater")
def count_abs_diff_greater(ctx: Handle, dtype: c_int, n: Int64, x: Handle, y: Handle, tol: Float64, result: Handle) abi("C") -> c_int:
    """
    Count the indices i with |x[i] - y[i]| > tol for the vectors 'x' and 'y' of length n, dispatched according to the numeric
    data type 'dtype'. The result is stored as 'ct_long' in host memory 'result'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _count_abs_greater_impl[DType.float32, False, True](ctx, n, x, y, tol, 0, result)
        if dtype == CT_DOUBLE_REAL:
            return _count_abs_greater_impl[DType.float64, False, True](ctx, n, x, y, tol, 0, result)
        if dtype == CT_SINGLE_COMPLEX:
            return _count_abs_greater_impl[DType.float32, True, True](ctx, n, x, y, tol, 0, result)
        if dtype == CT_DOUBLE_COMPLEX:
            return _count_abs_greater_impl[DType.float64, True, True](ctx, n, x, y, tol, 0, result)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU count_abs_diff_greater failed:", e)
        return -1


@export("mojo_gpu_count_identity_deviation")
def count_identity_deviation(ctx: Handle, dtype: c_int, n: Int64, x: Handle, tol: Float64, result: Handle) abi("C") -> c_int:
    """
    Count the entries of the n x n matrix 'x' deviating from the identity matrix by more than 'tol' in absolute value, dispatched
    according to the numeric data type 'dtype'. The result is stored as 'ct_long' in host memory 'result'.
    """
    try:
        if n < 0:
            raise Error("matrix dimension must be non-negative, received ", n)
        if dtype == CT_SINGLE_REAL:
            return _count_abs_greater_impl[DType.float32, False, False](ctx, n * n, x, x, tol, n + 1, result)
        if dtype == CT_DOUBLE_REAL:
            return _count_abs_greater_impl[DType.float64, False, False](ctx, n * n, x, x, tol, n + 1, result)
        if dtype == CT_SINGLE_COMPLEX:
            return _count_abs_greater_impl[DType.float32, True, False](ctx, n * n, x, x, tol, n + 1, result)
        if dtype == CT_DOUBLE_COMPLEX:
            return _count_abs_greater_impl[DType.float64, True, False](ctx, n * n, x, x, tol, n + 1, result)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU count_identity_deviation failed:", e)
        return -1


@export("mojo_gpu_count_adjoint_deviation")
def count_adjoint_deviation(ctx: Handle, dtype: c_int, n: Int64, x: Handle, tol: Float64, result: Handle) abi("C") -> c_int:
    """
    Count the entries x[i, j] with i <= j of the n x n matrix 'x' deviating from conj(x[j, i]) by more than 'tol' in absolute value,
    dispatched according to the numeric data type 'dtype'. The result is stored as 'ct_long' in host memory 'result'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _count_adjoint_deviation_impl[DType.float32, False](ctx, n, x, tol, result)
        if dtype == CT_DOUBLE_REAL:
            return _count_adjoint_deviation_impl[DType.float64, False](ctx, n, x, tol, result)
        if dtype == CT_SINGLE_COMPLEX:
            return _count_adjoint_deviation_impl[DType.float32, True](ctx, n, x, tol, result)
        if dtype == CT_DOUBLE_COMPLEX:
            return _count_adjoint_deviation_impl[DType.float64, True](ctx, n, x, tol, result)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU count_adjoint_deviation failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# trace
#
# Generalized trace of a tensor with all dimensions equal to n:
# the sum of the diagonal entries t[i, i, ..., i], which are located at linear offsets i * (1 + n + n^2 + ... + n^(d-1)).
# Same reduction scheme as for the Euclidean norm: each thread sums a strided subset of the diagonal entries,
# the threads of a block are combined by a block reduction, and the per-block sums are added on the host.
#

def _tensor_trace_kernel[dtype: DType, is_complex: Bool](
    partial: MutPointer[Scalar[dtype], MutAnyOrigin],
    t: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    n: Int64,
    entry_stride: Int64,
    grid_stride: Int64,
):
    """
    Sum the diagonal entries of the (real or interleaved complex) tensor 't' per thread block, and store the sum
    of block b as partial[b] (real case) or as partial[2*b], partial[2*b + 1] (real and imaginary part, complex case).
    """
    var tr_re = Scalar[dtype](0)
    var tr_im = Scalar[dtype](0)
    # grid-stride loop over the diagonal index
    var i = global_idx.x
    while i < Int(n):
        var j = i * Int(entry_stride)
        comptime if is_complex:
            tr_re += t[unsafe_offset=2 * j]
            tr_im += t[unsafe_offset=2 * j + 1]
        else:
            tr_re += t[unsafe_offset=j]
        i += Int(grid_stride)
    # reduce across the thread block (all threads must participate);
    # real and imaginary parts are reduced separately ('block.sum' would also sum the lanes of a SIMD vector)
    var block_re = block.sum[block_size=_block_dim, broadcast=False](tr_re)
    comptime if is_complex:
        var block_im = block.sum[block_size=_block_dim, broadcast=False](tr_im)
        if thread_idx.x == 0:
            partial[unsafe_offset=2 * block_idx.x]     = block_re
            partial[unsafe_offset=2 * block_idx.x + 1] = block_im
    else:
        if thread_idx.x == 0:
            partial[unsafe_offset=block_idx.x] = block_re


def _tensor_trace_impl[dtype: DType, is_complex: Bool](ctx: Handle, ndim: c_int, tdim_ptr: Handle, t_t: Handle, result: Handle) raises -> c_int:
    """
    Generalized trace of a tensor of degree 'ndim' with dimensions 'tdim_ptr' (all equal), stored in host memory 'result'
    (one scalar of type 'dtype', i.e., real and imaginary part for complex types).
    """
    ref context = _context(ctx)
    if not result:
        raise Error("invalid 'result' (NULL pointer)")
    if ndim < 1 or ndim > _max_degree:
        raise Error("tensor degree must be between 1 and ", _max_degree, ", received ", ndim)
    var d = Int(ndim)
    var tdim = _read_dims(d, tdim_ptr, "tdim")
    # the actual dimensions are the leading entries tdim[0], ..., tdim[d - 1]
    var n = Int(tdim[0])
    # geometric sum: entry_stride = 1 + n + n*n + ... + n^(d-1); nelem = n^d
    var entry_stride = 0
    var nelem = 1
    for k in range(d):
        if Int(tdim[k]) != n:
            raise Error("all dimensions of the tensor must agree for computing its generalized trace")
        entry_stride += nelem
        nelem *= n
    comptime factor = 2 if is_complex else 1
    var t_buf = _borrow_buffer[dtype](context, t_t, factor * nelem)
    var num_blocks = min(_num_blocks(n), _nrm2_max_blocks)
    var partial_buf = context.enqueue_create_buffer[dtype](factor * num_blocks)
    context.enqueue_function[_tensor_trace_kernel[dtype, is_complex]](
        partial_buf, t_buf, Int64(n), Int64(entry_stride), Int64(num_blocks * _block_dim), grid_dim=num_blocks, block_dim=_block_dim,
    )
    # sum the per-block values on the host; downloading waits for completion
    var tr_re = Scalar[dtype](0)
    var tr_im = Scalar[dtype](0)
    var h = _download_partials(context, partial_buf, factor * num_blocks)
    for b in range(num_blocks):
        comptime if is_complex:
            tr_re += h[2 * b]
            tr_im += h[2 * b + 1]
        else:
            tr_re += h[b]
    var res = result.value().unsafe_bitcast[Scalar[dtype]]()
    res[unsafe_offset=0] = tr_re
    comptime if is_complex:
        res[unsafe_offset=1] = tr_im
    return 0


@export("mojo_gpu_trace")
def trace(ctx: Handle, dtype: c_int, ndim: c_int, tdim: Handle, t: Handle, result: Handle) abi("C") -> c_int:
    """
    Compute the generalized trace of the tensor 't' of degree 'ndim' with dimensions 'tdim' (all equal),
    dispatched according to the numeric data type 'dtype'. The result is stored as scalar of type 'dtype' in host memory 'result'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _tensor_trace_impl[DType.float32, False](ctx, ndim, tdim, t, result)
        if dtype == CT_DOUBLE_REAL:
            return _tensor_trace_impl[DType.float64, False](ctx, ndim, tdim, t, result)
        if dtype == CT_SINGLE_COMPLEX:
            return _tensor_trace_impl[DType.float32, True](ctx, ndim, tdim, t, result)
        if dtype == CT_DOUBLE_COMPLEX:
            return _tensor_trace_impl[DType.float64, True](ctx, ndim, tdim, t, result)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU trace failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# identity
#
# Set a tensor with all dimensions equal to n to the identity operator:
# all entries are set to zero by a memset, followed by a kernel setting the n diagonal entries t[i, i, ..., i],
# located at linear offsets i * (1 + n + n^2 + ... + n^(d-1)), to one (both enqueued on the same stream).
#

def _set_diagonal_ones_kernel[dtype: DType, is_complex: Bool](
    t: MutPointer[Scalar[dtype], MutAnyOrigin],
    n: Int64,
    entry_stride: Int64,
):
    """
    Set the diagonal entries of the (real or interleaved complex) tensor 't' to one, one thread per diagonal entry
    (the imaginary parts of complex entries remain unchanged, i.e., zero after the memset).
    """
    var i = global_idx.x
    # kernel arguments must have fixed-width types
    if i >= Int(n):
        return
    var off = i * Int(entry_stride)
    comptime if is_complex:
        t[unsafe_offset=2 * off] = 1
    else:
        t[unsafe_offset=off] = 1


def _set_identity_impl[dtype: DType, is_complex: Bool](ctx: Handle, ndim: c_int, tdim_ptr: Handle, t_t: Handle) raises -> c_int:
    """
    Set the tensor of degree 'ndim' with dimensions 'tdim_ptr' (all equal) to the identity operator.
    """
    ref context = _context(ctx)
    if ndim < 1 or ndim > _max_degree:
        raise Error("tensor degree must be between 1 and ", _max_degree, ", received ", ndim)
    var d = Int(ndim)
    var tdim = _read_dims(d, tdim_ptr, "tdim")
    var n = Int(tdim[0])
    # geometric sum: entry_stride = 1 + n + n*n + ... + n^(d-1); nelem = n^d
    var entry_stride = 0
    var nelem = 1
    for k in range(d):
        if Int(tdim[k]) != n:
            raise Error("all dimensions of the tensor must agree for setting it to the identity")
        entry_stride += nelem
        nelem *= n
    comptime factor = 2 if is_complex else 1
    # set all entries to zero (an all-zero bit pattern represents zero for all numeric data types)
    var t_bytes = _borrow_buffer[DType.uint8](context, t_t, factor * nelem * size_of[Scalar[dtype]]())
    context.enqueue_memset(t_bytes, UInt8(0))
    # set the diagonal entries to one (ordered after the memset on the same stream)
    var t_buf = _borrow_buffer[dtype](context, t_t, factor * nelem)
    context.enqueue_function[_set_diagonal_ones_kernel[dtype, is_complex]](
        t_buf, Int64(n), Int64(entry_stride), grid_dim=_num_blocks(n), block_dim=_block_dim,
    )
    return 0


@export("mojo_gpu_set_identity")
def set_identity(ctx: Handle, dtype: c_int, ndim: c_int, tdim: Handle, t: Handle) abi("C") -> c_int:
    """
    Set the tensor 't' of degree 'ndim' with dimensions 'tdim' (all equal) to the identity operator,
    dispatched according to the numeric data type 'dtype'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _set_identity_impl[DType.float32, False](ctx, ndim, tdim, t)
        if dtype == CT_DOUBLE_REAL:
            return _set_identity_impl[DType.float64, False](ctx, ndim, tdim, t)
        if dtype == CT_SINGLE_COMPLEX:
            return _set_identity_impl[DType.float32, True](ctx, ndim, tdim, t)
        if dtype == CT_DOUBLE_COMPLEX:
            return _set_identity_impl[DType.float64, True](ctx, ndim, tdim, t)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU set_identity failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# cyclic partial trace
#
# "Cyclic" partial trace: tracing out the leading with
# the trailing axes of a tensor, interpreted as row-major array of dimensions m x n x m, where m is the product
# of the traced dimensions and n the number of output entries:
#
#   r[j] = sum_k t[k, j, k],  located at linear offset (k n + j) m + k.
#
# Each output entry is computed completely by one thread or one thread block before it is stored, such that
# overwriting and accumulating into 'r' differ only by the final store, and no atomic operations are required.
# For short sums (m below a threshold), each thread computes one output entry; otherwise, each thread block
# computes one output entry, with the threads summing strided subsets of the terms, combined by a block reduction.
#

# minimum length m of the sums for which a whole thread block computes each output entry
comptime _cyclic_trace_block_threshold = 32


def _cyclic_trace_thread_kernel[dtype: DType, is_complex: Bool, accumulate: Bool](
    r: MutPointer[Scalar[dtype], MutAnyOrigin],
    t: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    m_dev: Int64,
    n_dev: Int64,
):
    """
    Cyclic partial trace, one thread per output entry r[j].
    """
    # kernel arguments must have fixed-width types
    var m = Int(m_dev)
    var n = Int(n_dev)
    var j = global_idx.x
    if j >= n:
        return
    var sum_re = Scalar[dtype](0)
    var sum_im = Scalar[dtype](0)
    for k in range(m):
        var off = (k * n + j) * m + k
        comptime if is_complex:
            sum_re += t[unsafe_offset=2 * off]
            sum_im += t[unsafe_offset=2 * off + 1]
        else:
            sum_re += t[unsafe_offset=off]
    comptime if is_complex:
        comptime if accumulate:
            r[unsafe_offset=2 * j]     = r[unsafe_offset=2 * j]     + sum_re
            r[unsafe_offset=2 * j + 1] = r[unsafe_offset=2 * j + 1] + sum_im
        else:
            r[unsafe_offset=2 * j]     = sum_re
            r[unsafe_offset=2 * j + 1] = sum_im
    else:
        comptime if accumulate:
            r[unsafe_offset=j] = r[unsafe_offset=j] + sum_re
        else:
            r[unsafe_offset=j] = sum_re


def _cyclic_trace_block_kernel[dtype: DType, is_complex: Bool, accumulate: Bool](
    r: MutPointer[Scalar[dtype], MutAnyOrigin],
    t: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    m_dev: Int64,
    n_dev: Int64,
):
    """
    Cyclic partial trace, one thread block per output entry r[j]: the threads sum strided subsets of the m terms,
    which are then combined by a block reduction.
    """
    var m = Int(m_dev)
    var n = Int(n_dev)
    var j = block_idx.x
    var sum_re = Scalar[dtype](0)
    var sum_im = Scalar[dtype](0)
    var k = thread_idx.x
    while k < m:
        var off = (k * n + j) * m + k
        comptime if is_complex:
            sum_re += t[unsafe_offset=2 * off]
            sum_im += t[unsafe_offset=2 * off + 1]
        else:
            sum_re += t[unsafe_offset=off]
        k += _block_dim
    # reduce across the thread block (all threads must participate);
    # real and imaginary parts are reduced separately ('block.sum' would also sum the lanes of a SIMD vector)
    var block_re = block.sum[block_size=_block_dim, broadcast=False](sum_re)
    comptime if is_complex:
        var block_im = block.sum[block_size=_block_dim, broadcast=False](sum_im)
        if thread_idx.x == 0:
            comptime if accumulate:
                r[unsafe_offset=2 * j]     = r[unsafe_offset=2 * j]     + block_re
                r[unsafe_offset=2 * j + 1] = r[unsafe_offset=2 * j + 1] + block_im
            else:
                r[unsafe_offset=2 * j]     = block_re
                r[unsafe_offset=2 * j + 1] = block_im
    else:
        if thread_idx.x == 0:
            comptime if accumulate:
                r[unsafe_offset=j] = r[unsafe_offset=j] + block_re
            else:
                r[unsafe_offset=j] = block_re


def _cyclic_partial_trace_impl[dtype: DType, is_complex: Bool, accumulate: Bool](
    ctx: Handle, m: Int64, n: Int64, t_t: Handle, r_t: Handle,
) raises -> c_int:
    """
    Cyclic partial trace r[j] = sum_k t[k, j, k] (or r[j] += ..., if 'accumulate' is True) of the tensor 't' of dimensions m x n x m.
    """
    ref context = _context(ctx)
    if m <= 0 or n <= 0:
        raise Error("dimensions must be positive, received m = ", m, " and n = ", n)
    var mi = Int(m)
    var ni = Int(n)
    comptime factor = 2 if is_complex else 1
    var t_buf = _borrow_buffer[dtype](context, t_t, factor * mi * ni * mi)
    var r_buf = _borrow_buffer[dtype](context, r_t, factor * ni)
    if mi >= _cyclic_trace_block_threshold and ni <= Int(Int32.MAX):
        context.enqueue_function[_cyclic_trace_block_kernel[dtype, is_complex, accumulate]](
            r_buf, t_buf, m, n, grid_dim=ni, block_dim=_block_dim,
        )
    else:
        context.enqueue_function[_cyclic_trace_thread_kernel[dtype, is_complex, accumulate]](
            r_buf, t_buf, m, n, grid_dim=_num_blocks(ni), block_dim=_block_dim,
        )
    return 0


def _cyclic_partial_trace_dispatch[accumulate: Bool](ctx: Handle, dtype: c_int, m: Int64, n: Int64, t: Handle, r: Handle) -> c_int:
    """
    Dispatch the cyclic partial trace according to the numeric data type 'dtype'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _cyclic_partial_trace_impl[DType.float32, False, accumulate](ctx, m, n, t, r)
        if dtype == CT_DOUBLE_REAL:
            return _cyclic_partial_trace_impl[DType.float64, False, accumulate](ctx, m, n, t, r)
        if dtype == CT_SINGLE_COMPLEX:
            return _cyclic_partial_trace_impl[DType.float32, True, accumulate](ctx, m, n, t, r)
        if dtype == CT_DOUBLE_COMPLEX:
            return _cyclic_partial_trace_impl[DType.float64, True, accumulate](ctx, m, n, t, r)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU cyclic partial trace failed:", e)
        return -1


@export("mojo_gpu_cyclic_partial_trace")
def cyclic_partial_trace(ctx: Handle, dtype: c_int, m: Int64, n: Int64, t: Handle, r: Handle) abi("C") -> c_int:
    """
    Compute the cyclic partial trace r[j] = sum_k t[k, j, k] of the tensor 't' of dimensions m x n x m, overwriting 'r'.
    """
    return _cyclic_partial_trace_dispatch[False](ctx, dtype, m, n, t, r)


@export("mojo_gpu_cyclic_partial_trace_update")
def cyclic_partial_trace_update(ctx: Handle, dtype: c_int, m: Int64, n: Int64, t: Handle, r: Handle) abi("C") -> c_int:
    """
    Compute the cyclic partial trace of the tensor 't' of dimensions m x n x m, and add it to 'r': r[j] += sum_k t[k, j, k].
    """
    return _cyclic_partial_trace_dispatch[True](ctx, dtype, m, n, t, r)


# ________________________________________________________________________________________________________________________
#
# Kronecker product
#
# Kronecker product of two tensors s and t of the same degree d: r has dimensions r.dim[k] = s.dim[k] t.dim[k], and
#
#   r[r_0, ..., r_{d-1}] = s[i_0, ..., i_{d-1}] t[j_0, ..., j_{d-1}],  r_k = i_k t.dim[k] + j_k.
#
# The kernel uses one thread per output entry, decomposing the linear output index into
# the multi-index (row-major), such that consecutive threads write consecutive entries.
# The kernel is limited by integer division (emulated in software on GPUs), hence padded axes
# are skipped, each axis uses only two divisions, and 32-bit index arithmetic is used whenever
# the output size permits (about 8x faster than a straightforward 64-bit implementation).
# Dimensions are passed as SIMD vectors of fixed length '_max_degree', with the actual dimensions as leading
# entries and padded with trailing dimensions of 1 (which do not affect the row-major offsets),
# such that a single kernel supports all degrees.
#

comptime _max_degree = 16
comptime _Dims = SIMD[DType.int64, _max_degree]


def _kronecker_offsets[itype: DType](idx: Int, sdim: _Dims, tdim: _Dims, ndim: Int) -> Tuple[Int, Int]:
    """
    Linear offsets into s and t corresponding to the linear output index 'idx'.

    The index arithmetic uses the integer type 'itype' (32-bit integer division is considerably
    faster than 64-bit integer division on GPUs). The trailing padded axes (of dimension 1) are skipped,
    and remainders are obtained by multiplying back, such that each axis requires only two divisions.
    """
    var rem = Scalar[itype](idx)
    var off_s = Scalar[itype](0)
    var off_t = Scalar[itype](0)
    var stride_s = Scalar[itype](1)
    var stride_t = Scalar[itype](1)
    # traverse axes from last (fastest varying) to first; unrolled at compile time
    comptime for k in reversed(range(_max_degree)):
        # skip trailing padded axes (same branch for all threads)
        if k < ndim:
            var sd = Scalar[itype](sdim[k])
            var td = Scalar[itype](tdim[k])
            var q = rem // (sd * td)
            var rk = rem - q * (sd * td)  # index along axis k of the output
            rem = q
            var i = rk // td              # index along axis k of s
            off_s += i * stride_s
            off_t += (rk - i * td) * stride_t
            stride_s *= sd
            stride_t *= td
    return (Int(off_s), Int(off_t))


def _kronecker_kernel[dtype: DType, itype: DType](
    r: MutPointer[Scalar[dtype], MutAnyOrigin],
    s: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    t: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    sdim: _Dims,
    tdim: _Dims,
    ndim: Int64,
    rsize: Int64,
):
    """
    Kronecker product of real tensors, one thread per output entry.
    """
    var idx = global_idx.x
    # kernel arguments must have fixed-width types
    if idx >= Int(rsize):
        return
    var offsets = _kronecker_offsets[itype](idx, sdim, tdim, Int(ndim))
    r[unsafe_offset=idx] = s[unsafe_offset=offsets[0]] * t[unsafe_offset=offsets[1]]


def _complex_kronecker_kernel[dtype: DType, itype: DType](
    r: MutPointer[Scalar[dtype], MutAnyOrigin],
    s: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    t: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    sdim: _Dims,
    tdim: _Dims,
    ndim: Int64,
    rsize: Int64,
):
    """
    Kronecker product of interleaved complex tensors, one thread per output entry.
    """
    var idx = global_idx.x
    if idx >= Int(rsize):
        return
    var offsets = _kronecker_offsets[itype](idx, sdim, tdim, Int(ndim))
    var s_re = s[unsafe_offset=2 * offsets[0]]
    var s_im = s[unsafe_offset=2 * offsets[0] + 1]
    var t_re = t[unsafe_offset=2 * offsets[1]]
    var t_im = t[unsafe_offset=2 * offsets[1] + 1]
    r[unsafe_offset=2 * idx]     = s_re * t_re - s_im * t_im
    r[unsafe_offset=2 * idx + 1] = s_re * t_im + s_im * t_re


def _read_dims(ndim: Int, dims_ptr: Handle, name: StaticString) raises -> _Dims:
    """
    Read 'ndim' dimensions from the host array 'dims_ptr' (of type 'ct_long'),
    stored as leading entries and padded with trailing dimensions of 1 to length '_max_degree'.
    """
    var dims = _Dims(1)
    if ndim == 0:
        return dims
    if not dims_ptr:
        raise Error("invalid '", name, "' (NULL pointer)")
    var p = dims_ptr.value().unsafe_bitcast[Int64]()
    for i in range(ndim):
        var d = p[unsafe_offset=i]
        if d <= 0:
            raise Error("dimensions in '", name, "' must be positive, received ", d)
        dims[i] = d
    return dims


def _kronecker_impl[dtype: DType, is_complex: Bool](
    ctx: Handle, ndim: c_int, sdim_ptr: Handle, tdim_ptr: Handle, s_t: Handle, t_t: Handle, r_t: Handle,
) raises -> c_int:
    """
    Shared implementation of the real and complex Kronecker product.
    """
    ref context = _context(ctx)
    if ndim < 0 or ndim > _max_degree:
        raise Error("tensor degree must be between 0 and ", _max_degree, ", received ", ndim)
    var sdim = _read_dims(Int(ndim), sdim_ptr, "sdim")
    var tdim = _read_dims(Int(ndim), tdim_ptr, "tdim")
    var ssize = 1
    var tsize = 1
    for k in range(_max_degree):
        ssize *= Int(sdim[k])
        tsize *= Int(tdim[k])
    var rsize = ssize * tsize
    comptime factor = 2 if is_complex else 1
    var s_buf = _borrow_buffer[dtype](context, s_t, factor * ssize)
    var t_buf = _borrow_buffer[dtype](context, t_t, factor * tsize)
    var r_buf = _borrow_buffer[dtype](context, r_t, factor * rsize)
    # use 32-bit index arithmetic if possible (all offsets and intermediate products are bounded by 'rsize')
    if rsize <= Int(Int32.MAX):
        _launch_kronecker[dtype, is_complex, DType.int32](context, r_buf, s_buf, t_buf, sdim, tdim, ndim, rsize)
    else:
        _launch_kronecker[dtype, is_complex, DType.int64](context, r_buf, s_buf, t_buf, sdim, tdim, ndim, rsize)
    return 0


def _launch_kronecker[dtype: DType, is_complex: Bool, itype: DType](
    context: DeviceContext, r_buf: DeviceBuffer[dtype], s_buf: DeviceBuffer[dtype], t_buf: DeviceBuffer[dtype],
    sdim: _Dims, tdim: _Dims, ndim: c_int, rsize: Int,
) raises:
    """
    Enqueue the real or complex Kronecker product kernel using index type 'itype'.
    """
    comptime if is_complex:
        context.enqueue_function[_complex_kronecker_kernel[dtype, itype]](
            r_buf, s_buf, t_buf, sdim, tdim, Int64(ndim), Int64(rsize), grid_dim=_num_blocks(rsize), block_dim=_block_dim,
        )
    else:
        context.enqueue_function[_kronecker_kernel[dtype, itype]](
            r_buf, s_buf, t_buf, sdim, tdim, Int64(ndim), Int64(rsize), grid_dim=_num_blocks(rsize), block_dim=_block_dim,
        )


@export("mojo_gpu_kronecker")
def kronecker(ctx: Handle, dtype: c_int, ndim: c_int, sdim: Handle, tdim: Handle, s: Handle, t: Handle, r: Handle) abi("C") -> c_int:
    """
    Compute the Kronecker product r = s (x) t of two tensors of degree 'ndim', dispatched according to the numeric data type 'dtype'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _kronecker_impl[DType.float32, False](ctx, ndim, sdim, tdim, s, t, r)
        if dtype == CT_DOUBLE_REAL:
            return _kronecker_impl[DType.float64, False](ctx, ndim, sdim, tdim, s, t, r)
        if dtype == CT_SINGLE_COMPLEX:
            return _kronecker_impl[DType.float32, True](ctx, ndim, sdim, tdim, s, t, r)
        if dtype == CT_DOUBLE_COMPLEX:
            return _kronecker_impl[DType.float64, True](ctx, ndim, sdim, tdim, s, t, r)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU Kronecker product failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# transpose
#
# Generalized transpose: the i-th axis of the output tensor 'r' is the
# perm[i]-th axis of the input tensor 't'. Before launching the kernel, the permutation is simplified on the host:
# axes of dimension 1 are removed, and input axes which remain consecutive and in order in the output are fused.
# An effective degree of 1 (e.g., the identity permutation) amounts to a plain device-to-device copy. Otherwise,
# the kernel uses one thread per output entry (coalesced writes), converting the linear output index to the
# multi-index and accumulating the corresponding input offset via the input strides of the output axes.
# Since a transpose only moves data, entries are copied as 4- or 8-byte words (two words per double complex entry).
# The same index arithmetic optimizations as for the Kronecker product are applied.
#
# If the fastest varying input axis is not the fastest varying output axis, the reads of this kernel are not coalesced.
# In this case (and if both axes are sufficiently long), a tiled kernel is used instead, which treats the transpose as
# batch of 2D transposes between the last output axis 'A' and the last input axis 'B': each thread block loads a tile
# along 'B' (contiguous in the input) into shared memory and stores it along 'A' (contiguous in the output), such that
# both reads and writes are coalesced. The remaining axes form the batch, decomposed once per thread block.
#
# For the conjugate transpose (compile-time parameter 'conjugate'), the imaginary parts of complex entries are negated
# while copying, by flipping the sign bit of the corresponding word (IEEE negation, i.e., bitwise identical to 'conj').
#

# maximum degree of the input tensor (the effective degree after simplification must not exceed '_max_degree')
comptime _max_transpose_ndim = 32


@always_inline
def _conj_word[wtype: DType, words: Int, conjugate: Bool](w: Int, value: Scalar[wtype]) -> Scalar[wtype]:
    """
    Return the word 'value' at position 'w' within an entry, with the sign bit flipped if 'conjugate' is True and the
    word contains the imaginary part of a complex entry (the upper half of the last word: bit 63 of a 64-bit word).
    """
    comptime if conjugate:
        comptime sign_mask = Scalar[wtype](1) << Scalar[wtype](bit_width_of[wtype]() - 1)
        if w == words - 1:
            return value ^ sign_mask
    return value


def _transpose_kernel[wtype: DType, words: Int, itype: DType, conjugate: Bool](
    r: MutPointer[Scalar[wtype], MutAnyOrigin],
    t: ImmPointer[Scalar[wtype], ImmutAnyOrigin],
    rdim: _Dims,
    tstride: _Dims,
    ndim_dev: Int64,
    nelem: Int64,
):
    """
    Transpose kernel, one thread per output entry: 'rdim' are the (effective) dimensions of the output tensor,
    and 'tstride' the strides of the input tensor along the corresponding output axes (leading entries, padded).
    """
    var idx = global_idx.x
    # kernel arguments must have fixed-width types
    if idx >= Int(nelem):
        return
    var ndim = Int(ndim_dev)
    var rem = Scalar[itype](idx)
    var off = Scalar[itype](0)
    # traverse output axes from last (fastest varying) to first; unrolled at compile time
    comptime for k in reversed(range(_max_degree)):
        # skip trailing padded axes (same branch for all threads)
        if k < ndim:
            var d = Scalar[itype](rdim[k])
            var q = rem // d
            off += (rem - q * d) * Scalar[itype](tstride[k])
            rem = q
    var o = Int(off)
    comptime for w in range(words):
        r[unsafe_offset=words * idx + w] = _conj_word[wtype, words, conjugate](w, t[unsafe_offset=words * o + w])


# tile size of the tiled transpose kernel, and number of thread rows per block (each thread handles tile / rows entries)
comptime _transpose_tile = 32
comptime _transpose_block_rows = 8
# minimum length of both tiled axes for using the tiled kernel
comptime _transpose_tile_min_dim = 16


def _transpose_tiled_kernel[wtype: DType, words: Int, conjugate: Bool](
    r: MutPointer[Scalar[wtype], MutAnyOrigin],
    t: ImmPointer[Scalar[wtype], ImmutAnyOrigin],
    dim_a: Int64,
    dim_b: Int64,
    in_stride_a: Int64,
    out_stride_b: Int64,
    batch_dims: _Dims,
    batch_in_strides: _Dims,
    batch_out_strides: _Dims,
    nbatch_axes: Int64,
    tiles_a: Int64,
    tiles_b: Int64,
):
    """
    Tiled transpose kernel: input entry (batch, a, b) at offset batch_in + a * in_stride_a + b
    is copied to output offset batch_out + b * out_stride_b + a, using a tile in shared memory.
    Thread blocks have dimensions (_transpose_tile, _transpose_block_rows), one block per tile.
    """
    # padded tile (one additional column) to avoid shared memory bank conflicts
    comptime ld = _transpose_tile + 1
    var tile = unsafe_stack_allocation[_transpose_tile * ld * words, Scalar[wtype], address_space=.SHARED]()

    # decompose the block index into batch index and tile indices
    var blk = block_idx.x
    var tb = blk % Int(tiles_b)
    var rest = blk // Int(tiles_b)
    var ta = rest % Int(tiles_a)
    var batch = rest // Int(tiles_a)
    # offsets of the batch in the input and output tensors
    var batch_in = 0
    var batch_out = 0
    comptime for k in reversed(range(_max_degree)):
        if k < Int(nbatch_axes):
            var d = Int(batch_dims[k])
            var q = batch // d
            var ik = batch - q * d
            batch = q
            batch_in  += ik * Int(batch_in_strides[k])
            batch_out += ik * Int(batch_out_strides[k])

    var tx = thread_idx.x
    var ty = thread_idx.y
    # load tile along 'b' (contiguous in the input)
    comptime for j in range(0, _transpose_tile, _transpose_block_rows):
        var a = ta * _transpose_tile + ty + j
        var b = tb * _transpose_tile + tx
        if a < Int(dim_a) and b < Int(dim_b):
            var src = batch_in + a * Int(in_stride_a) + b
            comptime for w in range(words):
                tile[unsafe_offset=((ty + j) * ld + tx) * words + w] = t[unsafe_offset=words * src + w]
    # all threads must reach the barrier
    barrier()
    # store tile along 'a' (contiguous in the output)
    comptime for j in range(0, _transpose_tile, _transpose_block_rows):
        var b = tb * _transpose_tile + ty + j
        var a = ta * _transpose_tile + tx
        if a < Int(dim_a) and b < Int(dim_b):
            var dst = batch_out + b * Int(out_stride_b) + a
            comptime for w in range(words):
                r[unsafe_offset=words * dst + w] = _conj_word[wtype, words, conjugate](w, tile[unsafe_offset=(tx * ld + ty + j) * words + w])


def _transpose_impl[wtype: DType, words: Int, conjugate: Bool](
    ctx: Handle, ndim: c_int, perm_ptr: Handle, tdim_ptr: Handle, t_t: Handle, r_t: Handle,
) raises -> c_int:
    """
    Generalized transpose of the tensor 't' of degree 'ndim' with dimensions 'tdim_ptr' according to 'perm_ptr',
    with entries consisting of 'words' words of type 'wtype'; if 'conjugate' is True, complex entries are conjugated.
    """
    if ndim < 0 or ndim > _max_transpose_ndim:
        raise Error("tensor degree must be between 0 and ", _max_transpose_ndim, ", received ", ndim)
    var d = Int(ndim)
    # read dimensions and permutation from host memory
    var dim = List[Int]()
    var perm = List[Int]()
    if d > 0:
        if not tdim_ptr:
            raise Error("invalid 'dim' (NULL pointer)")
        if not perm_ptr:
            raise Error("invalid 'perm' (NULL pointer)")
        var pd = tdim_ptr.value().unsafe_bitcast[Int64]()
        var pp = perm_ptr.value().unsafe_bitcast[Int32]()
        for i in range(d):
            var di = Int(pd[unsafe_offset=i])
            if di <= 0:
                raise Error("dimensions must be positive, received ", di)
            dim.append(di)
            perm.append(Int(pp[unsafe_offset=i]))
    return _transpose_lists[wtype, words, conjugate](ctx, dim, perm, t_t, r_t)


def _transpose_lists[wtype: DType, words: Int, conjugate: Bool](
    ctx: Handle, dim: List[Int], perm: List[Int], t_t: Handle, r_t: Handle,
) raises -> c_int:
    """
    Generalized transpose of the tensor 't' with dimensions 'dim' according to 'perm' (host lists of the same length),
    with entries consisting of 'words' words of type 'wtype'; if 'conjugate' is True, complex entries are conjugated.
    """
    ref context = _context(ctx)
    var d = len(dim)
    if len(perm) != d:
        raise Error("'dim' and 'perm' must have the same length")
    for i in range(d):
        if dim[i] <= 0:
            raise Error("dimensions must be positive, received ", dim[i])
    # verify that 'perm' is a valid permutation
    var seen = List[Bool](length=d, fill=False)
    for i in range(d):
        if perm[i] < 0 or perm[i] >= d or seen[perm[i]]:
            raise Error("'perm' is not a valid permutation")
        seen[perm[i]] = True
    var nelem = 1
    for i in range(d):
        nelem *= dim[i]

    # simplify: remove axes of dimension 1
    var new_index = List[Int](length=d, fill=-1)
    var sdim = List[Int]()
    for a in range(d):
        if dim[a] != 1:
            new_index[a] = len(sdim)
            sdim.append(dim[a])
    var sperm = List[Int]()
    for i in range(d):
        if dim[perm[i]] != 1:
            sperm.append(new_index[perm[i]])
    # simplify: fuse input axes which are consecutive and in order in the output;
    # each group (in output order) consists of the input axes group_start[g], ..., group_start[g] + group_len[g] - 1
    var group_start = List[Int]()
    var group_len = List[Int]()
    var i = 0
    while i < len(sperm):
        var l = 1
        while i + l < len(sperm) and sperm[i + l] == sperm[i] + l:
            l += 1
        group_start.append(sperm[i])
        group_len.append(l)
        i += l
    var m = len(group_start)

    comptime elem_bytes = words * size_of[Scalar[wtype]]()
    if m <= 1:
        comptime if not conjugate:
            # effective degree 0 or 1: plain copy
            var t_bytes = _borrow_buffer[DType.uint8](context, t_t, nelem * elem_bytes)
            var r_bytes = _borrow_buffer[DType.uint8](context, r_t, nelem * elem_bytes)
            context.enqueue_copy(r_bytes, t_bytes)
        else:
            # effective degree 0 or 1 with conjugation: kernel with a single axis of unit stride
            var t_buf = _borrow_buffer[wtype](context, t_t, words * nelem)
            var r_buf = _borrow_buffer[wtype](context, r_t, words * nelem)
            var rdim1 = _Dims(1)
            var tstride1 = _Dims(0)
            rdim1[0] = Int64(nelem)
            tstride1[0] = 1
            if nelem <= Int(Int32.MAX):
                context.enqueue_function[_transpose_kernel[wtype, words, DType.int32, conjugate]](
                    r_buf, t_buf, rdim1, tstride1, Int64(1), Int64(nelem), grid_dim=_num_blocks(nelem), block_dim=_block_dim,
                )
            else:
                context.enqueue_function[_transpose_kernel[wtype, words, DType.int64, conjugate]](
                    r_buf, t_buf, rdim1, tstride1, Int64(1), Int64(nelem), grid_dim=_num_blocks(nelem), block_dim=_block_dim,
                )
        return 0
    if m > _max_degree:
        raise Error("effective tensor degree after simplification (", m, ") exceeds the maximum of ", _max_degree)

    # fused dimensions and row-major strides of the input, in input axis order
    # (the groups sorted by their starting input axis)
    var input_stride = List[Int](length=len(sdim), fill=0)
    var stride = 1
    for a in reversed(range(len(sdim))):
        input_stride[a] = stride
        stride *= sdim[a]
    # output axis k corresponds to group k: fused dimension and input stride of its last (fastest varying) axis
    var rdim = _Dims(1)
    var tstride = _Dims(0)
    for k in range(m):
        var gdim = 1
        for j in range(group_len[k]):
            gdim *= sdim[group_start[k] + j]
        rdim[k] = Int64(gdim)
        tstride[k] = Int64(input_stride[group_start[k] + group_len[k] - 1])

    var t_buf = _borrow_buffer[wtype](context, t_t, words * nelem)
    var r_buf = _borrow_buffer[wtype](context, r_t, words * nelem)

    # output position 'p' of the fastest varying input axis (the group containing the last input axis)
    var p = 0
    for k in range(m):
        if group_start[k] + group_len[k] == len(sdim):
            p = k
    # tiled kernel if the fastest varying input axis is not the fastest varying output axis,
    # and if both tiled axes are sufficiently long
    var dim_a = Int(rdim[m - 1])
    var dim_b = Int(rdim[p])
    if p != m - 1 and dim_a >= _transpose_tile_min_dim and dim_b >= _transpose_tile_min_dim:
        # row-major output strides
        var out_stride = List[Int](length=m, fill=1)
        for k in reversed(range(m - 1)):
            out_stride[k] = out_stride[k + 1] * Int(rdim[k + 1])
        # remaining axes form the batch
        var batch_dims = _Dims(1)
        var batch_in_strides = _Dims(0)
        var batch_out_strides = _Dims(0)
        var nbatch_axes = 0
        var nbatch = 1
        for k in range(m - 1):
            if k != p:
                batch_dims[nbatch_axes] = rdim[k]
                batch_in_strides[nbatch_axes] = tstride[k]
                batch_out_strides[nbatch_axes] = Int64(out_stride[k])
                nbatch_axes += 1
                nbatch *= Int(rdim[k])
        var tiles_a = (dim_a + _transpose_tile - 1) // _transpose_tile
        var tiles_b = (dim_b + _transpose_tile - 1) // _transpose_tile
        var num_blocks = nbatch * tiles_a * tiles_b
        if num_blocks <= Int(Int32.MAX):
            context.enqueue_function[_transpose_tiled_kernel[wtype, words, conjugate]](
                r_buf, t_buf, Int64(dim_a), Int64(dim_b), tstride[m - 1], Int64(out_stride[p]),
                batch_dims, batch_in_strides, batch_out_strides, Int64(nbatch_axes), Int64(tiles_a), Int64(tiles_b),
                grid_dim=num_blocks, block_dim=(_transpose_tile, _transpose_block_rows),
            )
            return 0

    # use 32-bit index arithmetic if possible (all offsets are bounded by 'nelem')
    if nelem <= Int(Int32.MAX):
        context.enqueue_function[_transpose_kernel[wtype, words, DType.int32, conjugate]](
            r_buf, t_buf, rdim, tstride, Int64(m), Int64(nelem), grid_dim=_num_blocks(nelem), block_dim=_block_dim,
        )
    else:
        context.enqueue_function[_transpose_kernel[wtype, words, DType.int64, conjugate]](
            r_buf, t_buf, rdim, tstride, Int64(m), Int64(nelem), grid_dim=_num_blocks(nelem), block_dim=_block_dim,
        )
    return 0


@export("mojo_gpu_transpose")
def transpose(ctx: Handle, dtype: c_int, ndim: c_int, perm: Handle, tdim: Handle, t: Handle, r: Handle) abi("C") -> c_int:
    """
    Generalized transpose of the tensor 't' of degree 'ndim' with dimensions 'tdim': the i-th axis of the output tensor 'r'
    is the perm[i]-th axis of 't'. Entries are copied as words according to the size of the numeric data type 'dtype'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _transpose_impl[DType.uint32, 1, False](ctx, ndim, perm, tdim, t, r)
        if dtype == CT_DOUBLE_REAL or dtype == CT_SINGLE_COMPLEX:
            return _transpose_impl[DType.uint64, 1, False](ctx, ndim, perm, tdim, t, r)
        if dtype == CT_DOUBLE_COMPLEX:
            return _transpose_impl[DType.uint64, 2, False](ctx, ndim, perm, tdim, t, r)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU transpose failed:", e)
        return -1


@export("mojo_gpu_conjugate_transpose")
def conjugate_transpose(ctx: Handle, dtype: c_int, ndim: c_int, perm: Handle, tdim: Handle, t: Handle, r: Handle) abi("C") -> c_int:
    """
    Generalized conjugate transpose of the tensor 't' (as 'mojo_gpu_transpose', with complex entries additionally conjugated
    in the same pass; equivalent to the plain transpose for real data types).
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _transpose_impl[DType.uint32, 1, False](ctx, ndim, perm, tdim, t, r)
        if dtype == CT_DOUBLE_REAL:
            return _transpose_impl[DType.uint64, 1, False](ctx, ndim, perm, tdim, t, r)
        if dtype == CT_SINGLE_COMPLEX:
            return _transpose_impl[DType.uint64, 1, True](ctx, ndim, perm, tdim, t, r)
        if dtype == CT_DOUBLE_COMPLEX:
            return _transpose_impl[DType.uint64, 2, True](ctx, ndim, perm, tdim, t, r)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU conjugate transpose failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# slice
#
# Selection of the indices 'ind' along one axis: with the tensor 't' interpreted as row-major array of dimensions
# ld x n x td and 'r' as ld x nind x td, r[j, k, c] = t[j, ind[k], c]. The indices are validated on the host and copied
# to a temporary GPU buffer. The plain slice kernel uses one thread per output word (entries are copied as words according
# to the size of the numeric data type, as for the transpose), such that consecutive threads write consecutive words.
# The inverse operation (scatter) writes the entries of 't' (ld x nind x td) into the selected indices of 'r' (ld x n x td),
# r[j, ind[k], c] = t[j, k, c], leaving all other entries of 'r' unchanged; the indices must be pairwise different.
# The variant with scaling additionally multiplies the entries by s[k] (r[j, k, c] = s[k] t[j, ind[k], c]),
# using one thread per output entry; 's' is either of the same numeric data type as 't' or real for complex 't'.
#

@always_inline
def _slice_source_offset[itype: DType](
    idx: Int, ind: ImmPointer[Int64, ImmutAnyOrigin], n: Int64, nind: Int64, td: Int64,
) -> Tuple[Int, Int]:
    """
    Decompose the output index 'idx' into (j, k, c) for an output tensor of dimensions ld x nind x td,
    and return the index k and the corresponding input offset (j * n + ind[k]) * td + c.
    """
    var tdi  = Scalar[itype](td)
    var nindi = Scalar[itype](nind)
    var q = Scalar[itype](idx) // tdi
    var c = Scalar[itype](idx) - q * tdi
    var j = q // nindi
    var k = q - j * nindi
    var src = (j * Scalar[itype](n) + Scalar[itype](ind[unsafe_offset=Int(k)])) * tdi + c
    return (Int(k), Int(src))


def _slice_kernel[wtype: DType, itype: DType, scatter: Bool](
    r: MutPointer[Scalar[wtype], MutAnyOrigin],
    t: ImmPointer[Scalar[wtype], ImmutAnyOrigin],
    ind: ImmPointer[Int64, ImmutAnyOrigin],
    n: Int64,
    nind: Int64,
    tdw: Int64,
    size: Int64,
):
    """
    Slice kernel, one thread per word of the sliced tensor (of dimensions ld x nind x td): 'tdw' is the number of words
    per trailing block (trailing dimension times words per entry), and 'size' the number of words of the sliced tensor.
    Selects the entries r[j, k, c] = t[j, ind[k], c] (gather), or writes them as r[j, ind[k], c] = t[j, k, c] if 'scatter' is True.
    """
    var idx = global_idx.x
    # kernel arguments must have fixed-width types
    if idx >= Int(size):
        return
    var ks = _slice_source_offset[itype](idx, ind, n, nind, tdw)
    comptime if scatter:
        r[unsafe_offset=ks[1]] = t[unsafe_offset=idx]
    else:
        r[unsafe_offset=idx] = t[unsafe_offset=ks[1]]


def _slice_scale_kernel[dtype: DType, itype: DType, t_complex: Bool, s_complex: Bool](
    r: MutPointer[Scalar[dtype], MutAnyOrigin],
    t: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    s: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    ind: ImmPointer[Int64, ImmutAnyOrigin],
    n: Int64,
    nind: Int64,
    td: Int64,
    size: Int64,
):
    """
    Slice kernel with scaling, one thread per output entry: r[j, k, c] = s[k] t[j, ind[k], c], with 'size' the number
    of output entries. 'dtype' is the real component type; complex entries are stored as interleaved pairs.
    """
    var idx = global_idx.x
    if idx >= Int(size):
        return
    var ks = _slice_source_offset[itype](idx, ind, n, nind, td)
    var k = ks[0]
    var o = ks[1]
    comptime if not t_complex:
        r[unsafe_offset=idx] = s[unsafe_offset=k] * t[unsafe_offset=o]
    else:
        var t_re = t[unsafe_offset=2 * o]
        var t_im = t[unsafe_offset=2 * o + 1]
        comptime if s_complex:
            # same operation order as C99 complex multiplication
            var s_re = s[unsafe_offset=2 * k]
            var s_im = s[unsafe_offset=2 * k + 1]
            r[unsafe_offset=2 * idx]     = s_re * t_re - s_im * t_im
            r[unsafe_offset=2 * idx + 1] = s_re * t_im + s_im * t_re
        else:
            var sk = s[unsafe_offset=k]
            r[unsafe_offset=2 * idx]     = sk * t_re
            r[unsafe_offset=2 * idx + 1] = sk * t_im


def _slice_indices_buffer(context: DeviceContext, n: Int64, nind: Int64, ind_ptr: Handle) raises -> DeviceBuffer[DType.int64]:
    """
    Validate the slice indices 'ind_ptr' (host array of length 'nind', entries in [0, n)) and copy them to a temporary
    GPU buffer (released in stream order after the kernels using it); for pageable host memory, the copy returns once
    the data has been staged, such that the caller may modify or free the indices afterwards.
    """
    if not ind_ptr:
        raise Error("invalid 'ind' (NULL pointer)")
    var pi = ind_ptr.value().unsafe_bitcast[Int64]()
    for k in range(Int(nind)):
        var ik = pi[unsafe_offset=k]
        if ik < 0 or ik >= n:
            raise Error("slice index ", ik, " out of range [0, ", n, ")")
    var ind_buf = context.enqueue_create_buffer[DType.int64](Int(nind))
    context.enqueue_copy(ind_buf, pi)
    return ind_buf^


def _slice_impl[wtype: DType, words: Int, scatter: Bool](
    ctx: Handle, ld: Int64, n: Int64, td: Int64, nind: Int64, ind_ptr: Handle, t_t: Handle, r_t: Handle,
) raises -> c_int:
    """
    Select the indices 'ind_ptr' (host array of length 'nind') along the middle axis of the tensor 't' of dimensions
    ld x n x td, with entries consisting of 'words' words of type 'wtype', and store the result in 'r' (ld x nind x td);
    or, if 'scatter' is True, write the entries of 't' (ld x nind x td) into the selected indices of 'r' (ld x n x td).
    """
    ref context = _context(ctx)
    if ld <= 0 or n <= 0 or td <= 0 or nind <= 0:
        raise Error("dimensions and number of indices must be positive")
    comptime if scatter:
        # pairwise different indices required (otherwise, several threads would write to the same entries)
        if not ind_ptr:
            raise Error("invalid 'ind' (NULL pointer)")
        var pi = ind_ptr.value().unsafe_bitcast[Int64]()
        var seen = List[Bool](length=Int(n), fill=False)
        for k in range(Int(nind)):
            var ik = Int(pi[unsafe_offset=k])
            if ik >= 0 and ik < Int(n):
                if seen[ik]:
                    raise Error("scatter indices must be pairwise different, index ", ik, " appears more than once")
                seen[ik] = True
    var ind_buf = _slice_indices_buffer(context, n, nind, ind_ptr)
    var tdw = Int(td) * words
    # sizes of the full tensor (ld x n x td) and of the sliced tensor (ld x nind x td), in words
    var full_size = Int(ld) * Int(n) * tdw
    var sliced_size = Int(ld) * Int(nind) * tdw
    var t_buf = _borrow_buffer[wtype](context, t_t, sliced_size if scatter else full_size)
    var r_buf = _borrow_buffer[wtype](context, r_t, full_size if scatter else sliced_size)
    # use 32-bit index arithmetic if possible (all offsets are bounded by the sizes of both tensors)
    if full_size <= Int(Int32.MAX) and sliced_size <= Int(Int32.MAX):
        context.enqueue_function[_slice_kernel[wtype, DType.int32, scatter]](
            r_buf, t_buf, ind_buf, n, nind, Int64(tdw), Int64(sliced_size), grid_dim=_num_blocks(sliced_size), block_dim=_block_dim,
        )
    else:
        context.enqueue_function[_slice_kernel[wtype, DType.int64, scatter]](
            r_buf, t_buf, ind_buf, n, nind, Int64(tdw), Int64(sliced_size), grid_dim=_num_blocks(sliced_size), block_dim=_block_dim,
        )
    return 0


def _slice_scale_impl[dtype: DType, t_complex: Bool, s_complex: Bool](
    ctx: Handle, ld: Int64, n: Int64, td: Int64, nind: Int64, ind_ptr: Handle, s_t: Handle, t_t: Handle, r_t: Handle,
) raises -> c_int:
    """
    Select the indices 'ind_ptr' (host array of length 'nind') along the middle axis of the tensor 't' of dimensions
    ld x n x td, multiply by the vector 's' of length 'nind' along this axis, and store the result in 'r' (ld x nind x td).
    """
    ref context = _context(ctx)
    if ld <= 0 or n <= 0 or td <= 0 or nind <= 0:
        raise Error("dimensions and number of indices must be positive")
    var ind_buf = _slice_indices_buffer(context, n, nind, ind_ptr)
    comptime tf = 2 if t_complex else 1
    comptime sf = 2 if s_complex else 1
    var tsize = Int(ld) * Int(n) * Int(td)
    var rsize = Int(ld) * Int(nind) * Int(td)
    var t_buf = _borrow_buffer[dtype](context, t_t, tf * tsize)
    var s_buf = _borrow_buffer[dtype](context, s_t, sf * Int(nind))
    var r_buf = _borrow_buffer[dtype](context, r_t, tf * rsize)
    # use 32-bit index arithmetic if possible (all entry offsets are bounded by the input and output sizes)
    if tsize <= Int(Int32.MAX) and rsize <= Int(Int32.MAX):
        context.enqueue_function[_slice_scale_kernel[dtype, DType.int32, t_complex, s_complex]](
            r_buf, t_buf, s_buf, ind_buf, n, nind, td, Int64(rsize), grid_dim=_num_blocks(rsize), block_dim=_block_dim,
        )
    else:
        context.enqueue_function[_slice_scale_kernel[dtype, DType.int64, t_complex, s_complex]](
            r_buf, t_buf, s_buf, ind_buf, n, nind, td, Int64(rsize), grid_dim=_num_blocks(rsize), block_dim=_block_dim,
        )
    return 0


@export("mojo_gpu_slice")
def tensor_slice(ctx: Handle, dtype: c_int, ld: Int64, n: Int64, td: Int64, nind: Int64, ind: Handle, t: Handle, r: Handle) abi("C") -> c_int:
    """
    Select the indices 'ind' along the middle axis of the tensor 't' of dimensions ld x n x td: r[j, k, c] = t[j, ind[k], c].
    Entries are copied as words according to the size of the numeric data type 'dtype'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _slice_impl[DType.uint32, 1, False](ctx, ld, n, td, nind, ind, t, r)
        if dtype == CT_DOUBLE_REAL or dtype == CT_SINGLE_COMPLEX:
            return _slice_impl[DType.uint64, 1, False](ctx, ld, n, td, nind, ind, t, r)
        if dtype == CT_DOUBLE_COMPLEX:
            return _slice_impl[DType.uint64, 2, False](ctx, ld, n, td, nind, ind, t, r)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU slice failed:", e)
        return -1


@export("mojo_gpu_slice_scatter")
def tensor_slice_scatter(ctx: Handle, dtype: c_int, ld: Int64, n: Int64, td: Int64, nind: Int64, ind: Handle, t: Handle, r: Handle) abi("C") -> c_int:
    """
    Write the entries of the tensor 't' of dimensions ld x nind x td into the indices 'ind' (pairwise different) along the
    middle axis of the tensor 'r' of dimensions ld x n x td: r[j, ind[k], c] = t[j, k, c] (inverse of 'mojo_gpu_slice').
    Entries are copied as words according to the size of the numeric data type 'dtype'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _slice_impl[DType.uint32, 1, True](ctx, ld, n, td, nind, ind, t, r)
        if dtype == CT_DOUBLE_REAL or dtype == CT_SINGLE_COMPLEX:
            return _slice_impl[DType.uint64, 1, True](ctx, ld, n, td, nind, ind, t, r)
        if dtype == CT_DOUBLE_COMPLEX:
            return _slice_impl[DType.uint64, 2, True](ctx, ld, n, td, nind, ind, t, r)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU slice scatter failed:", e)
        return -1


@export("mojo_gpu_slice_scale")
def tensor_slice_scale(ctx: Handle, dtype: c_int, sdtype: c_int, ld: Int64, n: Int64, td: Int64, nind: Int64, ind: Handle, s: Handle, t: Handle, r: Handle) abi("C") -> c_int:
    """
    Select the indices 'ind' along the middle axis of the tensor 't' of dimensions ld x n x td and multiply by the vector 's'
    along this axis: r[j, k, c] = s[k] t[j, ind[k], c]. 'dtype' is the numeric data type of 't' and 'r', and 'sdtype' that of 's'
    (either 'dtype' or the corresponding real type).
    """
    try:
        if dtype == CT_SINGLE_REAL and sdtype == CT_SINGLE_REAL:
            return _slice_scale_impl[DType.float32, False, False](ctx, ld, n, td, nind, ind, s, t, r)
        if dtype == CT_DOUBLE_REAL and sdtype == CT_DOUBLE_REAL:
            return _slice_scale_impl[DType.float64, False, False](ctx, ld, n, td, nind, ind, s, t, r)
        if dtype == CT_SINGLE_COMPLEX and sdtype == CT_SINGLE_COMPLEX:
            return _slice_scale_impl[DType.float32, True, True](ctx, ld, n, td, nind, ind, s, t, r)
        if dtype == CT_SINGLE_COMPLEX and sdtype == CT_SINGLE_REAL:
            return _slice_scale_impl[DType.float32, True, False](ctx, ld, n, td, nind, ind, s, t, r)
        if dtype == CT_DOUBLE_COMPLEX and sdtype == CT_DOUBLE_COMPLEX:
            return _slice_scale_impl[DType.float64, True, True](ctx, ld, n, td, nind, ind, s, t, r)
        if dtype == CT_DOUBLE_COMPLEX and sdtype == CT_DOUBLE_REAL:
            return _slice_scale_impl[DType.float64, True, False](ctx, ld, n, td, nind, ind, s, t, r)
        raise Error("unsupported combination of numeric data types ", dtype, " (tensor) and ", sdtype, " (scaling vector)")
    except e:
        print("GPU slice with scaling failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# batched slicing
#
# A batch of independent slicing operations (as for 'mojo_gpu_slice', 'mojo_gpu_slice_scatter' and 'mojo_gpu_slice_scale')
# within two common arrays t and r, computed by a single kernel launch, e.g., for slicing all dense blocks of a block-sparse tensor.
# Each item q describes a source and a destination at element offsets within t and r, interpreted as row-major arrays of
# dimensions ld x n x td (the full tensor) and ld x nind x td (the sliced tensor), and selects the indices ind[0], ..., ind[nind - 1]
# along the middle axis, given as a contiguous range of a common index array (or the identity map ind[k] = k for a negative start).
# The scaling variant additionally multiplies by the entries of a common vector s, selected by a second index range per item.
# The metadata (item descriptions, index arrays and the list of chunks of 'chunk_size' output entries) is validated on the host
# and copied to the GPU as a single array; each thread block processes one chunk of one item, with one thread per entry.
#

# number of entries of an item processed by one thread block
comptime _slice_batched_chunk = _block_dim
# number of metadata entries per item: offset in t, offset in r, ld, n, td, nind, start of indices (or -1), start of scaling indices (or -1)
comptime _slice_batched_item_width = 8


@always_inline
def _slice_batched_item_entry(meta: ImmPointer[Int64, ImmutAnyOrigin], q: Int, i: Int) -> Int:
    """
    Entry 'i' of the description of item 'q' within the metadata array.
    """
    return Int(meta[unsafe_offset=_slice_batched_item_width * q + i])


def _slice_batched_kernel[wtype: DType, words: Int, scatter: Bool](
    r: MutPointer[Scalar[wtype], MutAnyOrigin],
    t: ImmPointer[Scalar[wtype], ImmutAnyOrigin],
    meta: ImmPointer[Int64, ImmutAnyOrigin],
    ind_start: Int64,
    chunks_start: Int64,
):
    """
    Batched slicing kernel (entries copied as 'words' words of type 'wtype'): selects r[j, k, c] = t[j, ind[k], c] (gather),
    or writes r[j, ind[k], c] = t[j, k, c] if 'scatter' is True, for the item and chunk of output entries assigned to the thread block.
    """
    var chunk = block_idx.x
    var cs = Int(chunks_start)
    var q = Int(meta[unsafe_offset=cs + 2 * chunk])
    var e = Int(meta[unsafe_offset=cs + 2 * chunk + 1]) + thread_idx.x
    var t_off = _slice_batched_item_entry(meta, q, 0)
    var r_off = _slice_batched_item_entry(meta, q, 1)
    var ld    = _slice_batched_item_entry(meta, q, 2)
    var n     = _slice_batched_item_entry(meta, q, 3)
    var td    = _slice_batched_item_entry(meta, q, 4)
    var nind  = _slice_batched_item_entry(meta, q, 5)
    var istart = _slice_batched_item_entry(meta, q, 6)
    if e >= ld * nind * td:
        return
    # decompose the entry index of the sliced tensor into (j, k, c)
    var c = e % td
    var rest = e // td
    var k = rest % nind
    var j = rest // nind
    var ik = k if istart < 0 else Int(meta[unsafe_offset=Int(ind_start) + istart + k])
    var o = (j * n + ik) * td + c
    comptime for w in range(words):
        comptime if scatter:
            r[unsafe_offset=words * (r_off + o) + w] = t[unsafe_offset=words * (t_off + e) + w]
        else:
            r[unsafe_offset=words * (r_off + e) + w] = t[unsafe_offset=words * (t_off + o) + w]


def _slice_scale_batched_kernel[dtype: DType, t_complex: Bool, s_complex: Bool](
    r: MutPointer[Scalar[dtype], MutAnyOrigin],
    t: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    s: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    meta: ImmPointer[Int64, ImmutAnyOrigin],
    ind_start: Int64,
    chunks_start: Int64,
):
    """
    Batched slicing kernel with scaling: r[j, k, c] = s[sind[k]] t[j, ind[k], c] for the item and chunk of output entries
    assigned to the thread block. 'dtype' is the real component type; complex entries are stored as interleaved pairs.
    """
    var chunk = block_idx.x
    var cs = Int(chunks_start)
    var q = Int(meta[unsafe_offset=cs + 2 * chunk])
    var e = Int(meta[unsafe_offset=cs + 2 * chunk + 1]) + thread_idx.x
    var t_off = _slice_batched_item_entry(meta, q, 0)
    var r_off = _slice_batched_item_entry(meta, q, 1)
    var ld    = _slice_batched_item_entry(meta, q, 2)
    var n     = _slice_batched_item_entry(meta, q, 3)
    var td    = _slice_batched_item_entry(meta, q, 4)
    var nind  = _slice_batched_item_entry(meta, q, 5)
    var istart = _slice_batched_item_entry(meta, q, 6)
    var sstart = _slice_batched_item_entry(meta, q, 7)
    if e >= ld * nind * td:
        return
    var c = e % td
    var rest = e // td
    var k = rest % nind
    var j = rest // nind
    var ia = Int(ind_start)
    var ik = k if istart < 0 else Int(meta[unsafe_offset=ia + istart + k])
    var sk = Int(meta[unsafe_offset=ia + sstart + k])
    var o = t_off + (j * n + ik) * td + c
    var d = r_off + e
    comptime if not t_complex:
        r[unsafe_offset=d] = s[unsafe_offset=sk] * t[unsafe_offset=o]
    else:
        var t_re = t[unsafe_offset=2 * o]
        var t_im = t[unsafe_offset=2 * o + 1]
        comptime if s_complex:
            # same operation order as C99 complex multiplication
            var s_re = s[unsafe_offset=2 * sk]
            var s_im = s[unsafe_offset=2 * sk + 1]
            r[unsafe_offset=2 * d]     = s_re * t_re - s_im * t_im
            r[unsafe_offset=2 * d + 1] = s_re * t_im + s_im * t_re
        else:
            var sv = s[unsafe_offset=sk]
            r[unsafe_offset=2 * d]     = sv * t_re
            r[unsafe_offset=2 * d + 1] = sv * t_im


struct _SliceBatchedMeta(Movable):
    """
    Validated metadata of a batched slicing operation, as copied to the GPU, together with the required extents (in entries)
    of the source and destination arrays.
    """
    var meta: List[Int64]
    var ind_start: Int
    var chunks_start: Int
    var num_chunks: Int
    var t_size: Int
    var r_size: Int

    def __init__(out self):
        self.meta = List[Int64]()
        self.ind_start = 0
        self.chunks_start = 0
        self.num_chunks = 0
        self.t_size = 0
        self.r_size = 0


def _slice_batched_meta(
    num_items: Int64, item_info: Handle, width: Int, num_ind: Int64, ind: Handle, scatter: Bool, ns: Int64,
) raises -> _SliceBatchedMeta:
    """
    Validate the item descriptions 'item_info' (host array of 'width' entries per item, 7 without and 8 with scaling indices)
    and the index array 'ind' (host array of length 'num_ind'), and assemble the metadata array. For the scaling variant ('width' = 8),
    the scaling indices must be within [0, ns).
    """
    if num_items < 0 or num_ind < 0:
        raise Error("number of items and of indices must be non-negative")
    if num_items > 0 and not item_info:
        raise Error("invalid 'item_info' (NULL pointer)")
    if num_ind > 0 and not ind:
        raise Error("invalid 'ind' (NULL pointer)")
    var res = _SliceBatchedMeta()
    if num_items == 0:
        return res^
    var pi = item_info.value().unsafe_bitcast[Int64]()
    # item descriptions (padded to the uniform width), followed by the indices and the chunk list
    for q in range(Int(num_items)):
        for i in range(_slice_batched_item_width):
            res.meta.append(pi[unsafe_offset=width * q + i] if i < width else Int64(-1))
    res.ind_start = len(res.meta)
    if num_ind > 0:
        var pind = ind.value().unsafe_bitcast[Int64]()
        for i in range(Int(num_ind)):
            res.meta.append(pind[unsafe_offset=i])
    res.chunks_start = len(res.meta)
    for q in range(Int(num_items)):
        var t_off = Int(res.meta[_slice_batched_item_width * q])
        var r_off = Int(res.meta[_slice_batched_item_width * q + 1])
        var ld    = Int(res.meta[_slice_batched_item_width * q + 2])
        var n     = Int(res.meta[_slice_batched_item_width * q + 3])
        var td    = Int(res.meta[_slice_batched_item_width * q + 4])
        var nind  = Int(res.meta[_slice_batched_item_width * q + 5])
        var istart = Int(res.meta[_slice_batched_item_width * q + 6])
        var sstart = Int(res.meta[_slice_batched_item_width * q + 7])
        if t_off < 0 or r_off < 0 or ld <= 0 or n <= 0 or td <= 0 or nind < 0:
            raise Error("invalid description of item ", q)
        if istart < 0:
            # identity map
            if nind > n:
                raise Error("identity index map of item ", q, " exceeds the dimension ", n)
        else:
            if istart + nind > Int(num_ind):
                raise Error("index range of item ", q, " exceeds the index array")
            for k in range(nind):
                var ik = Int(res.meta[res.ind_start + istart + k])
                if ik < 0 or ik >= n:
                    raise Error("index ", ik, " of item ", q, " out of range [0, ", n, ")")
        if width == _slice_batched_item_width:
            if sstart < 0 or sstart + nind > Int(num_ind):
                raise Error("scaling index range of item ", q, " exceeds the index array")
            for k in range(nind):
                var sk = Int(res.meta[res.ind_start + sstart + k])
                if sk < 0 or sk >= Int(ns):
                    raise Error("scaling index ", sk, " of item ", q, " out of range [0, ", ns, ")")
        var size_full = ld * n * td
        var size_sliced = ld * nind * td
        if scatter:
            res.t_size = max(res.t_size, t_off + size_sliced)
            res.r_size = max(res.r_size, r_off + size_full)
        else:
            res.t_size = max(res.t_size, t_off + size_full)
            res.r_size = max(res.r_size, r_off + size_sliced)
        var nchunks = (size_sliced + _slice_batched_chunk - 1) // _slice_batched_chunk
        for ic in range(nchunks):
            res.meta.append(Int64(q))
            res.meta.append(Int64(ic * _slice_batched_chunk))
        res.num_chunks += nchunks
    if res.num_chunks > Int(Int32.MAX):
        raise Error("number of chunks exceeds the maximum grid size")
    return res^


def _slice_batched_impl[wtype: DType, words: Int](
    ctx: Handle, scatter: Bool, num_items: Int64, item_info: Handle, num_ind: Int64, ind: Handle, t_t: Handle, r_t: Handle,
) raises -> c_int:
    """
    Batched slicing (gather or scatter), with entries copied as 'words' words of type 'wtype'.
    """
    ref context = _context(ctx)
    var m = _slice_batched_meta(num_items, item_info, _slice_batched_item_width - 1, num_ind, ind, scatter, 0)
    if m.num_chunks == 0:
        return 0
    var t_buf = _borrow_buffer[wtype](context, t_t, words * max(m.t_size, 1))
    var r_buf = _borrow_buffer[wtype](context, r_t, words * max(m.r_size, 1))
    # copy the metadata to a temporary GPU buffer (released in stream order after the kernel); for pageable host memory,
    # the copy returns once the data has been staged, such that the host list may be released afterwards
    var meta_buf = context.enqueue_create_buffer[DType.int64](len(m.meta))
    context.enqueue_copy(meta_buf, m.meta.unsafe_ptr())
    if scatter:
        context.enqueue_function[_slice_batched_kernel[wtype, words, True]](
            r_buf, t_buf, meta_buf, Int64(m.ind_start), Int64(m.chunks_start), grid_dim=m.num_chunks, block_dim=_slice_batched_chunk,
        )
    else:
        context.enqueue_function[_slice_batched_kernel[wtype, words, False]](
            r_buf, t_buf, meta_buf, Int64(m.ind_start), Int64(m.chunks_start), grid_dim=m.num_chunks, block_dim=_slice_batched_chunk,
        )
    return 0


def _slice_scale_batched_impl[dtype: DType, t_complex: Bool, s_complex: Bool](
    ctx: Handle, num_items: Int64, item_info: Handle, num_ind: Int64, ind: Handle, ns: Int64, s_t: Handle, t_t: Handle, r_t: Handle,
) raises -> c_int:
    """
    Batched slicing with scaling, for real component type 'dtype'.
    """
    ref context = _context(ctx)
    if ns < 0:
        raise Error("length of the scaling vector must be non-negative")
    var m = _slice_batched_meta(num_items, item_info, _slice_batched_item_width, num_ind, ind, False, ns)
    if m.num_chunks == 0:
        return 0
    comptime tf = 2 if t_complex else 1
    comptime sf = 2 if s_complex else 1
    var t_buf = _borrow_buffer[dtype](context, t_t, tf * max(m.t_size, 1))
    var r_buf = _borrow_buffer[dtype](context, r_t, tf * max(m.r_size, 1))
    var s_buf = _borrow_buffer[dtype](context, s_t, sf * max(Int(ns), 1))
    var meta_buf = context.enqueue_create_buffer[DType.int64](len(m.meta))
    context.enqueue_copy(meta_buf, m.meta.unsafe_ptr())
    context.enqueue_function[_slice_scale_batched_kernel[dtype, t_complex, s_complex]](
        r_buf, t_buf, s_buf, meta_buf, Int64(m.ind_start), Int64(m.chunks_start), grid_dim=m.num_chunks, block_dim=_slice_batched_chunk,
    )
    return 0


@export("mojo_gpu_slice_batched")
def tensor_slice_batched(
    ctx: Handle, dtype: c_int, scatter: c_int, num_items: Int64, item_info: Handle, num_ind: Int64, ind: Handle, t: Handle, r: Handle,
) abi("C") -> c_int:
    """
    Batch of slicing operations (gather, or scatter if 'scatter' is non-zero) within the arrays 't' and 'r', as a single kernel launch;
    see the section description above and 'gpu_linalg.h' for the layout of 'item_info'. Entries are copied as words according to
    the size of the numeric data type 'dtype'.
    """
    try:
        var sc = scatter != 0
        if dtype == CT_SINGLE_REAL:
            return _slice_batched_impl[DType.uint32, 1](ctx, sc, num_items, item_info, num_ind, ind, t, r)
        if dtype == CT_DOUBLE_REAL or dtype == CT_SINGLE_COMPLEX:
            return _slice_batched_impl[DType.uint64, 1](ctx, sc, num_items, item_info, num_ind, ind, t, r)
        if dtype == CT_DOUBLE_COMPLEX:
            return _slice_batched_impl[DType.uint64, 2](ctx, sc, num_items, item_info, num_ind, ind, t, r)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU batched slicing failed:", e)
        return -1


@export("mojo_gpu_slice_scale_batched")
def tensor_slice_scale_batched(
    ctx: Handle, dtype: c_int, sdtype: c_int, num_items: Int64, item_info: Handle, num_ind: Int64, ind: Handle,
    ns: Int64, s: Handle, t: Handle, r: Handle,
) abi("C") -> c_int:
    """
    Batch of slicing operations with scaling, r[j, k, c] = s[sind[k]] t[j, ind[k], c], within the arrays 't' and 'r', as a single kernel launch.
    'dtype' is the numeric data type of 't' and 'r', and 'sdtype' that of the vector 's' of length 'ns' (either 'dtype' or the corresponding real type).
    """
    try:
        if dtype == CT_SINGLE_REAL and sdtype == CT_SINGLE_REAL:
            return _slice_scale_batched_impl[DType.float32, False, False](ctx, num_items, item_info, num_ind, ind, ns, s, t, r)
        if dtype == CT_DOUBLE_REAL and sdtype == CT_DOUBLE_REAL:
            return _slice_scale_batched_impl[DType.float64, False, False](ctx, num_items, item_info, num_ind, ind, ns, s, t, r)
        if dtype == CT_SINGLE_COMPLEX and sdtype == CT_SINGLE_COMPLEX:
            return _slice_scale_batched_impl[DType.float32, True, True](ctx, num_items, item_info, num_ind, ind, ns, s, t, r)
        if dtype == CT_SINGLE_COMPLEX and sdtype == CT_SINGLE_REAL:
            return _slice_scale_batched_impl[DType.float32, True, False](ctx, num_items, item_info, num_ind, ind, ns, s, t, r)
        if dtype == CT_DOUBLE_COMPLEX and sdtype == CT_DOUBLE_COMPLEX:
            return _slice_scale_batched_impl[DType.float64, True, True](ctx, num_items, item_info, num_ind, ind, ns, s, t, r)
        if dtype == CT_DOUBLE_COMPLEX and sdtype == CT_DOUBLE_REAL:
            return _slice_scale_batched_impl[DType.float64, True, False](ctx, num_items, item_info, num_ind, ind, ns, s, t, r)
        raise Error("unsupported combination of numeric data types ", dtype, " (tensor) and ", sdtype, " (scaling vector)")
    except e:
        print("GPU batched slicing with scaling failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# block extraction
#
# Extraction of a sub-block of a tensor 't' of degree d by selecting the indices idx[k][0], ..., idx[k][bdim[k] - 1] along each
# axis k: b[i_0, ..., i_{d-1}] = t[idx[0][i_0], ..., idx[d-1][i_{d-1}]], where the indices can be duplicate and need not be
# sorted. The indices are validated on the host and converted into tables of input offsets idx[k][i] * tstride[k] (in units
# of entries), which are concatenated and copied to a temporary GPU buffer. Axes of 'b' with dimension 1 only contribute a
# constant offset and are removed. The kernel uses one thread per output entry (coalesced writes), decomposing the output
# index into the multi-index and summing the corresponding table entries.
# The inverse operation (scatter) writes the entries of a block 'b' into 't' at the selected indices,
# t[idx[0][i_0], ..., idx[d-1][i_{d-1}]] = b[i_0, ..., i_{d-1}], leaving all other entries of 't' unchanged; the indices
# along each axis must be pairwise different. It uses the same kernel with one thread per entry of 'b' (coalesced reads).
#

def _block_kernel[wtype: DType, words: Int, itype: DType, scatter: Bool](
    dst: MutPointer[Scalar[wtype], MutAnyOrigin],
    src: ImmPointer[Scalar[wtype], ImmutAnyOrigin],
    table: ImmPointer[Int64, ImmutAnyOrigin],
    bdim: _Dims,
    table_start: _Dims,
    base: Int64,
    ndim_dev: Int64,
    nelem: Int64,
):
    """
    Block extraction kernel, one thread per entry of the block 'b': 'bdim' are the (effective) dimensions of 'b',
    'table_start' the start positions of the offset tables of the axes within 'table', and 'base' the constant offset in 't'
    of the removed axes (all offsets in units of entries). Copies b[i] = t[offset(i)] with 'dst' = b and 'src' = t (gather),
    or t[offset(i)] = b[i] with 'dst' = t and 'src' = b if 'scatter' is True.
    """
    var idx = global_idx.x
    # kernel arguments must have fixed-width types
    if idx >= Int(nelem):
        return
    var ndim = Int(ndim_dev)
    var rem = Scalar[itype](idx)
    var off = base
    # traverse axes from last (fastest varying) to first; unrolled at compile time
    comptime for k in reversed(range(_max_degree)):
        # skip trailing padded axes (same branch for all threads)
        if k < ndim:
            var d = Scalar[itype](bdim[k])
            var q = rem // d
            off += table[unsafe_offset=Int(table_start[k]) + Int(rem - q * d)]
            rem = q
    var o = Int(off)
    comptime for w in range(words):
        comptime if scatter:
            dst[unsafe_offset=words * o + w] = src[unsafe_offset=words * idx + w]
        else:
            dst[unsafe_offset=words * idx + w] = src[unsafe_offset=words * o + w]


def _block_impl[wtype: DType, words: Int, scatter: Bool](
    ctx: Handle, ndim: c_int, tdim_ptr: Handle, bdim_ptr: Handle, idx_ptr: Handle, t_t: Handle, b_t: Handle,
) raises -> c_int:
    """
    Extract the sub-block with dimensions 'bdim_ptr' of the tensor 't' of degree 'ndim' with dimensions 'tdim_ptr', selecting the
    indices idx[k] (host array of 'ndim' pointers to host arrays of length bdim[k]) along each axis k; or, if 'scatter' is True,
    write the block 'b' into 't' at these indices (which must then be pairwise different along each axis).
    """
    ref context = _context(ctx)
    if ndim < 0:
        raise Error("tensor degree must be non-negative, received ", ndim)
    var d = Int(ndim)
    var tdim = _read_long_list(d, tdim_ptr, "tdim")
    var bdim = _read_long_list(d, bdim_ptr, "bdim")
    if d > 0 and not idx_ptr:
        raise Error("invalid 'idx' (NULL pointer)")
    # row-major strides of 't'
    var tstride = List[Int](length=d, fill=1)
    var tsize = 1
    for k in reversed(range(d)):
        if tdim[k] <= 0 or bdim[k] <= 0:
            raise Error("dimensions must be positive")
        tstride[k] = tsize
        tsize *= tdim[k]
    # offset tables of the effective axes (dimension > 1), and constant offset of the removed axes
    var table = List[Int64]()
    var eff_bdim = _Dims(1)
    var eff_start = _Dims(0)
    var m = 0
    var base = 0
    var nelem = 1
    for k in range(d):
        var pk = idx_ptr.value().unsafe_bitcast[Handle]()[unsafe_offset=k]
        if not pk:
            raise Error("invalid 'idx[", k, "]' (NULL pointer)")
        var ik = pk.value().unsafe_bitcast[Int64]()
        for i in range(bdim[k]):
            var v = Int(ik[unsafe_offset=i])
            if v < 0 or v >= tdim[k]:
                raise Error("index ", v, " along axis ", k, " out of range [0, ", tdim[k], ")")
        comptime if scatter:
            # pairwise different indices required (otherwise, several threads would write to the same entries)
            var seen = List[Bool](length=tdim[k], fill=False)
            for i in range(bdim[k]):
                var v = Int(ik[unsafe_offset=i])
                if seen[v]:
                    raise Error("scatter indices along axis ", k, " must be pairwise different, index ", v, " appears more than once")
                seen[v] = True
        nelem *= bdim[k]
        if bdim[k] == 1:
            base += Int(ik[unsafe_offset=0]) * tstride[k]
            continue
        if m == _max_degree:
            raise Error("number of axes of the block with dimension greater than 1 exceeds the maximum of ", _max_degree)
        eff_bdim[m] = Int64(bdim[k])
        eff_start[m] = Int64(len(table))
        for i in range(bdim[k]):
            table.append(Int64(Int(ik[unsafe_offset=i]) * tstride[k]))
        m += 1
    if len(table) == 0:
        # all axes removed: dummy table entry (not accessed)
        table.append(0)

    var t_buf = _borrow_buffer[wtype](context, t_t, words * tsize)
    var b_buf = _borrow_buffer[wtype](context, b_t, words * nelem)
    # copy the offset tables to a temporary GPU buffer (released in stream order after the kernel); for pageable host memory,
    # the copy returns once the data has been staged, such that the host list may be released afterwards
    var table_buf = context.enqueue_create_buffer[DType.int64](len(table))
    context.enqueue_copy(table_buf, table.unsafe_ptr())
    # use 32-bit index arithmetic for decomposing the block index if possible
    comptime if scatter:
        if nelem <= Int(Int32.MAX):
            context.enqueue_function[_block_kernel[wtype, words, DType.int32, True]](
                t_buf, b_buf, table_buf, eff_bdim, eff_start, Int64(base), Int64(m), Int64(nelem), grid_dim=_num_blocks(nelem), block_dim=_block_dim,
            )
        else:
            context.enqueue_function[_block_kernel[wtype, words, DType.int64, True]](
                t_buf, b_buf, table_buf, eff_bdim, eff_start, Int64(base), Int64(m), Int64(nelem), grid_dim=_num_blocks(nelem), block_dim=_block_dim,
            )
    else:
        if nelem <= Int(Int32.MAX):
            context.enqueue_function[_block_kernel[wtype, words, DType.int32, False]](
                b_buf, t_buf, table_buf, eff_bdim, eff_start, Int64(base), Int64(m), Int64(nelem), grid_dim=_num_blocks(nelem), block_dim=_block_dim,
            )
        else:
            context.enqueue_function[_block_kernel[wtype, words, DType.int64, False]](
                b_buf, t_buf, table_buf, eff_bdim, eff_start, Int64(base), Int64(m), Int64(nelem), grid_dim=_num_blocks(nelem), block_dim=_block_dim,
            )
    return 0


@export("mojo_gpu_block")
def tensor_block(ctx: Handle, dtype: c_int, ndim: c_int, tdim: Handle, bdim: Handle, idx: Handle, t: Handle, b: Handle) abi("C") -> c_int:
    """
    Extract the sub-block with dimensions 'bdim' of the tensor 't' of degree 'ndim' with dimensions 'tdim', selecting the indices
    idx[k][0], ..., idx[k][bdim[k] - 1] along each axis k. Entries are copied as words according to the size of the numeric data type 'dtype'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _block_impl[DType.uint32, 1, False](ctx, ndim, tdim, bdim, idx, t, b)
        if dtype == CT_DOUBLE_REAL or dtype == CT_SINGLE_COMPLEX:
            return _block_impl[DType.uint64, 1, False](ctx, ndim, tdim, bdim, idx, t, b)
        if dtype == CT_DOUBLE_COMPLEX:
            return _block_impl[DType.uint64, 2, False](ctx, ndim, tdim, bdim, idx, t, b)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU block extraction failed:", e)
        return -1


@export("mojo_gpu_block_scatter")
def tensor_block_scatter(ctx: Handle, dtype: c_int, ndim: c_int, tdim: Handle, bdim: Handle, idx: Handle, b: Handle, t: Handle) abi("C") -> c_int:
    """
    Write the block 'b' with dimensions 'bdim' into the tensor 't' of degree 'ndim' with dimensions 'tdim' at the indices
    idx[k][0], ..., idx[k][bdim[k] - 1] (pairwise different) along each axis k (inverse of 'mojo_gpu_block').
    Entries are copied as words according to the size of the numeric data type 'dtype'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _block_impl[DType.uint32, 1, True](ctx, ndim, tdim, bdim, idx, t, b)
        if dtype == CT_DOUBLE_REAL or dtype == CT_SINGLE_COMPLEX:
            return _block_impl[DType.uint64, 1, True](ctx, ndim, tdim, bdim, idx, t, b)
        if dtype == CT_DOUBLE_COMPLEX:
            return _block_impl[DType.uint64, 2, True](ctx, ndim, tdim, bdim, idx, t, b)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU block scatter failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# block insertion and zero padding
#
# Insertion of a tensor 't' as sub-block into a tensor 'r' of the same degree, starting at the multi-index 'offset':
# r[offset[0] + i_0, ..., offset[d-1] + i_{d-1}] = t[i_0, ..., i_{d-1}], with all other entries of 'r' left unchanged
# (used, e.g., for composing block-diagonal tensors). Padding a tensor with zeros is the special case of inserting 't'
# at offset pad_before into an output tensor 'r' with dimensions pad_before[i] + dim[i] + pad_after[i], which is first set
# to zero by a memset (enqueued on the same stream). Before launching the kernel, the axes are simplified on the host:
# an axis along which 't' and 'r' have the same dimension is fused with the preceding axis (consecutive leading such axes
# are fused with each other), and the words of an entry are fused with the last axis, such that the effective degree is at
# most the number of axes with differing dimensions plus one. The kernel uses one thread per input word (coalesced reads,
# and contiguous writes along the last axis).
#

def _insert_block_kernel[wtype: DType, itype: DType](
    r: MutPointer[Scalar[wtype], MutAnyOrigin],
    t: ImmPointer[Scalar[wtype], ImmutAnyOrigin],
    tdim: _Dims,
    rstride: _Dims,
    roffset: Int64,
    ndim_dev: Int64,
    nelem: Int64,
):
    """
    Block insertion kernel, one thread per input word: 'tdim' are the (effective) dimensions of the input tensor in words,
    'rstride' the corresponding row-major strides of the output tensor, and 'roffset' the output offset of the first
    input word (leading entries, padded).
    """
    var idx = global_idx.x
    # kernel arguments must have fixed-width types
    if idx >= Int(nelem):
        return
    var ndim = Int(ndim_dev)
    var rem = Scalar[itype](idx)
    var off = Scalar[itype](roffset)
    # traverse axes from last (fastest varying) to first; unrolled at compile time
    comptime for k in reversed(range(_max_degree)):
        # skip trailing padded axes (same branch for all threads)
        if k < ndim:
            var d = Scalar[itype](tdim[k])
            var q = rem // d
            off += (rem - q * d) * Scalar[itype](rstride[k])
            rem = q
    r[unsafe_offset=Int(off)] = t[unsafe_offset=idx]


def _insert_block_lists[wtype: DType, words: Int](
    ctx: Handle, tdim: List[Int], rdim: List[Int], offset: List[Int], t_t: Handle, r_t: Handle, zero_fill: Bool,
) raises -> c_int:
    """
    Insert the tensor 't' with dimensions 'tdim' into the tensor 'r' with dimensions 'rdim' starting at the multi-index 'offset'
    (host lists of the same length), with entries consisting of 'words' words of type 'wtype'; if 'zero_fill' is True,
    'r' is set to zero beforehand.
    """
    ref context = _context(ctx)
    var d = len(tdim)
    if len(rdim) != d or len(offset) != d:
        raise Error("dimensions and offsets must have the same length")
    # effective axes (groups): input dimension, offset and output dimension
    var gdim = List[Int]()
    var goff = List[Int]()
    var grdim = List[Int]()
    for i in range(d):
        if tdim[i] <= 0 or rdim[i] <= 0:
            raise Error("dimensions must be positive")
        if offset[i] < 0 or offset[i] + tdim[i] > rdim[i]:
            raise Error("block along axis ", i, " (offset ", offset[i], ", dimension ", tdim[i], ") exceeds the output dimension ", rdim[i])
        if tdim[i] == rdim[i] and len(gdim) > 0:
            # fuse an axis along which 't' covers 'r' with the preceding axis
            gdim[len(gdim) - 1] *= tdim[i]
            goff[len(goff) - 1] *= tdim[i]
            grdim[len(grdim) - 1] *= tdim[i]
        else:
            gdim.append(tdim[i])
            goff.append(offset[i])
            grdim.append(rdim[i])
    if len(gdim) == 0:
        # degree zero: a single entry
        gdim.append(1)
        goff.append(0)
        grdim.append(1)
    # fuse the words of an entry with the last axis
    var last = len(gdim) - 1
    gdim[last] *= words
    goff[last] *= words
    grdim[last] *= words
    var m = len(gdim)
    if m > _max_degree:
        raise Error("effective tensor degree after simplification (", m, ") exceeds the maximum of ", _max_degree)

    var tdim_eff = _Dims(1)
    var rstride = _Dims(0)
    var nelem = 1
    var rsize = 1
    var roffset = 0
    for k in reversed(range(m)):
        tdim_eff[k] = Int64(gdim[k])
        rstride[k] = Int64(rsize)
        roffset += goff[k] * rsize
        nelem *= gdim[k]
        rsize *= grdim[k]

    var t_buf = _borrow_buffer[wtype](context, t_t, nelem)
    if zero_fill:
        # set all entries to zero (an all-zero bit pattern represents zero for all numeric data types)
        var r_bytes = _borrow_buffer[DType.uint8](context, r_t, rsize * size_of[Scalar[wtype]]())
        context.enqueue_memset(r_bytes, UInt8(0))
    # copy the input entries into the block (ordered after the memset on the same stream)
    var r_buf = _borrow_buffer[wtype](context, r_t, rsize)
    # use 32-bit index arithmetic if possible (all offsets are bounded by the output size)
    if rsize <= Int(Int32.MAX):
        context.enqueue_function[_insert_block_kernel[wtype, DType.int32]](
            r_buf, t_buf, tdim_eff, rstride, Int64(roffset), Int64(m), Int64(nelem), grid_dim=_num_blocks(nelem), block_dim=_block_dim,
        )
    else:
        context.enqueue_function[_insert_block_kernel[wtype, DType.int64]](
            r_buf, t_buf, tdim_eff, rstride, Int64(roffset), Int64(m), Int64(nelem), grid_dim=_num_blocks(nelem), block_dim=_block_dim,
        )
    return 0


def _read_long_list(ndim: Int, ptr: Handle, name: StaticString) raises -> List[Int]:
    """
    Read 'ndim' integers of type 'ct_long' from the host array 'ptr' (may be NULL for ndim = 0).
    """
    var values = List[Int]()
    if ndim == 0:
        return values^
    if not ptr:
        raise Error("invalid '", name, "' (NULL pointer)")
    var p = ptr.value().unsafe_bitcast[Int64]()
    for i in range(ndim):
        values.append(Int(p[unsafe_offset=i]))
    return values^


def _insert_block_impl[wtype: DType, words: Int](
    ctx: Handle, ndim: c_int, tdim_ptr: Handle, rdim_ptr: Handle, offset_ptr: Handle, t_t: Handle, r_t: Handle,
) raises -> c_int:
    """
    Insert the tensor 't' of degree 'ndim' with dimensions 'tdim_ptr' into the tensor 'r' with dimensions 'rdim_ptr'
    starting at the multi-index 'offset_ptr' (host arrays of length 'ndim').
    """
    if ndim < 0:
        raise Error("tensor degree must be non-negative, received ", ndim)
    var d = Int(ndim)
    return _insert_block_lists[wtype, words](ctx, _read_long_list(d, tdim_ptr, "tdim"), _read_long_list(d, rdim_ptr, "rdim"),
        _read_long_list(d, offset_ptr, "offset"), t_t, r_t, False)


def _pad_zeros_impl[wtype: DType, words: Int](
    ctx: Handle, ndim: c_int, tdim_ptr: Handle, pad_before_ptr: Handle, pad_after_ptr: Handle, t_t: Handle, r_t: Handle,
) raises -> c_int:
    """
    Pad the tensor 't' of degree 'ndim' with dimensions 'tdim_ptr' with zeros according to 'pad_before_ptr' and 'pad_after_ptr'
    (host arrays of length 'ndim'), with entries consisting of 'words' words of type 'wtype', and store the result in 'r'.
    """
    if ndim < 0:
        raise Error("tensor degree must be non-negative, received ", ndim)
    var d = Int(ndim)
    var tdim = _read_long_list(d, tdim_ptr, "dim")
    var pad_before = _read_long_list(d, pad_before_ptr, "pad_before")
    var pad_after = _read_long_list(d, pad_after_ptr, "pad_after")
    var rdim = List[Int]()
    for i in range(d):
        if pad_before[i] < 0 or pad_after[i] < 0:
            raise Error("padding widths must be non-negative")
        rdim.append(pad_before[i] + tdim[i] + pad_after[i])
    return _insert_block_lists[wtype, words](ctx, tdim, rdim, pad_before, t_t, r_t, True)


@export("mojo_gpu_insert_block")
def insert_block(ctx: Handle, dtype: c_int, ndim: c_int, tdim: Handle, rdim: Handle, offset: Handle, t: Handle, r: Handle) abi("C") -> c_int:
    """
    Insert the tensor 't' of degree 'ndim' with dimensions 'tdim' into the tensor 'r' with dimensions 'rdim' starting at the
    multi-index 'offset', leaving all other entries of 'r' unchanged. Entries are copied as words according to the size of
    the numeric data type 'dtype'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _insert_block_impl[DType.uint32, 1](ctx, ndim, tdim, rdim, offset, t, r)
        if dtype == CT_DOUBLE_REAL or dtype == CT_SINGLE_COMPLEX:
            return _insert_block_impl[DType.uint64, 1](ctx, ndim, tdim, rdim, offset, t, r)
        if dtype == CT_DOUBLE_COMPLEX:
            return _insert_block_impl[DType.uint64, 2](ctx, ndim, tdim, rdim, offset, t, r)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU block insertion failed:", e)
        return -1


@export("mojo_gpu_pad_zeros")
def pad_zeros(ctx: Handle, dtype: c_int, ndim: c_int, tdim: Handle, pad_before: Handle, pad_after: Handle, t: Handle, r: Handle) abi("C") -> c_int:
    """
    Pad the tensor 't' of degree 'ndim' with dimensions 'tdim' with zeros according to the leading and trailing padding widths
    'pad_before' and 'pad_after'. Entries are copied as words according to the size of the numeric data type 'dtype'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _pad_zeros_impl[DType.uint32, 1](ctx, ndim, tdim, pad_before, pad_after, t, r)
        if dtype == CT_DOUBLE_REAL or dtype == CT_SINGLE_COMPLEX:
            return _pad_zeros_impl[DType.uint64, 1](ctx, ndim, tdim, pad_before, pad_after, t, r)
        if dtype == CT_DOUBLE_COMPLEX:
            return _pad_zeros_impl[DType.uint64, 2](ctx, ndim, tdim, pad_before, pad_after, t, r)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU zero padding failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# broadcasting
#
# Repetition of a tensor 't' of n entries along additional leading axes with combined dimension m: the output tensor 'r'
# (interpreted as row-major array of dimensions m x n) consists of m copies of 't', r[j, i] = t[i]. The kernel uses one
# thread per output word (entries are copied as words according to the size of the numeric data type, as for the
# transpose), such that consecutive threads write consecutive words; the reads of 't' are served by the cache.
#

def _broadcast_kernel[wtype: DType, itype: DType](
    r: MutPointer[Scalar[wtype], MutAnyOrigin],
    t: ImmPointer[Scalar[wtype], ImmutAnyOrigin],
    nw: Int64,
    size: Int64,
):
    """
    Broadcast kernel, one thread per output word: 'nw' is the number of words of 't', and 'size' the number of output words.
    """
    var idx = global_idx.x
    # kernel arguments must have fixed-width types
    if idx >= Int(size):
        return
    var n = Scalar[itype](nw)
    var i = Scalar[itype](idx)
    r[unsafe_offset=idx] = t[unsafe_offset=Int(i - (i // n) * n)]


def _broadcast_impl[wtype: DType, words: Int](ctx: Handle, m: Int64, n: Int64, t_t: Handle, r_t: Handle) raises -> c_int:
    """
    Broadcast the tensor 't' of n entries (each consisting of 'words' words of type 'wtype') to 'r' consisting of m copies of 't'.
    """
    ref context = _context(ctx)
    if m <= 0 or n <= 0:
        raise Error("dimensions must be positive")
    var nw = Int(n) * words
    var size = Int(m) * nw
    var t_buf = _borrow_buffer[wtype](context, t_t, nw)
    var r_buf = _borrow_buffer[wtype](context, r_t, size)
    if m == 1:
        # single copy
        context.enqueue_copy(r_buf, t_buf)
        return 0
    # use 32-bit index arithmetic if possible
    if size <= Int(Int32.MAX):
        context.enqueue_function[_broadcast_kernel[wtype, DType.int32]](
            r_buf, t_buf, Int64(nw), Int64(size), grid_dim=_num_blocks(size), block_dim=_block_dim,
        )
    else:
        context.enqueue_function[_broadcast_kernel[wtype, DType.int64]](
            r_buf, t_buf, Int64(nw), Int64(size), grid_dim=_num_blocks(size), block_dim=_block_dim,
        )
    return 0


@export("mojo_gpu_broadcast")
def broadcast(ctx: Handle, dtype: c_int, m: Int64, n: Int64, t: Handle, r: Handle) abi("C") -> c_int:
    """
    Broadcast the tensor 't' of n entries to 'r' consisting of m copies of 't' (r[j, i] = t[i] for a row-major m x n array 'r').
    Entries are copied as words according to the size of the numeric data type 'dtype'.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _broadcast_impl[DType.uint32, 1](ctx, m, n, t, r)
        if dtype == CT_DOUBLE_REAL or dtype == CT_SINGLE_COMPLEX:
            return _broadcast_impl[DType.uint64, 1](ctx, m, n, t, r)
        if dtype == CT_DOUBLE_COMPLEX:
            return _broadcast_impl[DType.uint64, 2](ctx, m, n, t, r)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU broadcast failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# pointwise multiplication with broadcasting
#
# Pointwise multiplication of a tensor 's', interpreted as row-major array of dimensions m x n x k, by a vector 't'
# of length n broadcast along the leading and trailing axes: r[i, j, l] = s[i, j, l] t[j]. For multiplication by a tensor
# 't' matching the leading axes of 's', m = 1; for the trailing axes, k = 1. 't' is either of the same numeric data type
# as 's' or real for complex 's'. The kernel uses one thread per output entry.
#

def _multiply_pointwise_kernel[dtype: DType, itype: DType, s_complex: Bool, t_complex: Bool](
    r: MutPointer[Scalar[dtype], MutAnyOrigin],
    s: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    t: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    n_dev: Int64,
    k_dev: Int64,
    size: Int64,
):
    """
    Pointwise multiplication kernel, one thread per output entry: r[i, j, l] = s[i, j, l] t[j], with 'size' the number
    of entries. 'dtype' is the real component type; complex entries are stored as interleaved pairs.
    """
    var idx = global_idx.x
    # kernel arguments must have fixed-width types
    if idx >= Int(size):
        return
    var n = Scalar[itype](n_dev)
    var q = Scalar[itype](idx) // Scalar[itype](k_dev)
    var j = Int(q - (q // n) * n)
    comptime if not s_complex:
        r[unsafe_offset=idx] = s[unsafe_offset=idx] * t[unsafe_offset=j]
    else:
        var s_re = s[unsafe_offset=2 * idx]
        var s_im = s[unsafe_offset=2 * idx + 1]
        comptime if t_complex:
            # same operation order as C99 complex multiplication
            var t_re = t[unsafe_offset=2 * j]
            var t_im = t[unsafe_offset=2 * j + 1]
            r[unsafe_offset=2 * idx]     = s_re * t_re - s_im * t_im
            r[unsafe_offset=2 * idx + 1] = s_re * t_im + s_im * t_re
        else:
            var tj = t[unsafe_offset=j]
            r[unsafe_offset=2 * idx]     = s_re * tj
            r[unsafe_offset=2 * idx + 1] = s_im * tj


def _multiply_pointwise_impl[dtype: DType, s_complex: Bool, t_complex: Bool](
    ctx: Handle, m: Int64, n: Int64, k: Int64, s_t: Handle, t_t: Handle, r_t: Handle,
) raises -> c_int:
    """
    Pointwise multiplication r[i, j, l] = s[i, j, l] t[j] of the tensor 's' of dimensions m x n x k by the vector 't' of length n.
    """
    ref context = _context(ctx)
    if m <= 0 or n <= 0 or k <= 0:
        raise Error("dimensions must be positive")
    comptime sf = 2 if s_complex else 1
    comptime tf = 2 if t_complex else 1
    var size = Int(m) * Int(n) * Int(k)
    var s_buf = _borrow_buffer[dtype](context, s_t, sf * size)
    var t_buf = _borrow_buffer[dtype](context, t_t, tf * Int(n))
    var r_buf = _borrow_buffer[dtype](context, r_t, sf * size)
    # use 32-bit index arithmetic if possible
    if size <= Int(Int32.MAX):
        context.enqueue_function[_multiply_pointwise_kernel[dtype, DType.int32, s_complex, t_complex]](
            r_buf, s_buf, t_buf, n, k, Int64(size), grid_dim=_num_blocks(size), block_dim=_block_dim,
        )
    else:
        context.enqueue_function[_multiply_pointwise_kernel[dtype, DType.int64, s_complex, t_complex]](
            r_buf, s_buf, t_buf, n, k, Int64(size), grid_dim=_num_blocks(size), block_dim=_block_dim,
        )
    return 0


@export("mojo_gpu_multiply_pointwise")
def multiply_pointwise(ctx: Handle, sdtype: c_int, tdtype: c_int, m: Int64, n: Int64, k: Int64, s: Handle, t: Handle, r: Handle) abi("C") -> c_int:
    """
    Pointwise multiplication r[i, j, l] = s[i, j, l] t[j] of the tensor 's' of dimensions m x n x k by the vector 't' of length n.
    'sdtype' is the numeric data type of 's' and 'r', and 'tdtype' that of 't' (either 'sdtype' or the corresponding real type).
    """
    try:
        if sdtype == CT_SINGLE_REAL and tdtype == CT_SINGLE_REAL:
            return _multiply_pointwise_impl[DType.float32, False, False](ctx, m, n, k, s, t, r)
        if sdtype == CT_DOUBLE_REAL and tdtype == CT_DOUBLE_REAL:
            return _multiply_pointwise_impl[DType.float64, False, False](ctx, m, n, k, s, t, r)
        if sdtype == CT_SINGLE_COMPLEX and tdtype == CT_SINGLE_COMPLEX:
            return _multiply_pointwise_impl[DType.float32, True, True](ctx, m, n, k, s, t, r)
        if sdtype == CT_SINGLE_COMPLEX and tdtype == CT_SINGLE_REAL:
            return _multiply_pointwise_impl[DType.float32, True, False](ctx, m, n, k, s, t, r)
        if sdtype == CT_DOUBLE_COMPLEX and tdtype == CT_DOUBLE_COMPLEX:
            return _multiply_pointwise_impl[DType.float64, True, True](ctx, m, n, k, s, t, r)
        if sdtype == CT_DOUBLE_COMPLEX and tdtype == CT_DOUBLE_REAL:
            return _multiply_pointwise_impl[DType.float64, True, False](ctx, m, n, k, s, t, r)
        raise Error("unsupported combination of numeric data types ", sdtype, " and ", tdtype)
    except e:
        print("GPU pointwise multiplication failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# two-dimensional strided copy
#
# Copy of a 'rows' x 'cols' block of entries between matrices with arbitrary row strides (with offsets and strides
# in units of entries): dst[dst_offset + i * dst_stride + j] = src[src_offset + i * src_stride + j]
# for 0 <= i < rows and 0 <= j < cols. The kernel uses one thread per copied word (entries are copied as words according
# to the size of the numeric data type, as for the transpose), such that consecutive threads access consecutive words
# within each row.
#

def _copy_2d_kernel[wtype: DType, itype: DType](
    dst: MutPointer[Scalar[wtype], MutAnyOrigin],
    src: ImmPointer[Scalar[wtype], ImmutAnyOrigin],
    colsw_dev: Int64,
    src_offsetw: Int64,
    src_stridew: Int64,
    dst_offsetw: Int64,
    dst_stridew: Int64,
    size: Int64,
):
    """
    Two-dimensional strided copy kernel, one thread per copied word: all offsets, strides and the number of columns
    are given in words, and 'size' is the total number of copied words.
    """
    var idx = global_idx.x
    # kernel arguments must have fixed-width types
    if idx >= Int(size):
        return
    var colsw = Scalar[itype](colsw_dev)
    var i = Scalar[itype](idx) // colsw
    var j = Scalar[itype](idx) - i * colsw
    var o_dst = Scalar[itype](dst_offsetw) + i * Scalar[itype](dst_stridew) + j
    var o_src = Scalar[itype](src_offsetw) + i * Scalar[itype](src_stridew) + j
    dst[unsafe_offset=Int(o_dst)] = src[unsafe_offset=Int(o_src)]


def _copy_2d_impl[wtype: DType, words: Int](
    ctx: Handle, rows: Int64, cols: Int64, src_t: Handle, src_offset: Int64, src_stride: Int64,
    dst_t: Handle, dst_offset: Int64, dst_stride: Int64,
) raises -> c_int:
    """
    Copy a 'rows' x 'cols' block of entries (each consisting of 'words' words of type 'wtype') from 'src_t' to 'dst_t',
    with offsets and row strides in units of entries.
    """
    ref context = _context(ctx)
    if rows < 0 or cols < 0:
        raise Error("number of rows and columns must be non-negative")
    if rows == 0 or cols == 0:
        return 0
    if src_offset < 0 or dst_offset < 0:
        raise Error("offsets must be non-negative")
    if rows > 1 and (src_stride < cols or dst_stride < cols):
        raise Error("row strides must not be smaller than the number of columns")
    # extent of the source and destination regions (in entries)
    var src_extent = Int(src_offset) + (Int(rows) - 1) * Int(src_stride) + Int(cols)
    var dst_extent = Int(dst_offset) + (Int(rows) - 1) * Int(dst_stride) + Int(cols)
    var src_buf = _borrow_buffer[wtype](context, src_t, words * src_extent)
    var dst_buf = _borrow_buffer[wtype](context, dst_t, words * dst_extent)
    var size = words * Int(rows) * Int(cols)
    if rows == 1 or (Int(src_stride) == Int(cols) and Int(dst_stride) == Int(cols)):
        # contiguous regions: plain copy
        comptime elem_bytes = words * size_of[Scalar[wtype]]()
        var src_bytes = _borrow_buffer[DType.uint8](context, src_t, elem_bytes * src_extent)
        var dst_bytes = _borrow_buffer[DType.uint8](context, dst_t, elem_bytes * dst_extent)
        context.enqueue_copy(
            dst_bytes.create_sub_buffer[DType.uint8](elem_bytes * Int(dst_offset), elem_bytes * Int(rows) * Int(cols)),
            src_bytes.create_sub_buffer[DType.uint8](elem_bytes * Int(src_offset), elem_bytes * Int(rows) * Int(cols)),
        )
        return 0
    # use 32-bit index arithmetic if possible (all offsets are bounded by the extents)
    if words * src_extent <= Int(Int32.MAX) and words * dst_extent <= Int(Int32.MAX):
        context.enqueue_function[_copy_2d_kernel[wtype, DType.int32]](
            dst_buf, src_buf, Int64(words * Int(cols)), Int64(words * Int(src_offset)), Int64(words * Int(src_stride)),
            Int64(words * Int(dst_offset)), Int64(words * Int(dst_stride)), Int64(size), grid_dim=_num_blocks(size), block_dim=_block_dim,
        )
    else:
        context.enqueue_function[_copy_2d_kernel[wtype, DType.int64]](
            dst_buf, src_buf, Int64(words * Int(cols)), Int64(words * Int(src_offset)), Int64(words * Int(src_stride)),
            Int64(words * Int(dst_offset)), Int64(words * Int(dst_stride)), Int64(size), grid_dim=_num_blocks(size), block_dim=_block_dim,
        )
    return 0


@export("mojo_gpu_copy_2d")
def copy_2d(ctx: Handle, dtype: c_int, rows: Int64, cols: Int64, src: Handle, src_offset: Int64, src_stride: Int64,
            dst: Handle, dst_offset: Int64, dst_stride: Int64) abi("C") -> c_int:
    """
    Copy a 'rows' x 'cols' block of entries of numeric data type 'dtype':
    dst[dst_offset + i * dst_stride + j] = src[src_offset + i * src_stride + j], with offsets and strides in units of entries.
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _copy_2d_impl[DType.uint32, 1](ctx, rows, cols, src, src_offset, src_stride, dst, dst_offset, dst_stride)
        if dtype == CT_DOUBLE_REAL or dtype == CT_SINGLE_COMPLEX:
            return _copy_2d_impl[DType.uint64, 1](ctx, rows, cols, src, src_offset, src_stride, dst, dst_offset, dst_stride)
        if dtype == CT_DOUBLE_COMPLEX:
            return _copy_2d_impl[DType.uint64, 2](ctx, rows, cols, src, src_offset, src_stride, dst, dst_offset, dst_stride)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU two-dimensional copy failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# neighbor summation
#
# Summation over the incoming edges of each node of a graph, as in the interaction layer of equivariant message-passing
# neural networks: phi[j, l^2 C + k (2l + 1) + m] = sum_{edges e into j} r[e, l C + k] y[e, l^2 + m] h[src(e), k],
# for nodes j, channels k < C, angular quantum numbers l < L and m < 2l + 1. The incoming edges of each node are specified
# in compressed sparse row format, such that the kernel can use one thread per output entry, which accumulates the
# contributions of the edges in the given order (deterministic, without atomic operations).
#

def _neighbor_sum_kernel[dtype: DType](
    phi: MutPointer[Scalar[dtype], MutAnyOrigin],
    r: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    y: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    h: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    csr: ImmPointer[Int64, ImmutAnyOrigin],
    num_nodes: Int64,
    nnz: Int64,
    num_channels: Int64,
    dim_l: Int64,
):
    """
    Compute one entry phi[j, l^2 C + k (2l + 1) + m] per thread. 'csr' contains the node offsets (num_nodes + 1 entries),
    followed by the edge indices and the source nodes of the incoming edges (nnz entries each).
    """
    var idx = global_idx.x
    # kernel arguments must have fixed-width types
    var nc = Int(num_channels)
    var nl = Int(dim_l)
    var ncol = nc * nl * nl
    if idx >= Int(num_nodes) * ncol:
        return
    var j = idx // ncol
    var col = idx - j * ncol
    # angular quantum number l of the column: l^2 C <= col < (l + 1)^2 C
    var q = col // nc
    var l = 0
    while (l + 1) * (l + 1) <= q:
        l += 1
    var w = 2 * l + 1
    var rem = col - l * l * nc
    var k = rem // w
    var lm = l * l + (rem - k * w)
    var ids_start = Int(num_nodes) + 1
    var src_start = ids_start + Int(nnz)
    var acc: Scalar[dtype] = 0
    for p in range(Int(csr[unsafe_offset=j]), Int(csr[unsafe_offset=j + 1])):
        var e = Int(csr[unsafe_offset=ids_start + p])
        var i = Int(csr[unsafe_offset=src_start + p])
        acc += r[unsafe_offset=(e * nl + l) * nc + k] * y[unsafe_offset=e * nl * nl + lm] * h[unsafe_offset=i * nc + k]
    phi[unsafe_offset=idx] = acc


def _neighbor_sum_impl[dtype: DType](
    ctx: Handle, num_nodes: Int64, num_edges: Int64, num_channels: Int64, dim_l: Int64,
    node_offsets: Handle, edge_ids: Handle, edge_sources: Handle, r_t: Handle, y_t: Handle, h_t: Handle, phi_t: Handle,
) raises -> c_int:
    """
    Validate the compressed sparse row description of the incoming edges (host arrays), copy it to a temporary GPU buffer
    and launch the neighbor summation kernel.
    """
    ref context = _context(ctx)
    if num_nodes < 0 or num_edges < 0 or num_channels <= 0 or dim_l <= 0:
        raise Error("invalid dimensions")
    if num_nodes == 0:
        return 0
    if not node_offsets:
        raise Error("invalid 'node_offsets' (NULL pointer)")
    var po = node_offsets.value().unsafe_bitcast[Int64]()
    if po[unsafe_offset=0] != 0:
        raise Error("first node offset must be zero")
    for j in range(Int(num_nodes)):
        if po[unsafe_offset=j + 1] < po[unsafe_offset=j]:
            raise Error("node offsets must be non-decreasing")
    var nnz = po[unsafe_offset=Int(num_nodes)]
    var csr = List[Int64](capacity=Int(num_nodes) + 1 + 2 * Int(nnz))
    for j in range(Int(num_nodes) + 1):
        csr.append(po[unsafe_offset=j])
    if nnz > 0:
        if not edge_ids or not edge_sources:
            raise Error("invalid 'edge_ids' or 'edge_sources' (NULL pointer)")
        var pe = edge_ids.value().unsafe_bitcast[Int64]()
        var ps = edge_sources.value().unsafe_bitcast[Int64]()
        for p in range(Int(nnz)):
            var e = pe[unsafe_offset=p]
            if e < 0 or e >= num_edges:
                raise Error("edge index ", e, " out of range [0, ", num_edges, ")")
            csr.append(e)
        for p in range(Int(nnz)):
            var i = ps[unsafe_offset=p]
            if i < 0 or i >= num_nodes:
                raise Error("source node ", i, " out of range [0, ", num_nodes, ")")
            csr.append(i)
    var nc = Int(num_channels)
    var nl = Int(dim_l)
    var num_out = Int(num_nodes) * nc * nl * nl
    var r_buf = _borrow_buffer[dtype](context, r_t, max(Int(num_edges) * nl * nc, 1))
    var y_buf = _borrow_buffer[dtype](context, y_t, max(Int(num_edges) * nl * nl, 1))
    var h_buf = _borrow_buffer[dtype](context, h_t, Int(num_nodes) * nc)
    var phi_buf = _borrow_buffer[dtype](context, phi_t, num_out)
    # copy the index arrays to a temporary GPU buffer (released in stream order after the kernel); for pageable host memory,
    # the copy returns once the data has been staged, such that the host list may be released afterwards
    var csr_buf = context.enqueue_create_buffer[DType.int64](len(csr))
    context.enqueue_copy(csr_buf, csr.unsafe_ptr())
    context.enqueue_function[_neighbor_sum_kernel[dtype]](
        phi_buf, r_buf, y_buf, h_buf, csr_buf, num_nodes, nnz, num_channels, dim_l,
        grid_dim=_num_blocks(num_out), block_dim=_block_dim,
    )
    return 0


@export("mojo_gpu_neighbor_sum")
def neighbor_sum(
    ctx: Handle, dtype: c_int, num_nodes: Int64, num_edges: Int64, num_channels: Int64, dim_l: Int64,
    node_offsets: Handle, edge_ids: Handle, edge_sources: Handle, r: Handle, y: Handle, h: Handle, phi: Handle,
) abi("C") -> c_int:
    """
    Neighbor summation phi[j, l^2 C + k (2l + 1) + m] = sum_{edges e into j} r[e, l C + k] y[e, l^2 + m] h[src(e), k],
    dispatched according to the real numeric data type 'dtype' (see the section description above and 'gpu_linalg.h').
    """
    try:
        if dtype == CT_SINGLE_REAL:
            return _neighbor_sum_impl[DType.float32](ctx, num_nodes, num_edges, num_channels, dim_l, node_offsets, edge_ids, edge_sources, r, y, h, phi)
        if dtype == CT_DOUBLE_REAL:
            return _neighbor_sum_impl[DType.float64](ctx, num_nodes, num_edges, num_channels, dim_l, node_offsets, edge_ids, edge_sources, r, y, h, phi)
        raise Error("unsupported numeric data type ", dtype, " (only real data types are supported)")
    except e:
        print("GPU neighbor summation failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# real matrix multiplication
#
# C <- alpha A B + beta C: the scaling by 'alpha' is fused into the matrix product
# (as elementwise compute function applied before storing the result). For beta != 0,
# the product is first stored in a temporary buffer and then combined with C by a separate
# kernel, since reading the previous entries of C within the fused function is not reliable.
# A transposed B is handled by 'matmul' directly, whereas a transposed A (not supported by 'matmul')
# is transposed explicitly into a temporary buffer.
#

def _matmul_scaled[dtype: DType, transpose_b: Bool](
    context: DeviceContext, m: Int, n: Int, k: Int,
    alpha: Scalar[dtype], a_buf: DeviceBuffer[dtype], b_buf: DeviceBuffer[dtype], beta: Scalar[dtype], mut c_buf: DeviceBuffer[dtype],
) raises:
    """
    Enqueue C <- alpha A B + beta C for row-major A: m x k and C: m x n, with B stored as k x n matrix,
    or as n x k matrix (i.e., transposed) if 'transpose_b' is True.
    """
    # wrap GPU buffers as row-major tensors with runtime dimensions
    var a = TileTensor(a_buf, row_major(Coord(m, k)))
    var b = TileTensor(b_buf, row_major(Coord(n if transpose_b else k, k if transpose_b else n)))

    @__parameter
    @inline(.always)
    @__copy_capture(alpha)
    def scale_fn[
        _dtype: DType, width: SIMDLength, *, alignment: Int = 1
    ](idx: Coord, val: SIMD[_dtype, width]) capturing -> SIMD[_dtype, width]:
        return val * SIMD[_dtype, width](alpha.cast[_dtype]())

    # enqueue the matrix-matrix multiplication on the GPU (asynchronous)
    # (float32 may use reduced-precision matrix units, such as TF32 tensor cores on NVIDIA GPUs;
    # the 'use_tf32=False' option of 'matmul' is not supported on all GPUs)
    if beta == 0:
        # previous entries of C are not accessed (as in BLAS)
        var c = TileTensor(c_buf, row_major(Coord(m, n)))
        matmul[transpose_b=transpose_b, target="gpu", elementwise_compute_lambda_fn=scale_fn](c, a, b, context)
    else:
        # temporary buffer (freed asynchronously once the enqueued operations have completed)
        var t_buf = context.enqueue_create_buffer[dtype](m * n)
        var t = TileTensor(t_buf, row_major(Coord(m, n)))
        matmul[transpose_b=transpose_b, target="gpu", elementwise_compute_lambda_fn=scale_fn](t, a, b, context)
        context.enqueue_function[_axpby_kernel[dtype]](
            c_buf, t_buf, beta, Int64(m * n), grid_dim=_num_blocks(m * n), block_dim=_block_dim,
        )


def _gemm[dtype: DType](
    ctx: Handle, trans_a: Bool, trans_b: Bool, m: Int64, n: Int64, k: Int64,
    alpha: Scalar[dtype], a_mat: Handle, b_mat: Handle, beta: Scalar[dtype], c_mat: Handle,
) -> c_int:
    """
    Real matrix multiplication C <- alpha op(A) op(B) + beta C, with op(A): m x k, op(B): k x n, and op(X) = X^T if the
    corresponding transposition flag is set (A then stored as k x m and B as n x k matrix).
    """
    try:
        ref context = _context(ctx)
        var mn = _num_elements(m, n)
        var mk = _num_elements(m, k)
        var kn = _num_elements(k, n)
        comptime elem_bytes = size_of[Scalar[dtype]]()
        comptime wtype = DType.uint32 if elem_bytes == 4 else DType.uint64
        # 'matmul' does not support a transposed A: transpose A explicitly into a temporary GPU buffer
        var a_src = a_mat
        var a_tmp: Handle = None
        if trans_a:
            a_tmp = _tensor_malloc(ctx, Int64(mk * elem_bytes))
            if not a_tmp:
                raise Error("allocating temporary GPU memory failed")
            var tdim = List[Int]()
            tdim.append(Int(k))
            tdim.append(Int(m))
            var perm = List[Int]()
            perm.append(1)
            perm.append(0)
            _ = _transpose_lists[wtype, 1, False](ctx, tdim, perm, a_mat, a_tmp)
            a_src = a_tmp
        var a_buf = _borrow_buffer[dtype](context, a_src, mk)
        var b_buf = _borrow_buffer[dtype](context, b_mat, kn)
        var c_buf = _borrow_buffer[dtype](context, c_mat, mn)
        # 'matmul' supports a transposed B directly; for n = 1, B (1 x k) has the same memory layout as its
        # transpose, and the transposition is omitted (the GPU gemv path of 'matmul' in MAX 26.7, used for n = 1,
        # returns wrong results for a transposed B)
        if trans_b and n != 1:
            _matmul_scaled[dtype, True](context, Int(m), Int(n), Int(k), alpha, a_buf, b_buf, beta, c_buf)
        else:
            _matmul_scaled[dtype, False](context, Int(m), Int(n), Int(k), alpha, a_buf, b_buf, beta, c_buf)
        if trans_a:
            # released in stream order after the enqueued operations
            _tensor_free(ctx, a_tmp, Int64(mk * elem_bytes))
    except e:
        print("GPU matrix multiplication failed:", e)
        return -1
    return 0


# ________________________________________________________________________________________________________________________
#
# complex matrix multiplication
#
# Two implementations, selected according to the data type and the matrix dimensions:
#
# (1) Mapping to a real matrix product (used for large single precision matrices): the Mojo 'matmul' supports
# real data types only, and a complex matrix product C = alpha A B with A: m x k, B: k x n is mapped
# to a single real matrix product
#
#   C' = A2 B2,  A2 = [Re(alpha A) | Im(alpha A)] (m x 2k),  B2 = [B' ; (i B)'] (2k x 2n),
#
# where X' denotes the real (row-major, m x 2n) view of the interleaved complex
# matrix X, such that C' is the interleaved result C itself:
# C' = Re(alpha A) B' + Im(alpha A) (i B)' = (alpha A B)'.
# For beta != 0, the product is combined with C by a separate kernel. Transposed input matrices
# are handled while constructing A2 and B2 (without additional passes over the data).
#
# (2) Native tiled kernel (used for double precision and for small single precision matrices): operates directly
# on the interleaved complex entries, with the transpositions and the scaling by alpha and beta fused into
# a single kernel launch without temporary memory. For small matrices, the run time of (1) is dominated by
# the overhead of its several kernel launches, and for double precision, 'matmul' does not use specialized
# matrix units, such that (1) amounts to the floating-point operations of four real products.
#

def _split_complex_kernel[dtype: DType, trans_a: Bool](
    a2: MutPointer[Scalar[dtype], MutAnyOrigin],
    a: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    alpha_re: Scalar[dtype],
    alpha_im: Scalar[dtype],
    m_dev: Int64,
    k_dev: Int64,
):
    """
    Construct A2 = [Re(alpha op(A)) | Im(alpha op(A))] (m x 2k) from the interleaved complex matrix A,
    stored as m x k matrix, or as k x m matrix (op(A) = A^T) if 'trans_a' is True.
    """
    # kernel arguments must have fixed-width types
    var m = Int(m_dev)
    var k = Int(k_dev)
    var idx = global_idx.x
    if idx >= m * k:
        return
    var i = idx // k
    var l = idx % k
    var src = l * m + i if trans_a else idx
    var re = a[unsafe_offset=2 * src]
    var im = a[unsafe_offset=2 * src + 1]
    a2[unsafe_offset=i * 2 * k + l]     = alpha_re * re - alpha_im * im
    a2[unsafe_offset=i * 2 * k + k + l] = alpha_re * im + alpha_im * re


def _stack_complex_kernel[dtype: DType, trans_b: Bool](
    b2: MutPointer[Scalar[dtype], MutAnyOrigin],
    b: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    k_dev: Int64,
    n_dev: Int64,
):
    """
    Construct B2 = [op(B)' ; (i op(B))'] (2k x 2n) from the interleaved complex matrix B,
    stored as k x n matrix, or as n x k matrix (op(B) = B^T) if 'trans_b' is True.
    """
    var k = Int(k_dev)
    var n = Int(n_dev)
    var idx = global_idx.x
    if idx >= k * n:
        return
    var l = idx // n
    var j = idx % n
    var src = j * k + l if trans_b else idx
    var re = b[unsafe_offset=2 * src]
    var im = b[unsafe_offset=2 * src + 1]
    # upper half: B itself
    b2[unsafe_offset=l * 2 * n + 2 * j] = re
    b2[unsafe_offset=l * 2 * n + 2 * j + 1] = im
    # lower half: i B
    b2[unsafe_offset=(k + l) * 2 * n + 2 * j] = -im
    b2[unsafe_offset=(k + l) * 2 * n + 2 * j + 1] = re


def _gemm_complex[dtype: DType](
    ctx: Handle, trans_a: Bool, trans_b: Bool, m: Int64, n: Int64, k: Int64,
    alpha_re: Scalar[dtype], alpha_im: Scalar[dtype], a_mat: Handle, b_mat: Handle,
    beta_re: Scalar[dtype], beta_im: Scalar[dtype], c_mat: Handle,
) -> c_int:
    """
    Complex matrix multiplication C <- alpha op(A) op(B) + beta C, with 'dtype' the real data type of the real and imaginary parts,
    and op(X) = X^T if the corresponding transposition flag is set (A then stored as k x m and B as n x k matrix).
    """
    try:
        ref context = _context(ctx)
        var mi = Int(m)
        var ni = Int(n)
        var ki = Int(k)
        var mn = _num_elements(m, n)
        var a_buf = _borrow_buffer[dtype](context, a_mat, 2 * _num_elements(m, k))
        var b_buf = _borrow_buffer[dtype](context, b_mat, 2 * _num_elements(k, n))
        var c_buf = _borrow_buffer[dtype](context, c_mat, 2 * mn)
        # temporary real matrices A2 and B2 (freed asynchronously once the enqueued operations have completed)
        var a2_buf = context.enqueue_create_buffer[dtype](mi * 2 * ki)
        var b2_buf = context.enqueue_create_buffer[dtype](2 * ki * 2 * ni)
        # the transpositions are performed while constructing A2 and B2
        if trans_a:
            context.enqueue_function[_split_complex_kernel[dtype, True]](
                a2_buf, a_buf, alpha_re, alpha_im, m, k, grid_dim=_num_blocks(mi * ki), block_dim=_block_dim,
            )
        else:
            context.enqueue_function[_split_complex_kernel[dtype, False]](
                a2_buf, a_buf, alpha_re, alpha_im, m, k, grid_dim=_num_blocks(mi * ki), block_dim=_block_dim,
            )
        if trans_b:
            context.enqueue_function[_stack_complex_kernel[dtype, True]](
                b2_buf, b_buf, k, n, grid_dim=_num_blocks(ki * ni), block_dim=_block_dim,
            )
        else:
            context.enqueue_function[_stack_complex_kernel[dtype, False]](
                b2_buf, b_buf, k, n, grid_dim=_num_blocks(ki * ni), block_dim=_block_dim,
            )
        var a2 = TileTensor(a2_buf, row_major(Coord(mi, 2 * ki)))
        var b2 = TileTensor(b2_buf, row_major(Coord(2 * ki, 2 * ni)))
        if beta_re == 0 and beta_im == 0:
            # real matrix product C' = A2 B2; previous entries of C are not accessed (as in BLAS)
            var c = TileTensor(c_buf, row_major(Coord(mi, 2 * ni)))
            matmul[target="gpu"](c, a2, b2, context)
        else:
            # real matrix product T' = A2 B2, then C <- T + beta C
            var t_buf = context.enqueue_create_buffer[dtype](2 * mn)
            var t = TileTensor(t_buf, row_major(Coord(mi, 2 * ni)))
            matmul[target="gpu"](t, a2, b2, context)
            context.enqueue_function[_complex_axpby_kernel[dtype]](
                c_buf, t_buf, beta_re, beta_im, Int64(mn), grid_dim=_num_blocks(mn), block_dim=_block_dim,
            )
    except e:
        print("GPU complex matrix multiplication failed:", e)
        return -1
    return 0


# tile size of the native complex matrix multiplication kernel (thread blocks of dimensions tile x tile,
# each thread computing one entry of C)
comptime _cgemm_tile = 16
# maximum size m n k of a single precision complex matrix product handled by the native kernel; larger products are mapped
# to a real matrix product instead (measured crossover around 320^3, since 'matmul' may use reduced-precision matrix units)
comptime _cgemm_native_max_size_single = 1 << 25


def _cgemm_kernel[dtype: DType, trans_a: Bool, trans_b: Bool, use_beta: Bool](
    c: MutPointer[Scalar[dtype], MutAnyOrigin],
    a: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    b: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    alpha_re: Scalar[dtype],
    alpha_im: Scalar[dtype],
    beta_re: Scalar[dtype],
    beta_im: Scalar[dtype],
    m_dev: Int64,
    n_dev: Int64,
    k_dev: Int64,
    tiles_n: Int64,
):
    """
    Native complex matrix multiplication kernel C <- alpha op(A) op(B) + beta C for interleaved complex matrices,
    with op(A): m x k (A stored as k x m matrix if 'trans_a' is True), op(B): k x n (B stored as n x k matrix if 'trans_b' is True)
    and C: m x n. Each thread block computes a tile of C, staging tiles of op(A) and op(B) in shared memory;
    the previous entries of C are only accessed if 'use_beta' is True.
    """
    comptime T = _cgemm_tile
    var as_re = unsafe_stack_allocation[T * T, Scalar[dtype], address_space=.SHARED]()
    var as_im = unsafe_stack_allocation[T * T, Scalar[dtype], address_space=.SHARED]()
    var bs_re = unsafe_stack_allocation[T * T, Scalar[dtype], address_space=.SHARED]()
    var bs_im = unsafe_stack_allocation[T * T, Scalar[dtype], address_space=.SHARED]()

    # kernel arguments must have fixed-width types
    var m = Int(m_dev)
    var n = Int(n_dev)
    var k = Int(k_dev)
    var tx = thread_idx.x
    var ty = thread_idx.y
    # tile indices (one-dimensional grid of tiles)
    var blk = block_idx.x
    var ti = blk // Int(tiles_n)
    var tj = blk - ti * Int(tiles_n)
    var row = ti * T + ty
    var col = tj * T + tx

    var acc_re = Scalar[dtype](0)
    var acc_im = Scalar[dtype](0)
    var num_tiles_k = (k + T - 1) // T
    for p in range(num_tiles_k):
        # load tile of op(A): entry (ty, tx) corresponds to op(A)[row, p*T + tx]
        var la = p * T + tx
        var va_re = Scalar[dtype](0)
        var va_im = Scalar[dtype](0)
        if row < m and la < k:
            var src: Int
            comptime if trans_a:
                src = la * m + row
            else:
                src = row * k + la
            va_re = a[unsafe_offset=2 * src]
            va_im = a[unsafe_offset=2 * src + 1]
        as_re[unsafe_offset=ty * T + tx] = va_re
        as_im[unsafe_offset=ty * T + tx] = va_im
        # load tile of op(B): entry (ty, tx) corresponds to op(B)[p*T + ty, col]
        var lb = p * T + ty
        var vb_re = Scalar[dtype](0)
        var vb_im = Scalar[dtype](0)
        if lb < k and col < n:
            var src: Int
            comptime if trans_b:
                src = col * k + lb
            else:
                src = lb * n + col
            vb_re = b[unsafe_offset=2 * src]
            vb_im = b[unsafe_offset=2 * src + 1]
        bs_re[unsafe_offset=ty * T + tx] = vb_re
        bs_im[unsafe_offset=ty * T + tx] = vb_im
        # all threads must reach the barrier
        barrier()
        comptime for l in range(T):
            var x_re = as_re[unsafe_offset=ty * T + l]
            var x_im = as_im[unsafe_offset=ty * T + l]
            var y_re = bs_re[unsafe_offset=l * T + tx]
            var y_im = bs_im[unsafe_offset=l * T + tx]
            acc_re += x_re * y_re - x_im * y_im
            acc_im += x_re * y_im + x_im * y_re
        # tiles must not be overwritten before all threads have finished reading them
        barrier()

    if row < m and col < n:
        var r_re = alpha_re * acc_re - alpha_im * acc_im
        var r_im = alpha_re * acc_im + alpha_im * acc_re
        var dst = row * n + col
        comptime if use_beta:
            var c_re = c[unsafe_offset=2 * dst]
            var c_im = c[unsafe_offset=2 * dst + 1]
            r_re += beta_re * c_re - beta_im * c_im
            r_im += beta_re * c_im + beta_im * c_re
        c[unsafe_offset=2 * dst] = r_re
        c[unsafe_offset=2 * dst + 1] = r_im


def _enqueue_cgemm[dtype: DType, trans_a: Bool, trans_b: Bool](
    context: DeviceContext, m: Int64, n: Int64, k: Int64,
    alpha_re: Scalar[dtype], alpha_im: Scalar[dtype], a_buf: DeviceBuffer[dtype], b_buf: DeviceBuffer[dtype],
    beta_re: Scalar[dtype], beta_im: Scalar[dtype], c_buf: DeviceBuffer[dtype],
) raises:
    """
    Enqueue the native complex matrix multiplication kernel (a single kernel launch).
    """
    comptime T = _cgemm_tile
    var tiles_m = (Int(m) + T - 1) // T
    var tiles_n = (Int(n) + T - 1) // T
    var num_blocks = tiles_m * tiles_n
    if num_blocks == 0:
        return
    if beta_re == 0 and beta_im == 0:
        context.enqueue_function[_cgemm_kernel[dtype, trans_a, trans_b, False]](
            c_buf, a_buf, b_buf, alpha_re, alpha_im, beta_re, beta_im, m, n, k, Int64(tiles_n),
            grid_dim=num_blocks, block_dim=(T, T),
        )
    else:
        context.enqueue_function[_cgemm_kernel[dtype, trans_a, trans_b, True]](
            c_buf, a_buf, b_buf, alpha_re, alpha_im, beta_re, beta_im, m, n, k, Int64(tiles_n),
            grid_dim=num_blocks, block_dim=(T, T),
        )


def _gemm_complex_native[dtype: DType](
    ctx: Handle, trans_a: Bool, trans_b: Bool, m: Int64, n: Int64, k: Int64,
    alpha_re: Scalar[dtype], alpha_im: Scalar[dtype], a_mat: Handle, b_mat: Handle,
    beta_re: Scalar[dtype], beta_im: Scalar[dtype], c_mat: Handle,
) -> c_int:
    """
    Complex matrix multiplication C <- alpha op(A) op(B) + beta C using the native complex kernel
    (no temporary memory, a single kernel launch).
    """
    try:
        ref context = _context(ctx)
        var a_buf = _borrow_buffer[dtype](context, a_mat, 2 * _num_elements(m, k))
        var b_buf = _borrow_buffer[dtype](context, b_mat, 2 * _num_elements(k, n))
        var c_buf = _borrow_buffer[dtype](context, c_mat, 2 * _num_elements(m, n))
        if trans_a:
            if trans_b:
                _enqueue_cgemm[dtype, True, True](context, m, n, k, alpha_re, alpha_im, a_buf, b_buf, beta_re, beta_im, c_buf)
            else:
                _enqueue_cgemm[dtype, True, False](context, m, n, k, alpha_re, alpha_im, a_buf, b_buf, beta_re, beta_im, c_buf)
        else:
            if trans_b:
                _enqueue_cgemm[dtype, False, True](context, m, n, k, alpha_re, alpha_im, a_buf, b_buf, beta_re, beta_im, c_buf)
            else:
                _enqueue_cgemm[dtype, False, False](context, m, n, k, alpha_re, alpha_im, a_buf, b_buf, beta_re, beta_im, c_buf)
    except e:
        print("GPU complex matrix multiplication failed:", e)
        return -1
    return 0


# ________________________________________________________________________________________________________________________
#
# grouped matrix multiplication
#
# A group of independent matrix products C_p <- alpha sum_q op(A_q) op(B_q) + beta C_p, p = 0, ..., num_out - 1,
# where the sum runs over the contributions q assigned to output matrix p, computed by a single kernel launch.
# All matrices are stored contiguously (row-major) at element offsets within three common arrays A, B and C,
# as for the blocks of block-sparse tensors. Each thread block computes one tile of one output matrix
# and accumulates all its contributions in registers (deterministic summation order, no atomic operations).
# The kernel operates directly on the (interleaved complex) entries, analogous to the native complex kernel above.
#

def _gemm_grouped_kernel[dtype: DType, cplx: Bool, trans_a: Bool, trans_b: Bool, use_beta: Bool](
    c: MutPointer[Scalar[dtype], MutAnyOrigin],
    a: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    b: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    meta: ImmPointer[Int64, ImmutAnyOrigin],
    contribs_start: Int64,
    tiles_start: Int64,
    alpha_re: Scalar[dtype],
    alpha_im: Scalar[dtype],
    beta_re: Scalar[dtype],
    beta_im: Scalar[dtype],
):
    """
    Grouped matrix multiplication kernel, with the metadata array 'meta' consisting of the output descriptions 'outs'
    (starting at index 0), the contributions 'contribs' (starting at 'contribs_start') and the tiles (starting at 'tiles_start'):
    thread block 'tile' computes the tile tiles[2*tile + 1] (row-major enumeration of the tiles) of output matrix p = tiles[2*tile],
    described by outs[5*p : 5*p + 5] = (offset of C_p, m, n, index of first contribution, number of contributions),
    with contributions contribs[3*q : 3*q + 3] = (offset of A_q, offset of B_q, k).
    Offsets are in units of (real or complex) entries; op(A_q): m x k (A_q stored as k x m matrix if 'trans_a' is True),
    op(B_q): k x n (B_q stored as n x k matrix if 'trans_b' is True). Previous entries of C are only accessed if 'use_beta' is True.
    """
    comptime T = _cgemm_tile
    comptime words = 2 if cplx else 1
    var as_re = unsafe_stack_allocation[T * T, Scalar[dtype], address_space=.SHARED]()
    var bs_re = unsafe_stack_allocation[T * T, Scalar[dtype], address_space=.SHARED]()
    var as_im = unsafe_stack_allocation[T * T, Scalar[dtype], address_space=.SHARED]()
    var bs_im = unsafe_stack_allocation[T * T, Scalar[dtype], address_space=.SHARED]()

    var tx = thread_idx.x
    var ty = thread_idx.y
    var tile = block_idx.x
    var ts = Int(tiles_start)
    var cs = Int(contribs_start)
    var p = Int(meta[unsafe_offset=ts + 2 * tile])
    var local = Int(meta[unsafe_offset=ts + 2 * tile + 1])
    var c_off = Int(meta[unsafe_offset=5 * p])
    var m = Int(meta[unsafe_offset=5 * p + 1])
    var n = Int(meta[unsafe_offset=5 * p + 2])
    var q_start = Int(meta[unsafe_offset=5 * p + 3])
    var q_count = Int(meta[unsafe_offset=5 * p + 4])
    var tiles_n = (n + T - 1) // T
    var ti = local // tiles_n
    var tj = local - ti * tiles_n
    var row = ti * T + ty
    var col = tj * T + tx

    var acc_re = Scalar[dtype](0)
    var acc_im = Scalar[dtype](0)
    # the loop bounds are the same for all threads of the block (required for the barriers)
    for q in range(q_start, q_start + q_count):
        var a_off = Int(meta[unsafe_offset=cs + 3 * q])
        var b_off = Int(meta[unsafe_offset=cs + 3 * q + 1])
        var k = Int(meta[unsafe_offset=cs + 3 * q + 2])
        var num_tiles_k = (k + T - 1) // T
        for pk in range(num_tiles_k):
            # load tile of op(A_q): entry (ty, tx) corresponds to op(A_q)[row, pk*T + tx]
            var la = pk * T + tx
            var va_re = Scalar[dtype](0)
            var va_im = Scalar[dtype](0)
            if row < m and la < k:
                var src: Int
                comptime if trans_a:
                    src = a_off + la * m + row
                else:
                    src = a_off + row * k + la
                va_re = a[unsafe_offset=words * src]
                comptime if cplx:
                    va_im = a[unsafe_offset=words * src + 1]
            as_re[unsafe_offset=ty * T + tx] = va_re
            comptime if cplx:
                as_im[unsafe_offset=ty * T + tx] = va_im
            # load tile of op(B_q): entry (ty, tx) corresponds to op(B_q)[pk*T + ty, col]
            var lb = pk * T + ty
            var vb_re = Scalar[dtype](0)
            var vb_im = Scalar[dtype](0)
            if lb < k and col < n:
                var src: Int
                comptime if trans_b:
                    src = b_off + col * k + lb
                else:
                    src = b_off + lb * n + col
                vb_re = b[unsafe_offset=words * src]
                comptime if cplx:
                    vb_im = b[unsafe_offset=words * src + 1]
            bs_re[unsafe_offset=ty * T + tx] = vb_re
            comptime if cplx:
                bs_im[unsafe_offset=ty * T + tx] = vb_im
            # all threads must reach the barrier
            barrier()
            comptime for l in range(T):
                var x_re = as_re[unsafe_offset=ty * T + l]
                var y_re = bs_re[unsafe_offset=l * T + tx]
                comptime if cplx:
                    var x_im = as_im[unsafe_offset=ty * T + l]
                    var y_im = bs_im[unsafe_offset=l * T + tx]
                    acc_re += x_re * y_re - x_im * y_im
                    acc_im += x_re * y_im + x_im * y_re
                else:
                    acc_re += x_re * y_re
            # tiles must not be overwritten before all threads have finished reading them
            barrier()

    if row < m and col < n:
        var dst = c_off + row * n + col
        comptime if cplx:
            var r_re = alpha_re * acc_re - alpha_im * acc_im
            var r_im = alpha_re * acc_im + alpha_im * acc_re
            comptime if use_beta:
                var c_re = c[unsafe_offset=2 * dst]
                var c_im = c[unsafe_offset=2 * dst + 1]
                r_re += beta_re * c_re - beta_im * c_im
                r_im += beta_re * c_im + beta_im * c_re
            c[unsafe_offset=2 * dst] = r_re
            c[unsafe_offset=2 * dst + 1] = r_im
        else:
            var r = alpha_re * acc_re
            comptime if use_beta:
                r += beta_re * c[unsafe_offset=dst]
            c[unsafe_offset=dst] = r


def _enqueue_gemm_grouped[dtype: DType, cplx: Bool, trans_a: Bool, trans_b: Bool](
    context: DeviceContext, num_tiles: Int, c_buf: DeviceBuffer[dtype], a_buf: DeviceBuffer[dtype], b_buf: DeviceBuffer[dtype],
    meta_buf: DeviceBuffer[DType.int64], contribs_start: Int, tiles_start: Int,
    alpha_re: Scalar[dtype], alpha_im: Scalar[dtype], beta_re: Scalar[dtype], beta_im: Scalar[dtype],
) raises:
    """
    Enqueue the grouped matrix multiplication kernel, selecting the variant according to whether beta is zero.
    """
    comptime T = _cgemm_tile
    if beta_re == 0 and beta_im == 0:
        context.enqueue_function[_gemm_grouped_kernel[dtype, cplx, trans_a, trans_b, False]](
            c_buf, a_buf, b_buf, meta_buf, Int64(contribs_start), Int64(tiles_start), alpha_re, alpha_im, beta_re, beta_im,
            grid_dim=num_tiles, block_dim=(T, T),
        )
    else:
        context.enqueue_function[_gemm_grouped_kernel[dtype, cplx, trans_a, trans_b, True]](
            c_buf, a_buf, b_buf, meta_buf, Int64(contribs_start), Int64(tiles_start), alpha_re, alpha_im, beta_re, beta_im,
            grid_dim=num_tiles, block_dim=(T, T),
        )


def _gemm_grouped[dtype: DType, cplx: Bool](
    ctx: Handle, trans_a: Bool, trans_b: Bool, num_out: Int64, out_info: Handle, num_contrib: Int64, contrib_info: Handle,
    alpha_re: Scalar[dtype], alpha_im: Scalar[dtype], a_mat: Handle, b_mat: Handle,
    beta_re: Scalar[dtype], beta_im: Scalar[dtype], c_mat: Handle,
) raises -> c_int:
    """
    Grouped matrix multiplication (see the section description above); 'dtype' is the real data type of the entries
    (or of their real and imaginary parts if 'cplx' is True). 'out_info' and 'contrib_info' are host arrays.
    """
    comptime T = _cgemm_tile
    comptime words = 2 if cplx else 1
    ref context = _context(ctx)
    if num_out < 0 or num_contrib < 0:
        raise Error("number of output matrices and of contributions must be non-negative")
    if num_out == 0:
        return 0
    if not out_info:
        raise Error("invalid 'out_info' (NULL pointer)")
    if num_contrib > 0 and not contrib_info:
        raise Error("invalid 'contrib_info' (NULL pointer)")
    var po = out_info.value().unsafe_bitcast[Int64]()
    var pc = contrib_info.value().unsafe_bitcast[Int64]() if num_contrib > 0 else po
    # validate the metadata, determine the required extents of A, B and C, and enumerate the tiles
    var a_size = 0
    var b_size = 0
    var c_size = 0
    # metadata array: output descriptions, contributions and tiles (copied to the GPU in a single transfer)
    var meta = List[Int64](capacity=5 * Int(num_out) + 3 * Int(num_contrib))
    for i in range(5 * Int(num_out)):
        meta.append(po[unsafe_offset=i])
    var contribs_start = len(meta)
    for i in range(3 * Int(num_contrib)):
        meta.append(pc[unsafe_offset=i])
    var tiles_start = len(meta)
    for p in range(Int(num_out)):
        var c_off = Int(po[unsafe_offset=5 * p])
        var m = Int(po[unsafe_offset=5 * p + 1])
        var n = Int(po[unsafe_offset=5 * p + 2])
        var q_start = Int(po[unsafe_offset=5 * p + 3])
        var q_count = Int(po[unsafe_offset=5 * p + 4])
        if c_off < 0 or m <= 0 or n <= 0 or q_start < 0 or q_count < 0 or q_start + q_count > Int(num_contrib):
            raise Error("invalid description of output matrix ", p)
        c_size = max(c_size, c_off + m * n)
        for q in range(q_start, q_start + q_count):
            var a_off = Int(pc[unsafe_offset=3 * q])
            var b_off = Int(pc[unsafe_offset=3 * q + 1])
            var k = Int(pc[unsafe_offset=3 * q + 2])
            if a_off < 0 or b_off < 0 or k <= 0:
                raise Error("invalid description of contribution ", q)
            a_size = max(a_size, a_off + m * k)
            b_size = max(b_size, b_off + k * n)
        var ntiles = ((m + T - 1) // T) * ((n + T - 1) // T)
        for lt in range(ntiles):
            meta.append(Int64(p))
            meta.append(Int64(lt))
    var num_tiles = (len(meta) - tiles_start) // 2
    if num_tiles > Int(Int32.MAX):
        raise Error("number of tiles exceeds the maximum grid size")
    # an output matrix without contributions only requires 'a' and 'b' to be valid pointers
    var a_buf = _borrow_buffer[dtype](context, a_mat, words * max(a_size, 1))
    var b_buf = _borrow_buffer[dtype](context, b_mat, words * max(b_size, 1))
    var c_buf = _borrow_buffer[dtype](context, c_mat, words * c_size)
    # copy the metadata to a temporary GPU buffer (released in stream order after the kernel); for pageable host memory,
    # the copy returns once the data has been staged, such that the host list may be released afterwards
    var meta_buf = context.enqueue_create_buffer[DType.int64](len(meta))
    context.enqueue_copy(meta_buf, meta.unsafe_ptr())
    if trans_a:
        if trans_b:
            _enqueue_gemm_grouped[dtype, cplx, True, True](context, num_tiles, c_buf, a_buf, b_buf, meta_buf, contribs_start, tiles_start, alpha_re, alpha_im, beta_re, beta_im)
        else:
            _enqueue_gemm_grouped[dtype, cplx, True, False](context, num_tiles, c_buf, a_buf, b_buf, meta_buf, contribs_start, tiles_start, alpha_re, alpha_im, beta_re, beta_im)
    else:
        if trans_b:
            _enqueue_gemm_grouped[dtype, cplx, False, True](context, num_tiles, c_buf, a_buf, b_buf, meta_buf, contribs_start, tiles_start, alpha_re, alpha_im, beta_re, beta_im)
        else:
            _enqueue_gemm_grouped[dtype, cplx, False, False](context, num_tiles, c_buf, a_buf, b_buf, meta_buf, contribs_start, tiles_start, alpha_re, alpha_im, beta_re, beta_im)
    return 0


# size m n k of a matrix product beyond which the 'matmul'-based matrix multiplication is faster than the grouped kernel
# (measured crossovers; for float64, 'matmul' does not use specialized matrix units and the grouped kernel remains faster;
# complex products are computed by the native complex kernel up to the sizes given above)
comptime _gemm_grouped_max_size_float32 = 1 << 26
comptime _gemm_grouped_max_size_unlimited = Int64.MAX


@export("mojo_gpu_gemm_grouped_max_size")
def gemm_grouped_max_size(dtype: c_int) abi("C") -> Int64:
    """
    Size m n k of a matrix product beyond which 'mojo_gpu_gemm' is expected to be faster than including the product
    in 'mojo_gpu_gemm_grouped', for the numeric data type 'dtype' (-1 for an invalid data type).
    """
    if dtype == CT_SINGLE_REAL:
        return Int64(_gemm_grouped_max_size_float32)
    if dtype == CT_DOUBLE_REAL:
        return _gemm_grouped_max_size_unlimited
    if dtype == CT_SINGLE_COMPLEX:
        return Int64(_cgemm_native_max_size_single)
    if dtype == CT_DOUBLE_COMPLEX:
        return _gemm_grouped_max_size_unlimited
    return -1


@export("mojo_gpu_gemm_grouped")
def gemm_grouped(
    ctx: Handle, dtype: c_int, trans_a: c_int, trans_b: c_int, num_out: Int64, out_info: Handle, num_contrib: Int64, contrib_info: Handle,
    alpha: Handle, a: Handle, b: Handle, beta: Handle, c: Handle,
) abi("C") -> c_int:
    """
    Grouped matrix multiplication C_p <- alpha sum_q op(A_q) op(B_q) + beta C_p, dispatched according to the numeric data type 'dtype';
    see the section description above and 'gpu_linalg.h' for the layout of 'out_info' and 'contrib_info'.
    """
    var ta = trans_a != 0
    var tb = trans_b != 0
    try:
        if dtype == CT_SINGLE_REAL:
            return _gemm_grouped[DType.float32, False](ctx, ta, tb, num_out, out_info, num_contrib, contrib_info,
                _read_scalar[DType.float32](alpha, 0, "alpha"), 0, a, b, _read_scalar[DType.float32](beta, 0, "beta"), 0, c)
        if dtype == CT_DOUBLE_REAL:
            return _gemm_grouped[DType.float64, False](ctx, ta, tb, num_out, out_info, num_contrib, contrib_info,
                _read_scalar[DType.float64](alpha, 0, "alpha"), 0, a, b, _read_scalar[DType.float64](beta, 0, "beta"), 0, c)
        if dtype == CT_SINGLE_COMPLEX:
            return _gemm_grouped[DType.float32, True](ctx, ta, tb, num_out, out_info, num_contrib, contrib_info,
                _read_scalar[DType.float32](alpha, 0, "alpha"), _read_scalar[DType.float32](alpha, 1, "alpha"), a, b,
                _read_scalar[DType.float32](beta, 0, "beta"), _read_scalar[DType.float32](beta, 1, "beta"), c)
        if dtype == CT_DOUBLE_COMPLEX:
            return _gemm_grouped[DType.float64, True](ctx, ta, tb, num_out, out_info, num_contrib, contrib_info,
                _read_scalar[DType.float64](alpha, 0, "alpha"), _read_scalar[DType.float64](alpha, 1, "alpha"), a, b,
                _read_scalar[DType.float64](beta, 0, "beta"), _read_scalar[DType.float64](beta, 1, "beta"), c)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU grouped matrix multiplication failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# matrix multiplication: C interface
#
# Exported matrix multiplication function, dispatching to the real or complex implementations above
# according to the numeric data type (and for single precision complex matrices, according to the matrix dimensions).
#

@export("mojo_gpu_gemm")
def gemm(ctx: Handle, dtype: c_int, trans_a: c_int, trans_b: c_int, m: Int64, n: Int64, k: Int64, alpha: Handle, a: Handle, b: Handle, beta: Handle, c: Handle) abi("C") -> c_int:
    """
    Compute C <- alpha op(A) op(B) + beta C, dispatched according to the numeric data type 'dtype'; 'alpha' and 'beta' point to scalars of type 'dtype'.
    op(A) = A^T if 'trans_a' is non-zero (A stored as k x m matrix), and op(B) = B^T if 'trans_b' is non-zero (B stored as n x k matrix).
    """
    var ta = trans_a != 0
    var tb = trans_b != 0
    try:
        if dtype == CT_SINGLE_REAL:
            return _gemm[DType.float32](ctx, ta, tb, m, n, k,
                _read_scalar[DType.float32](alpha, 0, "alpha"), a, b, _read_scalar[DType.float32](beta, 0, "beta"), c)
        if dtype == CT_DOUBLE_REAL:
            return _gemm[DType.float64](ctx, ta, tb, m, n, k,
                _read_scalar[DType.float64](alpha, 0, "alpha"), a, b, _read_scalar[DType.float64](beta, 0, "beta"), c)
        if dtype == CT_SINGLE_COMPLEX:
            if _num_elements(m, n) * Int(k) > _cgemm_native_max_size_single:
                return _gemm_complex[DType.float32](ctx, ta, tb, m, n, k,
                    _read_scalar[DType.float32](alpha, 0, "alpha"), _read_scalar[DType.float32](alpha, 1, "alpha"), a, b,
                    _read_scalar[DType.float32](beta, 0, "beta"), _read_scalar[DType.float32](beta, 1, "beta"), c)
            return _gemm_complex_native[DType.float32](ctx, ta, tb, m, n, k,
                _read_scalar[DType.float32](alpha, 0, "alpha"), _read_scalar[DType.float32](alpha, 1, "alpha"), a, b,
                _read_scalar[DType.float32](beta, 0, "beta"), _read_scalar[DType.float32](beta, 1, "beta"), c)
        if dtype == CT_DOUBLE_COMPLEX:
            return _gemm_complex_native[DType.float64](ctx, ta, tb, m, n, k,
                _read_scalar[DType.float64](alpha, 0, "alpha"), _read_scalar[DType.float64](alpha, 1, "alpha"), a, b,
                _read_scalar[DType.float64](beta, 0, "beta"), _read_scalar[DType.float64](beta, 1, "beta"), c)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU matrix multiplication failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# QR decomposition
#
# Batched QR decomposition A_p = Q_p R_p of independent matrices A_p (m x n), with Q_p of dimension m x l and R_p of dimension l x n,
# where l = min(m, n) for the reduced and l = m for the complete decomposition. All matrices are stored contiguously (row-major)
# at element offsets within three common arrays A, Q and R, as for the blocks of block-sparse tensors.
#
# Each thread block decomposes one matrix using Householder reflections, following the conventions of the LAPACK routines
# ?geqrf and ?orgqr / ?ungqr: Q = H_0 H_1 ... H_{k-1} with reflectors H_j = I - tau_j v_j v_j^H, v_j[j] = 1, and real diagonal
# entries of R, such that the result agrees with LAPACK up to rounding errors. The reflectors are computed in a scratch copy
# of A in GPU memory (allocated per batch). Within a thread block, the columns to which a reflector is applied are distributed
# among groups of threads, which compute the required inner products by deterministic tree reductions (no atomic operations).
# The kernel is intended for small to medium-sized matrices, like the blocks of block-sparse tensors.
#
# The RQ decomposition A = R Q (A: m x n, R: m x l upper triangular, Q: l x n with orthonormal rows, where l = min(m, n) for the
# reduced and l = n for the complete decomposition) is reduced to a QR decomposition: with J denoting the reversal permutation
# matrices of matching dimensions, B = J A^H J (n x m) is decomposed as B = Q' R', such that A = (J R'^H J) (J Q'^H J),
# i.e., R[i, c] = conj(R'[l-1-c, m-1-i]) and Q[i, c] = conj(Q'[n-1-c, l-1-i]). Since the reflectors for B are computed from
# the reversed and conjugated rows of A, starting from the last row, this amounts to the same operations as in the LAPACK routines
# ?gerqf and ?orgrq / ?ungrq, and R has the same form as there (upper trapezoidal with the triangle in the last l columns if m < l,
# and in the last rows if m > l). The kernels perform the reversed and conjugated copying while loading A and storing R and Q.
#

# number of metadata entries per matrix: offsets of A_p, Q_p, R_p and of the scratch data, and dimensions m and n
comptime _qr_meta_width = 6


def _qr_apply_reflector[dtype: DType, cplx: Bool](
    x: MutPointer[Scalar[dtype], MutAnyOrigin],
    x_off: Int,
    ldx: Int,
    nrows: Int,
    ncols: Int,
    v: MutPointer[Scalar[dtype], MutAnyOrigin],
    v_off: Int,
    ldv: Int,
    tau_re: Scalar[dtype],
    tau_im: Scalar[dtype],
    red_re: Pointer[Scalar[dtype], MutUntrackedOrigin, address_space=AddressSpace.SHARED],
    red_im: Pointer[Scalar[dtype], MutUntrackedOrigin, address_space=AddressSpace.SHARED],
):
    """
    Apply the Householder reflector I - tau v v^H from the left to the nrows x ncols submatrix X with entry (i, c) at element offset
    x_off + i*ldx + c, where v[0] = 1 (not accessed) and v[i] is stored at element offset v_off + i*ldv for i >= 1.
    Must be called by all threads of the block (contains barriers); 'red_re' and 'red_im' are shared memory arrays of length _block_dim.
    The columns are processed in chunks of up to 32 columns: consecutive threads handle consecutive columns of the same row
    (coalesced memory access for row-major storage), and the R row lanes (R a power of two) of each column compute the inner product
    v^H X[:, c] by a tree reduction, followed by the rank-one update X[:, c] -= tau v (v^H X[:, c]).
    """
    comptime T = _block_dim
    comptime words = 2 if cplx else 1
    var tid = thread_idx.x
    # the loop bounds are the same for all threads of the block (required for the barriers)
    var c0 = 0
    while c0 < ncols:
        var cw = min(32, ncols - c0)
        # number of row lanes: largest power of two with R * cw <= T, and not much larger than the number of rows
        var num_lanes = 1
        while 2 * num_lanes * cw <= T and num_lanes < nrows:
            num_lanes *= 2
        var rl = tid // cw
        var cl = tid - rl * cw
        var active = rl < num_lanes
        var c = c0 + cl
        # partial inner product conj(v)^T X[:, c]
        var s_re = Scalar[dtype](0)
        var s_im = Scalar[dtype](0)
        if active:
            var i = rl
            while i < nrows:
                var v_re = Scalar[dtype](1)
                var v_im = Scalar[dtype](0)
                if i > 0:
                    v_re = v[unsafe_offset=words * (v_off + i * ldv)]
                    comptime if cplx:
                        v_im = v[unsafe_offset=words * (v_off + i * ldv) + 1]
                var e = x_off + i * ldx + c
                var x_re = x[unsafe_offset=words * e]
                comptime if cplx:
                    var x_im = x[unsafe_offset=words * e + 1]
                    s_re += v_re * x_re + v_im * x_im
                    s_im += v_re * x_im - v_im * x_re
                else:
                    s_re += v_re * x_re
                i += num_lanes
        red_re[unsafe_offset=tid] = s_re
        comptime if cplx:
            red_im[unsafe_offset=tid] = s_im
        barrier()
        # tree reduction over the row lanes (entry (rl, cl) is stored at index rl*cw + cl = tid)
        var s = num_lanes // 2
        while s > 0:
            if active and rl < s:
                red_re[unsafe_offset=tid] = red_re[unsafe_offset=tid] + red_re[unsafe_offset=tid + s * cw]
                comptime if cplx:
                    red_im[unsafe_offset=tid] = red_im[unsafe_offset=tid] + red_im[unsafe_offset=tid + s * cw]
            barrier()
            s //= 2
        var w_re = Scalar[dtype](0)
        var w_im = Scalar[dtype](0)
        if active:
            w_re = red_re[unsafe_offset=cl]
            comptime if cplx:
                w_im = red_im[unsafe_offset=cl]
        # all threads must have read the inner products before the shared memory is reused in the next chunk
        barrier()
        if active:
            # t = tau w
            var t_re = tau_re * w_re - tau_im * w_im
            var t_im = tau_re * w_im + tau_im * w_re
            var i = rl
            while i < nrows:
                var v_re = Scalar[dtype](1)
                var v_im = Scalar[dtype](0)
                if i > 0:
                    v_re = v[unsafe_offset=words * (v_off + i * ldv)]
                    comptime if cplx:
                        v_im = v[unsafe_offset=words * (v_off + i * ldv) + 1]
                var e = x_off + i * ldx + c
                comptime if cplx:
                    x[unsafe_offset=words * e]     = x[unsafe_offset=words * e]     - (v_re * t_re - v_im * t_im)
                    x[unsafe_offset=words * e + 1] = x[unsafe_offset=words * e + 1] - (v_re * t_im + v_im * t_re)
                else:
                    x[unsafe_offset=e] = x[unsafe_offset=e] - v_re * t_re
                i += num_lanes
        c0 += cw


def _qr_factor_columns[dtype: DType, cplx: Bool](
    w: MutPointer[Scalar[dtype], MutAnyOrigin],
    w_off: Int,
    ldw: Int,
    mr: Int,
    nc: Int,
    kf: Int,
    tau: MutPointer[Scalar[dtype], MutAnyOrigin],
    tau_off: Int,
    par: Pointer[Scalar[dtype], MutUntrackedOrigin, address_space=AddressSpace.SHARED],
    red_re: Pointer[Scalar[dtype], MutUntrackedOrigin, address_space=AddressSpace.SHARED],
    red_im: Pointer[Scalar[dtype], MutUntrackedOrigin, address_space=AddressSpace.SHARED],
) where dtype.is_floating_point():
    """
    Householder QR factorization (as in ?geqr2) of the first 'kf' columns of the mr x nc submatrix W with entry (i, c) at element offset
    w_off + i*ldw + c, with kf <= min(mr, nc): each reflector is also applied to the remaining columns of the submatrix.
    On exit, the upper triangular part of the first 'kf' columns contains the corresponding entries of R, the entries below the diagonal
    the reflector vectors v_j (without the implicit v_j[j] = 1), and tau[tau_off + j] the scalar factors.
    Must be called by all threads of the block (contains barriers); 'par' is a shared memory array of length 4,
    and 'red_re' and 'red_im' are shared memory arrays of length _block_dim.
    """
    comptime T = _block_dim
    comptime words = 2 if cplx else 1
    var tid = thread_idx.x
    # the loop bounds are the same for all threads of the block
    for j in range(kf):
        # squared norm of W[j+1:mr, j]
        var ssq = Scalar[dtype](0)
        var i = j + 1 + tid
        while i < mr:
            var e = w_off + i * ldw + j
            var x_re = w[unsafe_offset=words * e]
            ssq += x_re * x_re
            comptime if cplx:
                var x_im = w[unsafe_offset=words * e + 1]
                ssq += x_im * x_im
            i += T
        var xnorm2 = block.sum[block_size=T, broadcast=True](ssq)
        if tid == 0:
            # reflector (as in ?larfg): H^H (alpha, x) = (beta, 0) with real beta, and v = (1, x / (alpha - beta))
            var e = w_off + j * ldw + j
            var alpha_re = w[unsafe_offset=words * e]
            var alpha_im = Scalar[dtype](0)
            comptime if cplx:
                alpha_im = w[unsafe_offset=words * e + 1]
            var tau_re = Scalar[dtype](0)
            var tau_im = Scalar[dtype](0)
            var scale_re = Scalar[dtype](0)
            var scale_im = Scalar[dtype](0)
            if xnorm2 != 0 or alpha_im != 0:
                var nrm = sqrt(alpha_re * alpha_re + alpha_im * alpha_im + xnorm2)
                var beta = -nrm if alpha_re >= 0 else nrm
                tau_re = (beta - alpha_re) / beta
                tau_im = -alpha_im / beta
                var d_re = alpha_re - beta
                var d_im = alpha_im
                var dd = d_re * d_re + d_im * d_im
                scale_re = d_re / dd
                scale_im = -d_im / dd
                w[unsafe_offset=words * e] = beta
                comptime if cplx:
                    w[unsafe_offset=words * e + 1] = 0
            # otherwise H = I (tau = 0)
            par[unsafe_offset=0] = tau_re
            par[unsafe_offset=1] = tau_im
            par[unsafe_offset=2] = scale_re
            par[unsafe_offset=3] = scale_im
            tau[unsafe_offset=words * (tau_off + j)] = tau_re
            comptime if cplx:
                tau[unsafe_offset=words * (tau_off + j) + 1] = tau_im
        barrier()
        var tau_re = par[unsafe_offset=0]
        var tau_im = par[unsafe_offset=1]
        var scale_re = par[unsafe_offset=2]
        var scale_im = par[unsafe_offset=3]
        # condition is the same for all threads of the block
        if tau_re != 0 or tau_im != 0:
            # store v[j+1:mr] = x * scale in place of x
            i = j + 1 + tid
            while i < mr:
                var e = w_off + i * ldw + j
                comptime if cplx:
                    var x_re = w[unsafe_offset=2 * e]
                    var x_im = w[unsafe_offset=2 * e + 1]
                    w[unsafe_offset=2 * e]     = x_re * scale_re - x_im * scale_im
                    w[unsafe_offset=2 * e + 1] = x_re * scale_im + x_im * scale_re
                else:
                    w[unsafe_offset=e] = w[unsafe_offset=e] * scale_re
                i += T
            barrier()
            if j + 1 < nc:
                # apply H^H = I - conj(tau) v v^H to W[j:mr, j+1:nc]
                _qr_apply_reflector[dtype, cplx](w, w_off + j * ldw + j + 1, ldw, mr - j, nc - j - 1, w, w_off + j * ldw + j, ldw, tau_re, -tau_im, red_re, red_im)
        # updated entries and the shared parameters are only accessed after all threads have finished the current step
        barrier()


def _qr_batched_kernel[dtype: DType, cplx: Bool, complete: Bool, rq: Bool](
    q: MutPointer[Scalar[dtype], MutAnyOrigin],
    r: MutPointer[Scalar[dtype], MutAnyOrigin],
    w: MutPointer[Scalar[dtype], MutAnyOrigin],
    a: ImmPointer[Scalar[dtype], ImmutAnyOrigin],
    meta: ImmPointer[Int64, ImmutAnyOrigin],
) where dtype.is_floating_point():
    """
    Batched QR decomposition kernel: thread block p decomposes matrix p described by meta[6*p : 6*p + 6] =
    (offset of A_p, offset of Q_p, offset of R_p, offset of the scratch data, m, n), with offsets in units of (real or complex) entries.
    The scratch data consists of a copy of A_p (m x n), in which the reflectors are computed, followed by the min(m, n) factors tau_j.
    If 'rq' is True, the RQ decomposition of the matrix A_p with dimensions (n, m) is computed instead, via the QR decomposition
    of B_p = J A_p^H J (m x n, see the section description above), and the scratch data additionally contains Q'_p (m x l).
    """
    comptime T = _block_dim
    comptime words = 2 if cplx else 1
    var red_re = unsafe_stack_allocation[T, Scalar[dtype], address_space=.SHARED]()
    var red_im = unsafe_stack_allocation[T, Scalar[dtype], address_space=.SHARED]()
    # tau and the scaling factor of the current reflector (computed by thread 0 and shared with all threads)
    var par = unsafe_stack_allocation[4, Scalar[dtype], address_space=.SHARED]()

    var tid = thread_idx.x
    var p = block_idx.x
    var a_off = Int(meta[unsafe_offset=_qr_meta_width * p])
    var q_off = Int(meta[unsafe_offset=_qr_meta_width * p + 1])
    var r_off = Int(meta[unsafe_offset=_qr_meta_width * p + 2])
    var w_off = Int(meta[unsafe_offset=_qr_meta_width * p + 3])
    var m = Int(meta[unsafe_offset=_qr_meta_width * p + 4])
    var n = Int(meta[unsafe_offset=_qr_meta_width * p + 5])
    var k = min(m, n)
    var l = m if complete else k
    var tau_off = w_off + m * n

    # copy A_p (or B_p = J A_p^H J, with A_p: n x m, in the RQ case) into the scratch matrix W
    var idx = tid
    while idx < m * n:
        comptime if rq:
            var i = idx // n
            var j = idx - i * n
            var src = a_off + (n - 1 - j) * m + (m - 1 - i)
            w[unsafe_offset=words * (w_off + idx)] = a[unsafe_offset=words * src]
            comptime if cplx:
                w[unsafe_offset=words * (w_off + idx) + 1] = -a[unsafe_offset=words * src + 1]
        else:
            comptime for c in range(words):
                w[unsafe_offset=words * (w_off + idx) + c] = a[unsafe_offset=words * (a_off + idx) + c]
        idx += T
    barrier()

    # Householder reflectors for all k columns
    _qr_factor_columns[dtype, cplx](w, w_off, n, m, n, k, w, tau_off, par, red_re, red_im)

    # R_p: upper triangular part of W (rows beyond min(m, n) are zero in the complete case);
    # in the RQ case, R_p = J R'_p^H J (n x l) with R'_p (l x n) the upper triangular part of W
    idx = tid
    while idx < l * n:
        var row = idx // n
        var col = idx - row * n
        comptime if rq:
            # entry (i, c) of R_p corresponds to entry (l-1-c, n-1-i) of R'_p
            var i = idx // l
            var c = idx - i * l
            row = l - 1 - c
            col = n - 1 - i
        var dst = r_off + idx
        if col >= row:
            var src = w_off + row * n + col
            r[unsafe_offset=words * dst] = w[unsafe_offset=words * src]
            comptime if cplx:
                comptime if rq:
                    r[unsafe_offset=words * dst + 1] = -w[unsafe_offset=words * src + 1]
                else:
                    r[unsafe_offset=words * dst + 1] = w[unsafe_offset=words * src + 1]
        else:
            comptime for c in range(words):
                r[unsafe_offset=words * dst + c] = 0
        idx += T

    # Q_p: apply the reflectors in reverse order to the first l columns of the identity matrix (as in ?org2r / ?ung2r);
    # in the RQ case, Q'_p is formed in the scratch data and then copied to Q_p = J Q'_p^H J (l x m)
    var qf = q
    var qf_off = q_off
    comptime if rq:
        qf = w
        qf_off = tau_off + k
    idx = tid
    while idx < m * l:
        var row = idx // l
        var col = idx - row * l
        var dst = qf_off + idx
        qf[unsafe_offset=words * dst] = 1 if row == col else 0
        comptime if cplx:
            qf[unsafe_offset=words * dst + 1] = 0
        idx += T
    barrier()
    for jr in range(k):
        var j = k - 1 - jr
        var tau_re = w[unsafe_offset=words * (tau_off + j)]
        var tau_im = Scalar[dtype](0)
        comptime if cplx:
            tau_im = w[unsafe_offset=words * (tau_off + j) + 1]
        # condition is the same for all threads of the block; columns of Q_p before j are not affected by H_j
        if tau_re != 0 or tau_im != 0:
            _qr_apply_reflector[dtype, cplx](qf, qf_off + j * l + j, l, m - j, l - j, w, w_off + j * n + j, n, tau_re, tau_im, red_re, red_im)
        barrier()

    comptime if rq:
        idx = tid
        while idx < l * m:
            var i = idx // m
            var c = idx - i * m
            var src = qf_off + (m - 1 - c) * l + (l - 1 - i)
            q[unsafe_offset=words * (q_off + idx)] = w[unsafe_offset=words * src]
            comptime if cplx:
                q[unsafe_offset=words * (q_off + idx) + 1] = -w[unsafe_offset=words * src + 1]
            idx += T


def _qr_batched[dtype: DType, cplx: Bool, rq: Bool](
    ctx: Handle, complete: Bool, num: Int64, info: Handle, a_mat: Handle, q_mat: Handle, r_mat: Handle,
) raises -> c_int where dtype.is_floating_point():
    """
    Batched QR decomposition (see the section description above); 'dtype' is the real data type of the entries
    (or of their real and imaginary parts if 'cplx' is True). 'info' is a host array of 5 entries per matrix:
    (offset of A_p, offset of Q_p, offset of R_p, m, n), with offsets in units of (real or complex) entries.
    If 'rq' is True, the RQ decompositions A_p = R_p Q_p are computed instead, with 'info' containing the tuples
    (offset of A_p, offset of R_p, offset of Q_p, m, n), and 'r_mat' and 'q_mat' referring to R and Q.
    """
    comptime words = 2 if cplx else 1
    ref context = _context(ctx)
    if num < 0:
        raise Error("number of matrices must be non-negative")
    if num == 0:
        return 0
    if num > Int64(Int32.MAX):
        raise Error("number of matrices exceeds the maximum grid size")
    if not info:
        raise Error("invalid 'info' (NULL pointer)")
    var pi = info.value().unsafe_bitcast[Int64]()
    # validate the descriptions, determine the required extents of A, Q and R, and assign the scratch data
    var a_size = 0
    var q_size = 0
    var r_size = 0
    var w_size = 0
    var meta = List[Int64](capacity=_qr_meta_width * Int(num))
    for p in range(Int(num)):
        var a_off = Int(pi[unsafe_offset=5 * p])
        var q_off = Int(pi[unsafe_offset=5 * p + 1])
        var r_off = Int(pi[unsafe_offset=5 * p + 2])
        var m = Int(pi[unsafe_offset=5 * p + 3])
        var n = Int(pi[unsafe_offset=5 * p + 4])
        comptime if rq:
            # swap the offsets of R and Q, and decompose B = J A^H J with dimensions (n, m)
            swap(q_off, r_off)
            swap(m, n)
        if a_off < 0 or q_off < 0 or r_off < 0 or m <= 0 or n <= 0:
            raise Error("invalid description of matrix ", p)
        var k = min(m, n)
        var l = m if complete else k
        a_size = max(a_size, a_off + m * n)
        q_size = max(q_size, q_off + m * l)
        r_size = max(r_size, r_off + l * n)
        meta.append(Int64(a_off))
        meta.append(Int64(q_off))
        meta.append(Int64(r_off))
        meta.append(Int64(w_size))
        meta.append(Int64(m))
        meta.append(Int64(n))
        w_size += m * n + k
        comptime if rq:
            w_size += m * l
    var a_buf = _borrow_buffer[dtype](context, a_mat, words * a_size)
    var q_buf = _borrow_buffer[dtype](context, q_mat, words * q_size)
    var r_buf = _borrow_buffer[dtype](context, r_mat, words * r_size)
    # scratch data and metadata in temporary GPU buffers (released in stream order after the kernel)
    var w_buf = context.enqueue_create_buffer[dtype](words * w_size)
    var meta_buf = context.enqueue_create_buffer[DType.int64](len(meta))
    context.enqueue_copy(meta_buf, meta.unsafe_ptr())
    if complete:
        context.enqueue_function[_qr_batched_kernel[dtype, cplx, True, rq]](
            q_buf, r_buf, w_buf, a_buf, meta_buf, grid_dim=Int(num), block_dim=_block_dim)
    else:
        context.enqueue_function[_qr_batched_kernel[dtype, cplx, False, rq]](
            q_buf, r_buf, w_buf, a_buf, meta_buf, grid_dim=Int(num), block_dim=_block_dim)
    return 0


@export("mojo_gpu_qr_batched")
def qr_batched(ctx: Handle, dtype: c_int, complete: c_int, num: Int64, info: Handle, a: Handle, q: Handle, r: Handle) abi("C") -> c_int:
    """
    Batched QR decomposition A_p = Q_p R_p, dispatched according to the numeric data type 'dtype';
    see the section description above and 'gpu_linalg.h' for the layout of 'info'.
    """
    var cm = complete != 0
    try:
        if dtype == CT_SINGLE_REAL:
            return _qr_batched[DType.float32, False, False](ctx, cm, num, info, a, q, r)
        if dtype == CT_DOUBLE_REAL:
            return _qr_batched[DType.float64, False, False](ctx, cm, num, info, a, q, r)
        if dtype == CT_SINGLE_COMPLEX:
            return _qr_batched[DType.float32, True, False](ctx, cm, num, info, a, q, r)
        if dtype == CT_DOUBLE_COMPLEX:
            return _qr_batched[DType.float64, True, False](ctx, cm, num, info, a, q, r)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU QR decomposition failed:", e)
        return -1


@export("mojo_gpu_rq_batched")
def rq_batched(ctx: Handle, dtype: c_int, complete: c_int, num: Int64, info: Handle, a: Handle, r: Handle, q: Handle) abi("C") -> c_int:
    """
    Batched RQ decomposition A_p = R_p Q_p, dispatched according to the numeric data type 'dtype';
    see the section description above and 'gpu_linalg.h' for the layout of 'info'.
    """
    var cm = complete != 0
    try:
        if dtype == CT_SINGLE_REAL:
            return _qr_batched[DType.float32, False, True](ctx, cm, num, info, a, q, r)
        if dtype == CT_DOUBLE_REAL:
            return _qr_batched[DType.float64, False, True](ctx, cm, num, info, a, q, r)
        if dtype == CT_SINGLE_COMPLEX:
            return _qr_batched[DType.float32, True, True](ctx, cm, num, info, a, q, r)
        if dtype == CT_DOUBLE_COMPLEX:
            return _qr_batched[DType.float64, True, True](ctx, cm, num, info, a, q, r)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU RQ decomposition failed:", e)
        return -1


# ________________________________________________________________________________________________________________________
#
# blocked QR decomposition
#
# QR (and, via the reduction described above, RQ) decomposition A = Q R of a single larger m x n matrix (row-major) with the same conventions as above, using the blocked
# Householder algorithm (as in LAPACK ?geqrf): panels of _qr_panel_width columns are factorized column by column, and
# the product of the reflectors of a panel is represented in the compact WY form H_0 ... H_{b-1} = I - V T V^H (as in ?larft),
# with V: (m - j0) x b unit lower triangular and T: b x b upper triangular. The trailing matrix C is then updated by
# C <- (I - V T V^H)^H C = C - V (T^H (V^H C)), and Q is formed by applying the blocks I - V T V^H in reverse order to
# the identity matrix. These updates (most of the floating-point operations) are performed by tiled matrix multiplication kernels
# operating directly on the submatrices (with leading dimension), V being read from the factorized matrix.
#
# Since a single thread block cannot hide the memory latency for tall matrices, the work is distributed over row chunks:
# short panels are factorized by a single thread block, while tall panels use two multi-block kernel launches per column
# (partial inner products of the column with the panel, followed by the reflector update), and the products V^H C and
# the Gram matrix V^H V (from which T is computed) are split into partial products over row chunks, summed by the subsequent kernel.
#

comptime _qr_panel_width = 32

# number of thread blocks to aim for in the matrix products V^H C of tall matrices (split into row chunks),
# and minimum number of rows per chunk
comptime _qr_target_blocks = 128
comptime _qr_min_chunk_rows = 128

# panels with at least this number of rows are factorized by multiple thread blocks (two kernel launches per column),
# using at most _qr_max_panel_chunks row chunks
comptime _qr_multiblock_panel_rows = 512
comptime _qr_max_panel_chunks = 64


def _qr_v_entry[dtype: DType, cplx: Bool](
    v: MutPointer[Scalar[dtype], MutAnyOrigin], v_off: Int, ldv: Int, r: Int, i: Int, mr: Int, b: Int,
) -> SIMD[dtype, 2]:
    """
    Entry (r, i) of the unit lower triangular matrix V (mr x b) of reflector vectors, stored below the diagonal
    at element offset v_off + r*ldv + i (zero outside of the matrix dimensions), as (real, imaginary) pair.
    """
    comptime words = 2 if cplx else 1
    var val = SIMD[dtype, 2](0)
    if r >= mr or i >= b or r < i:
        return val
    if r == i:
        val[0] = 1
        return val
    var e = v_off + r * ldv + i
    val[0] = v[unsafe_offset=words * e]
    comptime if cplx:
        val[1] = v[unsafe_offset=words * e + 1]
    return val


def _qr_panel_kernel[dtype: DType, cplx: Bool](
    w: MutPointer[Scalar[dtype], MutAnyOrigin],
    tau: MutPointer[Scalar[dtype], MutAnyOrigin],
    j0_dev: Int64,
    b_dev: Int64,
    m_dev: Int64,
    n_dev: Int64,
) where dtype.is_floating_point():
    """
    Factorize the panel W[j0:m, j0:j0+b] of the m x n matrix W (single thread block), storing the factors tau_j at tau[j0 + j].
    """
    comptime T = _block_dim
    var red_re = unsafe_stack_allocation[T, Scalar[dtype], address_space=.SHARED]()
    var red_im = unsafe_stack_allocation[T, Scalar[dtype], address_space=.SHARED]()
    var par = unsafe_stack_allocation[4, Scalar[dtype], address_space=.SHARED]()
    var j0 = Int(j0_dev)
    var b = Int(b_dev)
    var m = Int(m_dev)
    var n = Int(n_dev)
    _qr_factor_columns[dtype, cplx](w, j0 * n + j0, n, m - j0, b, b, tau, j0, par, red_re, red_im)


def _qr_col_dot_kernel[dtype: DType, cplx: Bool](
    part: MutPointer[Scalar[dtype], MutAnyOrigin],
    w: MutPointer[Scalar[dtype], MutAnyOrigin],
    w_off_dev: Int64,
    ldw_dev: Int64,
    mr_dev: Int64,
    j_dev: Int64,
    b_dev: Int64,
    rows_chunk_dev: Int64,
):
    """
    First step of the multi-block factorization of column j of the mr x b panel W (entry (r, c) at element offset w_off + r*ldw + c):
    partial sums over chunks of 'rows_chunk' rows (chunk index k = block_idx.x) of s_c = sum_{r >= j} conj(W[r, j]) W[r, c]
    for j < c < b, and of the squared norm s_j = sum_{r > j} |W[r, j]|^2, stored at part[k*_qr_panel_width + c].
    Block 0 additionally copies the row W[j, j:b] to part[num_blocks*_qr_panel_width + c].
    """
    comptime T = _block_dim
    comptime NB = _qr_panel_width
    comptime words = 2 if cplx else 1
    var red_re = unsafe_stack_allocation[T, Scalar[dtype], address_space=.SHARED]()
    var red_im = unsafe_stack_allocation[T, Scalar[dtype], address_space=.SHARED]()
    var w_off = Int(w_off_dev)
    var ldw = Int(ldw_dev)
    var mr = Int(mr_dev)
    var j = Int(j_dev)
    var b = Int(b_dev)
    var rows_chunk = Int(rows_chunk_dev)
    var tid = thread_idx.x
    var chunk = block_idx.x
    var cw = b - j
    var num_lanes = 1
    while 2 * num_lanes * cw <= T:
        num_lanes *= 2
    var rl = tid // cw
    var cl = tid - rl * cw
    var active = rl < num_lanes
    var c = j + cl
    var s_re = Scalar[dtype](0)
    var s_im = Scalar[dtype](0)
    if active:
        var r = max(chunk * rows_chunk, j) + rl
        var r_end = min(mr, (chunk + 1) * rows_chunk)
        while r < r_end:
            if c > j or r > j:
                var ex = w_off + r * ldw + j
                var ec = w_off + r * ldw + c
                var x_re = w[unsafe_offset=words * ex]
                var y_re = w[unsafe_offset=words * ec]
                comptime if cplx:
                    var x_im = w[unsafe_offset=words * ex + 1]
                    var y_im = w[unsafe_offset=words * ec + 1]
                    s_re += x_re * y_re + x_im * y_im
                    s_im += x_re * y_im - x_im * y_re
                else:
                    s_re += x_re * y_re
            r += num_lanes
    red_re[unsafe_offset=tid] = s_re
    red_im[unsafe_offset=tid] = s_im
    barrier()
    var s = num_lanes // 2
    while s > 0:
        if active and rl < s:
            red_re[unsafe_offset=tid] = red_re[unsafe_offset=tid] + red_re[unsafe_offset=tid + s * cw]
            red_im[unsafe_offset=tid] = red_im[unsafe_offset=tid] + red_im[unsafe_offset=tid + s * cw]
        barrier()
        s //= 2
    if tid < cw:
        var pe = chunk * NB + c
        part[unsafe_offset=words * pe] = red_re[unsafe_offset=tid]
        comptime if cplx:
            part[unsafe_offset=words * pe + 1] = red_im[unsafe_offset=tid]
        if chunk == 0:
            var pr = grid_dim.x * NB + c
            var e = w_off + j * ldw + c
            part[unsafe_offset=words * pr] = w[unsafe_offset=words * e]
            comptime if cplx:
                part[unsafe_offset=words * pr + 1] = w[unsafe_offset=words * e + 1]


def _qr_col_update_kernel[dtype: DType, cplx: Bool](
    w: MutPointer[Scalar[dtype], MutAnyOrigin],
    tau: MutPointer[Scalar[dtype], MutAnyOrigin],
    part: MutPointer[Scalar[dtype], MutAnyOrigin],
    w_off_dev: Int64,
    ldw_dev: Int64,
    mr_dev: Int64,
    j_dev: Int64,
    b_dev: Int64,
    rows_chunk_dev: Int64,
    tau_off_dev: Int64,
) where dtype.is_floating_point():
    """
    Second step of the multi-block factorization of column j of the panel W (see '_qr_col_dot_kernel', same grid): each block
    sums the partial results, determines the reflector (as in ?larfg, with factor stored at tau[tau_off + j]), and updates
    its chunk of rows: W[r, c] -= conj(tau) v_r (v^H W[:, c]) for j < c < b, using v^H W[:, c] = (s_c - beta W[j, c]) / conj(alpha - beta),
    and then stores v_r = W[r, j] / (alpha - beta) for r > j and W[j, j] = beta.
    """
    comptime T = _block_dim
    comptime NB = _qr_panel_width
    comptime words = 2 if cplx else 1
    var par = unsafe_stack_allocation[4, Scalar[dtype], address_space=.SHARED]()
    var sc_re = unsafe_stack_allocation[NB, Scalar[dtype], address_space=.SHARED]()
    var sc_im = unsafe_stack_allocation[NB, Scalar[dtype], address_space=.SHARED]()
    var w_off = Int(w_off_dev)
    var ldw = Int(ldw_dev)
    var mr = Int(mr_dev)
    var j = Int(j_dev)
    var b = Int(b_dev)
    var rows_chunk = Int(rows_chunk_dev)
    var tau_off = Int(tau_off_dev)
    var tid = thread_idx.x
    var chunk = block_idx.x
    var num_chunks = grid_dim.x
    var cw = b - j

    # sums of the partial results
    if tid < cw:
        var acc_re = Scalar[dtype](0)
        var acc_im = Scalar[dtype](0)
        for kc in range(num_chunks):
            var pe = kc * NB + j + tid
            acc_re += part[unsafe_offset=words * pe]
            comptime if cplx:
                acc_im += part[unsafe_offset=words * pe + 1]
        sc_re[unsafe_offset=tid] = acc_re
        sc_im[unsafe_offset=tid] = acc_im
    barrier()
    if tid == 0:
        var xnorm2 = sc_re[unsafe_offset=0]
        var pa = num_chunks * NB + j
        var alpha_re = part[unsafe_offset=words * pa]
        var alpha_im = Scalar[dtype](0)
        comptime if cplx:
            alpha_im = part[unsafe_offset=words * pa + 1]
        var tau_re = Scalar[dtype](0)
        var tau_im = Scalar[dtype](0)
        var scale_re = Scalar[dtype](0)
        var scale_im = Scalar[dtype](0)
        var beta = alpha_re
        if xnorm2 != 0 or alpha_im != 0:
            var nrm = sqrt(alpha_re * alpha_re + alpha_im * alpha_im + xnorm2)
            beta = -nrm if alpha_re >= 0 else nrm
            tau_re = (beta - alpha_re) / beta
            tau_im = -alpha_im / beta
            var d_re = alpha_re - beta
            var d_im = alpha_im
            var dd = d_re * d_re + d_im * d_im
            scale_re = d_re / dd
            scale_im = -d_im / dd
        par[unsafe_offset=0] = tau_re
        par[unsafe_offset=1] = tau_im
        par[unsafe_offset=2] = scale_re
        par[unsafe_offset=3] = scale_im
        sc_re[unsafe_offset=0] = beta
        if chunk == 0:
            tau[unsafe_offset=words * (tau_off + j)] = tau_re
            comptime if cplx:
                tau[unsafe_offset=words * (tau_off + j) + 1] = tau_im
    barrier()
    var tau_re = par[unsafe_offset=0]
    var tau_im = par[unsafe_offset=1]
    var scale_re = par[unsafe_offset=2]
    var scale_im = par[unsafe_offset=3]
    var beta = sc_re[unsafe_offset=0]
    # condition is the same for all threads of the block
    if tau_re == 0 and tau_im == 0:
        return
    # t_c = conj(tau) conj(scale) (s_c - beta W[j, c]) for j < c < b (stored in place of s_c)
    if tid > 0 and tid < cw:
        var pr = num_chunks * NB + j + tid
        var u_re = sc_re[unsafe_offset=tid] - beta * part[unsafe_offset=words * pr]
        var u_im = Scalar[dtype](0)
        comptime if cplx:
            u_im = sc_im[unsafe_offset=tid] - beta * part[unsafe_offset=words * pr + 1]
        # z = conj(scale) u
        var z_re = scale_re * u_re + scale_im * u_im
        var z_im = scale_re * u_im - scale_im * u_re
        # t = conj(tau) z
        sc_re[unsafe_offset=tid] = tau_re * z_re + tau_im * z_im
        sc_im[unsafe_offset=tid] = tau_re * z_im - tau_im * z_re
    barrier()

    var r_begin = max(chunk * rows_chunk, j)
    var r_end = min(mr, (chunk + 1) * rows_chunk)
    if cw > 1:
        # rank-one update of the columns j < c < b (consecutive threads handle consecutive columns)
        var cu = cw - 1
        var num_lanes = T // cu
        var rl = tid // cu
        var cl = tid - rl * cu
        if rl < num_lanes:
            var c = j + 1 + cl
            var t_re = sc_re[unsafe_offset=1 + cl]
            var t_im = sc_im[unsafe_offset=1 + cl]
            var r = r_begin + rl
            while r < r_end:
                var v_re = Scalar[dtype](1)
                var v_im = Scalar[dtype](0)
                if r > j:
                    var ex = w_off + r * ldw + j
                    var x_re = w[unsafe_offset=words * ex]
                    comptime if cplx:
                        var x_im = w[unsafe_offset=words * ex + 1]
                        v_re = x_re * scale_re - x_im * scale_im
                        v_im = x_re * scale_im + x_im * scale_re
                    else:
                        v_re = x_re * scale_re
                var e = w_off + r * ldw + c
                comptime if cplx:
                    w[unsafe_offset=2 * e]     = w[unsafe_offset=2 * e]     - (v_re * t_re - v_im * t_im)
                    w[unsafe_offset=2 * e + 1] = w[unsafe_offset=2 * e + 1] - (v_re * t_im + v_im * t_re)
                else:
                    w[unsafe_offset=e] = w[unsafe_offset=e] - v_re * t_re
                r += num_lanes
        # column j must be read by all threads before it is overwritten
        barrier()
    # reflector vector and beta in column j
    var r = r_begin + tid
    while r < r_end:
        var e = w_off + r * ldw + j
        if r == j:
            w[unsafe_offset=words * e] = beta
            comptime if cplx:
                w[unsafe_offset=words * e + 1] = 0
        else:
            comptime if cplx:
                var x_re = w[unsafe_offset=2 * e]
                var x_im = w[unsafe_offset=2 * e + 1]
                w[unsafe_offset=2 * e]     = x_re * scale_re - x_im * scale_im
                w[unsafe_offset=2 * e + 1] = x_re * scale_im + x_im * scale_re
            else:
                w[unsafe_offset=e] = w[unsafe_offset=e] * scale_re
        r += T


def _qr_larft_kernel[dtype: DType, cplx: Bool](
    t: MutPointer[Scalar[dtype], MutAnyOrigin],
    g: MutPointer[Scalar[dtype], MutAnyOrigin],
    tau: MutPointer[Scalar[dtype], MutAnyOrigin],
    j0_dev: Int64,
    b_dev: Int64,
    num_chunks_dev: Int64,
    t_off_dev: Int64,
):
    """
    Compute the upper triangular b x b matrix T of the compact WY representation (as in ?larft, forward and column-wise)
    of the panel reflectors with factors tau[j0:j0+b] (single thread block), from the Gram matrix G = V^H V given as the sum
    of the 'num_chunks' partial products G_k: b x b (row-major, stored consecutively in 'g'), via T[i, i] = tau_i and
    T[0:i, i] = -tau_i T[0:i, 0:i] G[0:i, i]. T is stored with row stride _qr_panel_width at element offset 't_off' in 't'.
    """
    comptime T = _block_dim
    comptime NB = _qr_panel_width
    comptime words = 2 if cplx else 1
    var g_re = unsafe_stack_allocation[NB * NB, Scalar[dtype], address_space=.SHARED]()
    var g_im = unsafe_stack_allocation[NB * NB, Scalar[dtype], address_space=.SHARED]()
    var ts_re = unsafe_stack_allocation[NB * NB, Scalar[dtype], address_space=.SHARED]()
    var ts_im = unsafe_stack_allocation[NB * NB, Scalar[dtype], address_space=.SHARED]()

    var tid = thread_idx.x
    var j0 = Int(j0_dev)
    var b = Int(b_dev)
    var num_chunks = Int(num_chunks_dev)
    var t_off = Int(t_off_dev)

    var e = tid
    while e < NB * NB:
        var s = e // NB
        var i = e - s * NB
        var acc_re = Scalar[dtype](0)
        var acc_im = Scalar[dtype](0)
        if s < b and i < b:
            for kc in range(num_chunks):
                var ge = (kc * b + s) * b + i
                acc_re += g[unsafe_offset=words * ge]
                comptime if cplx:
                    acc_im += g[unsafe_offset=words * ge + 1]
        g_re[unsafe_offset=e] = acc_re
        g_im[unsafe_offset=e] = acc_im
        ts_re[unsafe_offset=e] = 0
        ts_im[unsafe_offset=e] = 0
        e += T
    barrier()

    for i in range(b):
        var tau_re = tau[unsafe_offset=words * (j0 + i)]
        var tau_im = Scalar[dtype](0)
        comptime if cplx:
            tau_im = tau[unsafe_offset=words * (j0 + i) + 1]
        if tid < i:
            var r = tid
            var acc_re = Scalar[dtype](0)
            var acc_im = Scalar[dtype](0)
            for s in range(r, i):
                var x_re = ts_re[unsafe_offset=r * NB + s]
                var x_im = ts_im[unsafe_offset=r * NB + s]
                var y_re = g_re[unsafe_offset=s * NB + i]
                var y_im = g_im[unsafe_offset=s * NB + i]
                acc_re += x_re * y_re - x_im * y_im
                acc_im += x_re * y_im + x_im * y_re
            ts_re[unsafe_offset=r * NB + i] = -(tau_re * acc_re - tau_im * acc_im)
            ts_im[unsafe_offset=r * NB + i] = -(tau_re * acc_im + tau_im * acc_re)
        if tid == 0:
            ts_re[unsafe_offset=i * NB + i] = tau_re
            ts_im[unsafe_offset=i * NB + i] = tau_im
        # column i is completed before it is used in the next step
        barrier()

    e = tid
    while e < NB * NB:
        t[unsafe_offset=words * (t_off + e)] = ts_re[unsafe_offset=e]
        comptime if cplx:
            t[unsafe_offset=words * (t_off + e) + 1] = ts_im[unsafe_offset=e]
        e += T


def _qr_wy_x_kernel[dtype: DType, cplx: Bool, gram: Bool](
    x: MutPointer[Scalar[dtype], MutAnyOrigin],
    c: MutPointer[Scalar[dtype], MutAnyOrigin],
    v: MutPointer[Scalar[dtype], MutAnyOrigin],
    c_off_dev: Int64,
    ldc_dev: Int64,
    v_off_dev: Int64,
    ldv_dev: Int64,
    mr_dev: Int64,
    nc_dev: Int64,
    b_dev: Int64,
    tiles_n_dev: Int64,
    rows_chunk_dev: Int64,
):
    """
    Partial products X_k = V[rows_k, :]^H C[rows_k, :] over chunks of 'rows_chunk' consecutive rows (chunk index k = block_idx.y),
    with V: mr x b (see '_qr_v_entry'), C: mr x nc with entry (r, col) at element offset c_off + r*ldc + col, or C = V (nc = b)
    if 'gram' is True, and X_k: b x nc (row-major) stored at element offset k*b*nc in 'x'. Each thread block computes a tile of X_k,
    staging tiles of V and C in shared memory.
    """
    comptime TT = _cgemm_tile
    comptime words = 2 if cplx else 1
    var vs_re = unsafe_stack_allocation[TT * TT, Scalar[dtype], address_space=.SHARED]()
    var vs_im = unsafe_stack_allocation[TT * TT, Scalar[dtype], address_space=.SHARED]()
    var cs_re = unsafe_stack_allocation[TT * TT, Scalar[dtype], address_space=.SHARED]()
    var cs_im = unsafe_stack_allocation[TT * TT, Scalar[dtype], address_space=.SHARED]()

    var c_off = Int(c_off_dev)
    var ldc = Int(ldc_dev)
    var v_off = Int(v_off_dev)
    var ldv = Int(ldv_dev)
    var mr = Int(mr_dev)
    var nc = Int(nc_dev)
    var b = Int(b_dev)
    var tiles_n = Int(tiles_n_dev)
    var rows_chunk = Int(rows_chunk_dev)
    var chunk = block_idx.y
    var r_end = min(mr, (chunk + 1) * rows_chunk)
    var tx = thread_idx.x
    var ty = thread_idx.y
    var tile = block_idx.x
    var ti = tile // tiles_n
    var tj = tile - ti * tiles_n
    var row = ti * TT + ty
    var col = tj * TT + tx

    var acc_re = Scalar[dtype](0)
    var acc_im = Scalar[dtype](0)
    # the loop bounds are the same for all threads of the block (required for the barriers)
    var r0 = chunk * rows_chunk
    while r0 < r_end:
        var r = r0 + ty
        var vv = _qr_v_entry[dtype, cplx](v, v_off, ldv, r, ti * TT + tx, r_end, b)
        vs_re[unsafe_offset=ty * TT + tx] = vv[0]
        vs_im[unsafe_offset=ty * TT + tx] = vv[1]
        var c_re = Scalar[dtype](0)
        var c_im = Scalar[dtype](0)
        comptime if gram:
            var cv = _qr_v_entry[dtype, cplx](v, v_off, ldv, r, col, r_end, b)
            c_re = cv[0]
            c_im = cv[1]
        else:
            if r < r_end and col < nc:
                var src = c_off + r * ldc + col
                c_re = c[unsafe_offset=words * src]
                comptime if cplx:
                    c_im = c[unsafe_offset=words * src + 1]
        cs_re[unsafe_offset=ty * TT + tx] = c_re
        cs_im[unsafe_offset=ty * TT + tx] = c_im
        barrier()
        comptime for rr in range(TT):
            var a_re = vs_re[unsafe_offset=rr * TT + ty]
            var y_re = cs_re[unsafe_offset=rr * TT + tx]
            comptime if cplx:
                var a_im = vs_im[unsafe_offset=rr * TT + ty]
                var y_im = cs_im[unsafe_offset=rr * TT + tx]
                # conj(a) * y
                acc_re += a_re * y_re + a_im * y_im
                acc_im += a_re * y_im - a_im * y_re
            else:
                acc_re += a_re * y_re
        barrier()
        r0 += TT

    if row < b and col < nc:
        var dst = (chunk * b + row) * nc + col
        x[unsafe_offset=words * dst] = acc_re
        comptime if cplx:
            x[unsafe_offset=words * dst + 1] = acc_im


def _qr_wy_y_kernel[dtype: DType, cplx: Bool, adjoint_t: Bool](
    y: MutPointer[Scalar[dtype], MutAnyOrigin],
    x: MutPointer[Scalar[dtype], MutAnyOrigin],
    t: MutPointer[Scalar[dtype], MutAnyOrigin],
    t_off_dev: Int64,
    b_dev: Int64,
    nc_dev: Int64,
    num_chunks_dev: Int64,
):
    """
    Y = op(T) X with op(T) = T^H if 'adjoint_t' is True and op(T) = T otherwise, where T: b x b is stored with row stride
    _qr_panel_width at element offset 't_off', X = sum_k X_k is the sum of the 'num_chunks' partial products X_k: b x nc
    (row-major, stored consecutively), and Y: b x nc (row-major); one thread per entry of Y.
    """
    comptime NB = _qr_panel_width
    comptime words = 2 if cplx else 1
    var t_off = Int(t_off_dev)
    var b = Int(b_dev)
    var nc = Int(nc_dev)
    var num_chunks = Int(num_chunks_dev)
    var idx = global_idx.x
    if idx >= b * nc:
        return
    var i = idx // nc
    var col = idx - i * nc
    var acc_re = Scalar[dtype](0)
    var acc_im = Scalar[dtype](0)
    for s in range(b):
        var te: Int
        comptime if adjoint_t:
            te = t_off + s * NB + i
        else:
            te = t_off + i * NB + s
        var t_re = t[unsafe_offset=words * te]
        var x_re = Scalar[dtype](0)
        var x_im = Scalar[dtype](0)
        for kc in range(num_chunks):
            var xe = (kc * b + s) * nc + col
            x_re += x[unsafe_offset=words * xe]
            comptime if cplx:
                x_im += x[unsafe_offset=words * xe + 1]
        comptime if cplx:
            var t_im = t[unsafe_offset=words * te + 1]
            comptime if adjoint_t:
                t_im = -t_im
            acc_re += t_re * x_re - t_im * x_im
            acc_im += t_re * x_im + t_im * x_re
        else:
            acc_re += t_re * x_re
    y[unsafe_offset=words * idx] = acc_re
    comptime if cplx:
        y[unsafe_offset=words * idx + 1] = acc_im


def _qr_wy_update_kernel[dtype: DType, cplx: Bool](
    c: MutPointer[Scalar[dtype], MutAnyOrigin],
    v: MutPointer[Scalar[dtype], MutAnyOrigin],
    y: MutPointer[Scalar[dtype], MutAnyOrigin],
    c_off_dev: Int64,
    ldc_dev: Int64,
    v_off_dev: Int64,
    ldv_dev: Int64,
    mr_dev: Int64,
    nc_dev: Int64,
    b_dev: Int64,
    tiles_n_dev: Int64,
):
    """
    C <- C - V Y, with V: mr x b (see '_qr_v_entry'), Y: b x nc (row-major) and C: mr x nc with entry (r, col) at element offset
    c_off + r*ldc + col. Each thread block updates a tile of C, staging tiles of V and Y in shared memory.
    """
    comptime TT = _cgemm_tile
    comptime words = 2 if cplx else 1
    var vs_re = unsafe_stack_allocation[TT * TT, Scalar[dtype], address_space=.SHARED]()
    var vs_im = unsafe_stack_allocation[TT * TT, Scalar[dtype], address_space=.SHARED]()
    var ys_re = unsafe_stack_allocation[TT * TT, Scalar[dtype], address_space=.SHARED]()
    var ys_im = unsafe_stack_allocation[TT * TT, Scalar[dtype], address_space=.SHARED]()

    var c_off = Int(c_off_dev)
    var ldc = Int(ldc_dev)
    var v_off = Int(v_off_dev)
    var ldv = Int(ldv_dev)
    var mr = Int(mr_dev)
    var nc = Int(nc_dev)
    var b = Int(b_dev)
    var tiles_n = Int(tiles_n_dev)
    var tx = thread_idx.x
    var ty = thread_idx.y
    var tile = block_idx.x
    var ti = tile // tiles_n
    var tj = tile - ti * tiles_n
    var row = ti * TT + ty
    var col = tj * TT + tx

    var acc_re = Scalar[dtype](0)
    var acc_im = Scalar[dtype](0)
    # the loop bounds are the same for all threads of the block (required for the barriers)
    var i0 = 0
    while i0 < b:
        var vv = _qr_v_entry[dtype, cplx](v, v_off, ldv, row, i0 + tx, mr, b)
        vs_re[unsafe_offset=ty * TT + tx] = vv[0]
        vs_im[unsafe_offset=ty * TT + tx] = vv[1]
        var y_re = Scalar[dtype](0)
        var y_im = Scalar[dtype](0)
        if i0 + ty < b and col < nc:
            var src = (i0 + ty) * nc + col
            y_re = y[unsafe_offset=words * src]
            comptime if cplx:
                y_im = y[unsafe_offset=words * src + 1]
        ys_re[unsafe_offset=ty * TT + tx] = y_re
        ys_im[unsafe_offset=ty * TT + tx] = y_im
        barrier()
        comptime for ii in range(TT):
            var a_re = vs_re[unsafe_offset=ty * TT + ii]
            var z_re = ys_re[unsafe_offset=ii * TT + tx]
            comptime if cplx:
                var a_im = vs_im[unsafe_offset=ty * TT + ii]
                var z_im = ys_im[unsafe_offset=ii * TT + tx]
                acc_re += a_re * z_re - a_im * z_im
                acc_im += a_re * z_im + a_im * z_re
            else:
                acc_re += a_re * z_re
        barrier()
        i0 += TT

    if row < mr and col < nc:
        var dst = c_off + row * ldc + col
        c[unsafe_offset=words * dst] = c[unsafe_offset=words * dst] - acc_re
        comptime if cplx:
            c[unsafe_offset=words * dst + 1] = c[unsafe_offset=words * dst + 1] - acc_im


def _qr_extract_r_kernel[dtype: DType, cplx: Bool](
    r: MutPointer[Scalar[dtype], MutAnyOrigin],
    w: MutPointer[Scalar[dtype], MutAnyOrigin],
    l_dev: Int64,
    n_dev: Int64,
):
    """
    R (l x n) <- upper triangular part of the first l rows of the factorized matrix W (m x n), zero below the diagonal.
    """
    comptime words = 2 if cplx else 1
    var l = Int(l_dev)
    var n = Int(n_dev)
    var idx = global_idx.x
    if idx >= l * n:
        return
    var row = idx // n
    var col = idx - row * n
    comptime for c in range(words):
        r[unsafe_offset=words * idx + c] = w[unsafe_offset=words * idx + c] if col >= row else 0


def _qr_flip_adjoint_kernel[dtype: DType, cplx: Bool](
    dst: MutPointer[Scalar[dtype], MutAnyOrigin],
    src: MutPointer[Scalar[dtype], MutAnyOrigin],
    rows_dev: Int64,
    cols_dev: Int64,
    tiles_dev: Int64,
):
    """
    D (cols x rows) <- J S^H J for S: rows x cols, i.e., D[i, j] = conj(S[rows-1-j, cols-1-i]). Each thread block handles a tile
    of D (with 'tiles' tiles per row of D), staged in shared memory such that both the reads of S and the writes of D are coalesced.
    """
    comptime TT = _cgemm_tile
    comptime words = 2 if cplx else 1
    # padded row length to avoid shared memory bank conflicts
    var ts_re = unsafe_stack_allocation[TT * (TT + 1), Scalar[dtype], address_space=.SHARED]()
    var ts_im = unsafe_stack_allocation[TT * (TT + 1), Scalar[dtype], address_space=.SHARED]()
    var rows = Int(rows_dev)
    var cols = Int(cols_dev)
    var tiles = Int(tiles_dev)
    var tx = thread_idx.x
    var ty = thread_idx.y
    var bi = block_idx.x // tiles
    var bj = block_idx.x - bi * tiles
    # load: consecutive threads read consecutive entries of a row of S, i.e., decreasing rows i of D
    var i = bi * TT + (TT - 1 - tx)
    var j = bj * TT + ty
    if i < cols and j < rows:
        var e = (rows - 1 - j) * cols + (cols - 1 - i)
        ts_re[unsafe_offset=ty * (TT + 1) + tx] = src[unsafe_offset=words * e]
        comptime if cplx:
            ts_im[unsafe_offset=ty * (TT + 1) + tx] = -src[unsafe_offset=words * e + 1]
    barrier()
    # store: consecutive threads write consecutive entries of a row of D
    i = bi * TT + ty
    j = bj * TT + tx
    if i < cols and j < rows:
        var t = tx * (TT + 1) + (TT - 1 - ty)
        var idx = i * rows + j
        dst[unsafe_offset=words * idx] = ts_re[unsafe_offset=t]
        comptime if cplx:
            dst[unsafe_offset=words * idx + 1] = ts_im[unsafe_offset=t]


def _qr_flip_adjoint[dtype: DType, cplx: Bool](
    context: DeviceContext, dst_buf: DeviceBuffer[dtype], src_buf: DeviceBuffer[dtype], rows: Int, cols: Int,
) raises:
    """
    Enqueue D (cols x rows) <- J S^H J for S: rows x cols (see '_qr_flip_adjoint_kernel').
    """
    comptime TT = _cgemm_tile
    var tiles_i = (cols + TT - 1) // TT
    var tiles_j = (rows + TT - 1) // TT
    context.enqueue_function[_qr_flip_adjoint_kernel[dtype, cplx]](
        dst_buf, src_buf, Int64(rows), Int64(cols), Int64(tiles_j), grid_dim=tiles_i * tiles_j, block_dim=(TT, TT))


def _qr_identity_kernel[dtype: DType, cplx: Bool](
    q: MutPointer[Scalar[dtype], MutAnyOrigin],
    m_dev: Int64,
    l_dev: Int64,
):
    """
    Q (m x l) <- first l columns of the m x m identity matrix.
    """
    comptime words = 2 if cplx else 1
    var m = Int(m_dev)
    var l = Int(l_dev)
    var idx = global_idx.x
    if idx >= m * l:
        return
    var row = idx // l
    var col = idx - row * l
    q[unsafe_offset=words * idx] = 1 if row == col else 0
    comptime if cplx:
        q[unsafe_offset=words * idx + 1] = 0


def _qr_row_chunks(mr: Int, tiles: Int) -> Int:
    """
    Number of rows per chunk for the partial products V^H C of '_qr_wy_x_kernel' with 'tiles' output tiles: tall matrices
    are split into chunks (of at least _qr_min_chunk_rows rows) such that about _qr_target_blocks thread blocks are launched.
    """
    comptime TT = _cgemm_tile
    var num_chunks = max(1, min((_qr_target_blocks + tiles - 1) // tiles, mr // _qr_min_chunk_rows))
    var rows_chunk = (mr + num_chunks - 1) // num_chunks
    return ((rows_chunk + TT - 1) // TT) * TT


def _qr_wy_apply[dtype: DType, cplx: Bool, adjoint_t: Bool](
    context: DeviceContext, c_buf: DeviceBuffer[dtype], c_off: Int, ldc: Int, v_buf: DeviceBuffer[dtype], v_off: Int, ldv: Int,
    mr: Int, nc: Int, b: Int, t_buf: DeviceBuffer[dtype], t_off: Int, x_buf: DeviceBuffer[dtype], y_buf: DeviceBuffer[dtype],
) raises:
    """
    Enqueue C <- (I - V op(T) V^H) C with op(T) = T^H if 'adjoint_t' is True and op(T) = T otherwise (three kernel launches),
    using the temporary arrays X of at least b x (nc + _qr_target_blocks * _cgemm_tile) entries and Y of at least b x nc entries.
    """
    comptime TT = _cgemm_tile
    var tiles_n = (nc + TT - 1) // TT
    var tiles_b = (b + TT - 1) // TT
    var tiles_m = (mr + TT - 1) // TT
    var rows_chunk = _qr_row_chunks(mr, tiles_b * tiles_n)
    var num_chunks = (mr + rows_chunk - 1) // rows_chunk
    context.enqueue_function[_qr_wy_x_kernel[dtype, cplx, False]](
        x_buf, c_buf, v_buf, Int64(c_off), Int64(ldc), Int64(v_off), Int64(ldv), Int64(mr), Int64(nc), Int64(b), Int64(tiles_n),
        Int64(rows_chunk), grid_dim=(tiles_b * tiles_n, num_chunks), block_dim=(TT, TT))
    context.enqueue_function[_qr_wy_y_kernel[dtype, cplx, adjoint_t]](
        y_buf, x_buf, t_buf, Int64(t_off), Int64(b), Int64(nc), Int64(num_chunks),
        grid_dim=_num_blocks(b * nc), block_dim=_block_dim)
    context.enqueue_function[_qr_wy_update_kernel[dtype, cplx]](
        c_buf, v_buf, y_buf, Int64(c_off), Int64(ldc), Int64(v_off), Int64(ldv), Int64(mr), Int64(nc), Int64(b), Int64(tiles_n),
        grid_dim=tiles_m * tiles_n, block_dim=(TT, TT))


def _qr_blocked[dtype: DType, cplx: Bool, rq: Bool](
    ctx: Handle, complete: Bool, m_in: Int64, n_in: Int64, a_mat: Handle, q_mat: Handle, r_mat: Handle,
) raises -> c_int where dtype.is_floating_point():
    """
    Blocked QR decomposition of the m x n matrix A (see the section description above); 'dtype' is the real data type of the entries
    (or of their real and imaginary parts if 'cplx' is True). If 'rq' is True, the RQ decomposition A = R Q of the matrix A
    with dimensions (n, m) is computed instead, via the QR decomposition B = Q' R' of B = J A^H J (m x n) and the reversed
    adjoints R = J R'^H J and Q = J Q'^H J (see the description of the batched QR decomposition), using temporary matrices for Q' and R'.
    """
    comptime NB = _qr_panel_width
    comptime TT = _cgemm_tile
    comptime words = 2 if cplx else 1
    ref context = _context(ctx)
    if m_in <= 0 or n_in <= 0:
        raise Error("matrix dimensions must be positive")
    var m = Int(m_in)
    var n = Int(n_in)
    comptime if rq:
        # decompose B = J A^H J with dimensions (n, m)
        swap(m, n)
    var k = min(m, n)
    var l = m if complete else k
    var a_buf = _borrow_buffer[dtype](context, a_mat, words * m * n)
    var q_buf = _borrow_buffer[dtype](context, q_mat, words * m * l)
    var r_buf = _borrow_buffer[dtype](context, r_mat, words * l * n)
    # temporary GPU buffers (released in stream order after the kernels): working copy of A, factors tau,
    # T matrices of all panels, and intermediate products of the block reflector updates
    var num_panels = (k + NB - 1) // NB
    var w_buf = context.enqueue_create_buffer[dtype](words * m * n)
    var tau_buf = context.enqueue_create_buffer[dtype](words * k)
    var t_buf = context.enqueue_create_buffer[dtype](words * num_panels * NB * NB)
    var x_buf = context.enqueue_create_buffer[dtype](words * NB * (max(n, l) + _qr_target_blocks * _cgemm_tile))
    var y_buf = context.enqueue_create_buffer[dtype](words * NB * max(n, l))
    var p_buf = context.enqueue_create_buffer[dtype](words * NB * (_qr_max_panel_chunks + 1))
    comptime if rq:
        _qr_flip_adjoint[dtype, cplx](context, w_buf, a_buf, n, m)
    else:
        context.enqueue_copy(w_buf, a_buf)

    # factorization: panels and trailing matrix updates C <- (I - V T V^H)^H C
    for p in range(num_panels):
        var j0 = p * NB
        var b = min(NB, k - j0)
        var mr = m - j0
        if mr < _qr_multiblock_panel_rows:
            context.enqueue_function[_qr_panel_kernel[dtype, cplx]](
                w_buf, tau_buf, Int64(j0), Int64(b), Int64(m), Int64(n), grid_dim=1, block_dim=_block_dim)
        else:
            # tall panel: two multi-block kernel launches per column
            var rows_chunk_p = max(_qr_min_chunk_rows, (mr + _qr_max_panel_chunks - 1) // _qr_max_panel_chunks)
            var num_chunks_p = (mr + rows_chunk_p - 1) // rows_chunk_p
            for j in range(b):
                context.enqueue_function[_qr_col_dot_kernel[dtype, cplx]](
                    p_buf, w_buf, Int64(j0 * n + j0), Int64(n), Int64(mr), Int64(j), Int64(b), Int64(rows_chunk_p),
                    grid_dim=num_chunks_p, block_dim=_block_dim)
                context.enqueue_function[_qr_col_update_kernel[dtype, cplx]](
                    w_buf, tau_buf, p_buf, Int64(j0 * n + j0), Int64(n), Int64(mr), Int64(j), Int64(b), Int64(rows_chunk_p), Int64(j0),
                    grid_dim=num_chunks_p, block_dim=_block_dim)
        # T matrix from the Gram matrix V^H V (partial products over row chunks, stored in X)
        var tiles_b = (b + TT - 1) // TT
        var rows_chunk = _qr_row_chunks(m - j0, tiles_b * tiles_b)
        var num_chunks = (m - j0 + rows_chunk - 1) // rows_chunk
        context.enqueue_function[_qr_wy_x_kernel[dtype, cplx, True]](
            x_buf, w_buf, w_buf, Int64(0), Int64(0), Int64(j0 * n + j0), Int64(n), Int64(m - j0), Int64(b), Int64(b), Int64(tiles_b),
            Int64(rows_chunk), grid_dim=(tiles_b * tiles_b, num_chunks), block_dim=(TT, TT))
        context.enqueue_function[_qr_larft_kernel[dtype, cplx]](
            t_buf, x_buf, tau_buf, Int64(j0), Int64(b), Int64(num_chunks), Int64(p * NB * NB), grid_dim=1, block_dim=_block_dim)
        var nc = n - j0 - b
        if nc > 0:
            _qr_wy_apply[dtype, cplx, True](context, w_buf, j0 * n + j0 + b, n, w_buf, j0 * n + j0, n, m - j0, nc, b, t_buf, p * NB * NB, x_buf, y_buf)

    # in the RQ case, R' and Q' are formed in temporary matrices
    var rf_buf = r_buf
    var qf_buf = q_buf
    comptime if rq:
        rf_buf = context.enqueue_create_buffer[dtype](words * l * n)
        qf_buf = context.enqueue_create_buffer[dtype](words * m * l)

    context.enqueue_function[_qr_extract_r_kernel[dtype, cplx]](
        rf_buf, w_buf, Int64(l), Int64(n), grid_dim=_num_blocks(l * n), block_dim=_block_dim)

    # Q: apply the blocks I - V T V^H in reverse order to the first l columns of the identity matrix
    # (columns of Q before j0 are not affected by the block of panel p)
    context.enqueue_function[_qr_identity_kernel[dtype, cplx]](
        qf_buf, Int64(m), Int64(l), grid_dim=_num_blocks(m * l), block_dim=_block_dim)
    for pr in range(num_panels):
        var p = num_panels - 1 - pr
        var j0 = p * NB
        var b = min(NB, k - j0)
        _qr_wy_apply[dtype, cplx, False](context, qf_buf, j0 * l + j0, l, w_buf, j0 * n + j0, n, m - j0, l - j0, b, t_buf, p * NB * NB, x_buf, y_buf)

    comptime if rq:
        # R = J R'^H J (n x l) and Q = J Q'^H J (l x m)
        _qr_flip_adjoint[dtype, cplx](context, r_buf, rf_buf, l, n)
        _qr_flip_adjoint[dtype, cplx](context, q_buf, qf_buf, m, l)
    return 0


@export("mojo_gpu_qr")
def qr(ctx: Handle, dtype: c_int, complete: c_int, m: Int64, n: Int64, a: Handle, q: Handle, r: Handle) abi("C") -> c_int:
    """
    Blocked QR decomposition A = Q R of a single m x n matrix, dispatched according to the numeric data type 'dtype';
    see the section description above and 'gpu_linalg.h'.
    """
    var cm = complete != 0
    try:
        if dtype == CT_SINGLE_REAL:
            return _qr_blocked[DType.float32, False, False](ctx, cm, m, n, a, q, r)
        if dtype == CT_DOUBLE_REAL:
            return _qr_blocked[DType.float64, False, False](ctx, cm, m, n, a, q, r)
        if dtype == CT_SINGLE_COMPLEX:
            return _qr_blocked[DType.float32, True, False](ctx, cm, m, n, a, q, r)
        if dtype == CT_DOUBLE_COMPLEX:
            return _qr_blocked[DType.float64, True, False](ctx, cm, m, n, a, q, r)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU QR decomposition failed:", e)
        return -1


@export("mojo_gpu_rq")
def rq(ctx: Handle, dtype: c_int, complete: c_int, m: Int64, n: Int64, a: Handle, r: Handle, q: Handle) abi("C") -> c_int:
    """
    Blocked RQ decomposition A = R Q of a single m x n matrix, dispatched according to the numeric data type 'dtype';
    see the section descriptions above and 'gpu_linalg.h'.
    """
    var cm = complete != 0
    try:
        if dtype == CT_SINGLE_REAL:
            return _qr_blocked[DType.float32, False, True](ctx, cm, m, n, a, q, r)
        if dtype == CT_DOUBLE_REAL:
            return _qr_blocked[DType.float64, False, True](ctx, cm, m, n, a, q, r)
        if dtype == CT_SINGLE_COMPLEX:
            return _qr_blocked[DType.float32, True, True](ctx, cm, m, n, a, q, r)
        if dtype == CT_DOUBLE_COMPLEX:
            return _qr_blocked[DType.float64, True, True](ctx, cm, m, n, a, q, r)
        raise Error("unsupported numeric data type ", dtype)
    except e:
        print("GPU RQ decomposition failed:", e)
        return -1
