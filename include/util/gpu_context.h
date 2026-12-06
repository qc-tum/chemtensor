/// \file gpu_context.h
/// \brief Macros for an optional GPU device context parameter, depending on whether GPU support is enabled.

#pragma once

#ifdef CT_ENABLE_GPU

#include "gpu_linalg.h"

/// \brief Leading function parameter 'c' for the GPU device context (including the trailing comma).
#define CT_GPU_CTX_PARAM(c) mojo_gpu_context* c,

/// \brief GPU device context 'c' as only function parameter.
#define CT_GPU_CTX_PARAM_ONLY(c) mojo_gpu_context* c

/// \brief Leading function argument 'c' for the GPU device context (including the trailing comma).
#define CT_GPU_CTX_ARG(c) (c),

/// \brief GPU device context 'c' as only function argument.
#define CT_GPU_CTX_ARG_ONLY(c) (c)

#else

#define CT_GPU_CTX_PARAM(c)
#define CT_GPU_CTX_PARAM_ONLY(c) void
#define CT_GPU_CTX_ARG(c)
#define CT_GPU_CTX_ARG_ONLY(c)

#endif
