cmake_minimum_required(VERSION 3.15)

project(chemtensor LANGUAGES C)

option(ENABLE_CHEMTENSOR_UNIT_TESTS "Build and run the ChemTensor unit tests" ON)
option(ENABLE_CHEMTENSOR_PYTHON_MODULE "Build the ChemTensor Python module library" ON)
option(BUILD_SHARED_LIBS "Build using shared libraries" ON)
option(ENABLE_CHEMTENSOR_GPU "Build GPU support (GPU linear algebra library written in Mojo)" OFF)

if (ENABLE_CHEMTENSOR_UNIT_TESTS)
    include(CTest)
endif()

if (APPLE)
    add_compile_definitions(ACCELERATE_NEW_LAPACK)
    add_compile_definitions(ACCELERATE_LAPACK_ILP64)
    find_library(ACCELERATE_FRAMEWORK Accelerate)
endif()

# Git version, available as preprocessor macro CT_GIT_VERSION (string literal)
find_package(Git QUIET)
set(CT_GIT_VERSION "unknown")
if (GIT_FOUND)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} describe --always
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        OUTPUT_VARIABLE CT_GIT_VERSION_OUT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE CT_GIT_RESULT)
    if (CT_GIT_RESULT EQUAL 0)
        set(CT_GIT_VERSION "${CT_GIT_VERSION_OUT}")
    endif()
endif()
message(STATUS "Git version: ${CT_GIT_VERSION}")
add_compile_definitions(CT_GIT_VERSION="${CT_GIT_VERSION}")

find_package(BLAS REQUIRED)
if (NOT BLAS_INCLUDE_DIRS)
    find_path(BLAS_INCLUDE_DIRS cblas.h "/usr/include" "/usr/include/cblas" "/usr/local/include" "/usr/local/include/cblas")
endif()
find_package(LAPACK REQUIRED)
find_path(LAPACK_INCLUDE_DIRS lapack.h "/usr/include" "/usr/include/lapack" "/usr/include/lapacke" "/usr/local/include" "/usr/local/include/lapack" "/usr/local/include/lapacke")
if (LAPACK_INCLUDE_DIRS)
    add_compile_definitions(LAPACK_H_AVAILABLE)
    message(STATUS "Found lapack.h in ${LAPACK_INCLUDE_DIRS}")
else()
    set(LAPACK_INCLUDE_DIRS "")
    message(STATUS "lapack.h not found")
endif()
find_package(HDF5 REQUIRED COMPONENTS C)
if (ENABLE_CHEMTENSOR_PYTHON_MODULE)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module NumPy)
endif()
find_package(OpenMP)

# GPU support: compile the GPU linear algebra library 'gpu/gpu_linalg.mojo' using the Mojo compiler;
# the choice is available as preprocessor macro CT_ENABLE_GPU (defined if GPU support is enabled)
set(CHEMTENSOR_GPU_LIBRARIES "")
if (ENABLE_CHEMTENSOR_GPU)
    # path to the Mojo compiler can be specified via -DMOJO_EXECUTABLE=...
    find_program(MOJO_EXECUTABLE mojo)
    if (NOT MOJO_EXECUTABLE)
        message(FATAL_ERROR "GPU support requires the Mojo compiler; specify its path via -DMOJO_EXECUTABLE=...")
    endif()
    # verify that the executable is indeed the Mojo compiler (another program named 'mojo' might be found first)
    execute_process(
        COMMAND ${MOJO_EXECUTABLE} --version
        OUTPUT_VARIABLE MOJO_VERSION_OUT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE MOJO_RESULT)
    if (NOT MOJO_RESULT EQUAL 0 OR NOT MOJO_VERSION_OUT MATCHES "^Mojo ")
        message(FATAL_ERROR "'${MOJO_EXECUTABLE}' does not appear to be the Mojo compiler; specify its path via -DMOJO_EXECUTABLE=...")
    endif()
    message(STATUS "Found Mojo compiler: ${MOJO_EXECUTABLE} (${MOJO_VERSION_OUT})")

    set(GPU_LINALG_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/gpu/gpu_linalg.mojo")
    set(GPU_LINALG_LIBRARY "${CMAKE_CURRENT_BINARY_DIR}/libgpu_linalg${CMAKE_SHARED_LIBRARY_SUFFIX}")
    # The Mojo runtime libraries are provided by the Python packages 'max-core' and 'mojo-compiler', which install them
    # into 'site-packages/modular/lib'. Besides the absolute path of the build environment (added by Mojo), the library
    # search path also contains this location relative to an installed 'site-packages/chemtensor/libgpu_linalg.so'.
    if (APPLE)
        # on macOS, the library location is referenced relative to the run-time search path of its users
        # (instead of the absolute path in the build directory), such that the library can be installed elsewhere
        set(GPU_LINALG_LINKER_FLAGS -Xlinker -rpath -Xlinker "@loader_path/../modular/lib"
                                    -Xlinker -install_name -Xlinker "@rpath/libgpu_linalg.dylib")
    else()
        set(GPU_LINALG_LINKER_FLAGS -Xlinker -rpath -Xlinker "$ORIGIN/../modular/lib")
    endif()
    add_custom_command(
        OUTPUT ${GPU_LINALG_LIBRARY}
        COMMAND ${MOJO_EXECUTABLE} build --emit shared-lib ${GPU_LINALG_SOURCE} -o ${GPU_LINALG_LIBRARY} ${GPU_LINALG_LINKER_FLAGS}
        DEPENDS ${GPU_LINALG_SOURCE}
        COMMENT "Compiling GPU linear algebra library gpu_linalg.mojo using Mojo"
        VERBATIM)
    add_custom_target(gpu_linalg_mojo DEPENDS ${GPU_LINALG_LIBRARY})

    # imported library target, providing the include directory and build dependency to its users
    add_library(gpu_linalg SHARED IMPORTED)
    set_target_properties(gpu_linalg PROPERTIES
        IMPORTED_LOCATION ${GPU_LINALG_LIBRARY}
        INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/gpu")
    if (APPLE)
        # install name set above
        set_target_properties(gpu_linalg PROPERTIES IMPORTED_SONAME "@rpath/libgpu_linalg.dylib")
    else()
        # the Mojo-generated library has no SONAME, such that it is linked by name instead of its absolute path
        set_target_properties(gpu_linalg PROPERTIES IMPORTED_NO_SONAME TRUE)
    endif()
    add_dependencies(gpu_linalg gpu_linalg_mojo)

    add_compile_definitions(CT_ENABLE_GPU)
    set(CHEMTENSOR_GPU_LIBRARIES gpu_linalg)
endif()

set(CHEMTENSOR_INCLUDE_DIRS "include" "include/tensor" "include/state" "include/operator" "include/mlip" "include/algorithm" "include/util")
set(CHEMTENSOR_SOURCES "src/tensor/dense_tensor.c" "src/tensor/block_sparse_tensor.c" "src/tensor/hdf5_tensor_util.c" "src/tensor/qnumber.c" "src/tensor/abelian_symmetry.c" "src/tensor/clebsch_gordan.c" "src/tensor/su2_recoupling.c" "src/tensor/su2_tree.c" "src/tensor/su2_graph.c" "src/tensor/su2_irreps.c" "src/tensor/su2_tensor.c" "src/tensor/su2_util.c" "src/state/mps.c" "src/state/su2_mps.c" "src/state/ttns.c" "src/operator/op_chain.c" "src/operator/local_op.c" "src/operator/mpo_graph.c" "src/operator/mpo.c" "src/operator/su2_mpo.c" "src/operator/ttno_graph.c" "src/operator/ttno.c" "src/operator/hamiltonian.c" "src/operator/su2_hamiltonian.c" "src/mlip/mlip_atomic_data.c" "src/mlip/mlip_embedding.c" "src/mlip/dense_layer.c" "src/mlip/fully_connected_net.c" "src/mlip/mlip_interaction.c" "src/mlip/mlip_model.c" "src/algorithm/truncation.c" "src/algorithm/bond_ops.c" "src/algorithm/su2_bond_ops.c" "src/algorithm/chain_ops.c" "src/algorithm/su2_chain_ops.c" "src/algorithm/tree_ops.c" "src/algorithm/dmrg.c" "src/algorithm/su2_dmrg.c" "src/algorithm/tdvp.c" "src/algorithm/gradient.c" "src/algorithm/bug.c" "src/algorithm/thc.c" "src/util/util.c" "src/util/axis_permutation.c" "src/util/queue.c" "src/util/linked_list.c" "src/util/hash_table.c" "src/util/abstract_graph.c" "src/util/bipartite_graph.c" "src/util/integer_linear_algebra.c" "src/util/krylov.c" "src/util/runge_kutta.c" "src/util/spherical_harmonics.c" "src/util/wigner.c" "src/util/pcg_basic.c" "src/util/rng.c" "src/util/hdf5_util.c" "src/util/timing.c" "src/util/logging.c" "src/util/logo.c")
if (ENABLE_CHEMTENSOR_GPU)
    # C helper functions for the GPU code paths
    list(APPEND CHEMTENSOR_SOURCES "gpu/gpu_gemm_group.c" "gpu/gpu_slice_batch.c")
endif()
set(TEST_SOURCES "test/tensor/test_dense_tensor.c" "test/tensor/test_block_sparse_tensor.c" "test/tensor/test_clebsch_gordan.c" "test/tensor/test_su2_tree.c" "test/tensor/test_su2_graph.c" "test/tensor/test_su2_tensor.c" "test/state/test_mps.c" "test/state/test_su2_mps.c" "test/state/test_ttns.c" "test/operator/test_mpo_graph.c" "test/operator/test_mpo.c" "test/operator/test_ttno_graph.c" "test/operator/test_ttno.c" "test/operator/test_hamiltonian.c" "test/operator/test_su2_hamiltonian.c" "test/mlip/test_mlip_atomic_data.c" "test/mlip/test_mlip_embedding.c" "test/mlip/test_mlip_interaction.c" "test/algorithm/test_truncation.c" "test/algorithm/test_bond_ops.c" "test/algorithm/test_su2_bond_ops.c" "test/algorithm/test_chain_ops.c" "test/algorithm/test_su2_chain_ops.c" "test/algorithm/test_tree_ops.c" "test/algorithm/test_dmrg.c" "test/algorithm/test_su2_dmrg.c" "test/algorithm/test_tdvp.c" "test/algorithm/numerical_gradient.c" "test/algorithm/test_gradient.c" "test/algorithm/test_bug.c" "test/algorithm/test_thc.c" "test/util/test_queue.c" "test/util/test_linked_list.c" "test/util/test_hash_table.c" "test/util/test_bipartite_graph.c" "test/util/test_integer_linear_algebra.c" "test/util/test_krylov.c" "test/util/test_runge_kutta.c" "test/util/test_spherical_harmonics.c" "test/util/test_wigner.c" "test/run_tests.c")

add_library(               chemtensor_lib ${CHEMTENSOR_SOURCES})
target_include_directories(chemtensor_lib PUBLIC ${CHEMTENSOR_INCLUDE_DIRS})
target_include_directories(chemtensor_lib PRIVATE ${BLAS_INCLUDE_DIRS} ${LAPACK_INCLUDE_DIRS} ${HDF5_INCLUDE_DIRS})
target_link_libraries(     chemtensor_lib PRIVATE ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES} ${HDF5_LIBRARIES} ${CHEMTENSOR_GPU_LIBRARIES})
if (OpenMP_C_FOUND)
    target_link_libraries( chemtensor_lib PRIVATE OpenMP::OpenMP_C)
endif()
set_target_properties(     chemtensor_lib PROPERTIES OUTPUT_NAME "chemtensor" LINKER_LANGUAGE C)

if (ENABLE_CHEMTENSOR_UNIT_TESTS)
    add_executable(            chemtensor_test ${CHEMTENSOR_SOURCES} ${TEST_SOURCES})
    target_include_directories(chemtensor_test PRIVATE ${CHEMTENSOR_INCLUDE_DIRS} ${BLAS_INCLUDE_DIRS} ${LAPACK_INCLUDE_DIRS} ${HDF5_INCLUDE_DIRS})
    target_link_libraries(     chemtensor_test PRIVATE ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES} ${HDF5_LIBRARIES} ${CHEMTENSOR_GPU_LIBRARIES})
    if (OpenMP_C_FOUND)
        target_link_libraries( chemtensor_test PRIVATE OpenMP::OpenMP_C)
    endif()
endif()

if (ENABLE_CHEMTENSOR_PYTHON_MODULE)
    add_library(               chemtensor_pymodule MODULE ${CHEMTENSOR_SOURCES} "python/pymodule.c")
    target_include_directories(chemtensor_pymodule PRIVATE ${CHEMTENSOR_INCLUDE_DIRS} ${BLAS_INCLUDE_DIRS} ${LAPACK_INCLUDE_DIRS} ${HDF5_INCLUDE_DIRS} ${Python3_INCLUDE_DIRS} ${Python3_NumPy_INCLUDE_DIRS})
    target_link_libraries(     chemtensor_pymodule PRIVATE ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES} ${HDF5_LIBRARIES} ${CHEMTENSOR_GPU_LIBRARIES} Python3::Module Python3::NumPy)
    if (OpenMP_C_FOUND)
        target_link_libraries( chemtensor_pymodule PRIVATE OpenMP::OpenMP_C)
    endif()
    set_target_properties(     chemtensor_pymodule PROPERTIES PREFIX "" OUTPUT_NAME "chemtensor_pymodule" LINKER_LANGUAGE C)
endif()

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)  # test whether current project is a stand-alone project
    add_executable(            basic_dmrg_fermi_hubbard ${CHEMTENSOR_SOURCES} "examples/dmrg/basic_dmrg_fermi_hubbard.c")
    target_include_directories(basic_dmrg_fermi_hubbard PRIVATE ${CHEMTENSOR_INCLUDE_DIRS} ${BLAS_INCLUDE_DIRS} ${LAPACK_INCLUDE_DIRS} ${HDF5_INCLUDE_DIRS})
    target_link_libraries(     basic_dmrg_fermi_hubbard PRIVATE ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES} ${HDF5_LIBRARIES} ${CHEMTENSOR_GPU_LIBRARIES})
    if (OpenMP_C_FOUND)
        target_link_libraries( basic_dmrg_fermi_hubbard PRIVATE OpenMP::OpenMP_C)
    endif()

    add_executable(            basic_su2_dmrg_fermi_hubbard ${CHEMTENSOR_SOURCES} "examples/dmrg/basic_su2_dmrg_fermi_hubbard.c")
    target_include_directories(basic_su2_dmrg_fermi_hubbard PRIVATE ${CHEMTENSOR_INCLUDE_DIRS} ${BLAS_INCLUDE_DIRS} ${LAPACK_INCLUDE_DIRS} ${HDF5_INCLUDE_DIRS})
    target_link_libraries(     basic_su2_dmrg_fermi_hubbard PRIVATE ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES} ${HDF5_LIBRARIES} ${CHEMTENSOR_GPU_LIBRARIES})
    if (OpenMP_C_FOUND)
        target_link_libraries( basic_su2_dmrg_fermi_hubbard PRIVATE OpenMP::OpenMP_C)
    endif()

    add_executable(            basic_tdvp_fermi_hubbard ${CHEMTENSOR_SOURCES} "examples/tdvp/basic_tdvp_fermi_hubbard.c")
    target_include_directories(basic_tdvp_fermi_hubbard PRIVATE ${CHEMTENSOR_INCLUDE_DIRS} ${BLAS_INCLUDE_DIRS} ${LAPACK_INCLUDE_DIRS} ${HDF5_INCLUDE_DIRS})
    target_link_libraries(     basic_tdvp_fermi_hubbard PRIVATE ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES} ${HDF5_LIBRARIES} ${CHEMTENSOR_GPU_LIBRARIES})
    if (OpenMP_C_FOUND)
        target_link_libraries( basic_tdvp_fermi_hubbard PRIVATE OpenMP::OpenMP_C)
    endif()

    add_executable(            perf_dmrg ${CHEMTENSOR_SOURCES} "perf/perf_dmrg.c")
    target_include_directories(perf_dmrg PRIVATE ${CHEMTENSOR_INCLUDE_DIRS} ${BLAS_INCLUDE_DIRS} ${LAPACK_INCLUDE_DIRS} ${HDF5_INCLUDE_DIRS})
    target_link_libraries(     perf_dmrg PRIVATE ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES} ${HDF5_LIBRARIES} ${CHEMTENSOR_GPU_LIBRARIES})
    if (OpenMP_C_FOUND)
        target_link_libraries( perf_dmrg PRIVATE OpenMP::OpenMP_C)
    endif()
endif()

if (ENABLE_CHEMTENSOR_UNIT_TESTS)
    add_test(NAME chemtensor_test COMMAND chemtensor_test)
endif()

if (ENABLE_CHEMTENSOR_PYTHON_MODULE)
    install(TARGETS chemtensor_pymodule DESTINATION .)
    if (ENABLE_CHEMTENSOR_GPU)
        # install the GPU library next to the Python module, which finds it via its library search path
        install(FILES ${GPU_LINALG_LIBRARY} DESTINATION .)
        if (APPLE)
            set_target_properties(chemtensor_pymodule PROPERTIES INSTALL_RPATH "@loader_path")
        else()
            set_target_properties(chemtensor_pymodule PROPERTIES INSTALL_RPATH "$ORIGIN")
        endif()
    endif()
endif()
