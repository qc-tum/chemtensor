[![CI](https://github.com/qc-tum/chemtensor/actions/workflows/ci.yml/badge.svg)](https://github.com/qc-tum/chemtensor/actions/workflows/ci.yml)


ChemTensor
==========

Tensor network algorithms for chemical systems.

ChemTensor is written in C, offering a Python 3 interface for more straightforward accessibility.
Optional GPU support is provided by a linear algebra library written in the [Mojo](https://mojolang.org) programming language.

Documentation is available at [chemtensor.readthedocs.io](https://chemtensor.readthedocs.io).


Examples
--------
The [examples](examples/) folder contains several demonstrations of the functionalities. Most examples use Jupyter notebooks and the Python interface.


Features
--------
- Matrix product state and operator structures
- Represent common Hamiltonians as MPOs, including molecular Hamiltonians
- General MPO and TTNO construction with optimized bond dimensions from a list of operator chains
- Block-sparse tensors based on additive quantum number conservation to implement abelian symmetries
- SU(2) symmetric tensors as preliminary support for non-abelian symmetries
- Single- and two-site DMRG algorithm, variants for abelian and for SU(2) symmetries
- Single- and two-site TDVP algorithm for abelian symmetries
- Gradient computation with respect to MPO parameters
- Tensor hypercontraction form of molecular Hamiltonians
- Tree tensor network topologies
- Basis-Update and Galerkin (BUG) rank-adaptive time integration
- Optional GPU acceleration (preliminary)


Installation
------------
ChemTensor can be conveniently installed as a Python package (in a virtual environment) via
```bash
(venv) $ pip install chemtensor
```
This downloads and installs a pre-built Python "wheel" from PyPI; see [pypi.org/project/chemtensor/](https://pypi.org/project/chemtensor/).

Alternatively, you can build the project locally; see the instructions below.

Note that ChemTensor can also run as a standalone C code.


Building
--------
The code requires the BLAS, LAPACK, HDF5, and (optionally) Python 3 development libraries with NumPy. These can be installed via 
- `sudo apt install libblas-dev liblapacke-dev libhdf5-dev python3-dev python3-numpy` (on Ubuntu Linux)
- `brew install hdf5 python3 numpy` (on arm64 macOS together with the Accelerate framework)

From the project directory, use `cmake` to build the project:
```bash
mkdir build_ct && cd build_ct
cmake ../
cmake --build .
```
Currently, this will compile the ChemTensor link library and unit tests, which you can run via `./chemtensor_test`, as well as the demo examples and Python module library.

To build the corresponding Python package directly, ensure that the Python [build](https://pypi.org/project/build/) tool is installed, and run
```bash
python3 -m build . --wheel
pip3 install dist/chemtensor-...whl
```
The first line should run `cmake` in the background and create a Python "wheel" (.whl file) in the `dist/` subfolder. This package file can then be installed locally via the second line.

GPU support (preliminary) requires the [Mojo](https://mojolang.org) compiler and is disabled by default. For the `cmake` build, enable it via `cmake -DENABLE_CHEMTENSOR_GPU=ON ../`. For the Python package, set the environment variable `CHEMTENSOR_ENABLE_GPU=ON` during the build, e.g.,
```bash
CHEMTENSOR_ENABLE_GPU=ON python3 -m build . --wheel
pip3 install dist/chemtensor-...whl
```
If the Mojo compiler is not found automatically, specify its path via the environment variable `MOJO_EXECUTABLE` (or the `cmake` option `-DMOJO_EXECUTABLE=...`). The optional `[gpu]` dependency installs the Mojo runtime libraries, whose version must match the Mojo compiler used for the build.


Performance tips
----------------
ChemTensor parallelizes operations on block-sparse tensors via OpenMP and calls BLAS from within the parallel regions. A multi-threaded BLAS library then competes with the OpenMP threads for the CPU cores, which can slow down computations severalfold. We therefore recommend restricting BLAS to a single thread via the corresponding environment variable, e.g., for OpenBLAS:
```bash
export OPENBLAS_NUM_THREADS=1
```
(or `MKL_NUM_THREADS=1` for Intel MKL). This applies to both the C code and the Python interface. The number of OpenMP threads can be set via `OMP_NUM_THREADS`.


Coding style conventions
------------------------
- Generally, follow the current coding style of the project.
- Naming: lower_case_with_underscores in general (variable, function, and struct names); exceptionally CAPITALIZATION for preprocessor and enum constants.
- Tabs for indentation at the beginning of a line, otherwise whitespace. This ensures that vertical alignment (of, e.g., comments for struct members) is independent of tab size. Avoid trailing whitespace.
- Comments: // for normal comments, /// for Doxygen documentation.
- Put curly braces `{ }` after every `if` and `else` (to avoid pitfalls).
- Left-align pointers throughout: `int* p` instead of `int *p`.
- Keep the `struct` and `enum` keywords in variable types: `struct foo f;` instead of `typedef struct foo { ... } foo_t; foo_t f;`.
- Use `const` for function arguments that are not modified by the function.


References
----------
- U. Schollwöck  
  The density-matrix renormalization group in the age of matrix product states  
  [Ann. Phys. 326, 96-192 (2011)](https://doi.org/10.1016/j.aop.2010.09.012) ([arXiv:1008.3477](https://arxiv.org/abs/1008.3477))
- J. Haegeman, C. Lubich, I. Oseledets, B. Vandereycken, F. Verstraete  
  Unifying time evolution and optimization with matrix product states  
  [Phys. Rev. B 94, 165116 (2016)](https://doi.org/10.1103/PhysRevB.94.165116) ([arXiv:1408.5056](https://arxiv.org/abs/1408.5056))
- C. Krumnow, L. Veis, Ö. Legeza, J. Eisert  
  Fermionic orbital optimization in tensor network states  
  [Phys. Rev. Lett. 117, 210402 (2016)](https://doi.org/10.1103/PhysRevLett.117.210402) ([arXiv:1504.00042](https://arxiv.org/abs/1504.00042))
- G. K.-L. Chan, A. Keselman, N. Nakatani, Z. Li, S. R. White  
  Matrix product operators, matrix product states, and ab initio density matrix renormalization group algorithms  
  [J. Chem. Phys. 145, 014102 (2016)](https://doi.org/10.1063/1.4955108) ([arXiv:1605.02611](https://arxiv.org/abs/1605.02611))
- J. Ren, W. Li, T. Jiang, Z. Shuai  
  A general automatic method for optimal construction of matrix product operators using bipartite graph theory  
  [J. Chem. Phys. 153, 084118 (2020)](https://doi.org/10.1063/5.0018149) ([arXiv:2006.02056](https://arxiv.org/abs/2006.02056))
- Gianluca Ceruti, Christian Lubich, Dominik Sulz  
  Rank-adaptive time integration of tree tensor networks  
  [SIAM J. Numer. Anal. 61, 194-222 (2023)](https://doi.org/10.1137/22M1473790) ([arXiv:2201.10291](https://arxiv.org/abs/2201.10291))
- Yu Wang, Maxine Luo, Matthias Reumann, Christian B. Mendl  
  Enhanced Krylov methods for molecular Hamiltonians: Reduced memory cost and complexity scaling via tensor hypercontraction  
  [J. Chem. Theory Comput. 21, 6874-6886 (2025)](https://doi.org/10.1021/acs.jctc.5c00525) ([arXiv:2409.12708](https://arxiv.org/abs/2409.12708))
- Richard M. Milbradt, Shuo Sun, Christian B. Mendl, Johnnie Gray, Garnet K.-L. Chan  
  Efficient application of tensor network operators to tensor network states  
  ([arXiv:2601.19650](https://arxiv.org/abs/2601.19650))
