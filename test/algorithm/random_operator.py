import numpy as np
from mpo import MPO
from block_sparse_util import is_qsparse


def construct_random_hermitian_mpo(nsites: int, qsite, rng: np.random.Generator):
    """
    Construct a random matrix product operator, such that the logical operator is Hermitian.
    """
    # Hermitian part with zero virtual bond quantum numbers
    qbonds_zero = [np.zeros(bi, dtype=int)
                   for bi in [1] + list(rng.integers(5, 10, size=nsites-1)) + [1]]
    h0 = MPO(qsite, qbonds_zero, fill="random", rng=rng)
    for i in range(nsites):
        h0.a[i] = 1.75 * (h0.a[i] + h0.a[i].conj().transpose((0, 2, 1, 3)))
    assert np.linalg.norm(h0.to_matrix(), ord=2) > 0.1

    # general part (plus adjoint copy)
    qbonds1 = [rng.integers(-1, 2, size=bi)
               for bi in [1] + list(rng.integers(5, 10, size=nsites-1)) + [1]]
    # require zero dummy bonds for addition of adjoint copy
    qbonds1[ 0] = np.array([0])
    qbonds1[-1] = np.array([0])
    h1 = MPO(qsite, qbonds1, fill="random", rng=rng)
    for i in range(nsites):
        h1.a[i] *= 3.5
    # Hermitian conjugated copy
    h1dag = MPO(qsite, [-qbi for qbi in qbonds1], fill="postpone")
    h1dag.a = [a.conj().transpose((0, 2, 1, 3)) for a in h1.a]
    # consistency check
    for i in range(nsites):
        assert is_qsparse(h1dag.a[i],
                          (h1dag.qbonds[i], h1dag.qsite, -h1dag.qsite, -h1dag.qbonds[i+1]))

    mpo = h0 + h1 + h1dag

    # randomly permute virtual bonds
    for i in range(nsites - 1):
        idx = rng.permutation(mpo.bond_dims[i + 1])
        mpo.a[i]    = mpo.a[i]  [ :,  :, :, idx]
        mpo.a[i+1]  = mpo.a[i+1][idx, :, :,  : ]
        mpo.qbonds[i+1] = mpo.qbonds[i+1][idx]
        assert is_qsparse(mpo.a[i],   (mpo.qbonds[i],   mpo.qsite, -mpo.qsite, -mpo.qbonds[i+1]))
        assert is_qsparse(mpo.a[i+1], (mpo.qbonds[i+1], mpo.qsite, -mpo.qsite, -mpo.qbonds[i+2]))

    return mpo
