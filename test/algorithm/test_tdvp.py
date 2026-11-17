import copy
import numpy as np
from scipy.linalg import expm
import h5py
import sys
sys.path.append("../operator/")
sys.path.append("../state/")
sys.path.append("../tensor/")
sys.path.append("../util/")
from tdvp import tdvp_singlesite, tdvp_twosite
from mps import MPS
from random_operator import construct_random_hermitian_mpo


def tdvp_singlesite_data():

    # random number generator
    rng = np.random.default_rng(461)

    # number of lattice sites
    nsites = 6

    # local physical quantum numbers
    qsite = np.array([0, -1, 1])

    # Hamiltonian
    hamiltonian = construct_random_hermitian_mpo(nsites, qsite, rng)
    # must be Hermitian
    hmat = hamiltonian.to_matrix()
    assert np.allclose(hmat, hmat.conj().T)

    # initial state
    psi_start = MPS.construct_random(nsites, qsite, qnum_sector=1, max_vdim=24, rng=rng)
    for i in range(nsites):
        psi_start.a[i] *= 5
    assert np.linalg.norm(psi_start.to_vector()) > 0.1

    # time step
    dt = -0.03 + 0.01j
    # number of steps
    num_steps = 13
    # number of Lanczos iterations
    numiter_lanczos = 20

    psi = copy.deepcopy(psi_start)
    tdvp_singlesite(hamiltonian, psi, dt, num_steps, numiter_lanczos)

    # sanity checks
    psi_start_vec = psi_start.to_vector()
    psi_vec = psi.to_vector()
    # compare with numerically exact time evolution
    # (should agree up to TDVP splitting and maximum bond dimension errors)
    psi_vec_exact = expm(-num_steps*dt*hmat) @ psi_start_vec
    assert np.linalg.norm(psi_vec - psi_vec_exact) / np.linalg.norm(psi_vec_exact) < 1e-2

    with h5py.File("data/test_tdvp_singlesite.hdf5", "w") as file:
        file.attrs["qsite"] = qsite
        file.attrs["dt"] = dt
        file.attrs["num_steps"] = num_steps
        file.attrs["numiter_lanczos"] = numiter_lanczos
        for i, qbond in enumerate(hamiltonian.qbonds):
            file.attrs[f"h_qbond{i}"] = qbond
        for i, ai in enumerate(hamiltonian.a):
            file[f"h_a{i}"] = ai
        for i, qbond in enumerate(psi_start.qbonds):
            file.attrs[f"psi_start_qbond{i}"] = qbond
        for i, ai in enumerate(psi_start.a):
            file[f"psi_start_a{i}"] = ai
        for i, qbond in enumerate(psi.qbonds):
            file.attrs[f"psi_qbond{i}"] = qbond
        for i, ai in enumerate(psi.a):
            file[f"psi_a{i}"] = ai


def tdvp_twosite_data():

    # random number generator
    rng = np.random.default_rng(573)

    # number of lattice sites
    nsites = 5

    # local physical quantum numbers
    qsite = np.array([0, 2, -1, 1])

    # Hamiltonian
    hamiltonian = construct_random_hermitian_mpo(nsites, qsite, rng)
    # must be Hermitian
    hmat = hamiltonian.to_matrix()
    assert np.allclose(hmat, hmat.conj().T)

    # initial state with small virtual bond dimensions,
    # which will grow during the two-site TDVP time evolution
    psi_start = MPS.construct_random(nsites, qsite, qnum_sector=1, max_vdim=3, rng=rng)
    for i in range(nsites):
        psi_start.a[i] *= 4
    assert np.linalg.norm(psi_start.to_vector()) > 0.1

    # time step
    dt = -0.02 + 0.03j
    # number of steps
    num_steps = 11
    # number of Lanczos iterations
    numiter_lanczos = 20
    # tolerance for SVD-splitting of neighboring MPS tensors
    tol_split = 1e-8

    psi = copy.deepcopy(psi_start)
    tdvp_twosite(hamiltonian, psi, dt, num_steps, numiter_lanczos, tol_split)

    # virtual bond dimensions must have increased
    assert max(psi.bond_dims) > max(psi_start.bond_dims)

    # sanity checks
    psi_start_vec = psi_start.to_vector()
    psi_vec = psi.to_vector()
    # compare with numerically exact time evolution
    # (should agree up to TDVP splitting and truncation errors)
    psi_vec_exact = expm(-num_steps*dt*hmat) @ psi_start_vec
    assert np.linalg.norm(psi_vec - psi_vec_exact) / np.linalg.norm(psi_vec_exact) < 1e-2

    with h5py.File("data/test_tdvp_twosite.hdf5", "w") as file:
        file.attrs["qsite"] = qsite
        file.attrs["dt"] = dt
        file.attrs["num_steps"] = num_steps
        file.attrs["numiter_lanczos"] = numiter_lanczos
        file.attrs["tol_split"] = tol_split
        for i, qbond in enumerate(hamiltonian.qbonds):
            file.attrs[f"h_qbond{i}"] = qbond
        for i, ai in enumerate(hamiltonian.a):
            file[f"h_a{i}"] = ai
        for i, qbond in enumerate(psi_start.qbonds):
            file.attrs[f"psi_start_qbond{i}"] = qbond
        for i, ai in enumerate(psi_start.a):
            file[f"psi_start_a{i}"] = ai
        for i, qbond in enumerate(psi.qbonds):
            file.attrs[f"psi_qbond{i}"] = qbond
        for i, ai in enumerate(psi.a):
            file[f"psi_a{i}"] = ai


def main():
    tdvp_singlesite_data()
    tdvp_twosite_data()


if __name__ == "__main__":
    main()
