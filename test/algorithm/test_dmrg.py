import copy
import numpy as np
import h5py
import sys
sys.path.append("../operator/")
sys.path.append("../state/")
sys.path.append("../tensor/")
sys.path.append("../util/")
from mps import MPS
from dmrg import dmrg_singlesite, dmrg_twosite
from random_operator import construct_random_hermitian_mpo


def dmrg_singlesite_data():

    # random number generator
    rng = np.random.default_rng(105)

    # number of lattice sites
    nsites = 7

    # local physical quantum numbers
    qsite = np.array([0, -1, 1])

    # Hamiltonian
    hamiltonian = construct_random_hermitian_mpo(nsites, qsite, rng)
    # must be Hermitian
    hmat = hamiltonian.to_matrix()
    assert np.allclose(hmat, hmat.conj().T)

    psi_start = MPS.construct_random(nsites, qsite, qnum_sector=1, rng=rng)
    for i in range(nsites):
        psi_start.a[i] *= 5
    assert np.linalg.norm(psi_start.to_vector()) > 0.1

    num_sweeps = 6

    psi = copy.deepcopy(psi_start)
    en_sweeps = dmrg_singlesite(hamiltonian, psi, num_sweeps)

    # reference (numerically exact) ground state energy
    en_min = np.linalg.eigvalsh(hmat)[0]
    assert en_sweeps[-1] >= en_min

    with h5py.File("data/test_dmrg_singlesite.hdf5", "w") as file:
        file.attrs["qsite"] = qsite
        for i, qbond in enumerate(hamiltonian.qbonds):
            file.attrs[f"h_qbond{i}"] = qbond
        for i, ai in enumerate(hamiltonian.a):
            file[f"h_a{i}"] = ai
        for i, qbond in enumerate(psi_start.qbonds):
            file.attrs[f"psi_start_qbond{i}"] = qbond
        for i, ai in enumerate(psi_start.a):
            file[f"psi_start_a{i}"] = ai
        file["en_sweeps"] = en_sweeps
        for i, qbond in enumerate(psi.qbonds):
            file.attrs[f"psi_qbond{i}"] = qbond
        for i, ai in enumerate(psi.a):
            file[f"psi_a{i}"] = ai


def dmrg_twosite_data():

    # random number generator
    rng = np.random.default_rng(287)

    # number of lattice sites
    nsites = 6

    # local physical quantum numbers
    qsite = np.array([0, -1, 1, 0])

    # Hamiltonian
    hamiltonian = construct_random_hermitian_mpo(nsites, qsite, rng)
    # must be Hermitian
    hmat = hamiltonian.to_matrix()
    assert np.allclose(hmat, hmat.conj().T)

    psi_start = MPS.construct_random(nsites, qsite, qnum_sector=2, max_vdim=56, rng=rng)
    for i in range(nsites):
        psi_start.a[i] *= 4
    assert np.linalg.norm(psi_start.to_vector()) > 0.1

    num_sweeps = 4
    tol_split = 1e-5

    psi = copy.deepcopy(psi_start)
    en_sweeps = dmrg_twosite(hamiltonian, psi, num_sweeps, numiter_lanczos=25, tol_split=tol_split)

    # reference (numerically exact) ground state energy
    en_min = np.linalg.eigvalsh(hmat)[0]
    assert en_sweeps[-1] >= en_min

    with h5py.File("data/test_dmrg_twosite.hdf5", "w") as file:
        file.attrs["qsite"] = qsite
        file.attrs["tol_split"] = tol_split
        for i, qbond in enumerate(hamiltonian.qbonds):
            file.attrs[f"h_qbond{i}"] = qbond
        for i, ai in enumerate(hamiltonian.a):
            file[f"h_a{i}"] = ai
        for i, qbond in enumerate(psi_start.qbonds):
            file.attrs[f"psi_start_qbond{i}"] = qbond
        for i, ai in enumerate(psi_start.a):
            file[f"psi_start_a{i}"] = ai
        file["en_sweeps"] = en_sweeps
        for i, qbond in enumerate(psi.qbonds):
            file.attrs[f"psi_qbond{i}"] = qbond
        for i, ai in enumerate(psi.a):
            file[f"psi_a{i}"] = ai


def main():
    dmrg_singlesite_data()
    dmrg_twosite_data()


if __name__ == "__main__":
    main()
