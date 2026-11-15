import numpy as np
from scipy.linalg import expm
import h5py
from krylov import lanczos_iteration, eigh_krylov, expm_krylov_symmetric
from crandn import crandn


def lanczos_iteration_s_data():

    # random number generator
    rng = np.random.default_rng(923)

    n = 273
    numiter = 19

    # random symmetric matrix
    a = rng.standard_normal((n, n), dtype=np.float32) / np.sqrt(n)
    a = 0.5 * (a + a.T)

    # random starting vector
    vstart = rng.standard_normal(n, dtype=np.float32) / np.sqrt(n)

    # perform Lanczos iteration, using 'a' as linear transformation
    alpha, beta, v = lanczos_iteration(lambda x: a @ x, vstart, numiter)

    # check orthogonality of Lanczos vectors
    assert np.allclose(v.T @ v, np.identity(numiter), atol=1e-6, rtol=1e-5)

    # Lanczos vectors must tridiagonalize 'a'
    t = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
    assert np.allclose(v.T @ a @ v, t, atol=1e-5, rtol=1e-5)

    with h5py.File("data/test_lanczos_iteration_s.hdf5", "w") as file:
        file["a"]      = a
        file["vstart"] = vstart
        file["alpha"]  = alpha
        file["beta"]   = beta
        file["v"]      = v.T  # transposition due to different convention


def lanczos_iteration_d_data():

    # random number generator
    rng = np.random.default_rng(355)

    n = 319
    numiter = 24

    # random symmetric matrix
    a = rng.standard_normal((n, n)) / np.sqrt(n)
    a = 0.5 * (a + a.T)

    # random starting vector
    vstart = rng.standard_normal(n) / np.sqrt(n)

    # perform Lanczos iteration, using 'a' as linear transformation
    alpha, beta, v = lanczos_iteration(lambda x: a @ x, vstart, numiter)

    # check orthogonality of Lanczos vectors
    assert np.allclose(v.T @ v, np.identity(numiter), rtol=1e-12)

    # Lanczos vectors must tridiagonalize 'a'
    t = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
    assert np.allclose(v.T @ a @ v, t, rtol=1e-12)

    with h5py.File("data/test_lanczos_iteration_d.hdf5", "w") as file:
        file["a"]      = a
        file["vstart"] = vstart
        file["alpha"]  = alpha
        file["beta"]   = beta
        file["v"]      = v.T  # transposition due to different convention


def lanczos_iteration_c_data():

    # random number generator
    rng = np.random.default_rng(107)

    n = 283
    numiter = 25

    # random Hermitian matrix
    a = crandn((n, n), rng).astype(np.complex64) / np.sqrt(n)
    a = 0.5 * (a + a.conj().T)

    # random complex starting vector
    vstart = crandn(n, rng).astype(np.complex64) / np.sqrt(n)

    # perform Lanczos iteration, using 'a' as linear transformation
    alpha, beta, v = lanczos_iteration(lambda x: a @ x, vstart, numiter)

    # check orthogonality of Lanczos vectors
    assert np.allclose(v.conj().T @ v, np.identity(numiter), atol=1e-6, rtol=1e-5)

    # Lanczos vectors must tridiagonalize 'a'
    t = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
    assert np.allclose(v.conj().T @ a @ v, t, atol=1e-5, rtol=1e-5)

    with h5py.File("data/test_lanczos_iteration_c.hdf5", "w") as file:
        file["a"]      = a
        file["vstart"] = vstart
        file["alpha"]  = alpha
        file["beta"]   = beta
        file["v"]      = v.T  # transposition due to different convention


def lanczos_iteration_z_data():

    # random number generator
    rng = np.random.default_rng(481)

    n = 173
    numiter = 24

    # random Hermitian matrix
    a = crandn((n, n), rng) / np.sqrt(n)
    a = 0.5 * (a + a.conj().T)

    # random complex starting vector
    vstart = crandn(n, rng) / np.sqrt(n)

    # perform Lanczos iteration, using 'a' as linear transformation
    alpha, beta, v = lanczos_iteration(lambda x: a @ x, vstart, numiter)

    # check orthogonality of Lanczos vectors
    assert np.allclose(v.conj().T @ v, np.identity(numiter), rtol=1e-12)

    # Lanczos vectors must tridiagonalize 'a'
    t = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
    assert np.allclose(v.conj().T @ a @ v, t, rtol=1e-12)

    with h5py.File("data/test_lanczos_iteration_z.hdf5", "w") as file:
        file["a"]      = a
        file["vstart"] = vstart
        file["alpha"]  = alpha
        file["beta"]   = beta
        file["v"]      = v.T  # transposition due to different convention


def eigensystem_krylov_symmetric_s_data():

    # random number generator
    rng = np.random.default_rng(492)

    n = 203
    numiter = 29
    numeig = 4

    # random symmetric matrix
    a = rng.standard_normal((n, n), dtype=np.float32) / np.sqrt(n)
    a = 0.5 * (a + a.T)

    # random starting vector
    vstart = rng.standard_normal(n, dtype=np.float32) / np.sqrt(n)

    w, u_ritz = eigh_krylov(lambda x: a @ x, vstart, numiter, numeig)
    assert np.linalg.norm(u_ritz.imag) == 0
    # function returns complex Ritz vectors by default
    u_ritz = u_ritz.real

    # check orthogonality of Ritz vectors
    assert np.allclose(u_ritz.T @ u_ritz, np.identity(numeig), atol=1e-5, rtol=1e-5)

    with h5py.File("data/test_eigensystem_krylov_symmetric_s.hdf5", "w") as file:
        file["a"]      = a
        file["vstart"] = vstart
        file["lambda"] = w
        file["u_ritz"] = u_ritz


def eigensystem_krylov_symmetric_d_data():

    # random number generator
    rng = np.random.default_rng(354)

    n = 197
    numiter = 35
    numeig = 5

    # random symmetric matrix
    a = rng.standard_normal((n, n)) / np.sqrt(n)
    a = 0.5 * (a + a.T)

    # random starting vector
    vstart = rng.standard_normal(n) / np.sqrt(n)

    w, u_ritz = eigh_krylov(lambda x: a @ x, vstart, numiter, numeig)
    assert np.linalg.norm(u_ritz.imag) == 0
    # function returns complex Ritz vectors by default
    u_ritz = u_ritz.real

    # check orthogonality of Ritz vectors
    assert np.allclose(u_ritz.T @ u_ritz, np.identity(numeig), rtol=1e-12)

    with h5py.File("data/test_eigensystem_krylov_symmetric_d.hdf5", "w") as file:
        file["a"]      = a
        file["vstart"] = vstart
        file["lambda"] = w
        file["u_ritz"] = u_ritz


def eigensystem_krylov_symmetric_c_data():

    # random number generator
    rng = np.random.default_rng(704)

    n = 174
    numiter = 33
    numeig = 5

    # random Hermitian matrix
    a = crandn((n, n), rng).astype(np.complex64) / np.sqrt(n)
    a = 0.5 * (a + a.conj().T)

    # random complex starting vector
    vstart = crandn(n, rng).astype(np.complex64) / np.sqrt(n)

    w, u_ritz = eigh_krylov(lambda x: a @ x, vstart, numiter, numeig)

    # check orthogonality of Ritz vectors
    assert np.allclose(u_ritz.conj().T @ u_ritz, np.identity(numeig), atol=1e-5, rtol=1e-5)

    with h5py.File("data/test_eigensystem_krylov_symmetric_c.hdf5", "w") as file:
        file["a"]      = a
        file["vstart"] = vstart
        file["lambda"] = w
        file["u_ritz"] = u_ritz


def eigensystem_krylov_symmetric_z_data():

    # random number generator
    rng = np.random.default_rng(207)

    n = 185
    numiter = 37
    numeig = 6

    # random Hermitian matrix
    a = crandn((n, n), rng) / np.sqrt(n)
    a = 0.5 * (a + a.conj().T)

    # random complex starting vector
    vstart = crandn(n, rng) / np.sqrt(n)

    w, u_ritz = eigh_krylov(lambda x: a @ x, vstart, numiter, numeig)

    # check orthogonality of Ritz vectors
    assert np.allclose(u_ritz.conj().T @ u_ritz, np.identity(numeig), rtol=1e-12)

    with h5py.File("data/test_eigensystem_krylov_symmetric_z.hdf5", "w") as file:
        file["a"]      = a
        file["vstart"] = vstart
        file["lambda"] = w
        file["u_ritz"] = u_ritz


def expm_krylov_symmetric_s_data():

    # random number generator
    rng = np.random.default_rng(381)

    n = 196
    numiter = 15
    # time step
    dt = 0.6

    # random symmetric matrix
    a = rng.standard_normal((n, n)) / np.sqrt(n)
    a = 0.5 * (a + a.T)

    # random input vector
    v = rng.standard_normal(n) / np.sqrt(n)

    # reference: exact matrix exponential applied to 'v'
    vt = expm(dt*a) @ v

    # Krylov approximation must agree with exact result
    assert np.allclose(expm_krylov_symmetric(lambda x: a @ x, v, dt, numiter),
                       vt, rtol=1e-12, atol=1e-12)

    with h5py.File("data/test_expm_krylov_symmetric_s.hdf5", "w") as file:
        file.attrs["dt"] = np.float32(dt)
        file["a"]  = a.astype(np.float32)
        file["v"]  = v.astype(np.float32)
        file["vt"] = vt.astype(np.float32)


def expm_krylov_symmetric_d_data():

    # random number generator
    rng = np.random.default_rng(529)

    n = 213
    numiter = 21
    # time step (e.g., imaginary-time evolution)
    dt = -0.8

    # random symmetric matrix
    a = rng.standard_normal((n, n)) / np.sqrt(n)
    a = 0.5 * (a + a.T)

    # random input vector
    v = rng.standard_normal(n) / np.sqrt(n)

    # reference: exact matrix exponential applied to 'v'
    vt = expm(dt*a) @ v

    # Krylov approximation must agree with exact result
    assert np.allclose(expm_krylov_symmetric(lambda x: a @ x, v, dt, numiter),
                       vt, rtol=1e-13, atol=1e-13)

    with h5py.File("data/test_expm_krylov_symmetric_d.hdf5", "w") as file:
        file.attrs["dt"] = dt
        file["a"]  = a
        file["v"]  = v
        file["vt"] = vt


def expm_krylov_symmetric_c_data():

    # random number generator
    rng = np.random.default_rng(674)

    n = 187
    numiter = 16
    # complex time step
    dt = 0.4 - 0.7j

    # random Hermitian matrix
    a = crandn((n, n), rng) / np.sqrt(n)
    a = 0.5 * (a + a.conj().T)

    # random complex input vector
    v = crandn(n, rng) / np.sqrt(n)

    # reference: exact matrix exponential applied to 'v'
    vt = expm(dt*a) @ v

    # Krylov approximation must agree with exact result
    assert np.allclose(expm_krylov_symmetric(lambda x: a @ x, v, dt, numiter),
                       vt, rtol=1e-12, atol=1e-12)

    with h5py.File("data/test_expm_krylov_symmetric_c.hdf5", "w") as file:
        file.attrs["dt"] = np.complex64(dt)
        file["a"]  = a.astype(np.complex64)
        file["v"]  = v.astype(np.complex64)
        file["vt"] = vt.astype(np.complex64)


def expm_krylov_symmetric_z_data():

    # random number generator
    rng = np.random.default_rng(805)

    n = 232
    numiter = 24
    # complex time step
    dt = -0.3 - 1.1j

    # random Hermitian matrix
    a = crandn((n, n), rng) / np.sqrt(n)
    a = 0.5 * (a + a.conj().T)

    # random complex input vector
    v = crandn(n, rng) / np.sqrt(n)

    # reference: exact matrix exponential applied to 'v'
    vt = expm(dt*a) @ v

    # Krylov approximation must agree with exact result
    assert np.allclose(expm_krylov_symmetric(lambda x: a @ x, v, dt, numiter),
                       vt, rtol=1e-13, atol=1e-13)

    with h5py.File("data/test_expm_krylov_symmetric_z.hdf5", "w") as file:
        file.attrs["dt"] = dt
        file["a"]  = a
        file["v"]  = v
        file["vt"] = vt


def main():
    lanczos_iteration_s_data()
    lanczos_iteration_d_data()
    lanczos_iteration_c_data()
    lanczos_iteration_z_data()
    eigensystem_krylov_symmetric_s_data()
    eigensystem_krylov_symmetric_d_data()
    eigensystem_krylov_symmetric_c_data()
    eigensystem_krylov_symmetric_z_data()
    expm_krylov_symmetric_s_data()
    expm_krylov_symmetric_d_data()
    expm_krylov_symmetric_c_data()
    expm_krylov_symmetric_z_data()


if __name__ == "__main__":
    main()
