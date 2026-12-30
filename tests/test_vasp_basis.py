"""Plane-wave basis reconstruction for VASP WAVECAR files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.synthetic_wavecar import write_synthetic_wavecar
from unmochan.io.vasp_wfc import (
    HSQDTM,
    WavecarReader,
    compute_weights_from_wavecar,
    generate_vasp_g_vectors,
    select_vasp_g_vectors_by_count,
)

pytestmark = pytest.mark.unit

# Hexagonal cell (60 deg between a1 and a2), where a box bounded by G_max/|b_i|
# is too small by sin 60 deg.
A = 13.8  # sqrt(19) x 3.16 A: the 13.17 deg twisted MoS2 cell
HEX = np.array([[A, 0.0, 0.0], [-A / 2, A * np.sqrt(3) / 2, 0.0], [0.0, 0.0, 4.0]])
ENCUT = 400.0
KPOINTS = [np.zeros(3), np.array([1 / 3, 1 / 3, 0.0]), np.array([0.21, -0.07, 0.0])]


def _brute_force_sphere(lattice: np.ndarray, kpoint: np.ndarray, encut: float) -> set:
    reciprocal = 2.0 * np.pi * np.linalg.inv(lattice).T
    # Twice the exact per-axis bound, independent of the code under test.
    g_max = np.sqrt(encut / HSQDTM) + np.linalg.norm(kpoint @ reciprocal)
    m = 2 * np.ceil(g_max * np.linalg.norm(lattice, axis=1) / (2 * np.pi)).astype(int) + 2
    axes = [np.arange(-mi, mi + 1) for mi in m]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    cart = (grid + kpoint) @ reciprocal
    keep = HSQDTM * np.einsum("ij,ij->i", cart, cart) <= encut + 1e-10
    return {tuple(v) for v in grid[keep]}


@pytest.mark.parametrize("kpoint", KPOINTS)
def test_hexagonal_sphere_is_complete(kpoint: np.ndarray) -> None:
    generated = generate_vasp_g_vectors(HEX, kpoint, ENCUT)
    assert {tuple(v) for v in generated} == _brute_force_sphere(HEX, kpoint, ENCUT)
    assert len({tuple(v) for v in generated}) == generated.shape[0]


@pytest.mark.parametrize("kpoint", KPOINTS)
def test_count_selection_reproduces_sphere(kpoint: np.ndarray) -> None:
    generated = generate_vasp_g_vectors(HEX, kpoint, ENCUT)
    selected = select_vasp_g_vectors_by_count(HEX, kpoint, ENCUT, generated.shape[0])
    np.testing.assert_array_equal(selected, generated)  # same set, same scan order


def _next_shell(kpoint: np.ndarray) -> np.ndarray:
    """A sphere one |k+G| shell larger than the HSQDTM sphere: what a VASP build
    with a slightly different hbar^2/2m stores."""

    n_g = generate_vasp_g_vectors(HEX, kpoint, ENCUT).shape[0]
    larger = generate_vasp_g_vectors(HEX, kpoint, 1.005 * ENCUT)
    reciprocal = 2.0 * np.pi * np.linalg.inv(HEX).T
    cart = (larger + kpoint) @ reciprocal
    kinetic = np.round(HSQDTM * np.einsum("ij,ij->i", cart, cart), 8)
    shells = np.unique(kinetic)
    boundary = shells[np.searchsorted(shells, np.sort(kinetic)[n_g - 1]) + 1]
    return larger[kinetic <= boundary]


def test_reader_falls_back_to_stored_count(tmp_path: Path) -> None:
    kpoint = KPOINTS[2]
    basis = _next_shell(kpoint)
    assert basis.shape[0] > generate_vasp_g_vectors(HEX, kpoint, ENCUT).shape[0]
    # Weight only on G with even n1: unfolding onto a 2x cell along a1 gives
    # back the fraction of such vectors, which depends on the exact basis.
    coeffs = (basis[:, 0] % 2 == 0).astype(np.complex128)
    wavecar = tmp_path / "WAVECAR"
    write_synthetic_wavecar(
        wavecar,
        lattice=HEX,
        encut=ENCUT,
        rtag=45210,
        kpoints=kpoint[None],
        energies=np.array([[-1.0]]),
        occupations=np.array([[1.0]]),
        coefficients=coeffs[None, None, None, :],
        g_vectors_per_k=[basis],
        record_length=16 * (basis.shape[0] + 8),
    )
    with WavecarReader(wavecar) as reader:
        header = reader.read_kpoint_header(1, 1)
    np.testing.assert_array_equal(header.g_vectors, basis)
    assert header.n_components == 1

    supercell = np.diag([2, 1, 1])
    k_prim = (kpoint @ np.linalg.inv(supercell).T)[None]  # k_sc = k_pc @ T.T
    _, _, weights = compute_weights_from_wavecar(wavecar, k_prim, kpoint[None], supercell)
    assert weights[0, 0] == pytest.approx(1.0)


def test_count_selection_rejects_split_shell() -> None:
    kpoint = np.zeros(3)
    generated = generate_vasp_g_vectors(HEX, kpoint, ENCUT)
    # At Gamma every shell of the hexagonal cell has >= 2 members (G and -G).
    with pytest.raises(ValueError, match="split a shell"):
        select_vasp_g_vectors_by_count(HEX, kpoint, ENCUT, generated.shape[0] + 1)


def test_count_selection_rejects_far_boundary() -> None:
    n_g = generate_vasp_g_vectors(HEX, np.zeros(3), 0.5 * ENCUT).shape[0]
    with pytest.raises(ValueError):
        select_vasp_g_vectors_by_count(HEX, np.zeros(3), ENCUT, n_g)
