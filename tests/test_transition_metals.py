"""PM6 for transition metals, and the d-orbital terms they exposed. Needs no MOPAC binary.

The reference heats (kcal/mol) and metal charges are OpenMOPAC v23.2.5 results at these geometries.
"""
import warnings

import numpy as np
import pytest

from mlxmolkit.nddo import nddo_energy
from mlxmolkit.nddo.d_two_center import _yx_pair_w, _yy_pair_w
from mlxmolkit.nddo.gradient import nddo_gradient
from mlxmolkit.nddo.methods import get_params
from mlxmolkit.nddo.scf import nddo_energy_batch, rm1_energy_batch_mlx


def _ring(*degrees):
    return [(np.cos(np.radians(a)), np.sin(np.radians(a)), 0.0) for a in degrees]


_AXIS = [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
_SHAPES = {
    "linear": _ring(0, 180), "trigonal": _ring(0, 120, 240), "square": _ring(0, 90, 180, 270),
    "tetrahedral": np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3.0),
    "bipyramid": _ring(0, 120, 240) + _AXIS, "octahedral": _ring(0, 90, 180, 270) + _AXIS,
}
_LIGANDS = {"H": (1,), "O": (8,), "F": (9,), "Cl": (17,), "CO": (6, 8)}

# metal, Z, ligand, shape, metal-ligand distance (A), charge, heat of formation, metal charge
_COMPOUNDS = [
    ("Sc", 21, "Cl", "trigonal", 2.30, 0, -161.598, 0.8010),
    ("Ti", 22, "Cl", "tetrahedral", 2.17, 0, -173.554, 0.4431),
    ("V", 23, "F", "bipyramid", 1.72, 0, -351.412, 1.9687),
    ("Cr", 24, "O", "tetrahedral", 1.60, -2, -149.274, 1.3604),
    ("Mn", 25, "CO", "octahedral", 1.90, 1, -78.485, -0.7044),
    ("Fe", 26, "CO", "bipyramid", 1.82, 0, -111.744, -0.0378),
    ("Co", 27, "CO", "bipyramid", 1.85, 1, 50.026, 0.8024),
    ("Ni", 28, "CO", "tetrahedral", 1.84, 0, -104.887, -0.3664),
    ("Cu", 29, "Cl", "linear", 2.10, -1, -94.021, 0.4201),
    ("Y", 39, "Cl", "trigonal", 2.45, 0, -176.065, 1.2845),
    ("Zr", 40, "Cl", "tetrahedral", 2.32, 0, -198.519, 0.6557),
    ("Nb", 41, "F", "bipyramid", 1.88, 0, -394.751, 1.7255),
    ("Mo", 42, "CO", "octahedral", 2.06, 0, -226.893, 0.0110),
    ("Tc", 43, "CO", "octahedral", 2.00, 1, -65.485, -0.2555),
    ("Ru", 44, "CO", "bipyramid", 1.95, 0, -134.955, -0.5484),
    ("Rh", 45, "CO", "square", 1.95, 1, 95.886, -0.1116),
    ("Pd", 46, "Cl", "square", 2.30, -2, -106.188, 0.8174),
    ("Ag", 47, "Cl", "linear", 2.35, -1, -101.304, 0.4655),
    ("La", 57, "Cl", "trigonal", 2.60, 0, -159.413, 1.2576),
    ("Lu", 71, "Cl", "trigonal", 2.40, 0, -155.758, 1.6197),
    ("Hf", 72, "Cl", "tetrahedral", 2.32, 0, -200.595, -0.7310),
    ("Ta", 73, "Cl", "bipyramid", 2.30, 0, -152.267, 1.0927),
    ("W", 74, "CO", "octahedral", 2.06, 0, -204.578, -1.0656),
    ("Os", 76, "CO", "bipyramid", 1.95, 0, -148.676, -3.2103),
    ("Ir", 77, "CO", "bipyramid", 1.95, 1, 147.463, 0.8394),
    ("Pt", 78, "Cl", "square", 2.32, -2, -101.087, 0.1111),
    ("Au", 79, "Cl", "linear", 2.28, -1, -66.300, 0.3160),
    ("Hg", 80, "Cl", "linear", 2.25, 0, -22.968, 0.6089),
    # MOPAC needs the keyword CAMP to reach these states. Its default stops in excited ones, at
    # 52.578 and 458.898, and so did a plain SCF here.
    ("Re", 75, "CO", "octahedral", 2.00, 1, 9.203, -1.6440),
    ("W", 74, "H", "octahedral", 1.75, 0, 243.358, 0.1914),
]
# Each was wrong for its own reason: fluorine's hpp, the order of a d-d pair, the valence of Zn and
# Cd, a pair without core parameters, and the Si-O term.
_MAIN_GROUP = [
    ("SF6", 16, "F", "octahedral", 1.56, -301.928, 2.4442),
    ("SiF4", 14, "F", "tetrahedral", 1.56, -375.089, 0.9224),
    ("GeCl4", 32, "Cl", "tetrahedral", 2.11, -120.594, 0.9389),
    ("ZnCl2", 30, "Cl", "linear", 2.10, -51.021, 0.2251),
    ("CdCl2", 48, "Cl", "linear", 2.28, -42.195, 0.9096),
    ("SrCl2", 38, "Cl", "linear", 2.63, -115.130, 0.9915),
    ("SiO2", 14, "O", "linear", 1.50, -52.664, 0.9646),
]
_WATER = ([8, 1, 1], np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]]))
_PCL3 = ([15, 17, 17, 17], np.array([[0, 0, 0], [1.8, 0, 0.9], [-0.9, 1.5588, 0.9], [-0.9, -1.5588, 0.9]]))


def _build(z, ligand, shape, distance):
    atoms, coords = [z], [np.zeros(3)]
    for direction in np.asarray(_SHAPES[shape], dtype=float):
        for k, atom in enumerate(_LIGANDS[ligand]):
            atoms.append(atom)
            coords.append(direction * (distance + 1.14 * k))
    return atoms, np.array(coords)


@pytest.mark.parametrize("metal,z,ligand,shape,distance,charge,heat,q_metal", _COMPOUNDS,
                         ids=[f"{c[0]}-{c[2]}" for c in _COMPOUNDS])
def test_metal_compound_matches_mopac(metal, z, ligand, shape, distance, charge, heat, q_metal):
    result = nddo_energy(*_build(z, ligand, shape, distance), method="PM6", molecular_charge=charge, max_iter=300)
    assert result["converged"]
    assert result["heat_of_formation_kcal"] == pytest.approx(heat, abs=0.3)
    assert result["charges"][0] == pytest.approx(q_metal, abs=0.002)


@pytest.mark.parametrize("name,z,ligand,shape,distance,heat,q_center", _MAIN_GROUP, ids=[c[0] for c in _MAIN_GROUP])
def test_main_group_compound_matches_mopac(name, z, ligand, shape, distance, heat, q_center):
    result = nddo_energy(*_build(z, ligand, shape, distance), method="PM6", max_iter=300)
    assert result["converged"]
    assert result["heat_of_formation_kcal"] == pytest.approx(heat, abs=0.05)
    assert result["charges"][0] == pytest.approx(q_center, abs=0.002)


@pytest.mark.parametrize("z,ligand,shape,distance", [(22, "Cl", "tetrahedral", 2.17), (21, "Cl", "trigonal", 2.30)], ids=["TiCl4", "ScCl3"])
def test_gradient_matches_finite_difference(z, ligand, shape, distance):
    """Sc also has its own core radius (rho_core)."""
    atoms, coords = _build(z, ligand, shape, distance)
    coords = coords + np.random.default_rng(0).normal(scale=0.02, size=coords.shape)
    _, gradient = nddo_gradient(atoms, coords, method="PM6")
    step = 2e-4
    for atom in (0, 1):
        for axis in range(3):
            energy = []
            for sign in (1, -1):
                moved = coords.copy()
                moved[atom, axis] += sign * step
                energy.append(nddo_energy(atoms, moved, method="PM6", conv_tol=1e-9, max_iter=400)["energy_eV"])
            assert gradient[atom, axis] == pytest.approx((energy[0] - energy[1]) / (2 * step), abs=1e-3)


def test_every_metal_is_tested():
    metals = {z for z, p in get_params("PM6").items() if p.d_electrons}
    assert metals == {c[1] for c in _COMPOUNDS} - {80}
    assert metals == {*range(21, 30), *range(39, 48), 57, *range(71, 80)}


@pytest.mark.parametrize("atoms,coords,charge", [(*_PCL3, 0), (*_build(78, "Cl", "square", 2.32), -2)], ids=["PCl3", "PtCl4"])
def test_energy_does_not_depend_on_orientation(atoms, coords, charge):
    """A wrong sign in the d-d overlap changed these by up to 1.8 kcal/mol."""
    heats = []
    for seed in range(3):
        rotation, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
        rotation *= np.sign(np.linalg.det(rotation))
        heats.append(nddo_energy(atoms, coords @ rotation.T, method="PM6", molecular_charge=charge)["heat_of_formation_kcal"])
    assert np.ptp(heats) < 1e-3


@pytest.mark.parametrize("partner,pair", [(6, _yx_pair_w), (17, _yy_pair_w)], ids=["C", "Cl"])
def test_d_quadrupole_signs(partner, pair):
    """In (dd|pp) along z, x2-y2 * z2 has -2/sqrt(3) times the xx-yy quadrupole of xz * xz."""
    table = get_params("PM6")
    w = pair(table[44], table[partner], np.zeros(3), np.array([0.0, 0.0, 2.0]))
    xx_yy = w[:, :, 1, 1] - w[:, :, 2, 2]
    assert abs(xx_yy[5, 5]) > 1e-4
    assert xx_yy[4, 6] / xx_yy[5, 5] == pytest.approx(-2.0 / np.sqrt(3.0), abs=1e-4)
    assert xx_yy[7, 7] == pytest.approx(-xx_yy[5, 5], abs=1e-9)


@pytest.mark.parametrize("batch", [nddo_energy_batch, rm1_energy_batch_mlx])
def test_pm6_batch_equals_single(batch):
    """Batch PM6 used the AM1 core repulsion (water came out at -154 instead of -54 kcal/mol)."""
    molecules = [_WATER, _PCL3, _build(22, "Cl", "tetrahedral", 2.17)]
    for (atoms, coords), result in zip(molecules, batch(molecules, method="PM6")):
        single = nddo_energy(atoms, coords, method="PM6")
        assert result["converged"]
        assert result["heat_of_formation_kcal"] == pytest.approx(single["heat_of_formation_kcal"], abs=0.01)
        np.testing.assert_allclose(result["charges"], single["charges"], atol=2e-4)


def test_no_warning_for_metals():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        nddo_energy(*_build(29, "Cl", "linear", 2.10), method="PM6", molecular_charge=-1)
