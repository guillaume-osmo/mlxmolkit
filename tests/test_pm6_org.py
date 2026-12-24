"""PM6-ORG against OpenMOPAC for all 18 elements of the method. Needs no MOPAC binary.

The reference heats (kcal/mol) and charges are OpenMOPAC v23.2.5 results at these geometries, with
the keywords PM6-ORG 1SCF PRECISE.
"""
import numpy as np
import pytest

from mlxmolkit.nddo import nddo_energy
from mlxmolkit.nddo.gradient import nddo_gradient
from mlxmolkit.nddo.integrals import nuclear_repulsion_for_method, pair_repulsion_for_method
from mlxmolkit.nddo.methods import get_params
from mlxmolkit.nddo.params import EV_TO_KCAL
from mlxmolkit.nddo.pm6_d3h4 import d3_energy, hh_repulsion
from mlxmolkit.nddo.pm6_org_corrections import PM6_ORG_DISP, corrections
from mlxmolkit.nddo.pwcct import c_triple_bond_correction, get_pwcct_org
from mlxmolkit.nddo.scf import nddo_energy_batch, rm1_energy_batch_mlx


def _ring(*degrees):
    return [(np.cos(np.radians(a)), np.sin(np.radians(a)), 0.0) for a in degrees]


_AXIS = [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
_SHAPES = {
    "single": _ring(0), "bent": _ring(0, 110), "linear": _ring(0, 180), "trigonal": _ring(0, 120, 240),
    "tetrahedral": np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3.0),
    "bipyramid": _ring(0, 120, 240) + _AXIS, "octahedral": _ring(0, 90, 180, 270) + _AXIS,
}
_LIGANDS = {"H": (1,), "O": (8,), "F": (9,), "Cl": (17,), "Se": (34,), "Br": (35,), "I": (53,),
            "CO": (6, 8), "CN": (6, 7)}

# name, Z, ligand, shape, distance (A), charge, heat of formation, charge of the first atom
_COMPOUNDS = [
    ("CF4", 6, "F", "tetrahedral", 1.33, 0, -216.6011, 0.7824),
    ("NH4+", 7, "H", "tetrahedral", 1.02, 1, 141.1773, 0.2804),
    ("H2O", 8, "H", "bent", 0.96, 0, -54.6404, -0.6306),
    ("NaI", 11, "I", "single", 2.71, 0, -161.4837, 0.3571),
    ("MgCl2", 12, "Cl", "linear", 2.18, 0, -96.0414, 0.7292),
    ("PCl5", 15, "Cl", "bipyramid", 2.10, 0, -104.0092, 0.9939),
    ("SF6", 16, "F", "octahedral", 1.56, 0, -286.3655, 1.8864),
    ("ClO3-", 17, "O", "trigonal", 1.49, -1, -16.0852, 2.3834),
    ("KBr", 19, "Br", "single", 2.82, 0, -31.3802, 0.7490),
    ("CaF2", 20, "F", "linear", 2.10, 0, -179.3916, 1.3853),
    ("Fe(CO)5", 26, "CO", "bipyramid", 1.82, 0, -106.5289, -0.3660),
    ("Fe(CO)4--", 26, "CO", "tetrahedral", 1.78, -2, -33.9510, -1.3981),
    ("FeCl4", 26, "Cl", "tetrahedral", 2.20, 0, 79.7111, 0.4698),
    ("Co(CO)5+", 27, "CO", "bipyramid", 1.85, 1, 92.8225, 1.4159),
    ("Co(CN)6---", 27, "CN", "octahedral", 1.90, -3, 258.9785, -0.4606),
    ("CoF", 27, "F", "single", 1.80, 0, 44.6845, 0.1189),
    ("ZnCl2", 30, "Cl", "linear", 2.10, 0, -47.3076, 0.4819),
    ("ZnI4--", 30, "I", "tetrahedral", 2.65, -2, -16.9904, 0.1426),
    ("SeF6", 34, "F", "octahedral", 1.69, 0, -262.7934, 2.2995),
    ("BrF5", 35, "F", "bipyramid", 1.75, 0, -99.8651, 2.2989),
    ("ICl", 53, "Cl", "single", 2.32, 0, -55.4339, 0.0815),
    # MOPAC has no core parameters for the pairs Se-I and Ca-Se
    ("SeI2", 34, "I", "bent", 2.50, 0, 72.5190, 0.2289),
    ("CaSe", 20, "Se", "single", 2.60, 0, -42.3316, 0.8507),
]

_WATER = [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]
# name: atoms, coordinates (A), charge, heat of formation, charges
_MOLECULES = {
    "hydrogen bond": (
        [8, 1, 1, 8, 1, 1], _WATER + [[2.86, 0.05, 0.03], [3.2, 0.5, 0.75], [3.2, 0.5, -0.75]], 0,
        -113.0300, [-0.6321, 0.3288, 0.2936, -0.6238, 0.3159, 0.3176]),
    # Beyond 5.5 A the hydrogen-bond polynomial diverges, and MOPAC leaves it out.
    "distant waters": (
        [8, 1, 1, 8, 1, 1], _WATER + [[6.86, 0.05, 0.03], [7.2, 0.5, 0.75], [7.2, 0.5, -0.75]], 0,
        -109.7229, [-0.6047, 0.3036, 0.3011, -0.6153, 0.3069, 0.3084]),
    "propyne": (
        [6, 6, 6, 1, 1, 1, 1], [[0, 0, 0], [1.2, 0.01, 0], [2.66, 0, 0.02], [-1.06, 0, 0],
                               [3.04, 1.02, 0], [3.04, -0.51, 0.88], [3.04, -0.51, -0.88]], 0,
        48.8989, [-0.1347, -0.0720, -0.0960, 0.1072, 0.0654, 0.0640, 0.0661]),
    # Two C-C bonds on the slope of the triple-bond term
    "butatriene": (
        [6, 6, 6, 6, 1, 1, 1, 1], [[0, 0, 0], [1.31, 0.02, 0], [2.57, 0, 0.03], [3.88, 0, 0],
                                  [-0.56, 0.93, 0], [-0.56, -0.93, 0], [4.44, 0.93, 0], [4.44, -0.93, 0]], 0,
        78.9968, [-0.0831, -0.0636, -0.0635, -0.0829, 0.0726, 0.0740, 0.0732, 0.0734]),
    # Beyond 7 A the integrals are those of point charges
    "distant ions": ([11, 17], [[0, 0, 0], [7.5, 0.3, 0.2]], 0, 44.3872, [0.9996, -0.9996]),
    "acetate and water": (
        [6, 8, 8, 6, 1, 1, 1, 8, 1, 1],
        [[0, 0, 0], [1.1, 0.65, 0], [-1.12, 0.6, 0], [0.02, -1.52, 0], [1.05, -1.9, 0], [-0.5, -1.9, 0.88],
         [-0.5, -1.9, -0.88], [3.4, 2.0, 0.1], [2.55, 1.53, 0.05], [4.1, 1.35, 0]], -1,
        -193.3684, [0.9427, -0.9151, -0.8370, -0.3331, 0.0554, 0.0554, 0.0551, -0.7161, 0.4063, 0.2864]),
}


def _build(z, ligand, shape, distance):
    atoms, coords = [z], [np.zeros(3)]
    for direction in np.asarray(_SHAPES[shape], dtype=float):
        for k, atom in enumerate(_LIGANDS[ligand]):
            atoms.append(atom)
            coords.append(direction * (distance + 1.14 * k))
    return atoms, np.array(coords)


def _system(name):
    """Atoms, coordinates and charge of a named system."""
    if name in _MOLECULES:
        atoms, coords, charge, _, _ = _MOLECULES[name]
        return atoms, np.array(coords, dtype=float), charge
    compound = next(c for c in _COMPOUNDS if c[0] == name)
    return *_build(*compound[1:5]), compound[5]


def _rotation(seed=1):
    rotation, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return rotation * np.sign(np.linalg.det(rotation))


def _energy(atoms, coords, charge=0, **options):
    return nddo_energy(atoms, coords, method="PM6_ORG", molecular_charge=charge, max_iter=300, **options)


@pytest.mark.parametrize("name,z,ligand,shape,distance,charge,heat,q_first", _COMPOUNDS,
                         ids=[c[0] for c in _COMPOUNDS])
def test_compound_matches_mopac(name, z, ligand, shape, distance, charge, heat, q_first):
    result = _energy(*_build(z, ligand, shape, distance), charge)
    assert result["converged"]
    assert result["heat_of_formation_kcal"] == pytest.approx(heat, abs=0.01)
    assert result["charges"][0] == pytest.approx(q_first, abs=5e-4)


@pytest.mark.parametrize("name", _MOLECULES)
def test_molecule_matches_mopac(name):
    atoms, coords, charge = _system(name)
    result = _energy(atoms, coords, charge)
    assert result["converged"]
    assert result["heat_of_formation_kcal"] == pytest.approx(_MOLECULES[name][3], abs=0.01)
    np.testing.assert_allclose(result["charges"], _MOLECULES[name][4], atol=5e-4)


def test_every_element_is_tested():
    tested = {z for c in _COMPOUNDS for z in _build(*c[1:5])[0]}
    assert tested == set(get_params("PM6_ORG"))
    assert tested == {1, 6, 7, 8, 9, 11, 12, 15, 16, 17, 19, 20, 26, 27, 30, 34, 35, 53}


@pytest.mark.parametrize("z,ligand,shape,distance,heat,mopac", [
    (26, "Cl", "linear", 2.10, 95.9087, 99.6444),
    (27, "H", "single", 1.50, 141.3419, 155.7026),
], ids=["FeCl2", "CoH"])
def test_open_d_shell_ends_below_the_state_of_mopac(z, ligand, shape, distance, heat, mopac):
    """MOPAC stops in an excited state of these. Started from its density, this SCF gives its heat."""
    result = _energy(*_build(z, ligand, shape, distance))
    assert result["converged"]
    assert result["heat_of_formation_kcal"] == pytest.approx(heat, abs=0.01)
    assert heat < mopac - 1.0


@pytest.mark.parametrize("name", ["butatriene", "distant ions", "acetate and water", "Fe(CO)5", "Co(CO)5+",
                                  "ZnCl2", "SeI2", "PCl5"])
def test_gradient_matches_finite_difference(name):
    atoms, coords, charge = _system(name)
    rng = np.random.default_rng(0)
    coords = (coords + rng.normal(scale=0.01, size=coords.shape)) @ _rotation()
    energy, gradient = nddo_gradient(atoms, coords, method="PM6_ORG", molecular_charge=charge)
    reference = _energy(atoms, coords, charge, conv_tol=1e-9)
    assert energy == pytest.approx(reference["energy_eV"], abs=1e-6)
    np.testing.assert_allclose(gradient.sum(0), 0.0, atol=1e-6)
    step = 5e-4
    for _ in range(3):
        direction = rng.normal(size=coords.shape)
        direction /= np.linalg.norm(direction)
        plus, minus = (_energy(atoms, coords + sign * step * direction, charge, conv_tol=1e-9,
                               P_init=reference["density"])["energy_eV"] for sign in (1, -1))
        assert np.sum(gradient * direction) == pytest.approx((plus - minus) / (2 * step), abs=2e-4)


@pytest.mark.parametrize("solve", [
    lambda molecules, charges: nddo_energy_batch(
        molecules, method="PM6_ORG", use_metal=False, molecular_charges=charges),
    lambda molecules, charges: nddo_energy_batch(
        molecules, method="PM6_ORG", use_metal=True, molecular_charges=charges),
    lambda molecules, charges: rm1_energy_batch_mlx(molecules, method="PM6_ORG", molecular_charges=charges),
], ids=["cpu", "metal", "mlx"])
def test_batch_equals_single(solve):
    systems = [_system(name) for name in [*_MOLECULES, "CF4", "PCl5", "SF6", "Fe(CO)5", "Co(CO)5+", "ZnCl2",
                                          "SeI2", "KBr"]]
    # Na2 has several self-consistent states, and undamped steps ended in a higher one.
    systems.append(([11, 11], np.array([[0, 0, 0], [3.08, 0, 0]]), 0))
    results = solve([(atoms, coords) for atoms, coords, _ in systems], [charge for *_, charge in systems])
    for system, result in zip(systems, results):
        single = _energy(*system)
        assert result["converged"]
        for key in ("heat_of_formation_kcal", "energy_kcal"):
            assert result[key] == pytest.approx(single[key], abs=0.02)
        # The charge of Na2 is so soft that single precision leaves 0.001 e.
        np.testing.assert_allclose(result["charges"], single["charges"], atol=2e-3 if system[0] == [11, 11] else 2e-4)


@pytest.mark.parametrize("name", ["acetate and water", "PCl5", "Fe(CO)5", "Co(CN)6---"])
def test_energy_does_not_depend_on_orientation(name):
    atoms, coords, charge = _system(name)
    heats = [_energy(atoms, coords @ _rotation(seed), charge)["heat_of_formation_kcal"] for seed in range(3)]
    assert np.ptp(heats) < 1e-3


def test_energy_includes_the_corrections():
    atoms, coords, charge = _system("hydrogen bond")
    result = _energy(atoms, coords, charge)
    terms = corrections(atoms, coords)
    assert terms["hydrogen_bond"] < -0.5
    assert (result["energy_eV"] - result["electronic_eV"] - result["nuclear_eV"]) * EV_TO_KCAL == pytest.approx(
        sum(terms.values()), abs=1e-6)


@pytest.mark.parametrize("name", ["distant waters", "propyne", "butatriene", "acetate and water", "Fe(CO)5"])
def test_corrections_equal_the_scalar_routines(name):
    atoms, coords, _ = _system(name)
    terms = corrections(atoms, coords)
    assert terms["dispersion"] == pytest.approx(d3_energy(atoms, coords, params=PM6_ORG_DISP)["e_disp"], abs=1e-9)
    assert terms["hydrogen_repulsion"] == pytest.approx(hh_repulsion(atoms, coords), abs=1e-9)
    assert terms["triple_bond"] == pytest.approx(c_triple_bond_correction(atoms, coords), abs=1e-9)
    if name == "distant waters":
        assert terms["hydrogen_bond"] == 0.0


def test_pair_repulsion_adds_up_and_covers_pairs_without_parameters():
    params = get_params("PM6_ORG")
    assert get_pwcct_org(34, 53) == (0.0, 0.0)
    atoms, coords, _ = _system("SeI2")
    pairs = [pair_repulsion_for_method(atoms, coords, i, j, params, "PM6_ORG") for i, j in ((0, 1), (0, 2), (1, 2))]
    assert sum(pairs) == pytest.approx(nuclear_repulsion_for_method(atoms, coords, params, "PM6_ORG"), abs=1e-10)


def test_parameters_have_the_precision_of_mopac():
    """Six decimals of the parameters are not enough for 0.001 kcal/mol."""
    params = get_params("PM6_ORG")
    assert params[6].Uss == -49.97894304
    assert params[1].gauss_K[0] == -0.00418845
    assert get_pwcct_org(1, 1) == (4.9687374, 5.50167002)
    assert params[26].rho_core == 1.47728348
    # Iron has a core radius of its own in PM6-ORG; cobalt and zinc must not borrow one from PM6.
    assert params[27].rho_core == params[30].rho_core == 0.0


def test_import_tool_reads_the_fortran_source():
    from tools.import_pm6_org_params import extract
    atoms, pairs = extract("""
      data     uss_org(  6)/     -49.97894304D0/
      data gues_org1(  6,1)/       0.02037941D0/
      alpb( 7, 6) =     2.68610800d0 !    Nitrogen -       Carbon
      xfac( 7, 6) =     0.85994900d0 !    Nitrogen -       Carbon
    """)
    carbon = next(row for row in atoms if row["N"] == 6)
    assert (carbon["U_ss"], carbon["Gaussian1_K"], carbon["rho_core"]) == (-49.97894304, 0.02037941, 0.0)
    assert pairs == [(7, 6, 2.686108, 0.859949)]
