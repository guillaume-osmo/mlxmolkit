import numpy as np
from rdkit import Chem
from mlxmolkit import SubstructLibrary, find_mcs_pairs


def test_substructure_queries_and_mcs_cpu_fallbacks():
    targets = [Chem.MolFromSmiles("C1CC1"), Chem.MolFromSmiles("C=C")]
    queries = [Chem.MolFromSmarts("[#6]-,=[#6]"), Chem.MolFromSmarts("[$([#6;r3])]"), Chem.MolFromSmarts("")]
    library = SubstructLibrary(targets)
    expected = [[target.GetSubstructMatches(query, maxMatches=2) for target in targets] for query in queries]
    assert library.search(queries, max_matches=2) == expected
    np.testing.assert_array_equal(library.search(queries, mode="count", max_matches=2),
                                  [[len(matches) for matches in row] for row in expected])
    np.testing.assert_array_equal(library.search(queries, mode="has"),
                                  [[bool(matches) for matches in row] for row in expected])
    assert find_mcs_pairs([(targets[0], Chem.MolFromSmiles("CCC"))])[0].numAtoms == 3


def test_screened_smarts_matches_reference_for_recursive_and_stereochemical_queries():
    targets = [Chem.MolFromSmiles(s) for s in ("F[C@H](C)Cl", "F[C@@H](C)Cl", "C=O", "CC(=O)O",
                                             "C1CC1", "[13CH3][NH3+]", "c1ccncc1")]
    queries = [Chem.MolFromSmarts(s) for s in ("F[C@H](C)Cl", "[$(C=O)]", "C-,=O", "[#6;r3]",
                                               "[13C]", "[$([a]);!$([nH])]", "", "[N+]")]
    screened = SubstructLibrary(targets)
    direct = SubstructLibrary(targets, screen=False)
    for backend in ("auto", "rdkit", "mlx"):
        for mode in ("has", "count", "matches"):
            for chirality in (False, True):
                actual = screened.search(queries, mode=mode, use_chirality=chirality, block_size=2, backend=backend)
                expected = direct.search(queries, mode=mode, use_chirality=chirality, backend="mlx")
                if mode == "matches":
                    assert actual == expected
                else:
                    np.testing.assert_array_equal(actual, expected)
