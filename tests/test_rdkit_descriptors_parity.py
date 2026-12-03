import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

from mlxmolkit import Property3D, calc_3d_properties


def test_3d_descriptor_conformer_ids():
    mol = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
    assert len(AllChem.EmbedMultipleConfs(mol, 4, randomSeed=42)) == 4
    mol.RemoveConformer(1)
    ids = [conf.GetId() for conf in mol.GetConformers()]
    properties = [Property3D.DCLV_VOLUME, Property3D.PMI1, Property3D.EEM_CHARGES]
    rows = calc_3d_properties([mol], properties)[0]
    assert list(rows) == ids
    for conf_id, values in rows.items():
        assert values["DCLVVolume"] == rdMolDescriptors.DoubleCubicLatticeVolume(mol, False, True, 1.4, conf_id).GetVolume()
        assert values["PMI1"] == rdMolDescriptors.CalcPMI1(mol, conf_id)
        np.testing.assert_allclose(values["EEMcharges"], rdMolDescriptors.CalcEEMcharges(mol, conf_id))


def test_device_moments_and_autotuner_use_rdkit_reference():
    from mlxmolkit import tune_validated
    from mlxmolkit.descriptors3d import _MOMENTS

    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccsc1C#C"))
    ids = list(AllChem.EmbedMultipleConfs(mol, 3, randomSeed=35))
    mol.RemoveConformer(ids[1])
    requested = [*sorted(_MOMENTS), Property3D.DCLV_POLAR_SURFACE_AREA, Property3D.EEM_CHARGES]
    expected = calc_3d_properties([mol], requested, include_s_and_p=True)[0]
    got = calc_3d_properties([mol], requested, include_s_and_p=True, backend="mlx")[0]
    assert list(got) == [ids[0], ids[2]]
    for conf_id in got:
        for prop, values in expected[conf_id].items():
            np.testing.assert_allclose(got[conf_id][prop], values, rtol=3e-6, atol=2e-6)

    settings = tune_validated(lambda size: size, [{"size": 1}, {"size": 2}],
                              matches_reference=lambda value: value == 2, synchronize=lambda _: None, repeats=2)
    assert [r.settings for r in settings] == [{"size": 2}]


def test_autotuner_continues_after_incorrect_and_failed_trials():
    from mlxmolkit import tune_validated

    def run(size):
        if size < 0:
            raise RuntimeError("unavailable setting")
        return size

    failures = []
    results = tune_validated(run, [{"size": -1}, {"size": 1}, {"size": 2}],
                             matches_reference=lambda value: value == 2,
                             synchronize=lambda _: None, failures=failures, repeats=2)
    assert [record.settings["size"] for record in failures] == [-1, 1]
    assert [result.settings["size"] for result in results] == [2]
