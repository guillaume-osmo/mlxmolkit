"""Independently verify benchmark coordinates against the declared input stereo."""
from rdkit import Chem


def _specified_stereo(mol):
    supported = (Chem.StereoType.Atom_Tetrahedral, Chem.StereoType.Bond_Double)
    return {
        (item.type, item.centeredOn): (item.descriptor, tuple(item.controllingAtoms))
        for item in Chem.FindPotentialStereo(mol, flagPossible=False)
        if item.type in supported and item.specified == Chem.StereoSpecified.Specified
    }


def validate_stereo(template, mol, stage):
    """Check each conformer's coordinates in the template's atom order."""
    expected = _specified_stereo(template)
    if not expected:
        return

    probe = Chem.Mol(mol)
    for conformer in probe.GetConformers():
        # Derive the assignments from this conformer, independent of any tags
        # on the input molecule or assignments made for the previous conformer.
        Chem.RemoveStereochemistry(probe)
        conf_id = conformer.GetId()
        Chem.AssignStereochemistryFrom3D(probe, confId=conf_id)
        actual = _specified_stereo(probe)
        for center, assignment in expected.items():
            if actual.get(center) != assignment:
                kind, index = center
                smiles = Chem.MolToSmiles(Chem.RemoveHs(template))
                raise RuntimeError(
                    f"{stage} changed specified {kind} stereo at index {index} "
                    f"in conformer {conf_id} of {smiles}"
                )
