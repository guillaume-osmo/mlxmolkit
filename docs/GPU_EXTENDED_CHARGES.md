# GPU eEEM and ePEOP charges

MLXMolKit includes the atom typing and published parameters from Guillaume
Godin's [rdkit_ext_charges](https://github.com/guillaume-osmo/rdkit_ext_charges)
at revision `19ae7264685afd56e6e644db481c1b6955e31029`. The numerical
calculation runs through MLX and Metal. RDKit supplies atom types, molecular
graphs, and the chosen conformer coordinates.

| Model | Input | Reference used for fitting |
| --- | --- | --- |
| eEEM | 3D geometry with explicit hydrogen atoms | g-xTB atomic charges |
| ePEOP | Molecular graph | Espaloma and PM6 charges for the extended atom types |
| ePEOP-BCC | Molecular graph and AM1-BCC-like atom typing | AM1-BCC charges |

```python
from rdkit import Chem
from rdkit.Chem import AllChem
from mlxmolkit import eeem_charges_mlx, epeop_charges_mlx

mol = Chem.AddHs(Chem.MolFromSmiles("CC(=O)[O-]"))
q_epeop = epeop_charges_mlx(mol)
q_epeop_bcc = epeop_charges_mlx(mol, bcc=True)

conf_id = AllChem.EmbedMolecule(mol, randomSeed=42)
if conf_id < 0:
    raise RuntimeError("RDKit could not generate a conformer")
q_eeem = eeem_charges_mlx(mol, conf_id=conf_id)
```

The batch APIs `eeem_charges_batch_mlx` and `epeop_charges_batch_mlx`
return MLX float32 arrays in input and atom order. eEEM groups conformers by
atom count and accepts an optional conformer ID for each molecule. It assembles
the constrained system with compensated arithmetic, uses a pivoted GPU solve,
and refines against a compensated residual. Pairs near the covalent distance
cutoff are classified using the original double-precision coordinates.
Use the default RDKit aromaticity for eEEM atom typing after MMFF.

ePEOP tracks implicit-hydrogen charge during iteration. Add hydrogens before
calling the API if you need one charge per hydrogen atom and a complete
molecular charge sum. Its charge redistribution is evaluated for the whole
batch on the GPU. Select BCC typing with `bcc=True`.

The regression tests include released eEEM fixtures and pinned outputs from
the corresponding ePEOP reference models. The algorithms describe different
charge conventions, so compare each to the reference used for the intended
application. [eEEM and ePEOP preprint](https://doi.org/10.26434/chemrxiv.15012997/v1)
