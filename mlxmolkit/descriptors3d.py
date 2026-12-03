"""RDKit conformer descriptors with optional MLX moment computations."""
from __future__ import annotations

from enum import Enum
from functools import lru_cache

import numpy as np


class Property3D(str, Enum):
    PMI1 = "PMI1"
    PMI2 = "PMI2"
    PMI3 = "PMI3"
    NPR1 = "NPR1"
    NPR2 = "NPR2"
    RADIUS_OF_GYRATION = "RadiusOfGyration"
    INERTIAL_SHAPE_FACTOR = "InertialShapeFactor"
    ECCENTRICITY = "Eccentricity"
    ASPHERICITY = "Asphericity"
    SPHEROCITY_INDEX = "SpherocityIndex"
    PBF = "PBF"
    WHIM = "WHIM"
    RDF = "RDF"
    MORSE = "MORSE"
    AUTOCORR3D = "AUTOCORR3D"
    USR = "USR"
    USRCAT = "USRCAT"
    GETAWAY = "GETAWAY"
    DCLV_SURFACE_AREA = "DCLVSurfaceArea"
    DCLV_POLAR_SURFACE_AREA = "DCLVPolarSurfaceArea"
    DCLV_VOLUME = "DCLVVolume"
    DCLV_VDW_VOLUME = "DCLVVDWVolume"
    DCLV_POLAR_VOLUME = "DCLVPolarVolume"
    DCLV_COMPACTNESS = "DCLVCompactness"
    DCLV_PACKING_DENSITY = "DCLVPackingDensity"
    EEM_CHARGES = "EEMcharges"
    EEEM_CHARGES = "eEEMcharges"


_MOMENTS = frozenset((
    Property3D.PMI1, Property3D.PMI2, Property3D.PMI3, Property3D.NPR1, Property3D.NPR2,
    Property3D.RADIUS_OF_GYRATION, Property3D.INERTIAL_SHAPE_FACTOR, Property3D.ECCENTRICITY,
    Property3D.ASPHERICITY, Property3D.SPHEROCITY_INDEX,
))


@lru_cache(maxsize=1)
def _covariance_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="conformer_covariance",
        input_names=["coords", "weights"],
        output_names=["covariance"],
        source="""
uint conf = threadgroup_position_in_grid.x;
uint weight_row = threadgroup_position_in_grid.y;
uint lane = thread_position_in_threadgroup.x;
uint atoms = coords_shape[1];
size_t start = (size_t)conf * atoms * 3;
size_t weight_start = (size_t)weight_row * atoms;
float3 centroid(0.0f);
float total = 0.0f;
for (uint atom = lane; atom < atoms; atom += 32) {
    size_t xyz = start + (size_t)atom * 3;
    float3 r(coords[xyz], coords[xyz + 1], coords[xyz + 2]);
    float w = weights[weight_start + atom];
    centroid += w * r;
    total += w;
}
total = simd_sum(total);
centroid = float3(simd_sum(centroid.x), simd_sum(centroid.y), simd_sum(centroid.z)) / total;
float3 diagonal(0.0f);
float3 upper(0.0f);
for (uint atom = lane; atom < atoms; atom += 32) {
    size_t xyz = start + (size_t)atom * 3;
    float3 r = float3(coords[xyz], coords[xyz + 1], coords[xyz + 2]) - centroid;
    float3 wr = weights[weight_start + atom] * r;
    diagonal += wr * r;
    upper += float3(wr.x * r.y, wr.x * r.z, wr.y * r.z);
}
diagonal = float3(simd_sum(diagonal.x), simd_sum(diagonal.y), simd_sum(diagonal.z)) / total;
upper = float3(simd_sum(upper.x), simd_sum(upper.y), simd_sum(upper.z)) / total;
if (lane == 0) {
    size_t out = ((size_t)weight_row * coords_shape[0] + conf) * 9;
    covariance[out] = diagonal.x;
    covariance[out + 1] = covariance[out + 3] = upper.x;
    covariance[out + 2] = covariance[out + 6] = upper.y;
    covariance[out + 4] = diagonal.y;
    covariance[out + 5] = covariance[out + 7] = upper.z;
    covariance[out + 8] = diagonal.z;
}
""",
    )


def _covariance_moments(positions, masses, include_unweighted):
    import mlx.core as mx

    shifted = np.asarray(positions - positions[:, :1], dtype=np.float32)
    weights = [masses, np.ones_like(masses)] if include_unweighted else [masses]
    covariances = _covariance_kernel()(
        inputs=[mx.array(shifted), mx.array(np.stack(weights), dtype=mx.float32)],
        grid=(32 * len(positions), len(weights), 1), threadgroup=(32, 1, 1),
        output_shapes=[(len(weights), len(positions), 3, 3)], output_dtypes=[mx.float32],
        stream=mx.gpu,
    )[0]
    return np.maximum(np.linalg.eigvalsh(np.asarray(covariances, dtype=np.float64)), 0.0)


def _mlx_moment_values(mol, conformers, requested):
    from rdkit.Chem import rdMolDescriptors

    positions = np.stack([conf.GetPositions() for conf in conformers])
    masses = np.fromiter((atom.GetMass() for atom in mol.GetAtoms()), dtype=np.float64)
    if not np.all(np.isfinite(positions)):
        raise ValueError("descriptor coordinates must be finite")
    include_unweighted = Property3D.SPHEROCITY_INDEX in requested
    moments = _covariance_moments(positions, masses, include_unweighted)
    weighted = moments[0]
    # Pairwise sums avoid cancellation for linear coordinates.
    p1, p2, p3 = ((weighted[:, [0, 0, 1]] + weighted[:, [1, 2, 2]]) * masses.sum()).T
    g1, g2, g3 = weighted.T
    trace = g1 + g2 + g3
    span = np.maximum(p3 * p3 - p1 * p1, 0)

    def divide(a, b, mask):
        return np.divide(a, b, out=np.zeros_like(trace), where=mask)

    values = {
        Property3D.PMI1: p1, Property3D.PMI2: p2, Property3D.PMI3: p3,
        Property3D.NPR1: divide(p1, p3, p3 >= 1e-8),
        Property3D.NPR2: divide(p2, p3, p3 >= 1e-8),
        Property3D.RADIUS_OF_GYRATION: np.sqrt(trace),
        Property3D.INERTIAL_SHAPE_FACTOR: divide(p2, p1 * p3, (p1 >= 1e-4) & (p3 >= 1e-4)),
        Property3D.ECCENTRICITY: divide(np.sqrt(span), p3, (p3 >= 1e-4) & (span >= 1e-4)),
        Property3D.ASPHERICITY: divide(
            0.5 * ((g1 - g2) ** 2 + (g1 - g3) ** 2 + (g2 - g3) ** 2), trace ** 2, g3 >= 1e-4,
        ),
    }
    near_branch = {
        Property3D.NPR1: np.isclose(p3, 1e-8, rtol=1e-4, atol=0),
        Property3D.NPR2: np.isclose(p3, 1e-8, rtol=1e-4, atol=0),
        Property3D.INERTIAL_SHAPE_FACTOR: p1 <= np.maximum(1.01e-4, p3 * 1e-4),
        Property3D.ECCENTRICITY: np.isclose(span, 1e-4, rtol=1e-2, atol=0) | np.isclose(p3, 1e-4, rtol=1e-4, atol=0),
        Property3D.ASPHERICITY: np.isclose(g3, 1e-4, rtol=1e-4, atol=0),
    }
    if include_unweighted:
        unweighted = moments[1]
        values[Property3D.SPHEROCITY_INDEX] = divide(
            3 * unweighted[:, 0], unweighted.sum(axis=1), unweighted[:, 2] >= 1e-4,
        )
        near_branch[Property3D.SPHEROCITY_INDEX] = np.isclose(unweighted[:, 2], 1e-4, rtol=1e-4, atol=0)
    # Evaluate RDKit itself near small-eigenvalue cutoffs and for numerically
    # sensitive inertia ratios in nearly singular conformers.
    for prop in requested:
        for i in np.flatnonzero(near_branch.get(prop, ())):
            calculate = getattr(rdMolDescriptors, "Calc" + prop.value)
            values[prop][i] = calculate(mol, confId=conformers[i].GetId())
    return {prop: values[prop] for prop in requested}


def calc_3d_properties(mols, properties, *, probe_radius: float = 1.4,
                       include_s_and_p: bool = False, include_polar_hs: bool = False,
                       backend: str = "rdkit") -> list[dict]:
    """Map original conformer IDs to requested properties for each molecule.

    Backend 'rdkit' calls RDKit directly. 'mlx' uses Metal covariance and
    CPU 3x3 eigenanalysis for moments, with RDKit for other descriptors.
    """
    from rdkit.Chem import rdMolDescriptors

    if backend not in ("rdkit", "mlx"):
        raise ValueError("backend must be rdkit or mlx")
    if isinstance(properties, str):
        properties = [properties]
    requested = tuple(dict.fromkeys(Property3D(prop) for prop in properties))
    selected_moments = _MOMENTS.intersection(requested)
    names = [(prop, prop.value) for prop in requested]
    use_dclv = any(name.startswith("DCLV") for _, name in names)
    rdkit_functions = {
        prop: getattr(rdMolDescriptors, ("Get" if name in ("USR", "USRCAT") else "Calc") + name)
        for prop, name in names if not name.startswith("DCLV") and prop is not Property3D.EEEM_CHARGES
    }
    if use_dclv and (not np.isfinite(probe_radius) or probe_radius < 0):
        raise ValueError("probe_radius must be finite and non-negative")
    molecules = list(mols)
    if backend == "rdkit" and len(selected_moments) == len(requested):
        functions = tuple((name, rdkit_functions[prop]) for prop, name in names)
        return [
            {
                cid: {name: function(mol, confId=cid) for name, function in functions}
                for cid in (conf.GetId() for conf in mol.GetConformers())
            }
            for mol in molecules
        ]
    all_conformers = [list(mol.GetConformers()) for mol in molecules]
    charges = iter(())
    if Property3D.EEEM_CHARGES in requested:
        try:
            from .extended_charges import eeem_charges_batch_mlx
        except ModuleNotFoundError as exc:
            if exc.name != f"{__package__}.extended_charges":
                raise
            raise RuntimeError("eEEMcharges requires the extended-charge backend") from exc
        selected = [(mol, conf.GetId()) for mol, confs in zip(molecules, all_conformers) for conf in confs]
        charges = iter(eeem_charges_batch_mlx([m for m, _ in selected], conf_ids=[i for _, i in selected]))
    output = []
    for mol, conformers in zip(molecules, all_conformers):
        moments = (_mlx_moment_values(mol, conformers, selected_moments)
                   if backend == "mlx" and selected_moments and conformers and mol.GetNumAtoms() else {})
        rows = {}
        for index, conf in enumerate(conformers):
            conf_id = conf.GetId()
            lattice = None
            if use_dclv:
                lattice = rdMolDescriptors.DoubleCubicLatticeVolume(mol, False, True, probe_radius, conf_id)
            values = {}
            for prop, name in names:
                if prop in moments:
                    value = float(moments[prop][index])
                elif prop is Property3D.EEEM_CHARGES:
                    value = np.asarray(next(charges))
                elif name.startswith("DCLV"):
                    function = getattr(lattice, "Get" + name[4:])
                    value = function(include_s_and_p, include_polar_hs) if "Polar" in name else function()
                else:
                    value = rdkit_functions[prop](mol, confId=conf_id)
                values[name] = np.asarray(value) if isinstance(value, (list, tuple)) else value
            rows[conf_id] = values
        output.append(rows)
    return output
