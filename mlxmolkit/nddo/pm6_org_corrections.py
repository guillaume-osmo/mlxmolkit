"""Geometry corrections of PM6-ORG and their gradient, from OpenMOPAC, Apache-2.0.

Sources: corrections/post_scf_corrections.F90 (which terms a method takes),
dftd3.F90 and dftd3_bits.F90, H_bond_correction_bits.F90, H_bonds4.F90 and
set_up_dentate.F90. Copyright 2021 Virginia Polytechnic Institute and State
University. Nonperiodic scope.

PM6-ORG takes the D3 dispersion, the H4 hydrogen bond, the H-H repulsion and
the C-C triple-bond term. It has its own D3 constants; H4 and H-H are those of
PM6-D3H4. The planar-nitrogen and O=C-N-H terms of PM6 are not part of it.
"""
import numpy as np

from .params import EV_TO_KCAL
from .pm6_d3h4 import (AU_TO_KCAL, BOHR, PM6_D3H4_H4, RCOV, _h_bonds4_triple, _load_c6ab,
                       _load_r0ab)
from .pwcct import _CTB_PARAM1, _CTB_PARAM2, _CTB_RMAX, _CTB_RMIN, C_TRIPLE_BOND_KCAL

# v_par_org(7..10); MOPAC gives no fourth constant, so there is no r^-8 term.
PM6_ORG_DISP = dict(s6=0.69935551, alp=22.90643249, rs6=0.63309647, s8=0.0, rs8=1.0)

# find_H__Y_bonds: the longest donor-H bond and the longest donor-acceptor
# distance, Angstrom. The H4 radial polynomial diverges beyond 5.5 Angstrom.
_H_BOND_DONOR = 1.15
_H_BOND_CUTOFF = 5.5


def _add_pairs(gradient, i, j, slope, vector, r):
    """Add dE/dr of the pairs (i, j), with vector = x[j] - x[i], to the gradient."""
    force = (slope / r)[:, None] * vector
    np.add.at(gradient, j, force)
    np.add.at(gradient, i, -force)


def _dispersion(z, x, gradient=None):
    """D3 dispersion with zero damping, kcal/mol. Adds its derivative to `gradient`."""
    i, j = np.triu_indices(len(z), 1)
    s6, alp, rs6 = PM6_ORG_DISP['s6'], PM6_ORG_DISP['alp'], PM6_ORG_DISP['rs6']
    vector = (x[j] - x[i]) / BOHR
    r = np.sqrt((vector ** 2).sum(1))

    # fractional coordination numbers
    rcov = 4.0 / 3.0 * RCOV[z - 1] / BOHR
    ratio = (rcov[i] + rcov[j]) / r
    count = 1.0 / (1.0 + np.exp(-16.0 * (ratio - 1.0)))
    cn = np.zeros(len(z))
    np.add.at(cn, i, count)
    np.add.at(cn, j, count)

    near = np.flatnonzero(r <= 15.0 / BOHR)
    a, b, d = i[near], j[near], r[near]

    # C6 interpolated between the reference coordination numbers of the two atoms
    c6ab, _ = _load_c6ab()
    reference = c6ab[z[a] - 1, z[b] - 1]
    known = reference[..., 0] > 0.0
    da = reference[..., 1] - cn[a, None, None]
    db = reference[..., 2] - cn[b, None, None]
    weight = np.where(known, np.exp(-4.0 * (da ** 2 + db ** 2)), 0.0)
    total = weight.sum((1, 2))
    # Far from every reference the weights vanish; MOPAC then takes the last one.
    lost = total <= 0.0
    c6 = (weight * reference[..., 0]).sum((1, 2)) / np.where(lost, 1.0, total)
    if lost.any():
        c6[lost] = [block[block > 0.0][-1] for block in reference[lost][..., 0]]

    power = 6.0 * (rs6 * _load_r0ab()[z[a] - 1, z[b] - 1] / d) ** alp
    damp = 1.0 / (1.0 + power)
    unit = -s6 * AU_TO_KCAL
    pair = damp / d ** 6
    if gradient is not None:
        _add_pairs(gradient, a, b, unit * c6 * pair * (alp * power * damp - 6.0) / d / BOHR,
                   vector[near], d)
        # The energy also depends on the distances through the coordination numbers.
        shift = reference[..., 0] - c6[:, None, None]
        scale = unit * pair * 8.0 / np.where(lost, 1.0, total)
        by_count = np.zeros(len(z))
        np.add.at(by_count, a, scale * (weight * da * shift).sum((1, 2)))
        np.add.at(by_count, b, scale * (weight * db * shift).sum((1, 2)))
        _add_pairs(gradient, i, j, -16.0 * (by_count[i] + by_count[j])
                   * count * (1.0 - count) * ratio / r / BOHR, vector, r)
    return float(unit * (c6 * pair).sum())


def _hydrogen_bond_triples(z, x):
    """The (hydrogen, heavy atom, heavy atom) triples MOPAC treats as hydrogen bonds."""
    heavy, hydrogen = np.flatnonzero((z == 7) | (z == 8)), np.flatnonzero(z == 1)
    if heavy.size < 2 or hydrogen.size == 0:
        return []
    to_h = x[hydrogen][:, None] - x[heavy][None]
    bonded = np.sqrt((to_h ** 2).sum(-1)) < _H_BOND_DONOR
    close = np.sqrt(((x[heavy][:, None] - x[heavy][None]) ** 2).sum(-1)) < _H_BOND_CUTOFF
    triples = set()
    for h, d in np.argwhere(bonded).tolist():
        for a in np.flatnonzero(close[d]).tolist():
            # an angle D-H...A of more than 90 degrees
            if a != d and to_h[h, d] @ to_h[h, a] < 0.0:
                triples.add((int(hydrogen[h]), *sorted((int(heavy[d]), int(heavy[a])))))
    return sorted(triples)


def _hydrogen_bonds(z, x, gradient=None, step=1e-5):
    """H4 hydrogen-bond energy, kcal/mol. Its derivative is a central difference."""
    energy = 0.0
    for h, i, j in _hydrogen_bond_triples(z, x):
        energy += _h_bonds4_triple(z, x, h, i, j, PM6_D3H4_H4)
        if gradient is None:
            continue
        # The strength depends on the valences of the donor, of the acceptor and
        # of a carboxylate around it, so on atoms up to three bonds away.
        near = np.sqrt(((x[:, None] - x[[h, i, j]]) ** 2).sum(-1)).min(1) < 8.0
        shifted = x.copy()
        for k in np.flatnonzero(near).tolist():
            for axis in range(3):
                shifted[k, axis] = x[k, axis] + step
                plus = _h_bonds4_triple(z, shifted, h, i, j, PM6_D3H4_H4)
                shifted[k, axis] = x[k, axis] - step
                minus = _h_bonds4_triple(z, shifted, h, i, j, PM6_D3H4_H4)
                shifted[k, axis] = x[k, axis]
                gradient[k, axis] += (plus - minus) / (2.0 * step)
    return float(energy)


def _pairs_of(z, x, element):
    """Index pairs of one element with their vectors and distances."""
    atoms = np.flatnonzero(z == element)
    i, j = np.triu_indices(atoms.size, 1)
    i, j = atoms[i], atoms[j]
    vector = x[j] - x[i]
    return i, j, vector, np.sqrt((vector ** 2).sum(1))


_HH_POLYNOMIAL = np.array([-2714.952351603469651, 17103.650110591705015, -42511.857982217959943,
                           52063.196799138342612, -31430.658335972289933, 7516.084696095140316])


def _hydrogen_repulsion(z, x, gradient=None):
    """Repulsion between hydrogen atoms, kcal/mol."""
    i, j, vector, r = _pairs_of(z, x, 1)
    if r.size == 0:
        return 0.0
    tail = 118.7326 * np.exp(-1.53965 * r ** 1.72905)
    ranges = [r <= 1.0, r < 1.5]
    if gradient is not None:
        slope = np.select(ranges, [0.0 * r, np.polyval(np.polyder(_HH_POLYNOMIAL), r)],
                          -1.53965 * 1.72905 * r ** 0.72905 * tail)
        _add_pairs(gradient, i, j, slope, vector, r)
    return float(np.select(ranges, [0.0 * r + 25.46293603147693,
                                    np.polyval(_HH_POLYNOMIAL, r)], tail).sum())


# 1 - 10t^3 + 15t^4 - 6t^5 + (p1 + p2 t)(t^3 - 3t^4 + 3t^5 - t^6), highest power first
_TRIPLE_POLYNOMIAL = np.polyadd(
    [-6.0, 15.0, -10.0, 0.0, 0.0, 1.0],
    np.polymul([_CTB_PARAM2, _CTB_PARAM1], [-1.0, 3.0, -3.0, 1.0, 0.0, 0.0, 0.0]))


def _triple_bonds(z, x, gradient=None):
    """MOPAC's C_triple_bond_C, kcal/mol: 12 per C-C triple bond, switched off by 1.33 A."""
    i, j, vector, r = _pairs_of(z, x, 6)
    t = (r - _CTB_RMIN) / (_CTB_RMAX - _CTB_RMIN)
    inside = (t >= 0.0) & (t < 1.0)
    if gradient is not None and inside.any():
        slope = (C_TRIPLE_BOND_KCAL / (_CTB_RMAX - _CTB_RMIN)
                 * np.polyval(np.polyder(_TRIPLE_POLYNOMIAL), t[inside]))
        _add_pairs(gradient, i[inside], j[inside], slope, vector[inside], r[inside])
    return C_TRIPLE_BOND_KCAL * float(
        (t < 0.0).sum() + np.polyval(_TRIPLE_POLYNOMIAL, t[inside]).sum())


_TERMS = dict(dispersion=_dispersion, hydrogen_bond=_hydrogen_bonds,
              hydrogen_repulsion=_hydrogen_repulsion, triple_bond=_triple_bonds)


def corrections(atoms, coords):
    """The four corrections of PM6-ORG by name, kcal/mol."""
    z, x = np.asarray(atoms, dtype=np.int64), np.asarray(coords, dtype=np.float64)
    return {name: term(z, x) for name, term in _TERMS.items()}


def correction_gradient(atoms, coords, step=1e-5):
    """Derivative of the sum of :func:`corrections`, eV/Angstrom."""
    z, x = np.asarray(atoms, dtype=np.int64), np.asarray(coords, dtype=np.float64)
    gradient = np.zeros_like(x)
    for term in (_dispersion, _hydrogen_repulsion, _triple_bonds):
        term(z, x, gradient)
    _hydrogen_bonds(z, x, gradient, step)
    return gradient / EV_TO_KCAL
