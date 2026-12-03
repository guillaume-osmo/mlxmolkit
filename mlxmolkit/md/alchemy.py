"""Alchemical decoupling of one solute per box, lambda state per box (for HREX / MBAR).

Same end states and steric path as openmmtools' AbsoluteAlchemicalFactory with
annihilate_electrostatics=True, annihilate_sterics=False. For one ethanol in TIP3P water the
energies of both end states and of every steric state agree with it to 0.02 kJ/mol. At
intermediate charge states the solute's own 1-4 charge products scale as lambda_elec^2 here
(every solute charge is scaled) and as lambda_elec there, so those energies differ by
(lambda^2 - lambda) times the solute's 1-4 Coulomb energy; the free energy between the end
states does not depend on that choice.
  * solute charges scaled by lambda_elec everywhere (real space, PME, exceptions, Ewald self
    term), so intramolecular electrostatics are annihilated too;
  * solute-solvent LJ: soft-core U = lam 4 eps x (x - 1), x = 1/(alpha (1 - lam) + (r/sigma)^6);
  * intramolecular LJ untouched; dispersion tail = solvent-solvent + lam_sterics * solute-solvent.
Every box b carries its own (lam_s[b], lam_e[b]); evaluating energies of one configuration at
all K states is the same call on K copies with K lambda pairs.
"""

import mlx.core as mx
import numpy as np

from mlxmolkit.md import forcefield as ff
from mlxmolkit.md import kernels
from mlxmolkit.md.integrator import Dynamics


class Alchemy:
    def __init__(self, t: ff.Topology, n_solute: int, e_disp_solvent: float, e_tail_solute: float, box_len: np.ndarray, softcore_alpha: float = 0.5):
        self.t = t
        self.n_solute = n_solute
        al = np.zeros(t.n, np.int32)
        al[:n_solute] = 1
        self.alch = mx.array(al)
        self.solute_mask = mx.array(al.astype(bool))
        exc = np.asarray(t.exc_idx)
        self.exc_solute = mx.array(((exc[:, 0] < n_solute) & (exc[:, 1] < n_solute)).astype(np.int32))
        self.e_disp_solvent, self.e_tail_solute = e_disp_solvent, e_tail_solute
        self.alpha_sc = softcore_alpha
        self.pme = ff.PME(t, box_len)
        self.bonded = kernels.BondedTerms(t)

    def energy_forces(self, x, box, nbr, nnb, maxnb, lam_s, lam_e):
        t = self.t
        qb = t.q[None, :] * mx.where(self.solute_mask[None, :], lam_e[:, None], 1.0)
        ed, fd = kernels.direct_fused(x, box, nbr, nnb, maxnb, t, qb=qb, alch=self.alch, lam_s=lam_s, softcore_alpha=self.alpha_sc)
        er, fr = ff.pme_energy_forces_fused(self.pme, x, box, qb=qb)
        eb, fb = self.bonded.energy_forces(x, qb=qb, lam_e=lam_e, exc_solute=self.exc_solute)
        v = box[:, 0] * box[:, 1] * box[:, 2]
        self_e = float(-ff.ONE_4PI_EPS0 * t.alpha / np.sqrt(np.pi)) * (qb * qb).sum(-1)
        disp = (self.e_disp_solvent + lam_s * self.e_tail_solute) * t.v0 / v
        return ed + er + eb + self_e + disp, fd + fr + fb


class AlchemicalDynamics(Dynamics):
    """Dynamics where box b samples lambda state state_of[b] (lam_s, lam_e ladders)."""

    def __init__(self, t, d, alch: Alchemy, lam_s: np.ndarray, lam_e: np.ndarray, state_of: np.ndarray, **kw):
        super().__init__(t, d, B=len(state_of), **kw)
        self.al = alch
        self.lam_s_ladder = mx.array(np.asarray(lam_s, np.float32))
        self.lam_e_ladder = mx.array(np.asarray(lam_e, np.float32))
        self.set_states(state_of)
        self._alchemical_compiled = mx.compile(
            lambda x, box, nbr, nnb, lam_s, lam_e: self.al.energy_forces(x, box, nbr, nnb, self.maxnb, lam_s, lam_e)
        )

    def set_states(self, state_of):
        self.state_of = np.asarray(state_of)
        idx = mx.array(self.state_of.astype(np.int32))
        self.lam_s, self.lam_e = self.lam_s_ladder[idx], self.lam_e_ladder[idx]

    def forces(self, x, box, nbr, nnb):
        return self._alchemical_compiled(x, box, nbr, nnb, self.lam_s, self.lam_e)

    def reduced_energies_all_states(self, x, box, nbr, nnb, kT):
        """u[b, k] = E(x_b at state k) / kT for every box b and state k.

        One evaluation of the whole batch per state, all on the same neighbour list: copying
        the list once per state would not fit MLX's 32-bit array sizes for large batches.
        """
        B = x.shape[0]
        columns = []
        for k in range(self.lam_s_ladder.shape[0]):
            lam_s = mx.broadcast_to(self.lam_s_ladder[k], (B,))
            lam_e = mx.broadcast_to(self.lam_e_ladder[k], (B,))
            energy, _ = self._alchemical_compiled(x, box, nbr, nnb, lam_s, lam_e)
            columns.append(energy)
        return mx.stack(columns, axis=1) / kT
