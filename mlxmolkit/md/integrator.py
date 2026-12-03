"""Batched Langevin dynamics with X-H constraints on the Apple GPU (OpenMM LangevinMiddle scheme).

Per step (OpenMM's LangevinMiddleIntegrator):
  v += dt F/m;  x' = x + dt/2 v;  v = a v + sqrt(1 - a^2) sqrt(kT/m) R;  x'' = x' + dt/2 v;
  SHAKE(x'' | reference x);  v += (x''_constrained - x'') / dt
The whole update runs in one kernel, one GPU thread per constraint cluster or free atom, with
iterated SHAKE and RATTLE in coordinates relative to the cluster's first atom. A cluster is a
heavy atom and its hydrogens (X-H bonds), or a rigid three-site water: the two O-H bonds plus
the H-H distance.
The neighbour list is rebuilt every `nlist_every` steps on the GPU (all pairs within
cutoff + skin by minimum image, exceptions excluded): for ~3 nm boxes the cell grid is
2x2x2, so all-pairs costs the same as cells and is simpler.
"""

import mlx.core as mx
import numpy as np

from mlxmolkit.md import forcefield as ff
from mlxmolkit.md import kernels

KB = 0.0083144626  # kJ/mol/K

_NLIST_SRC = """
    uint gid = thread_position_in_grid.x;
    uint N = meta[0], B = meta[1], MAXNB = meta[2], MAXEX = meta[3];
    if (gid >= N * B) return;
    uint b = gid / N;
    uint li = gid - b * N;
    float3 Lb = float3(box[3 * b], box[3 * b + 1], box[3 * b + 2]);
    float3 invL = 1.0f / Lb;
    float rl2 = rl[0] * rl[0];
    float3 pi = float3(pos[3 * gid], pos[3 * gid + 1], pos[3 * gid + 2]);
    int nex = nexcl[li];
    uint cnt = 0;
    device int* out = nbr + (size_t)gid * MAXNB;
    for (uint lj = 0; lj < N; lj++) {
        if (lj == li) continue;
        uint gj = b * N + lj;
        float3 d = pi - float3(pos[3 * gj], pos[3 * gj + 1], pos[3 * gj + 2]);
        d -= Lb * rint(d * invL);
        if (dot(d, d) >= rl2) continue;
        bool skip = false;
        for (int e = 0; e < nex; e++) {
            if (excl[li * MAXEX + e] == (int)lj) { skip = true; break; }
        }
        if (skip) continue;
        if (cnt < MAXNB) out[cnt] = (int)lj;
        cnt++;
    }
    nnb[gid] = (int)min(cnt, MAXNB);
    overflow[gid] = (int)(cnt > MAXNB);
"""

_SHAKE_SRC = """
    uint gid = thread_position_in_grid.x;
    uint C = meta[0], B = meta[1], N = meta[2], ITERS = meta[3];
    if (gid >= C * B) return;
    uint b = gid / C;
    uint c = gid - b * C;
    uint off = b * N;
    int center = cl_center[c];
    int nh = cl_n[c];
    float mc = 1.0f / inv_m[center];
    float3 rc = float3(xnew[3 * (off + center)], xnew[3 * (off + center) + 1], xnew[3 * (off + center) + 2]);
    float3 oc = float3(xref[3 * (off + center)], xref[3 * (off + center) + 1], xref[3 * (off + center) + 2]);
    float3 rh[4]; float3 oh[4]; float d2[4]; float imh[4]; int ha[4];
    for (int k = 0; k < nh; k++) {
        ha[k] = cl_h[4 * c + k];
        uint a = off + ha[k];
        rh[k] = float3(xnew[3 * a], xnew[3 * a + 1], xnew[3 * a + 2]);
        oh[k] = float3(xref[3 * a], xref[3 * a + 1], xref[3 * a + 2]);
        d2[k] = cl_d[4 * c + k] * cl_d[4 * c + k];
        imh[k] = inv_m[ha[k]];
    }
    float imc = inv_m[center];
    float hh2 = cl_hh[c] * cl_hh[c];  // 0 unless the two partners are constrained to each other
    for (uint it = 0; it < ITERS; it++) {
        for (int k = 0; k < nh; k++) {
            float3 s = rh[k] - rc;
            float3 so = oh[k] - oc;
            float diff = d2[k] - dot(s, s);
            float g = diff / (2.0f * dot(s, so) * (imc + imh[k]));
            rh[k] += g * imh[k] * so;
            rc -= g * imc * so;
        }
        if (hh2 > 0.0f) {
            float3 s = rh[1] - rh[0];
            float3 so = oh[1] - oh[0];
            float diff = hh2 - dot(s, s);
            float g = diff / (2.0f * dot(s, so) * (imh[0] + imh[1]));
            rh[1] += g * imh[1] * so;
            rh[0] -= g * imh[0] * so;
        }
    }
    xout[3 * (off + center)] = rc.x; xout[3 * (off + center) + 1] = rc.y; xout[3 * (off + center) + 2] = rc.z;
    for (int k = 0; k < nh; k++) {
        uint a = off + ha[k];
        xout[3 * a] = rh[k].x; xout[3 * a + 1] = rh[k].y; xout[3 * a + 2] = rh[k].z;
    }
"""

_nlist_k = mx.fast.metal_kernel(name="md_nlist_allpairs", input_names=["pos", "box", "excl", "nexcl", "rl", "meta"],
                                output_names=["nbr", "nnb", "overflow"], source=_NLIST_SRC)
_shake_k = mx.fast.metal_kernel(name="md_shake_clusters",
                                input_names=["xnew", "xref", "inv_m", "cl_center", "cl_n", "cl_h", "cl_d", "cl_hh", "meta"],
                                output_names=["xout"], source=_SHAKE_SRC)

_RATTLE_V_SRC = """
    uint gid = thread_position_in_grid.x;
    uint C = meta[0], B = meta[1], N = meta[2], ITERS = meta[3];
    if (gid >= C * B) return;
    uint b = gid / C;
    uint c = gid - b * C;
    uint off = b * N;
    int center = cl_center[c];
    int nh = cl_n[c];
    float imc = inv_m[center];
    uint ac = off + center;
    float3 rc = float3(x[3 * ac], x[3 * ac + 1], x[3 * ac + 2]);
    float3 vc = float3(v[3 * ac], v[3 * ac + 1], v[3 * ac + 2]);
    float3 rh[4]; float3 vh[4]; float imh[4]; int ha[4];
    for (int k = 0; k < nh; k++) {
        ha[k] = cl_h[4 * c + k];
        uint a = off + ha[k];
        rh[k] = float3(x[3 * a], x[3 * a + 1], x[3 * a + 2]);
        vh[k] = float3(v[3 * a], v[3 * a + 1], v[3 * a + 2]);
        imh[k] = inv_m[ha[k]];
    }
    for (uint it = 0; it < ITERS; it++) {
        for (int k = 0; k < nh; k++) {
            float3 s = rh[k] - rc;
            float g = dot(s, vh[k] - vc) / (dot(s, s) * (imc + imh[k]));
            vh[k] -= g * imh[k] * s;
            vc += g * imc * s;
        }
        if (cl_hh[c] > 0.0f) {
            float3 s = rh[1] - rh[0];
            float g = dot(s, vh[1] - vh[0]) / (dot(s, s) * (imh[0] + imh[1]));
            vh[1] -= g * imh[1] * s;
            vh[0] += g * imh[0] * s;
        }
    }
    vout[3 * ac] = vc.x; vout[3 * ac + 1] = vc.y; vout[3 * ac + 2] = vc.z;
    for (int k = 0; k < nh; k++) {
        uint a = off + ha[k];
        vout[3 * a] = vh[k].x; vout[3 * a + 1] = vh[k].y; vout[3 * a + 2] = vh[k].z;
    }
"""
_rattle_k = mx.fast.metal_kernel(name="md_rattle_velocities",
                                 input_names=["x", "v", "inv_m", "cl_center", "cl_n", "cl_h", "cl_hh", "meta"],
                                 output_names=["vout"], source=_RATTLE_V_SRC)

_RATTLE_LOCAL = """
    for (uint it = 0; it < ITERS && n > 0; it++) {
        for (int k = 1; k <= n; k++) {
            float3 s = P[k] - P[0];
            float g = dot(s, V[k] - V[0]) / (dot(s, s) * (im[0] + im[k]));
            V[k] -= g * im[k] * s;
            V[0] += g * im[0] * s;
        }
        if (hh2 > 0.0f) {
            float3 s = P[2] - P[1];
            float g = dot(s, V[2] - V[1]) / (dot(s, s) * (im[1] + im[2]));
            V[2] -= g * im[2] * s;
            V[1] += g * im[1] * s;
        }
    }
"""

# One thread per constraint cluster or free atom: the whole LangevinMiddle update of its atoms.
_ADVANCE_SRC = """
    uint gid = thread_position_in_grid.x;
    uint U = meta[0], B = meta[1], N = meta[2], ITERS = meta[3];
    if (gid >= U * B) return;
    uint b = gid / U;
    uint u = gid - b * U;
    uint off = b * N;
    float dt = cst[0], damp = cst[1], kick = cst[2];
    int n = un[u];
    int at[5];
    at[0] = uc[u];
    for (int k = 0; k < n; k++) at[k + 1] = uh[4 * u + k];
    float hh2 = uhh[u] * uhh[u];  // 0 unless the two partners are constrained to each other
    float3 R[5]; float3 P[5]; float3 V[5]; float3 C[5]; float im[5];
    // Work relative to the first atom: nearby coordinates subtract exactly, and the cluster is
    // then resolved a few hundred times more finely than absolute single-precision positions.
    uint a0 = off + at[0];
    float3 origin = float3(x[3 * a0], x[3 * a0 + 1], x[3 * a0 + 2]);
    for (int k = 0; k <= n; k++) {
        uint a = off + at[k];
        im[k] = inv_m[at[k]];
        R[k] = float3(x[3 * a], x[3 * a + 1], x[3 * a + 2]) - origin;
        V[k] = float3(v[3 * a], v[3 * a + 1], v[3 * a + 2]) + dt * im[k] * float3(f[3 * a], f[3 * a + 1], f[3 * a + 2]);
        C[k] = float3(0.0f);
    }
    // Stored positions satisfy the constraints only to their rounding. Restore the exact
    // geometry first, without touching the velocities, so that this rounding is not
    // corrected later as if it were motion.
    for (uint it = 0; it < 3 && n > 0; it++) {
        for (int k = 1; k <= n; k++) {
            float3 s = R[k] - R[0];
            float g = (ud[4 * u + k - 1] * ud[4 * u + k - 1] - dot(s, s)) / (2.0f * dot(s, s) * (im[0] + im[k]));
            R[k] += g * im[k] * s;
            R[0] -= g * im[0] * s;
        }
        if (hh2 > 0.0f) {
            float3 s = R[2] - R[1];
            float g = (hh2 - dot(s, s)) / (2.0f * dot(s, s) * (im[1] + im[2]));
            R[2] += g * im[2] * s;
            R[1] -= g * im[1] * s;
        }
    }
    for (int k = 0; k <= n; k++) P[k] = R[k];
""" + _RATTLE_LOCAL + """
    for (int k = 0; k <= n; k++) {
        uint a = off + at[k];
        P[k] += 0.5f * dt * V[k];
        V[k] = damp * V[k] + kick * skm[at[k]] * float3(noise[3 * a], noise[3 * a + 1], noise[3 * a + 2]);
    }
    // thermostat noise along a constraint must not survive the step
""" + _RATTLE_LOCAL + """
    for (int k = 0; k <= n; k++) P[k] += 0.5f * dt * V[k];
    // SHAKE against the directions of the starting geometry; C accumulates each atom's correction
    for (uint it = 0; it < ITERS && n > 0; it++) {
        for (int k = 1; k <= n; k++) {
            float3 s = P[k] - P[0];
            float3 so = R[k] - R[0];
            float diff = ud[4 * u + k - 1] * ud[4 * u + k - 1] - dot(s, s);
            float g = diff / (2.0f * dot(s, so) * (im[0] + im[k]));
            P[k] += g * im[k] * so; C[k] += g * im[k] * so;
            P[0] -= g * im[0] * so; C[0] -= g * im[0] * so;
        }
        if (hh2 > 0.0f) {
            float3 s = P[2] - P[1];
            float3 so = R[2] - R[1];
            float diff = hh2 - dot(s, s);
            float g = diff / (2.0f * dot(s, so) * (im[1] + im[2]));
            P[2] += g * im[2] * so; C[2] += g * im[2] * so;
            P[1] -= g * im[1] * so; C[1] -= g * im[1] * so;
        }
    }
    // carry the post-noise velocity plus the constraint correction, then remove what is left
    // along the constraints at the new geometry
    for (int k = 0; k <= n; k++) V[k] += C[k] / dt;
""" + _RATTLE_LOCAL + """
    for (int k = 0; k <= n; k++) {
        uint a = off + at[k];
        float3 q = origin + P[k];
        xout[3 * a] = q.x; xout[3 * a + 1] = q.y; xout[3 * a + 2] = q.z;
        vout[3 * a] = V[k].x; vout[3 * a + 1] = V[k].y; vout[3 * a + 2] = V[k].z;
    }
"""
_advance_k = mx.fast.metal_kernel(
    name="md_langevin_middle",
    input_names=["x", "v", "f", "noise", "inv_m", "skm", "uc", "un", "uh", "ud", "uhh", "cst", "meta"],
    output_names=["xout", "vout"], source=_ADVANCE_SRC)


class Dynamics:
    def __init__(self, t: ff.Topology, d, B: int, dt_ps: float = 0.004, temperature: float = 298.0, friction: float = 1.0,
                 skin: float = 0.1, nlist_every: int = 10, shake_iters: int = 20, maxnb: int = 1400, seed: int = 0):
        self.t, self.B, self.dt, self.T = t, B, dt_ps, temperature
        self.pme = ff.PME(t, np.diag(np.asarray(d["box"])))
        self.bonded = kernels.BondedTerms(t)
        m = np.asarray(d["masses"], np.float64)
        if m.shape != (t.n,) or not np.all(np.isfinite(m) & (m > 0)):
            raise ValueError("masses must contain one finite positive mass per atom")
        self.inv_m = mx.array((1.0 / m).astype(np.float32))
        self.sqrt_kt_m = mx.array(np.sqrt(KB * temperature / m).astype(np.float32))[None, :, None]
        self.a = float(np.exp(-friction * dt_ps))
        self.skin, self.nlist_every, self.maxnb, self.shake_iters = skin, nlist_every, maxnb, shake_iters
        n = t.n
        # exclusion lists for the neighbour builder
        ex = [[] for _ in range(n)]
        for i, j in t.exc_set:
            ex[i].append(j)
            ex[j].append(i)
        # Bind a valid buffer even when there are no nonbonded exclusions.
        maxex = max(1, max((len(e) for e in ex), default=0))
        excl = np.full((n, maxex), -1, np.int32)
        for i, e in enumerate(ex):
            excl[i, : len(e)] = e
        self.excl, self.nexcl, self.maxex = mx.array(excl.reshape(-1)), mx.array(np.array([len(e) for e in ex], np.int32)), maxex
        # constraint clusters: a heavy atom + its H, or a rigid three-site water
        cons = np.asarray(d["constraints"], np.float64).reshape(-1, 3)
        pair_dist: dict[tuple[int, int], float] = {}
        linked: dict[int, set[int]] = {}
        for i, j, dist in cons:
            i, j = int(i), int(j)
            if not (0 <= i < n and 0 <= j < n and i != j and np.isfinite(dist) and dist > 0):
                raise ValueError("constraints must name valid atoms and finite positive distances")
            pair_dist[(min(i, j), max(i, j))] = float(dist)
            linked.setdefault(i, set()).add(j)
            linked.setdefault(j, set()).add(i)
        clusters: dict[int, list[tuple[int, float]]] = {}
        triangle_dist: dict[int, float] = {}
        in_triangle: set[int] = set()
        for a in sorted(linked):
            # three atoms constrained to each other and to nothing else
            if a in in_triangle or len(linked[a]) != 2:
                continue
            b, c = sorted(linked[a])
            if linked[b] != {a, c} or linked[c] != {a, b}:
                continue
            atoms = sorted((a, b, c), key=lambda k: (-m[k], k))
            centre, h1, h2 = atoms[0], *sorted(atoms[1:])
            clusters[centre] = [(h, pair_dist[(min(centre, h), max(centre, h))]) for h in (h1, h2)]
            triangle_dist[centre] = pair_dist[(h1, h2)]
            in_triangle.update(atoms)
        for i, j, dist in cons:
            i, j = int(i), int(j)
            if i in in_triangle:
                continue
            heavy, h = (i, j) if m[i] > m[j] else (j, i)
            clusters.setdefault(heavy, []).append((h, float(dist)))
        if max((len(v) for v in clusters.values()), default=0) > 4:
            raise ValueError("SHAKE supports at most four constrained partners per atom")
        used_atoms = set(clusters)
        for partners in clusters.values():
            for partner, _ in partners:
                if partner in used_atoms:
                    raise ValueError("SHAKE requires disjoint X-H constraint clusters or rigid three-site molecules")
                used_atoms.add(partner)
        cen = np.array(sorted(clusters), np.int32)
        cl_h = np.full((len(cen), 4), -1, np.int32)
        cl_d = np.zeros((len(cen), 4), np.float32)
        for c, a in enumerate(cen):
            for k, (h, dist) in enumerate(clusters[int(a)]):
                cl_h[c, k], cl_d[c, k] = h, dist
        self.n_constraints = len(cons)
        self.cl = (mx.array(cen), mx.array(np.array([len(clusters[int(a)]) for a in cen], np.int32)), mx.array(cl_h.reshape(-1)), mx.array(cl_d.reshape(-1)), len(cen))
        # distance between a cluster's two partners when they are constrained to each other, else 0
        self.cl_hh = mx.array(np.array([triangle_dist.get(int(a), 0.0) for a in cen], np.float32))
        cmask = np.zeros(n, bool)
        cmask[cen] = True
        cmask[cl_h[cl_h >= 0]] = True
        self.cmask = mx.array(cmask)[None, :, None]
        # integration units: every constraint cluster, then every atom outside one
        free = np.flatnonzero(~cmask).astype(np.int32)
        n_free = len(free)
        self.units = (
            mx.array(np.concatenate([cen, free]).astype(np.int32)),
            mx.array(np.concatenate([[len(clusters[int(a)]) for a in cen], np.zeros(n_free)]).astype(np.int32)),
            mx.array(np.concatenate([cl_h, np.full((n_free, 4), -1, np.int32)]).reshape(-1).astype(np.int32)),
            mx.array(np.concatenate([cl_d, np.zeros((n_free, 4), np.float32)]).reshape(-1).astype(np.float32)),
            mx.array(np.concatenate([[triangle_dist.get(int(a), 0.0) for a in cen], np.zeros(n_free)]).astype(np.float32)),
            len(cen) + n_free,
        )
        self.skm = mx.array(np.sqrt(KB * temperature / m).astype(np.float32))
        self.key = mx.random.key(seed)
        # One traced graph per input shape: building the per-step graph in Python costs more
        # than running it for small batches.
        self._forces_compiled = mx.compile(self._forces)
        self._advance_compiled = mx.compile(self._advance_with_key)

    def nlist(self, x: mx.array, box: mx.array):
        B, N = x.shape[0], x.shape[1]
        meta = mx.array(np.array([N, B, self.maxnb, self.maxex], np.uint32))
        nbr, nnb, ovf = _nlist_k(inputs=[x.reshape(-1), box.reshape(-1), self.excl, self.nexcl, mx.array(np.array([self.t.cutoff + self.skin], np.float32)), meta],
                                 grid=(B * N, 1, 1), threadgroup=(256, 1, 1),
                                 output_shapes=[(B * N * self.maxnb,), (B * N,), (B * N,)], output_dtypes=[mx.int32, mx.int32, mx.int32])
        return nbr, nnb, ovf

    def forces(self, x, box, nbr, nnb):
        return self._forces_compiled(x, box, nbr, nnb)

    def _forces(self, x, box, nbr, nnb):
        ed, fd = kernels.direct_fused(x, box, nbr, nnb, self.maxnb, self.t)
        er, fr = ff.pme_energy_forces_fused(self.pme, x, box)
        eb, fb = self.bonded.energy_forces(x)
        v = box[:, 0] * box[:, 1] * box[:, 2]
        return ed + er + eb + ff.self_energy(self.t) + self.t.e_disp_v0 * self.t.v0 / v, fd + fr + fb

    def shake(self, xnew, xref):
        B, N = xnew.shape[0], xnew.shape[1]
        cen, cn, ch, cd, C = self.cl
        if not C:
            return xnew
        meta = mx.array(np.array([C, B, N, self.shake_iters], np.uint32))
        (xo,) = _shake_k(inputs=[xnew.reshape(-1), xref.reshape(-1), self.inv_m, cen, cn, ch, cd, self.cl_hh, meta], grid=(C * B, 1, 1), threadgroup=(256, 1, 1),
                         output_shapes=[(B * N * 3,)], output_dtypes=[mx.float32], init_value=0.0)
        return mx.where(self.cmask, xo.reshape(B, N, 3), xnew)  # atoms in no cluster keep xnew

    def rattle_v(self, x, v):
        """Remove velocity components along the constraints (RATTLE velocity stage)."""
        B, N = x.shape[0], x.shape[1]
        cen, cn, ch, cd, C = self.cl
        if not C:
            return v
        meta = mx.array(np.array([C, B, N, self.shake_iters], np.uint32))
        (vo,) = _rattle_k(inputs=[x.reshape(-1), v.reshape(-1), self.inv_m, cen, cn, ch, self.cl_hh, meta], grid=(C * B, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(B * N * 3,)], output_dtypes=[mx.float32], init_value=0.0)
        return mx.where(self.cmask, vo.reshape(B, N, 3), v)

    def _advance(self, x, v, f):
        x2, v, self.key = self._advance_compiled(x, v, f, self.key)
        return x2, v

    def _advance_with_key(self, x, v, f, key):
        """One LangevinMiddle step of positions and velocities in a single kernel:
        kick, half drift, thermostat, half drift, SHAKE, with the RATTLE velocity stage after
        the kick, the thermostat and the SHAKE. The velocity carries the constraint correction
        accumulated by SHAKE rather than (x_new - x_unconstrained) / dt, whose rounding in single
        precision would add noise, and whose use of (x_new - x_old) / dt would halve the
        thermostat noise."""
        B, N = x.shape[0], x.shape[1]
        key, sub = mx.random.split(key)
        noise = mx.random.normal(v.shape, key=sub)
        centre, count, partner, distance, pair, n_units = self.units
        cst = mx.array(np.array([self.dt, self.a, np.sqrt(1.0 - self.a**2)], np.float32))
        meta = mx.array(np.array([n_units, B, N, self.shake_iters], np.uint32))
        x2, v2 = _advance_k(
            inputs=[x.reshape(-1), v.reshape(-1), f.reshape(-1), noise.reshape(-1), self.inv_m, self.skm,
                    centre, count, partner, distance, pair, cst, meta],
            grid=(n_units * B, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(B * N * 3,), (B * N * 3,)], output_dtypes=[mx.float32, mx.float32])
        return x2.reshape(B, N, 3), v2.reshape(B, N, 3), key

    def step(self, x, v, f, box, nbr, nnb):
        x2, v = self._advance(x, v, f)
        e, f = self.forces(x2, box, nbr, nnb)
        return x2, v, f, e

    def kinetic_temperature(self, v):
        m = 1.0 / self.inv_m
        ke = 0.5 * (m[None, :, None] * v * v).sum(axis=(1, 2))
        dof = 3 * self.t.n - self.n_constraints - 3
        return 2.0 * ke / (dof * KB)
