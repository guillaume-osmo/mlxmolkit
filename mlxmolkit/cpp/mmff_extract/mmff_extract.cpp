// MMFF94 parameter extraction in C++, bound with nanobind.
//
// Produces exactly the arrays mlxmolkit.mmff_params._extract_mmff_params_py
// produces -- same terms, same order, same float32 values -- by making the same
// RDKit MMFFMolProperties lookups. The Python function remains the reference;
// tests compare the two bit for bit.
//
// Structure: compute() touches only RDKit and plain C++ containers, so it runs
// without the GIL. extract_many() fans compute() out over std::thread workers;
// Python objects are created only before (unwrapping the molecules) and after
// (building numpy arrays) the threaded phase.
//
// RDKit's own Python wrappers are Boost.Python, so a molecule arrives as a
// Boost.Python instance and is unwrapped with boost::python::extract. That is
// the only use of Boost.Python here; the module itself is nanobind.

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <boost/python.hpp>

#include <numpy/arrayobject.h>

#include <ForceField/MMFF/Params.h>
#include <GraphMol/Atom.h>
#include <GraphMol/Bond.h>
#include <GraphMol/Conformer.h>
#include <GraphMol/ForceFieldHelpers/MMFF/AtomTyper.h>
#include <GraphMol/MolOps.h>
#include <GraphMol/ROMol.h>
#include <RDGeneral/RDLog.h>
#include <RDGeneral/versions.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nb = nanobind;
using ForceFields::MMFF::MMFFAngle;
using ForceFields::MMFF::MMFFBond;
using ForceFields::MMFF::MMFFOop;
using ForceFields::MMFF::MMFFStbn;
using ForceFields::MMFF::MMFFTor;
using ForceFields::MMFF::MMFFVdWRijstarEps;

namespace {

using IVec = std::vector<std::int32_t>;
using FVec = std::vector<float>;

// Raised for inputs the Python reference rejects with ValueError.
struct InputError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Params {
  unsigned int n_atoms = 0;
  IVec b1, b2;
  FVec b_kb, b_r0;
  IVec a1, a2, a3, a_lin;
  FVec a_ka, a_th;
  IVec s1, s2, s3;
  FVec s_ijk, s_kji, s_r0ij, s_r0kj, s_th;
  IVec o1, o2, o3, o4;
  FVec o_k;
  IVec t1, t2, t3, t4;
  FVec t_v1, t_v2, t_v3;
  IVec v1, v2;
  FVec v_r, v_eps;
  IVec e1, e2, e_14;
  FVec e_q;
};

// No Python here: safe to call without the GIL, one thread per molecule.
Params compute(RDKit::ROMol &mol, int conf_id, double non_bonded_thresh,
               const std::string &mmff_variant) {
  // Verbosity NONE writes nothing, but the stream reference must outlive mp.
  std::ostringstream sink;
  RDKit::MMFF::MMFFMolProperties mp(mol, mmff_variant,
                                    RDKit::MMFF::MMFF_VERBOSITY_NONE, sink);
  if (!mp.isValid()) {
    throw InputError("Could not compute MMFF properties for molecule");
  }

  Params P;
  const unsigned int n = mol.getNumAtoms();
  P.n_atoms = n;

  // One pass over the bonds: bond list plus neighbours in bond order.
  std::vector<std::pair<unsigned int, unsigned int>> bonds;
  bonds.reserve(mol.getNumBonds());
  std::vector<std::vector<unsigned int>> nbrs(n);
  for (const auto *bond : mol.bonds()) {
    const unsigned int i = bond->getBeginAtomIdx();
    const unsigned int j = bond->getEndAtomIdx();
    bonds.emplace_back(i, j);
    nbrs[i].push_back(j);
    nbrs[j].push_back(i);
  }
  // A centre is linear when its MMFF atom type says so (MMFFPROP "linh"):
  // the rule RDKit's force-field builder uses to pick the linear angle form
  // and to skip stretch-bend.
  const auto *prop_table = RDKit::MMFF::DefaultParameters::getMMFFProp();
  std::vector<char> is_linear(n, 0);
  for (unsigned int i = 0; i < n; ++i) {
    const auto *prop = (*prop_table)(mp.getMMFFAtomType(i));
    is_linear[i] = prop != nullptr && prop->linh;
  }

  // --- 1. Bond stretch ---
  // r0 of the bond between a centre and its k-th neighbour; < 0 = no params.
  std::vector<std::vector<double>> nbr_r0(n);
  for (unsigned int a = 0; a < n; ++a) {
    nbr_r0[a].assign(nbrs[a].size(), -1.0);
  }
  auto set_r0 = [&](unsigned int a, unsigned int b, double r0) {
    for (size_t k = 0; k < nbrs[a].size(); ++k) {
      if (nbrs[a][k] == b) {
        nbr_r0[a][k] = r0;
      }
    }
  };
  for (const auto &[i, j] : bonds) {
    unsigned int bond_type;
    MMFFBond p;
    if (mp.getMMFFBondStretchParams(mol, i, j, bond_type, p)) {
      P.b1.push_back(i);
      P.b2.push_back(j);
      P.b_kb.push_back(static_cast<float>(p.kb));
      P.b_r0.push_back(static_cast<float>(p.r0));
      set_r0(i, j, p.r0);
      set_r0(j, i, p.r0);
    }
  }

  // --- 2 & 3. Angle bend and stretch-bend ---
  for (unsigned int c = 0; c < n; ++c) {
    const auto &cn = nbrs[c];
    const size_t deg = cn.size();
    if (deg < 2) {
      continue;
    }
    const bool linear = is_linear[c];
    for (size_t ii = 0; ii < deg; ++ii) {
      const unsigned int i = cn[ii];
      for (size_t jj = ii + 1; jj < deg; ++jj) {
        const unsigned int j = cn[jj];
        unsigned int angle_type, sb_type;
        MMFFAngle ang;
        MMFFStbn stbn;
        MMFFBond sb_bonds[2];
        // A successful stretch-bend lookup has already run this triple's
        // angle-bend lookup internally and hands its result back, so the
        // separate angle call is needed only when stretch-bend fails.
        const bool has_sb =
            !linear && mp.getMMFFStretchBendParams(mol, i, c, j, sb_type, stbn,
                                                   sb_bonds, ang);
        const bool has_ang =
            has_sb || mp.getMMFFAngleBendParams(mol, i, c, j, angle_type, ang);
        if (has_ang) {
          P.a1.push_back(i);
          P.a2.push_back(c);
          P.a3.push_back(j);
          P.a_ka.push_back(static_cast<float>(ang.ka));
          P.a_th.push_back(static_cast<float>(ang.theta0));
          P.a_lin.push_back(linear ? 1 : 0);
        }
        if (has_sb) {
          P.s1.push_back(i);
          P.s2.push_back(c);
          P.s3.push_back(j);
          P.s_ijk.push_back(static_cast<float>(stbn.kbaIJK));
          P.s_kji.push_back(static_cast<float>(stbn.kbaKJI));
          // 1.5 mirrors the Python reference's fallback for a bond that has
          // no stretch parameters.
          const double rij = nbr_r0[c][ii], rkj = nbr_r0[c][jj];
          P.s_r0ij.push_back(static_cast<float>(rij < 0.0 ? 1.5 : rij));
          P.s_r0kj.push_back(static_cast<float>(rkj < 0.0 ? 1.5 : rkj));
          P.s_th.push_back(static_cast<float>(ang.theta0));
        }
      }
    }
  }

  // --- 4. Out-of-plane bending ---
  for (unsigned int c = 0; c < n; ++c) {
    const auto &cn = nbrs[c];
    if (cn.size() != 3) {
      continue;
    }
    MMFFOop oop;
    if (!mp.getMMFFOopBendParams(mol, cn[0], c, cn[1], cn[2], oop)) {
      continue;
    }
    const unsigned int perm[3][3] = {
        {cn[0], cn[1], cn[2]}, {cn[0], cn[2], cn[1]}, {cn[1], cn[2], cn[0]}};
    for (const auto &q : perm) {
      P.o1.push_back(q[0]);
      P.o2.push_back(c);
      P.o3.push_back(q[1]);
      P.o4.push_back(q[2]);
      P.o_k.push_back(static_cast<float>(oop.koop));
    }
  }

  // --- 5. Torsion ---
  for (const auto &[i2, i3] : bonds) {
    for (const unsigned int i1 : nbrs[i2]) {
      if (i1 == i3) {
        continue;
      }
      for (const unsigned int i4 : nbrs[i3]) {
        if (i4 == i2 || i4 == i1) {
          continue;
        }
        unsigned int tor_type;
        MMFFTor tor;
        if (mp.getMMFFTorsionParams(mol, i1, i2, i3, i4, tor_type, tor)) {
          P.t1.push_back(i1);
          P.t2.push_back(i2);
          P.t3.push_back(i3);
          P.t4.push_back(i4);
          P.t_v1.push_back(static_cast<float>(tor.V1));
          P.t_v2.push_back(static_cast<float>(tor.V2));
          P.t_v3.push_back(static_cast<float>(tor.V3));
        }
      }
    }
  }

  // --- 6 & 7. Non-bonded ---
  // Conformer looked up by hand, not via getConformer(): this module is built
  // with hidden visibility, so RDKit's ConformerException would not be caught.
  const RDKit::Conformer *conf = nullptr;
  for (auto it = mol.beginConformers(); it != mol.endConformers(); ++it) {
    if (static_cast<int>((*it)->getId()) == conf_id) {
      conf = it->get();
      break;
    }
  }
  if (conf == nullptr) {
    throw InputError("Bad Conformer Id");
  }
  const double *topo = RDKit::MolOps::getDistanceMat(mol);
  std::vector<double> q(n);
  // vdW parameters depend on the two MMFF atom types alone, so they are
  // looked up once per ordered pair of types and reused.
  std::vector<int> type_id(n);
  int n_types = 0;
  {
    int dense[256];
    std::fill(std::begin(dense), std::end(dense), -1);
    for (unsigned int i = 0; i < n; ++i) {
      q[i] = mp.getMMFFPartialCharge(i);
      const std::uint8_t t = mp.getMMFFAtomType(i);
      if (dense[t] < 0) {
        dense[t] = n_types++;
      }
      type_id[i] = dense[t];
    }
  }
  struct VdwSlot {
    char state = 0;  // 0 unknown, 1 has params, 2 none
    float r = 0.f, eps = 0.f;
  };
  std::vector<VdwSlot> vdw_table(static_cast<size_t>(n_types) * n_types);

  const size_t n_pairs = static_cast<size_t>(n) * (n > 0 ? n - 1 : 0) / 2;
  P.v1.reserve(n_pairs);
  P.v2.reserve(n_pairs);
  P.v_r.reserve(n_pairs);
  P.v_eps.reserve(n_pairs);
  for (unsigned int i = 0; i < n; ++i) {
    const auto &pi = conf->getAtomPos(i);
    const bool qi = std::fabs(q[i]) > 1e-10;
    for (unsigned int j = i + 1; j < n; ++j) {
      const long d = static_cast<long>(topo[static_cast<size_t>(i) * n + j]);
      if (d == 1 || d == 2) {
        continue;  // 1-2 and 1-3 pairs carry no non-bonded term
      }
      const auto &pj = conf->getAtomPos(j);
      const double dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
      if (std::sqrt(dx * dx + dy * dy + dz * dz) > non_bonded_thresh) {
        continue;
      }
      VdwSlot &slot =
          vdw_table[static_cast<size_t>(type_id[i]) * n_types + type_id[j]];
      if (slot.state == 0) {
        MMFFVdWRijstarEps vdw;
        if (mp.getMMFFVdWParams(i, j, vdw)) {
          slot.state = 1;
          // Donor-acceptor SCALED R*/eps: the values RDKit's MMFF applies.
          slot.r = static_cast<float>(vdw.R_ij_star);
          slot.eps = static_cast<float>(vdw.epsilon);
        } else {
          slot.state = 2;
        }
      }
      if (slot.state == 1) {
        P.v1.push_back(i);
        P.v2.push_back(j);
        P.v_r.push_back(slot.r);
        P.v_eps.push_back(slot.eps);
      }
      if (qi && std::fabs(q[j]) > 1e-10) {
        P.e1.push_back(i);
        P.e2.push_back(j);
        P.e_q.push_back(static_cast<float>(q[i] * q[j]));
        P.e_14.push_back(d == 3 ? 1 : 0);
      }
    }
  }
  return P;
}

// Arrays are made with the NumPy C API (one allocation and a memcpy each).
// nanobind's ndarray export goes through DLPack and costs several times more,
// which matters at 38 arrays per molecule: this conversion holds the GIL, so
// it is the serial part of extract_many.
inline int npy_type(std::int32_t) { return NPY_INT32; }
inline int npy_type(float) { return NPY_FLOAT32; }

template <typename T>
PyObject *to_numpy(const std::vector<T> &v) {
  npy_intp dim = static_cast<npy_intp>(v.size());
  PyObject *arr = PyArray_SimpleNew(1, &dim, npy_type(T{}));
  if (arr == nullptr) {
    throw nb::python_error();
  }
  if (!v.empty()) {
    std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(arr)), v.data(),
                v.size() * sizeof(T));
  }
  return arr;
}

enum Key {
  K_n_atoms, K_bond_idx1, K_bond_idx2, K_bond_kb, K_bond_r0,
  K_angle_idx1, K_angle_idx2, K_angle_idx3, K_angle_ka, K_angle_theta0,
  K_angle_is_linear,
  K_strbend_idx1, K_strbend_idx2, K_strbend_idx3, K_strbend_kba_ijk,
  K_strbend_kba_kji, K_strbend_r0_ij, K_strbend_r0_kj, K_strbend_theta0,
  K_oop_idx1, K_oop_idx2, K_oop_idx3, K_oop_idx4, K_oop_koop,
  K_torsion_idx1, K_torsion_idx2, K_torsion_idx3, K_torsion_idx4,
  K_torsion_V1, K_torsion_V2, K_torsion_V3,
  K_vdw_idx1, K_vdw_idx2, K_vdw_R_star, K_vdw_eps,
  K_ele_idx1, K_ele_idx2, K_ele_charge_term, K_ele_is_1_4, K_ele_diel_model,
  K_COUNT
};
const char *const KEY_NAMES[K_COUNT] = {
    "n_atoms", "bond_idx1", "bond_idx2", "bond_kb", "bond_r0",
    "angle_idx1", "angle_idx2", "angle_idx3", "angle_ka", "angle_theta0",
    "angle_is_linear",
    "strbend_idx1", "strbend_idx2", "strbend_idx3", "strbend_kba_ijk",
    "strbend_kba_kji", "strbend_r0_ij", "strbend_r0_kj", "strbend_theta0",
    "oop_idx1", "oop_idx2", "oop_idx3", "oop_idx4", "oop_koop",
    "torsion_idx1", "torsion_idx2", "torsion_idx3", "torsion_idx4",
    "torsion_V1", "torsion_V2", "torsion_V3",
    "vdw_idx1", "vdw_idx2", "vdw_R_star", "vdw_eps",
    "ele_idx1", "ele_idx2", "ele_charge_term", "ele_is_1_4", "ele_diel_model"};
PyObject *g_keys[K_COUNT];  // interned once at module init

nb::dict to_dict(const Params &P) {
  nb::dict out;
  auto put = [&](Key k, PyObject *value) {  // steals `value`
    if (value == nullptr) {
      throw nb::python_error();
    }
    const int rc = PyDict_SetItem(out.ptr(), g_keys[k], value);
    Py_DECREF(value);
    if (rc != 0) {
      throw nb::python_error();
    }
  };
  put(K_n_atoms, PyLong_FromUnsignedLong(P.n_atoms));
  put(K_bond_idx1, to_numpy(P.b1));
  put(K_bond_idx2, to_numpy(P.b2));
  put(K_bond_kb, to_numpy(P.b_kb));
  put(K_bond_r0, to_numpy(P.b_r0));
  put(K_angle_idx1, to_numpy(P.a1));
  put(K_angle_idx2, to_numpy(P.a2));
  put(K_angle_idx3, to_numpy(P.a3));
  put(K_angle_ka, to_numpy(P.a_ka));
  put(K_angle_theta0, to_numpy(P.a_th));
  put(K_angle_is_linear, to_numpy(P.a_lin));
  put(K_strbend_idx1, to_numpy(P.s1));
  put(K_strbend_idx2, to_numpy(P.s2));
  put(K_strbend_idx3, to_numpy(P.s3));
  put(K_strbend_kba_ijk, to_numpy(P.s_ijk));
  put(K_strbend_kba_kji, to_numpy(P.s_kji));
  put(K_strbend_r0_ij, to_numpy(P.s_r0ij));
  put(K_strbend_r0_kj, to_numpy(P.s_r0kj));
  put(K_strbend_theta0, to_numpy(P.s_th));
  put(K_oop_idx1, to_numpy(P.o1));
  put(K_oop_idx2, to_numpy(P.o2));
  put(K_oop_idx3, to_numpy(P.o3));
  put(K_oop_idx4, to_numpy(P.o4));
  put(K_oop_koop, to_numpy(P.o_k));
  put(K_torsion_idx1, to_numpy(P.t1));
  put(K_torsion_idx2, to_numpy(P.t2));
  put(K_torsion_idx3, to_numpy(P.t3));
  put(K_torsion_idx4, to_numpy(P.t4));
  put(K_torsion_V1, to_numpy(P.t_v1));
  put(K_torsion_V2, to_numpy(P.t_v2));
  put(K_torsion_V3, to_numpy(P.t_v3));
  put(K_vdw_idx1, to_numpy(P.v1));
  put(K_vdw_idx2, to_numpy(P.v2));
  put(K_vdw_R_star, to_numpy(P.v_r));
  put(K_vdw_eps, to_numpy(P.v_eps));
  put(K_ele_idx1, to_numpy(P.e1));
  put(K_ele_idx2, to_numpy(P.e2));
  put(K_ele_charge_term, to_numpy(P.e_q));
  put(K_ele_is_1_4, to_numpy(P.e_14));
  // RDKit's default constant dielectric. It doubles as the exponent n in
  // 1/(r+0.05)^n that the minimiser kernels multiply dE/dr by, so it must
  // not be 0 (see mmff_params._extract_mmff_params_py).
  put(K_ele_diel_model, PyLong_FromLong(1));
  return out;
}

RDKit::ROMol &unwrap(nb::handle py_mol) {
  boost::python::extract<RDKit::ROMol &> get_mol(py_mol.ptr());
  if (!get_mol.check()) {
    throw nb::type_error("extract_mmff_params: expected an rdkit.Chem.Mol");
  }
  return get_mol();
}

nb::dict extract(nb::handle py_mol, int conf_id, double non_bonded_thresh,
                 const std::string &mmff_variant) {
  RDKit::ROMol &mol = unwrap(py_mol);
  try {
    return to_dict(compute(mol, conf_id, non_bonded_thresh, mmff_variant));
  } catch (const InputError &e) {
    throw nb::value_error(e.what());
  }
}

// Wall time of the last extract_many() threaded phase, for benchmarking.
double g_last_compute_seconds = 0.0;

nb::list extract_many(nb::sequence py_mols, const std::vector<int> &conf_ids,
                      double non_bonded_thresh, const std::string &mmff_variant,
                      int n_threads) {
  const size_t n_mols = nb::len(py_mols);
  if (conf_ids.size() != n_mols) {
    throw nb::value_error("extract_many: need one conformer id per molecule");
  }

  // Unwrap under the GIL. Extraction mutates its molecule (MMFF aromaticity,
  // cached distance matrix), so a molecule object listed more than once is
  // given to ONE job and that job evaluates every conformer asked of it.
  struct Job {
    RDKit::ROMol *mol;
    std::vector<size_t> slots;  // positions in the output list
  };
  std::vector<Job> jobs;
  jobs.reserve(n_mols);
  {
    std::unordered_map<RDKit::ROMol *, size_t> seen;
    size_t k = 0;
    for (nb::handle h : py_mols) {
      RDKit::ROMol *mol = &unwrap(h);
      auto [it, fresh] = seen.try_emplace(mol, jobs.size());
      if (fresh) {
        jobs.push_back({mol, {}});
      }
      jobs[it->second].slots.push_back(k++);
    }
  }

  std::vector<Params> results(n_mols);
  const auto t_start = std::chrono::steady_clock::now();
  std::vector<std::string> errors(n_mols);
  std::vector<char> failed(n_mols, 0);
  std::atomic<size_t> next{0};
  auto worker = [&]() {
    for (;;) {
      const size_t j = next.fetch_add(1, std::memory_order_relaxed);
      if (j >= jobs.size()) {
        return;
      }
      for (const size_t slot : jobs[j].slots) {
        try {
          results[slot] = compute(*jobs[j].mol, conf_ids[slot],
                                  non_bonded_thresh, mmff_variant);
        } catch (const std::exception &e) {
          failed[slot] = 1;
          errors[slot] = e.what();
        } catch (...) {
          failed[slot] = 1;
          errors[slot] = "unknown C++ exception";
        }
      }
    }
  };

  unsigned int want = n_threads > 0 ? static_cast<unsigned int>(n_threads)
                                    : std::thread::hardware_concurrency();
  want = std::max(1u, std::min<unsigned int>(want, jobs.size()));
  {
    // RDKit's log streams can be redirected into Python, which must not be
    // called once the GIL is released. Silence them for this phase; the
    // previous state is restored when `quiet` goes out of scope.
    RDLog::LogStateSetter quiet;
    nb::gil_scoped_release nogil;
    if (want == 1) {
      worker();
    } else {
      std::vector<std::thread> pool;
      pool.reserve(want - 1);
      for (unsigned int t = 1; t < want; ++t) {
        pool.emplace_back(worker);
      }
      worker();
      for (auto &t : pool) {
        t.join();
      }
    }
  }

  g_last_compute_seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - t_start)
                               .count();
  for (size_t k = 0; k < n_mols; ++k) {
    if (failed[k]) {
      const std::string msg =
          "molecule " + std::to_string(k) + ": " + errors[k];
      throw nb::value_error(msg.c_str());
    }
  }
  nb::list out;
  for (size_t k = 0; k < n_mols; ++k) {
    out.append(to_dict(results[k]));
  }
  return out;
}

}  // namespace

void *init_numpy() {
  import_array();  // returns nullptr from this function on failure
  return reinterpret_cast<void *>(1);
}

NB_MODULE(_mmff_extract_cpp, m) {
  m.doc() = "C++ MMFF94 parameter extraction (see mlxmolkit.mmff_params).";
  if (init_numpy() == nullptr) {
    throw nb::python_error();
  }
  for (int k = 0; k < K_COUNT; ++k) {
    g_keys[k] = PyUnicode_InternFromString(KEY_NAMES[k]);
  }
  m.def("last_compute_seconds", []() { return g_last_compute_seconds; },
        "Wall time of the threaded phase of the last extract_many() call.");
  m.attr("RDKIT_VERSION") = RDKit::rdkitVersion;
  m.def(
      "linear_atom_types",
      []() {
        std::vector<int> out;
        const auto *table = RDKit::MMFF::DefaultParameters::getMMFFProp();
        for (int t = 1; t < 100; ++t) {
          const auto *prop = (*table)(static_cast<unsigned int>(t));
          if (prop != nullptr && prop->linh) {
            out.push_back(t);
          }
        }
        return out;
      },
      "MMFF atom types RDKit treats as linear centres.");
  m.def("extract", &extract, nb::arg("mol"), nb::arg("conf_id") = 0,
        nb::arg("non_bonded_thresh") = 100.0,
        nb::arg("mmff_variant") = "MMFF94",
        "Return a dict of MMFFParams fields for an rdkit.Chem.Mol.");
  m.def("extract_many", &extract_many, nb::arg("mols"), nb::arg("conf_ids"),
        nb::arg("non_bonded_thresh") = 100.0,
        nb::arg("mmff_variant") = "MMFF94", nb::arg("n_threads") = 0,
        "extract() for a sequence of molecules on C++ threads (0 = all "
        "cores). Returns a list of dicts in input order.");
}
