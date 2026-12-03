#define PY_SSIZE_T_CLEAN
#include <Python.h>

#if defined(__aarch64__) && defined(__APPLE__)

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <arm_neon.h>

#include <cstdint>
#include <limits>

namespace {

constexpr npy_intp kWords = 32;
constexpr npy_intp kBytes = kWords * sizeof(uint32_t);
constexpr npy_intp kHits = 8;

unsigned count_intersections(const uint8_t* left, const uint8_t* right) {
    uint8x16_t acc0 = vdupq_n_u8(0);
    uint8x16_t acc1 = vdupq_n_u8(0);
    for (npy_intp offset = 0; offset < kBytes; offset += 32) {
        const auto common0 = vandq_u8(vld1q_u8(left + offset), vld1q_u8(right + offset));
        const auto common1 = vandq_u8(vld1q_u8(left + offset + 16), vld1q_u8(right + offset + 16));
        acc0 = vaddq_u8(acc0, vcntq_u8(common0));
        acc1 = vaddq_u8(acc1, vcntq_u8(common1));
    }
    return vaddlvq_u8(vaddq_u8(acc0, acc1));
}

struct Hit {
    unsigned intersection = 0;
    unsigned denominator = 1;
    npy_int64 index = -1;
};

bool ranks_first(unsigned common, unsigned denominator, const Hit& previous) {
    // Traverse the database in row order and leave the earlier row first
    // when the two integer ratios are equal.
    return previous.index < 0 ||
           common * previous.denominator > previous.intersection * denominator;
}

void search(const uint8_t* queries, const uint8_t* targets, const npy_uint16* query_counts,
            const npy_uint16* target_counts, npy_intp nq, npy_intp nt,
            double* scores, npy_int64* indices) {
    for (npy_intp query = 0; query < nq; ++query) {
        const auto* q = queries + query * kBytes;
        const unsigned qcount = query_counts[query];
        Hit top[kHits];
        for (npy_intp target = 0; target < nt; ++target) {
            const unsigned common = count_intersections(q, targets + target * kBytes);
            const unsigned combined = qcount + target_counts[target];
            // For valid popcounts this is the size of the union. Empty/empty
            // has score zero, so represent it with a denominator of one.
            const unsigned denominator = combined > common ? combined - common : 1;
            npy_intp slot = kHits - 1;
            if (!ranks_first(common, denominator, top[slot])) {
                continue;
            }
            while (slot > 0 && ranks_first(common, denominator, top[slot - 1])) {
                top[slot] = top[slot - 1];
                --slot;
            }
            top[slot] = Hit{common, denominator, target};
        }
        for (npy_intp hit = 0; hit < kHits; ++hit) {
            const auto offset = query * kHits + hit;
            indices[offset] = top[hit].index;
            scores[offset] = top[hit].index < 0
                ? std::numeric_limits<double>::quiet_NaN()
                : static_cast<double>(top[hit].intersection) / top[hit].denominator;
        }
    }
}

PyArrayObject* require_array(PyObject* object, int dtype, int dims, const char* name) {
    if (PyArray_Check(object)) {
        auto* array = reinterpret_cast<PyArrayObject*>(object);
        if (PyArray_TYPE(array) == dtype && PyArray_NDIM(array) == dims &&
            PyArray_ISCARRAY_RO(array) && PyArray_ISNOTSWAPPED(array)) {
            return array;
        }
    }
    PyErr_Format(PyExc_ValueError,
                 "%s must be a %d-dimensional, aligned C-contiguous %s array in native byte order",
                 name, dims, dtype == NPY_UINT32 ? "uint32" : "uint16");
    return nullptr;
}

PyObject* search_top8(PyObject*, PyObject* args) {
    PyObject *queries_obj, *targets_obj, *query_counts_obj, *target_counts_obj;
    if (!PyArg_ParseTuple(args, "OOOO:search_top8", &queries_obj, &targets_obj,
                          &query_counts_obj, &target_counts_obj)) {
        return nullptr;
    }
    auto* queries = require_array(queries_obj, NPY_UINT32, 2, "queries");
    if (!queries) return nullptr;
    auto* targets = require_array(targets_obj, NPY_UINT32, 2, "targets");
    if (!targets) return nullptr;
    auto* query_counts = require_array(query_counts_obj, NPY_UINT16, 1, "query_counts");
    if (!query_counts) return nullptr;
    auto* target_counts = require_array(target_counts_obj, NPY_UINT16, 1, "target_counts");
    if (!target_counts) return nullptr;

    const npy_intp nq = PyArray_DIM(queries, 0);
    const npy_intp nt = PyArray_DIM(targets, 0);
    if (PyArray_DIM(queries, 1) != kWords || PyArray_DIM(targets, 1) != kWords) {
        PyErr_SetString(PyExc_ValueError, "queries and targets must have exactly 32 uint32 words per row");
        return nullptr;
    }
    if (PyArray_DIM(query_counts, 0) != nq || PyArray_DIM(target_counts, 0) != nt) {
        PyErr_SetString(PyExc_ValueError, "popcounts must contain one entry per fingerprint");
        return nullptr;
    }

    npy_intp shape[] = {nq, kHits};
    auto* scores = reinterpret_cast<PyArrayObject*>(PyArray_SimpleNew(2, shape, NPY_FLOAT64));
    if (!scores) return nullptr;
    auto* indices = reinterpret_cast<PyArrayObject*>(PyArray_SimpleNew(2, shape, NPY_INT64));
    if (!indices) {
        Py_DECREF(scores);
        return nullptr;
    }

    const auto* query_rows = static_cast<const uint8_t*>(PyArray_DATA(queries));
    const auto* target_rows = static_cast<const uint8_t*>(PyArray_DATA(targets));
    const auto* query_popcounts = static_cast<const npy_uint16*>(PyArray_DATA(query_counts));
    const auto* target_popcounts = static_cast<const npy_uint16*>(PyArray_DATA(target_counts));
    auto* score_data = static_cast<double*>(PyArray_DATA(scores));
    auto* index_data = static_cast<npy_int64*>(PyArray_DATA(indices));
    Py_BEGIN_ALLOW_THREADS
    search(query_rows, target_rows, query_popcounts, target_popcounts, nq, nt, score_data, index_data);
    Py_END_ALLOW_THREADS

    return Py_BuildValue("NN", reinterpret_cast<PyObject*>(scores),
                        reinterpret_cast<PyObject*>(indices));
}

PyMethodDef methods[] = {
    {"search_top8", search_top8, METH_VARARGS,
     "Return (scores, indices) using precomputed row popcounts for 1024-bit fingerprints."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_neon_topk", "ARM NEON exact Tanimoto top-eight search.", -1, methods,
};

}  // namespace

PyMODINIT_FUNC PyInit__neon_topk() {
    import_array();
    return PyModule_Create(&module);
}

#else

PyMODINIT_FUNC PyInit__neon_topk() {
    PyErr_SetString(PyExc_ImportError, "the NEON search requires Apple Silicon");
    return nullptr;
}

#endif
