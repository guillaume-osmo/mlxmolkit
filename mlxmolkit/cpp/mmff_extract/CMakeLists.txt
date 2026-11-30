# Optional C++ fast path for mlxmolkit.mmff_params.extract_mmff_params.
#
# Needs, from ONE Python installation (conda: `rdkit librdkit-dev nanobind`):
#   - RDKit C++ headers and libraries matching the RDKit that Python imports
#   - the Boost.Python that RDKit's wrappers were built with
#   - nanobind and numpy
#
#   cmake -S mlxmolkit/cpp/mmff_extract -B build/mmff_extract \
#         -DPython_EXECUTABLE=$(which python) -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/mmff_extract
#
# The module lands in mlxmolkit/ next to mmff_params.py, which uses it when it
# imports and falls back to pure Python when it does not.
cmake_minimum_required(VERSION 3.18)
project(mlxmolkit_mmff_extract LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python 3.9 COMPONENTS Interpreter Development.Module NumPy REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)
find_package(RDKit CONFIG REQUIRED)
# Boost.Python is located as a plain library: conda's libboost-python ships the
# dylib without a CMake component config.
find_package(Boost REQUIRED)
find_library(BOOST_PYTHON_LIB
  NAMES boost_python${Python_VERSION_MAJOR}${Python_VERSION_MINOR}
  REQUIRED)

nanobind_add_module(_mmff_extract_cpp NB_STATIC mmff_extract.cpp)
# No FMA contraction: keep the cutoff comparison's arithmetic plain IEEE.
target_compile_options(_mmff_extract_cpp PRIVATE -ffp-contract=off)
target_link_libraries(_mmff_extract_cpp PRIVATE
  RDKit::ForceFieldHelpers RDKit::ForceField RDKit::GraphMol RDKit::RDGeneral
  Boost::headers "${BOOST_PYTHON_LIB}" Python::NumPy)
get_filename_component(_rdkit_libdir "${RDKit_DIR}/../.." ABSOLUTE)
set_target_properties(_mmff_extract_cpp PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.."
  BUILD_RPATH "${_rdkit_libdir}")
