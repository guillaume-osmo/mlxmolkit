from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

try:
    import numpy as np
except Exception:  # pragma: no cover - setup-time guard
    np = None

ROOT = Path(__file__).resolve().parent
MMFF_EXTRACT_SRC = ROOT / "mlxmolkit" / "cpp" / "mmff_extract"


def _mmff_extract_missing() -> list[str]:
    """What stands between this interpreter and the C++ MMFF extractor."""
    missing = []
    if shutil.which("cmake") is None:
        missing.append("cmake")
    for module in ("nanobind", "rdkit"):
        try:
            __import__(module)
        except Exception:
            missing.append(module)
    return missing


class BuildExt(build_ext):
    """build_ext, plus the optional nanobind MMFF extractor.

    The extractor links RDKit's C++ libraries and Boost.Python, which only some
    installations provide (a pip RDKit wheel ships no headers), so it is built
    through its own CMakeLists and is never allowed to fail the package build:
    without it mlxmolkit.mmff_params runs its pure-Python extractor.

    MLXMOLKIT_MMFF_CPP=0 skips it; MLXMOLKIT_MMFF_CPP=1 makes a failure fatal.
    """

    def run(self):
        super().run()
        self._build_mmff_extract()

    def build_extension(self, ext):
        if ext.name == "mlxmolkit._neon_topk":
            if sys.platform != "darwin":
                return
            if os.uname().machine != "arm64" and not self.plat_name.endswith(("arm64", "universal2")):
                return
        super().build_extension(ext)

    def _build_mmff_extract(self):
        mode = os.environ.get("MLXMOLKIT_MMFF_CPP", "auto").lower()
        required = mode in ("1", "on", "true", "require")
        if mode in ("0", "off", "false"):
            print("mmff_extract: skipped (MLXMOLKIT_MMFF_CPP=0)")
            return

        def give_up(reason: str):
            message = (
                f"mmff_extract: C++ extractor NOT built ({reason}); "
                "mlxmolkit will use the Python extractor. "
                f"See {MMFF_EXTRACT_SRC / 'CMakeLists.txt'}."
            )
            if required:
                raise RuntimeError(message)
            print(message)

        missing = _mmff_extract_missing()
        if missing:
            give_up("missing: " + ", ".join(missing))
            return

        out_dir = (ROOT if self.inplace else Path(self.build_lib).resolve()) / "mlxmolkit"
        out_dir.mkdir(parents=True, exist_ok=True)
        build_dir = Path(self.build_temp).resolve() / "mmff_extract"
        build_dir.mkdir(parents=True, exist_ok=True)
        configure = [
            "cmake", "-S", str(MMFF_EXTRACT_SRC), "-B", str(build_dir),
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-DCMAKE_PREFIX_PATH={sys.prefix}",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DMMFF_EXTRACT_OUTPUT_DIR={out_dir}",
        ]
        build = ["cmake", "--build", str(build_dir), "--parallel"]
        for label, command in (("configure", configure), ("compile", build)):
            proc = subprocess.run(command, capture_output=True, text=True)
            if proc.returncode != 0:
                tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-15:])
                give_up(f"cmake {label} failed:\n{tail}\n")
                return
        built = sorted(out_dir.glob("_mmff_extract_cpp*.so"))
        print(f"mmff_extract: built {built[-1] if built else out_dir}")


ext_modules = []
if np is not None:
    ext_modules.append(
        Extension(
            "mlxmolkit.xtb._multipole_cpp",
            ["mlxmolkit/xtb/_multipole_cpp.cpp"],
            include_dirs=[np.get_include()],
            language="c++",
            extra_compile_args=["-std=c++17", "-O3", "-DNDEBUG"],
        )
    )
    ext_modules.append(
        Extension(
            "mlxmolkit.xtb._gxtb_cpp",
            ["mlxmolkit/xtb/_gxtb_cpp.cpp"],
            include_dirs=[np.get_include()],
            language="c++",
            extra_compile_args=["-std=c++17", "-O3", "-DNDEBUG"],
        )
    )

    # Register the source on every build host so an sdist can be built for
    # Apple Silicon later. BuildExt skips it on unsupported platforms.
    ext_modules.append(
        Extension(
            "mlxmolkit._neon_topk",
            ["mlxmolkit/_neon_topk.cpp"],
            include_dirs=[np.get_include()],
            language="c++",
            extra_compile_args=["-std=c++17", "-O3", "-DNDEBUG"],
            optional=True,
        )
    )


setup(ext_modules=ext_modules, cmdclass={"build_ext": BuildExt})
