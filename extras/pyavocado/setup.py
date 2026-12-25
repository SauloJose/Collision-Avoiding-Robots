"""Builds the Python module ``avocado`` from the AVOCADO library of its authors.

The sources are the git submodule ``extras/AVOCADO`` (https://github.com/dmartinezbaselga/AVOCADO),
used as they are. This file replaces the setup.py of that repository, which does not build on
Windows (it looks for the library outside the Release folder) nor with CMake 4 (its CMakeLists.txt
asks for CMake 2.8), and which compiles without optimization on Linux. Everything it generates stays
in ``build/`` of this folder, so the submodule is never written to.

From the root of the repository:  pip install ./extras/pyavocado
pip runs this file from its own folder: the paths below are relative to it.
"""

from __future__ import annotations

import platform
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

IS_WINDOWS = platform.system() == "Windows"
SOURCES = Path("..", "AVOCADO")  # the submodule
# One folder per system: CMake refuses the cache of another one, and the same clone may be used
# from Windows and from Linux (WSL).
BUILD = Path("build", sysconfig.get_platform())
LIBRARY = BUILD / "AVOCADO"  # CMake build of the C++ library
WRAPPER = BUILD / "avocado.cpp"  # avocado.pyx translated by Cython

if not (SOURCES / "src" / "avocado.pyx").is_file():
    sys.exit("extras/AVOCADO is empty. From the root of the repository: git submodule update --init")


class BuildAvocado(build_ext):
    """Compiles the C++ library with CMake and translates avocado.pyx before the extension."""

    def run(self) -> None:
        # Configured at every build: pip installs CMake in a temporary environment for each build,
        # so a cache left by an earlier build would point to a CMake that no longer exists.
        # CMAKE_POLICY_VERSION_MINIMUM lets CMake 4 accept the "CMake 2.8" of the authors' file.
        configure = ["cmake", "-S", str(SOURCES), "-B", str(LIBRARY), "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"]
        # Release: the optimized library on both systems, so that the decision times are comparable.
        # Visual Studio takes this option when it builds, and make, when it is configured.
        build = ["cmake", "--build", str(LIBRARY)]
        if IS_WINDOWS:
            build += ["--config", "Release"]
        else:
            configure += ["-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_FLAGS=-fPIC"]
        subprocess.check_call(configure)
        subprocess.check_call(build)

        WRAPPER.parent.mkdir(parents=True, exist_ok=True)
        pyx = SOURCES / "src" / "avocado.pyx"
        subprocess.check_call([sys.executable, "-m", "cython", "--cplus", str(pyx), "-o", str(WRAPPER)])
        super().run()


extension = Extension(
    "avocado",
    sources=[str(WRAPPER)],
    language="c++",
    include_dirs=[str(SOURCES / "src")],
    libraries=["AVOCADO"],
    library_dirs=[str(LIBRARY / "src" / "Release")] if IS_WINDOWS else [str(LIBRARY / "src")],
    extra_compile_args=[] if IS_WINDOWS else ["-fPIC"],
)

setup(name="pyavocado", ext_modules=[extension], cmdclass={"build_ext": BuildAvocado})
