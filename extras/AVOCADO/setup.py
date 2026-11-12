import os
import platform
import subprocess
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext as _build_ext
from Cython.Build import cythonize

IS_WINDOWS = platform.system() == "Windows"


class BuildAvocadoExt(_build_ext):
    """Builds AVOCADO C++ library before compiling the Cython extension."""

    def run(self):
        build_dir = os.path.abspath("build/AVOCADO")
        os.makedirs(build_dir, exist_ok=True)

        # Só roda a configuração do CMake se o CMakeCache.txt ainda não existir
        if not os.path.exists(os.path.join(build_dir, "CMakeCache.txt")):
            cmake_args = ["cmake", "../..", "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"]
            if not IS_WINDOWS:
                cmake_args.append("-DCMAKE_CXX_FLAGS=-fPIC")
            subprocess.check_call(cmake_args, cwd=build_dir)

        build_args = ["cmake", "--build", "."]
        if IS_WINDOWS:
            build_args += ["--config", "Release"]
        subprocess.check_call(build_args, cwd=build_dir)

        _build_ext.run(self)


extensions = [
    Extension(
        "avocado",
        ["src/*.pyx"],
        include_dirs=["src"],
        libraries=["AVOCADO"],
        library_dirs=(
            ["build/AVOCADO/src/Release", "build/AVOCADO/src"]
            if IS_WINDOWS
            else ["build/AVOCADO/src"]
        ),
        extra_compile_args=[] if IS_WINDOWS else ["-fPIC"],
    ),
]

setup(
    name="pyavocado",
    ext_modules=cythonize(extensions),
    cmdclass={"build_ext": BuildAvocadoExt},
)