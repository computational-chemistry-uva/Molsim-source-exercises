"""
Build script next to pyproject.toml (which holds all the metadata and the list of extension modules).

Its only task is to add the directory with the pybind11 headers to the include path of the extension modules.
The pybind11 of conda-forge installs its headers in the include directory of the environment, where the compiler
finds them, but the pybind11 of PyPI (used in a virtual environment, and in the isolated build of 'pip install .')
keeps them inside the Python package.
"""

from setuptools import setup
from setuptools.command.build_ext import build_ext


class BuildExtension(build_ext):
    def build_extensions(self):
        import pybind11

        for extension in self.extensions:
            extension.include_dirs.append(pybind11.get_include())
        super().build_extensions()


setup(cmdclass={"build_ext": BuildExtension})
