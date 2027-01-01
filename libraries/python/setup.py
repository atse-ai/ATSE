"""The package holds a compiled library but no Python extension: one wheel per system, for every Python 3."""
import os

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel


class Wheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        # pack.py names the system: a wheel for Linux can be put together on Windows and the other way round
        return "py3", "none", os.environ.get("ATSE_WHEEL_SYSTEM") or super().get_tag()[2]


setup(cmdclass={"bdist_wheel": Wheel})
