"""Compatibility shim for older pip/setuptools (<61) editable installs."""
from setuptools import find_packages, setup

setup(
    name="interpretcognates",
    version="3.0.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    entry_points={"console_scripts": ["interpretcognates=interpretcognates.cli:main"]},
)
