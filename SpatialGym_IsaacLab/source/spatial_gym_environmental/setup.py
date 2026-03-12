"""Installation script for the 'spatial_gym.environmental' package."""

import os

import toml
from setuptools import find_packages, setup

EXTENSION_PATH = os.path.dirname(os.path.realpath(__file__))
EXTENSION_TOML_DATA = toml.load(os.path.join(EXTENSION_PATH, "config", "extension.toml"))

setup(
    name="spatial_gym_environmental",
    packages=find_packages(),
    author=EXTENSION_TOML_DATA["package"]["author"],
    version=EXTENSION_TOML_DATA["package"]["version"],
    description=EXTENSION_TOML_DATA["package"]["description"],
    keywords=EXTENSION_TOML_DATA["package"]["keywords"],
    install_requires=["spatial_gym_core"],
    license="Apache-2.0",
    include_package_data=True,
    python_requires=">=3.10",
    zip_safe=False,
)
