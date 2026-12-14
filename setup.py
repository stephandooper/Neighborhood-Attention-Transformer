from setuptools import find_packages, setup

setup(
    name="neighborhood-attention-transformer",
    version="0.0.0",
    packages=find_packages(include=["model", "model.*"]),
)
