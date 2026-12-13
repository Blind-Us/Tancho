from setuptools import find_packages, setup


setup(
    name="tancho_v4_lab",
    version="0.1.0",
    description="Isaac Lab environments for Tancho V4",
    packages=find_packages(),
    include_package_data=True,
    install_requires=["psutil"],
    python_requires=">=3.10",
)
