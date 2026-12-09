from pathlib import Path
from setuptools import setup, find_packages

ROOT = Path(__file__).resolve().parent

setup(
    name="ChromaPH",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[],
    include_package_data=True,
    author="Seth Kriz, Daniel Garzon Otero, ",
    author_email=" Seth Kriz <eda3cm@virginia.edu, Daniel Garzon Otero <vvd9fd@virginia.edu>>",
    description="ChromaPH: A chromatography and pH-dependent simulation framework.",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/Vecchiarello-Group/CHROMATOGRAPH",
    python_requires=">=3.10",
    license="AGPL-3.0-only",
    license_files=["LICENSE"],
    keywords=[
        "chromatography",
        "pH",
        "pKa",
        "protein",
        "antibody",
        "molecular modeling",
        "adsorption",
        "process simulation",
        "bioprocessing",
        "ColabFold",
    ],
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Chemistry",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Operating System :: POSIX :: Linux",
    ],
    project_urls={
        "Source Code": "https://github.com/Vecchiarello-Group/CHROMATOGRAPH",
        "Documentation": "https://github.com/Vecchiarello-Group/CHROMATOGRAPH#readme",
        "Bug Tracker": "https://github.com/Vecchiarello-Group/CHROMATOGRAPH/issues",
    },
)