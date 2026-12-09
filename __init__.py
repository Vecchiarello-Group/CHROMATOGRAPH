from setuptools import setup, find_packages

from setuptools import setup, find_packages

setup(
    name="NIIMBL_pKa",
    version="0.0.1",
    packages=find_packages(),
    install_requires=[
        "biopython",
        "pandas",
        "numpy",
        "matplotlib",
        "colabfold",
        "propka",
        "openmm",
        "freesasa",
        "scipy",
        "scikit-learn",
        "py3Dmol",
        "mablab"
    ],
    include_package_data=True,
    author="Daniel Garzon Otero",
    author_email="vvd9fd@virginia.edu",
    description="Antibody and protein pKa prediction and structure modeling using ColabFold and related tools.",
    long_description_content_type="text/markdown",
    url="https://github.com/ViralYooper/Python-chromatography-model.git",
    python_requires='>=3.10',
    license="",
)

