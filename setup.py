"""
Causal Feature Selection System (CFSS)
======================================
A machine learning feature selection system that selects features based on
estimated causal interventional effects (do-calculus) rather than observational
statistical correlation.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [
        line.strip()
        for line in fh
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="cfss",
    version="1.0.0",
    author="[MY FULL NAME, AFFILIATION: VIT Vellore, EMAIL]",
    author_email="[EMAIL]",
    description="Causal Feature Selection System using Do-Calculus Approximation",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    python_requires=">=3.9,<3.14",
    install_requires=requirements,
    extras_require={
        "dev": ["pytest>=7.4.0", "pytest-cov>=4.1.0"],
        "dashboard": ["flask>=3.0.0", "flask-cors>=4.0.0"],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    entry_points={
        "console_scripts": [
            "cfss=cfss.selector:main",
        ],
    },
)
