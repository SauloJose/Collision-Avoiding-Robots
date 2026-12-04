"""Setup script, kept for tools that still call setup.py (for example, pip older than 21.3).

The metadata and the dependencies are in pyproject.toml. Install from the root of the repository:

    pip install -r requirements.txt     # versions of the experiments, AVOCADO, and this project
    pip install -e .                    # only this project, without AVOCADO
"""

from setuptools import setup

setup()
