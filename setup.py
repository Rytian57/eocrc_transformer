from setuptools import setup, find_packages

setup(
    name             = 'eocrc_transformer',
    version          = '0.1.0',
    author           = 'Ruiyi Zhang',
    author_email     = 'ruiyi.zhang@wustl.edu',
    description      = 'EOCRC Pre-Diagnostic Trajectory Transformer',
    packages         = find_packages(),
    python_requires  = '>=3.9',
    install_requires = open('requirements.txt').read().splitlines(),
)
