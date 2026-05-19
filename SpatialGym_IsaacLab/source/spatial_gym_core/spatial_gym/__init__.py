"""spatial_gym — namespace package shared by core / figural / environmental / train.

Uses ``pkgutil.extend_path`` (rather than PEP 420 implicit namespace) so all
sibling source roots that include this file contribute their ``spatial_gym/*``
subpackages — including, crucially, the unit-test ``sys.path`` injection used
by the training extension before ``pip install -e`` has been run.
"""
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)
