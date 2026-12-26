"""Every test in this folder runs with the network blocked (see tests/nonet.py)."""

from tests.nonet import no_network  # noqa: F401  (an autouse fixture: importing it applies it)
