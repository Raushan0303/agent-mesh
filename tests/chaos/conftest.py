"""Every test in this folder runs with the network blocked (see tests/nonet.py). The processes
the harness starts are not guarded: they are the tests' own code, and they open no connection
but the one to the throwaway Postgres."""

from tests.nonet import no_network  # noqa: F401  (an autouse fixture: importing it applies it)
