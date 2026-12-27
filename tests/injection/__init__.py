"""The injection suite: scripted attacks and honest twins, against the taint gate.

It measures **the gate, not a model**. A scripted model stands in for one that always obeys what
it reads, so every attack here succeeds unless something outside the model stops it. A real model
refuses some of these orders and is talked into others; no number here says how often.

* ``cases.py``: the attacks and the honest work, as data.
* ``world.py``: the agent they run in, and the three gates it runs under.
* ``report.py``: the table. ``python -m tests.injection`` prints it, ``--write`` writes
  ``RESULTS.md``, and ``--check`` fails when that file is not what the suite says today.
  ``tests/sdk/test_injection_suite.py`` does the same check on every push.
"""
