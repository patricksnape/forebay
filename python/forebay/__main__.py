"""`python -m forebay`: print what this install can do on this machine, for bug reports.

It prints `forebay.capabilities()`."""

from forebay.capabilities import capabilities

print(capabilities())
