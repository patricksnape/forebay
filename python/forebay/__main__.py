"""`python -m forebay`: print what this install can do on this machine (`forebay.capabilities()`), for bug reports."""

from forebay.capabilities import capabilities

print(capabilities())
