"""`python -m forebay`: print what this install can do on this machine (`fb.capabilities()`), for bug reports."""
from forebay.capabilities import capabilities

print(capabilities())
