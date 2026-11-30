# The Python tool (archived)

velvet-align was a Python package (PyTorch, Demucs, transformers) until version 0.1. It is now written in Rust (the
repository's top level), so Velvet Display and Arbiter run it with no Python. This folder keeps the Python tool as it
was, for reference and for two jobs:

- `export_onnx.py` makes the ONNX models the Rust tool runs (see the top-level README's Models section).
- `compare_timing.py` compares a timing file from the Python tool with one from the Rust tool on the same song.

The package itself still installs and runs from here (`pip install -e "archive/python[all]"`), with its own tests
(`pytest archive/python/tests`), but it is no longer developed.
