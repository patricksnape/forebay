"""forebay's custom GPU kernels, single source in Triton: compiled ahead of time (a baseline PTX
embedded in the wheel) or for the actual GPU when a pipeline is built, and launched from Rust
(forebay-cuda's Triton launcher), never from Python per batch."""
