//! forebay's pipeline orchestration: what runs above the engines and never inside one. The join of several engines
//! over one plan ([`join`]) settles every step's failures once across them. It depends on the neutral source
//! interface ([`forebay_source`]) alone: no engine depends on it, and the Python extension wires engines into it.
pub mod join;
