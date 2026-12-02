//! An integer reference of the Qwen2 forward pass with Q8_0 weights.
//!
//! A proof system works with integers. The Metal run works with floats,
//! and its rounding depends on the kernel. So a proof is of this
//! reference, not of the Metal run. The agreement of the two is a
//! measurement (`fornace-agreement`), and it is not exact.

pub mod fixed;
pub mod model;
pub mod weights;
