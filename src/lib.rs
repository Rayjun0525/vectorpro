//! tensorpro: programs stored as 1, 0 and -1, learned from examples and executed without translation.
#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(not(feature = "std"))]
extern crate alloc as std;

/// Names that Rust only provides by itself when there is an operating system.
#[cfg(not(feature = "std"))]
mod base { pub use std::{format, string::{String, ToString}, vec, vec::Vec}; }
#[cfg(not(feature = "std"))]
use base::*;

pub type Res<T> = Result<T, String>;

pub mod cell;
pub mod file;
#[cfg(feature = "std")]
pub mod http;
pub mod json;
#[cfg(feature = "std")]
pub mod learn;
#[cfg(feature = "std")]
pub mod lesson;
#[cfg(feature = "std")]
pub mod native;
pub mod ops;
#[cfg(feature = "std")]
pub mod process;
pub mod program;
pub mod world;
