//! tensorpro: programs stored as 1, 0 and -1, learned from examples and executed without translation.
pub type Res<T> = Result<T, String>;

pub mod cell;
pub mod file;
pub mod http;
pub mod json;
pub mod learn;
pub mod lesson;
pub mod native;
pub mod ops;
pub mod process;
pub mod program;
pub mod world;
