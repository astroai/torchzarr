//! Reads and writes arrays of Zarr, version 2 and 3, straight into the memory of the caller and out of it.
//!
//! An array is written in chunks, and each of them is compressed on its own, in a file of its own or in one with others.
//! A thread reads and decodes one chunk at a time. If the result takes a chunk as it is, it is decoded there and never
//! copied. The files can also be on a server, for whoever brings a [`Store`](bolide_far::Store), or in a [`Zip`].
//!
//! ```no_run
//! use torchzarr::{Along, Group, Map, New, Span};
//!
//! let group = Group::open("weather.zarr")?;
//! let array = group.array("2m_temperature")?;
//! let mut bytes = vec![0; array.len() * array.dtype()?.size()];
//! array.read(&Span::whole(&array.shape), &mut bytes, 4)?;
//!
//! let results = Group::create("results.zarr", 3, &Map::new(), false)?;
//! let copy = results.create_array("copy", &New::of(array.form.clone(), &array.shape), false)?;
//! let all: Vec<_> = array.shape.iter().map(|&length| Along::all(length)).collect();
//! copy.write(&all, &bytes, 4)?;
//! # Ok::<_, bolide_base::Error>(())
//! ```

mod ahead;
mod array;
mod boxes;
mod change;
mod check;
mod chunk;
mod codec;
mod codecs;
mod create;
mod disk;
mod error;
mod exact;
mod far;
mod filter;
mod form;
mod group;
mod kept;
mod kind;
mod numbers;
mod part;
#[cfg(feature = "python")]
pub mod python;
mod read;
mod uneven;
mod write;
mod zip;

pub use array::Array;
pub use boxes::ask_all;
pub use create::New;
pub use form::{Field, Form};
pub use group::{Group, Node};
pub use kind::Kind;
pub use read::Span;
/// What attributes hold.
pub use serde_json::Value;
pub use uneven::Edges;
pub use write::Along;
pub use zip::Zip;
pub type Map = serde_json::Map<String, Value>;
