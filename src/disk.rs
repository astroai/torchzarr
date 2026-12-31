//! Files on a disk that others may replace or remove at any moment.

use std::path::Path;
use std::sync::Arc;

use bolide_base::steady::steady;
use bolide_base::{Error, File, Result, Source};
use bolide_gather::Disk;

use crate::error::damaged;

/// Open a file, if there is one.
pub fn open(path: &Path) -> Result<Option<Disk>> {
    match Disk::open(path) {
        Ok(file) => Ok(Some(file)),
        Err(Error::Missing(_)) => Ok(None),
        Err(error) => Err(error),
    }
}

/// All bytes of a file, if there is one, and the file that had them. It is an error if there are more than `most`.
pub fn read(path: &Path, most: u64) -> Result<Option<(Vec<u8>, Arc<File>)>> {
    let mut opened = None;
    let bytes = steady(|| {
        let Some(file) = open(path)? else { return Ok(None) };
        if file.size() > most {
            return Err(damaged!("{}: this file is too long", path.display()));
        }
        let bytes = file.read_range(0..file.size());
        // It may be longer by now.
        file.file().check()?;
        opened = Some(file.file().clone());
        bytes.map(Some)
    })?;
    Ok(bytes.zip(opened))
}
