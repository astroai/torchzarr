//! Files on a disk that others may replace or remove at any moment.

use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use bolide_base::steady::steady;
use bolide_base::{Error, File, Result, Source};
use bolide_gather::Disk;

use crate::error::damaged;

/// The milliseconds before each further try.
const PAUSES: &[u64] = if cfg!(windows) { &[1, 2, 4, 8, 16, 32, 64] } else { &[] };

/// Open a file, if there is one.
pub fn open(path: &Path) -> Result<Option<Disk>> {
    match patiently(|error| matches!(error, Error::Forbidden(_)), || Disk::open(path)) {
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

/// Do something with a file. While somebody removes or replaces it, Windows refuses all others, as if they were not
/// allowed to use it. So there it takes a moment until this is an error.
pub fn patiently<T, E>(is_refused: impl Fn(&E) -> bool, mut work: impl FnMut() -> Result<T, E>) -> Result<T, E> {
    for &pause in PAUSES {
        match work() {
            Err(error) if is_refused(&error) => thread::sleep(Duration::from_millis(pause)),
            done => return done,
        }
    }
    work()
}

#[cfg(all(test, windows))]
mod tests {
    use std::fs::{self, File};
    use std::io::ErrorKind;
    use std::os::windows::fs::OpenOptionsExt;

    use super::*;

    #[test]
    fn a_file_that_goes_away_is_not_forbidden() {
        const DELETE: u32 = 0x1_0000;
        const DELETE_ON_CLOSE: u32 = 0x400_0000;
        let path = std::env::temp_dir().join(format!("torchzarr-{}", std::process::id()));
        fs::write(&path, "abc").unwrap();
        // The name stays until the last one who has the file closes it, and nobody else can open it meanwhile.
        let reader = File::open(&path).unwrap();
        drop(File::options().access_mode(DELETE).custom_flags(DELETE_ON_CLOSE).open(&path).unwrap());
        assert_eq!(File::open(&path).unwrap_err().kind(), ErrorKind::PermissionDenied);
        let closes = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            drop(reader);
        });
        assert!(open(&path).unwrap().is_none());
        closes.join().unwrap();
    }
}
