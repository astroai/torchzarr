//! Any description and any chunks are an array, or an error. A part of an array has the same numbers as the whole one, and
//! they can be written again.
//!
//!     python fuzz/seeds.py fuzz/corpus/store fuzz/corpus/ice
//!     cargo +nightly fuzz run store -- -max_len=20000 -rss_limit_mb=4000
//!
//! The bytes are files, each behind its size in two bytes: `zarr.json`, `.zarray`, `.zattrs`, and then chunks.

#![no_main]

use std::sync::Arc;

use bolide_base::Result;
use bolide_base::array::Shared;
use bolide_far::{Answer, Part, Store, Wanted};
use libfuzzer_sys::fuzz_target;
use torchzarr::{Along, Array, Node, Span};

/// No array is read that is larger, and none with larger chunks. A few bytes can say that there are many.
const MOST: usize = 1 << 20;

struct Files {
    about: Vec<Vec<u8>>,
    chunks: Vec<Vec<u8>>,
}

struct Here(Option<Vec<u8>>);

impl Answer for Here {
    fn wait(self: Box<Self>) -> Result<Option<Shared>> {
        Ok(self.0.map(|bytes| Arc::new(bytes) as Shared))
    }
}

impl Files {
    fn find(&self, path: &str) -> Option<&Vec<u8>> {
        let names = ["zarr.json", ".zarray", ".zattrs"];
        if let Some(i) = names.iter().position(|name| *name == path) {
            return self.about.get(i).filter(|bytes| !bytes.is_empty());
        }
        // Every other name is a chunk, and some of them are not there.
        let number = path.bytes().fold(7usize, |all, byte| all.wrapping_mul(31).wrapping_add(byte.into()));
        let is_chunk = !path.contains(".z") && !path.contains("zarr");
        self.chunks.get(number % (self.chunks.len() + 1)).filter(|_| is_chunk)
    }
}

impl Store for Files {
    fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>> {
        let answer = |wanted: &Wanted| {
            let bytes = self.find(&wanted.path).map(|bytes| {
                let len = bytes.len();
                let at = |place: u64| usize::try_from(place).unwrap_or(len).min(len);
                match wanted.part {
                    Part::Whole(most) => bytes[..at(most.saturating_add(1))].to_vec(),
                    Part::Last(count) => bytes[len - at(count)..].to_vec(),
                    Part::Between(start, end) => bytes[at(start)..at(end).max(at(start))].to_vec(),
                }
            });
            Box::new(Here(bytes)) as Box<dyn Answer>
        };
        Ok(wanted.iter().map(answer).collect())
    }

    fn size(&self) -> Result<u64> {
        Err(bolide_base::Error::Unsupported("this is a folder".into()))
    }

    /// Nobody reads what this array has written.
    fn put(&self, files: Vec<(String, Vec<u8>)>) -> Result<Vec<Box<dyn Answer>>> {
        Ok(files.into_iter().map(|_| Box::new(Here(None)) as Box<dyn Answer>).collect())
    }

    fn delete(&self, _paths: &[String]) -> Result<()> {
        Ok(())
    }
}

fn look(array: &Array, seed: u64) -> Result<()> {
    let count = |shape: &[usize]| shape.iter().try_fold(1usize, |all, &n| all.checked_mul(n)).unwrap_or(usize::MAX);
    let _ = (array.fill(), array.shards(), array.lengths(1000));
    let everywhere: Vec<_> = array.shape.iter().map(|&length| Along::all(length)).collect();
    let Some(size) = array.form.size() else {
        if count(&array.shape) <= 4096 && count(array.chunks()) <= MOST {
            let places: Vec<_> = (0..array.len() as u64).collect();
            let values = array.any_length(&places, 1)?;
            let _ = array.write_any_length(&everywhere, &values, 1);
        }
        return Ok(());
    };
    for field in &*array.form.fields {
        let _ = array.field(&field.name);
    }
    if array.is_empty() || count(&array.shape) > MOST / size || count(array.chunks()) > MOST {
        return Ok(());
    }
    let mut all = vec![0; array.len() * size];
    array.read(&Span::whole(&array.shape), &mut all, 1)?;
    let mut random = seed;
    let mut next = |below: usize| {
        random = random.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (random >> 33) as usize % below
    };
    let of = |spans: &[Span]| {
        let mut places = vec![0];
        for (span, &len) in spans.iter().zip(&array.shape) {
            let along = (0..span.count).map(|i| span.start + i * span.step);
            places = places.iter().flat_map(|place| along.clone().map(move |i| place * len + i)).collect();
        }
        places.iter().flat_map(|&i| &all[i * size..][..size]).copied().collect::<Vec<u8>>()
    };
    for _ in 0..3 {
        let spans = array.shape.iter().map(|&len| {
            let (start, step) = (next(len), 1 + next(3));
            Span { start, count: 1 + next((len - start).div_ceil(step)), step }
        });
        let spans: Vec<_> = spans.collect();
        let mut part = vec![0; spans.iter().map(|span| span.count).product::<usize>() * size];
        array.read(&spans, &mut part, 1).expect("all of it could be read");
        assert!(part == of(&spans));
    }
    // Boxes of the same size at three places.
    let shape: Vec<_> = array.shape.iter().map(|&len| 1 + next(len)).collect();
    let starts = (0..3).map(|_| array.shape.iter().zip(&shape).map(|(len, side)| next(len - side + 1)).collect());
    let starts: Vec<Vec<usize>> = starts.collect();
    let mut boxes = vec![0; 3 * shape.iter().product::<usize>() * size];
    array.read_boxes(&starts, &shape, &mut boxes, 1).expect("all of it could be read");
    let wanted = starts.iter().flat_map(|start| {
        let axes = start.iter().zip(&shape);
        of(&axes.map(|(&start, &count)| Span { start, count, step: 1 }).collect::<Vec<_>>())
    });
    assert!(boxes == wanted.collect::<Vec<u8>>());
    // What nobody can write is an error.
    let _ = array.write(&everywhere, &all, 1);
    Ok(())
}

fuzz_target!(|bytes: &[u8]| {
    let seed = bytes.iter().fold(1u64, |all, byte| all.wrapping_mul(31).wrapping_add(u64::from(*byte)));
    let (mut files, mut rest) = (Vec::new(), bytes);
    while let Some((size, after)) = rest.split_first_chunk() {
        let (file, after) = after.split_at(after.len().min(usize::from(u16::from_le_bytes(*size))));
        files.push(file.to_vec());
        rest = after;
    }
    let chunks = files.split_off(files.len().min(3));
    if let Ok(Node::Array(array)) = Node::open_from(Arc::new(Files { about: files, chunks }), "memory") {
        let _ = look(&array, seed);
    }
});
