//! Stores of Icechunk, which keep every version of their groups and arrays.
//!
//! A snapshot is one version. Its file has the descriptions of all groups and arrays, and says which manifests have the
//! chunks of each array. A manifest says for each chunk where its bytes are: in the manifest itself, in a file of the
//! store, or in a file that is somewhere else and may not even belong to Zarr. None of these files ever changes. Only the
//! names of the branches and tags lead to other snapshots after a while. Here, all of it is read as if somebody far away
//! had the files that a folder of Zarr would have.
//!
//! <https://icechunk.io/en/stable/spec/> describes the format.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use bolide_base::array::Shared;
use bolide_base::lock::{Lock, Once};
use bolide_base::{Error, Result, pool};
use bolide_far::{Answer, Part, Store, Wanted};
use zstd_safe::{DCtx, DDict, InBuffer, OutBuffer};

use crate::Node;
use crate::elsewhere::{About, Coming, Dates, Elsewhere, Home, Place, decoded};
use crate::error::{argument, damaged, unsupported};
use crate::far::Files;
use crate::flat::{Flex, Table};
use crate::zip::folders_in;

/// What each file begins with. The name of the program that wrote it and three numbers follow.
const MAGIC: &[u8] = "ICE🧊CHUNK".as_bytes();
const HEAD: usize = 39;
/// The versions of the format that this one reads.
const NEWEST: u8 = 2;
/// The largest file of these. FlatBuffers have no more than 2 GB, before somebody packs them.
const LONGEST: u64 = 1 << 31;
/// Real files are never packed to so small a part of their bytes. So who wants to fill the memory needs a large file.
const RATIO: usize = 2000;
/// The longest address of a chunk that Icechunk writes if it packs them.
const ADDRESS: usize = 1 << 16;
/// Manifests with so many bytes stay in memory, and at least those that the last question was about.
const KEPT: usize = 1 << 29;

type Id = [u8; 12];

/// Which version of a store somebody wants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum At {
    /// The last one of a branch.
    Branch(String),
    Tag(String),
    Snapshot(String),
}

impl Default for At {
    fn default() -> At {
        At::Branch("main".into())
    }
}

/// One version of a store of Icechunk.
pub struct Ice {
    home: Home,
    snapshot: String,
    /// The file of the snapshot, unpacked.
    about: Vec<u8>,
    /// Where the descriptions of groups and arrays are in it, by the paths that their files would have.
    nodes: BTreeMap<String, usize>,
    manifests: Lock<HashMap<Id, Known>>,
    /// The names that the store has for the beginnings of addresses.
    names: Vec<(String, String)>,
    /// Those who have files elsewhere, with the beginnings of the addresses.
    elsewhere: Vec<(String, Home)>,
}

/// A manifest, or one that is about to come, and when somebody has used it last.
struct Known {
    manifest: Arc<Once<Manifest>>,
    used: u64,
}

struct Manifest {
    bytes: Vec<u8>,
    /// What unpacks the addresses.
    dictionary: Option<DDict<'static>>,
}

/// Where the bytes of a chunk are.
enum Found {
    Here(Vec<u8>),
    /// The number of the home, and the path of the file there.
    There {
        home: usize,
        path: String,
        start: u64,
        size: u64,
        then: About,
    },
}

/// What a file in a store of Zarr would be.
enum Sought {
    Nothing,
    Text(Vec<u8>),
    /// The array, the manifest and the numbers of a chunk.
    Chunk([u8; 8], Id, Vec<u32>),
}

impl Ice {
    /// Whether there is such a store in a folder.
    pub(crate) fn is_at(path: &Path) -> bool {
        let mut head = [0; MAGIC.len()];
        let read = std::fs::File::open(path.join("repo")).and_then(|mut file| file.read_exact(&mut head));
        read.is_ok() && head == MAGIC || path.join("refs/branch.main/ref.json").is_file()
    }

    /// Open a version of a store in a folder. `elsewhere` says who has chunks that are not in the store itself. Nobody
    /// follows any other address, because anybody could have written that.
    pub fn open(path: &Path, at: &At, elsewhere: Vec<Elsewhere>) -> Result<Ice> {
        Ice::new(Home::new(Place::Path(path.to_owned()), Dates::Unknown), at, elsewhere)
            .map_err(|error| error.at(path.display()))
    }

    /// The same for one that is not on a disk of this machine.
    pub fn open_from(store: Arc<dyn Store>, at: &At, elsewhere: Vec<Elsewhere>) -> Result<Ice> {
        Ice::new(Home::new(Place::Store(store), Dates::Unknown), at, elsewhere)
    }

    fn new(home: Home, at: &At, elsewhere: Vec<Elsewhere>) -> Result<Ice> {
        let (first, others) = home.look_for(at)?;
        let mut names = Vec::new();
        let snapshot = match (first, at) {
            (Some(repo), at) => {
                let repo = unpack(&repo, 6).map_err(|error| error.at("repo"))?;
                let repo = Table::root(&repo)?;
                names = names_of(&repo)?;
                find_in(&repo, at)?
            }
            (None, At::Snapshot(id)) => id.clone(),
            (None, At::Branch(name) | At::Tag(name)) => match others {
                Some(text) => {
                    let about: serde_json::Value =
                        serde_json::from_slice(&text).map_err(|error| damaged!("{name}: {error}"))?;
                    let id = about.get("snapshot").and_then(|id| id.as_str());
                    id.ok_or_else(|| damaged!("{name}: there is no snapshot in it"))?.to_owned()
                }
                None => return Err(Error::Missing(format!("there is no store of Icechunk with {at}"))),
            },
        };
        // It is a part of a path from here on.
        if parse_id(&snapshot).is_none() {
            return Err(argument!("{snapshot:?} is not the name of a snapshot"));
        }
        let path = format!("snapshots/{snapshot}");
        let missing = || Error::Missing(format!("there is no store of Icechunk with the snapshot {snapshot}"));
        let bytes = home.read(&path)?.ok_or_else(missing)?;
        let about = unpack(&bytes, 1).map_err(|error| error.at(&path))?;
        let nodes = nodes_in(&about).map_err(|error| error.at(&path))?;
        let home_of = |Elsewhere { prefix, place, dates }: Elsewhere| {
            (prefix.trim_end_matches('/').to_owned(), Home::new(place, dates))
        };
        let elsewhere = elsewhere.into_iter().map(home_of).collect();
        Ok(Ice { home, snapshot, about, nodes, manifests: Lock::default(), names, elsewhere })
    }

    /// The group or the array at the root of this version. `name` is what to call the store.
    pub fn node(self, name: impl Into<PathBuf>) -> Result<Node> {
        Node::of_files(&self.files(name)?)
    }

    pub(crate) fn files(self, name: impl Into<PathBuf>) -> Result<Arc<Files>> {
        let snapshot = self.snapshot.clone();
        Files::of_version(Arc::new(self), name, snapshot)
    }

    /// The name of this version, which always leads to the same one.
    pub fn snapshot(&self) -> &str {
        &self.snapshot
    }

    /// What a path in a store of Zarr means here.
    fn seek(&self, path: &str) -> Result<Sought> {
        if let Some(&node) = self.nodes.get(path) {
            let text = Table::at(&self.about, node)?.bytes(2)?;
            return Ok(text.map_or(Sought::Nothing, |text| Sought::Text(text.to_vec())));
        }
        // The numbers of a chunk stand behind the name of its array and a `c`.
        let (mut rest, mut place) = (path, Vec::new());
        while let Some((before, number)) = rest.rsplit_once('/')
            && let Ok(number) = number.parse()
        {
            place.insert(0, number);
            rest = before;
        }
        let array = if rest == "c" { Some("") } else { rest.strip_suffix("c") };
        let Some(&node) = array.and_then(|array| self.nodes.get(&format!("{array}zarr.json"))) else {
            return Ok(Sought::Nothing);
        };
        let node = Table::at(&self.about, node)?;
        let (Some(id), Some(1), Some(array)) = (node.fixed(0)?, node.u8(3)?, node.table(4)?) else {
            return Ok(Sought::Nothing);
        };
        for manifest in array.tables(2)?.iter() {
            let manifest = manifest?;
            let extents = manifest.entries::<8>(1)?.iter().map(|extent| {
                let [from, to] = [0, 4].map(|at| u32::from_le_bytes([0, 1, 2, 3].map(|i| extent[at + i])));
                from..to
            });
            if extents.zip(&place).all(|(extent, number)| extent.contains(number)) {
                let manifest = manifest.fixed(0)?.ok_or_else(|| damaged!("{path}: its manifest has no name"))?;
                return Ok(Sought::Chunk(id, manifest, place));
            }
        }
        Ok(Sought::Nothing)
    }

    /// Get the manifests that nobody has got yet, all at the same time.
    fn manifests(&self, ids: HashSet<Id>) -> Result<HashMap<Id, Arc<Once<Manifest>>>> {
        let found: HashMap<_, _> = {
            let mut known = self.manifests.lock();
            let now = known.values().map(|known| known.used).max().unwrap_or(0) + 1;
            let get = |id| {
                let one = known.entry(id).or_insert_with(|| Known { manifest: Arc::new(Once::new()), used: 0 });
                one.used = now;
                (id, one.manifest.clone())
            };
            ids.into_iter().map(get).collect()
        };
        let missing: Vec<_> = found.iter().filter(|(_, manifest)| manifest.get().is_none()).collect();
        if missing.is_empty() {
            return Ok(found);
        }
        let path = |id: &Id| format!("manifests/{}", name_of(id));
        let wanted: Vec<_> = missing.iter().map(|(id, _)| file(path(id))).collect();
        let coming: Vec<_> = missing.into_iter().zip(self.home.far.ask(&wanted)?).collect();
        pool::run_each(coming, pool::available(), |((id, manifest), asked)| {
            let get = || {
                let missing = || damaged!("this file is gone, although the snapshot {} needs it", self.snapshot);
                Manifest::new(asked.wait()?.ok_or_else(missing)?.get())
            };
            manifest.get_or_try_init(get).map(drop).map_err(|error| error.at(path(id)))
        })?;
        // The oldest go if there is no room for all.
        let mut known = self.manifests.lock();
        let mut all: Vec<_> = known.iter().map(|(id, one)| (one.used, *id, one.memory())).collect();
        all.sort_unstable();
        let mut bytes: usize = all.iter().map(|(.., bytes)| bytes).sum();
        for (_, id, size) in all.into_iter().filter(|(_, id, _)| !found.contains_key(id)) {
            if bytes <= KEPT {
                break;
            }
            known.remove(&id);
            bytes -= size;
        }
        Ok(found)
    }

    /// Where the bytes of a chunk are, if somebody wrote it.
    fn find(&self, manifest: &Manifest, array: [u8; 8], place: &[u32]) -> Result<Option<Found>> {
        let arrays = Table::root(&manifest.bytes)?.tables(1)?;
        let Some(array) = arrays.find(|other| Ok(other.fixed(0)?.unwrap_or_default().cmp(&array)))? else {
            return Ok(None);
        };
        let order = |chunk: &Table| {
            let numbers = chunk.entries(0)?.iter().map(|number| u32::from_le_bytes(*number));
            Ok(numbers.cmp(place.iter().copied()))
        };
        let Some(chunk) = array.tables(1)?.find(order)? else { return Ok(None) };
        let (start, size) = (chunk.u64(2)?, chunk.u64(3)?);
        if let Some(id) = chunk.fixed(4)? {
            let path = format!("chunks/{}", name_of(&id));
            return Ok(Some(Found::There { home: 0, path, start, size, then: About::default() }));
        }
        let address = match (chunk.bytes(8)?, &manifest.dictionary) {
            (Some(packed), Some(dictionary)) => {
                let mut room = vec![0; ADDRESS];
                let size = DCtx::create().decompress_using_ddict(&mut room[..], packed, dictionary).map_err(wrong)?;
                room.truncate(size);
                String::from_utf8(room).map_err(|_| damaged!("the address of a chunk is no text"))?
            }
            (Some(_), None) => return Err(damaged!("an address is packed with a dictionary that is not there")),
            (None, _) => match (chunk.text(5)?, chunk.bytes(1)?) {
                (Some(address), _) => address.to_owned(),
                (None, Some(bytes)) => return Ok(Some(Found::Here(bytes.to_vec()))),
                (None, None) => return Err(damaged!("nothing says where a chunk is")),
            },
        };
        let (home, path) = self.follow(&address)?;
        let modified = Some(chunk.u32(7)?).filter(|&seconds| seconds > 0).map(f64::from);
        let then = About { etag: chunk.text(6)?.map(str::to_owned), modified };
        Ok(Some(Found::There { home, path, start, size, then }))
    }

    /// Who has the file with an address, and its path there.
    fn follow(&self, address: &str) -> Result<(usize, String)> {
        // An address can also begin with a name that the store has for the rest of the beginning.
        let named = address.strip_prefix("vcc://").and_then(|rest| rest.split_once('/'));
        let named = named.and_then(|(name, rest)| {
            let (_, prefix) = self.names.iter().find(|(other, _)| other == name)?;
            Some(format!("{prefix}{rest}"))
        });
        let inside = |address: &str, prefix: &str| {
            let rest = address.strip_prefix(prefix)?;
            if rest.is_empty() { Some(String::new()) } else { rest.strip_prefix('/').map(str::to_owned) }
        };
        let full = named.as_deref().unwrap_or(address);
        let homes = self.elsewhere.iter().enumerate().filter_map(|(i, (prefix, home))| {
            let rest = inside(full, prefix).or_else(|| inside(address, prefix))?;
            Some((prefix.len(), i, home, rest))
        });
        // The one that says most about the address.
        let Some((_, i, home, rest)) = homes.max_by_key(|(size, i, ..)| (*size, *i)) else {
            let text =
                format!("a chunk is in {full}, outside of the store. `elsewhere` says from where such chunks may come");
            return Err(Error::Forbidden(text));
        };
        let is_web = full.starts_with("http://") || full.starts_with("https://");
        let path = if is_web && home.folder.is_none() { rest } else { decoded(&rest)? };
        // An address could lead out of the folder.
        let is_inside = || Path::new(&path).components().all(|part| matches!(part, Component::Normal(_)));
        if home.folder.is_some() && !is_inside() {
            return Err(damaged!("a chunk is in {full}, which leads out of its folder"));
        }
        Ok((i + 1, path))
    }
}

impl Store for Ice {
    fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>> {
        let sought: Vec<_> = wanted.iter().map(|wanted| self.seek(&wanted.path)).collect::<Result<_>>()?;
        let ids =
            sought.iter().filter_map(|sought| if let Sought::Chunk(_, id, _) = sought { Some(*id) } else { None });
        let manifests = self.manifests(ids.collect())?;
        let found = sought.into_iter().map(|sought| match sought {
            Sought::Nothing => Ok(None),
            Sought::Text(text) => Ok(Some(Found::Here(text))),
            Sought::Chunk(array, id, place) => {
                let manifest = manifests.get(&id).and_then(|manifest| manifest.get());
                manifest.map_or(Ok(None), |manifest| self.find(manifest, array, &place))
            }
        });
        let answers = wanted.iter().zip(found).map(|(wanted, found)| {
            let answer =
                found.and_then(|found| found.map_or(Ok(Answered::Known(None)), |found| found.part(wanted.part)));
            Named(wanted.path.clone(), answer)
        });
        let mut answers: Vec<_> = answers.collect();
        // Each home gets all questions to it at once.
        for (number, home) in [&self.home].into_iter().chain(self.elsewhere.iter().map(|(_, home)| home)).enumerate() {
            home.ask(answers.iter_mut().filter_map(|answer| match &mut answer.1 {
                Ok(Answered::Coming(home, coming)) if *home == number => Some(coming),
                _ => None,
            }))?;
        }
        Ok(answers.into_iter().map(|answer| Box::new(answer) as Box<dyn Answer>).collect())
    }

    fn size(&self) -> Result<u64> {
        Err(unsupported!("this is a folder, and not a file"))
    }

    fn folders(&self, path: &str) -> Result<Vec<String>> {
        Ok(folders_in(&self.nodes, path))
    }

    fn put(&self, _files: Vec<(String, Vec<u8>)>) -> Result<Vec<Box<dyn Answer>>> {
        Err(read_only())
    }

    fn delete(&self, _paths: &[String]) -> Result<()> {
        Err(read_only())
    }
}

/// The answer for a path in the store.
struct Named(String, Result<Answered>);

enum Answered {
    Known(Option<Vec<u8>>),
    /// The number of the home that has it, and what comes from there.
    Coming(usize, Coming),
}

impl Found {
    fn part(self, part: Part) -> Result<Answered> {
        let size = match &self {
            Found::Here(bytes) => bytes.len() as u64,
            Found::There { size, .. } => *size,
        };
        let (from, to) = match part {
            Part::Whole(most) if size > most => {
                return Err(damaged!("this file has {size} bytes, which are too many"));
            }
            Part::Whole(_) => (0, size),
            Part::Last(count) => (size.saturating_sub(count), size),
            Part::Between(start, end) => (start.min(size), end.min(size).max(start.min(size))),
        };
        Ok(match self {
            Found::Here(bytes) => Answered::Known(Some(bytes[from as usize..to as usize].to_vec())),
            Found::There { home, path, start, then, .. } => {
                let end = start.checked_add(to).ok_or_else(|| damaged!("its place is too large"))?;
                Answered::Coming(home, Coming::new(path, start + from..end, then))
            }
        })
    }
}

impl Answer for Named {
    fn wait(self: Box<Self>) -> Result<Option<Shared>> {
        let get = |answer| match answer {
            Answered::Known(bytes) => Ok(bytes.map(|bytes| Arc::new(bytes) as Shared)),
            Answered::Coming(_, coming) => coming.wait().map(Some),
        };
        self.1.and_then(get).map_err(|error| error.at(&self.0))
    }
}

impl Home {
    fn read(&self, path: &str) -> Result<Option<Vec<u8>>> {
        let asked = self.far.ask(&[file(path.to_owned())])?.pop();
        let piece = asked.map(|asked| asked.wait()).transpose().map_err(|error| error.at(path))?;
        Ok(piece.flatten().map(|piece| piece.get().to_vec()))
    }

    /// The file that says everything about the versions of a store, and the one that does so for this branch or tag if
    /// the format is an older one.
    #[allow(clippy::type_complexity)]
    fn look_for(&self, at: &At) -> Result<(Option<Vec<u8>>, Option<Vec<u8>>)> {
        let mut wanted = vec![file("repo".into())];
        // Older ones have no names with several parts, and a path must not lead out of the store.
        let old = match at {
            At::Branch(name) => Some(format!("branch.{name}")),
            At::Tag(name) => Some(format!("tag.{name}")),
            At::Snapshot(_) => None,
        };
        if let Some(name) = old.filter(|name| !name.contains(['/', '\\'])) {
            wanted.extend(["", ".deleted"].map(|end| file(format!("refs/{name}/ref.json{end}"))));
        }
        let found = self.far.ask(&wanted)?.into_iter().map(|asked| Ok(asked.wait()?.map(|piece| piece.get().to_vec())));
        let mut found: Vec<Result<Option<Vec<u8>>>> = found.collect();
        let mut take = |i| found.get_mut(i).map_or(Ok(None), |found| std::mem::replace(found, Ok(None)));
        let (repo, old, deleted) = (take(0), take(1), take(2));
        // Some servers do not say that a file is not there, but that nobody may read it.
        if let Ok(Some(repo)) = &repo
            && repo.starts_with(MAGIC)
        {
            return Ok((Some(repo.clone()), None));
        }
        match old {
            Ok(Some(old)) => Ok((None, (!matches!(deleted, Ok(Some(_)))).then_some(old))),
            other => repo.and(other).map(|_| (None, None)),
        }
    }
}

impl Known {
    fn memory(&self) -> usize {
        self.manifest.get().map_or(0, |manifest| manifest.bytes.len())
    }
}

impl Manifest {
    fn new(file: &[u8]) -> Result<Manifest> {
        let bytes = unpack(file, 2)?;
        let root = Table::root(&bytes)?;
        let dictionary = match (root.bytes(2)?, root.u8(3)?.unwrap_or(1)) {
            (None, _) => None,
            (Some(bytes), 1) => {
                Some(DDict::try_create(bytes).ok_or_else(|| damaged!("its dictionary cannot be used"))?)
            }
            (_, other) => return Err(unsupported!("its addresses are packed in a way with the number {other}")),
        };
        Ok(Manifest { bytes, dictionary })
    }
}

impl std::fmt::Display for At {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            At::Branch(name) => write!(f, "a branch {name:?}"),
            At::Tag(name) => write!(f, "a tag {name:?}"),
            At::Snapshot(id) => write!(f, "a snapshot {id:?}"),
        }
    }
}

/// The snapshot that somebody wants, from the file that lists all of them.
fn find_in(repo: &Table, at: &At) -> Result<String> {
    let (list, what, wanted) = match at {
        At::Snapshot(id) => return Ok(id.clone()),
        At::Branch(name) => (2, "branches", name),
        At::Tag(name) => (1, "tags", name),
    };
    let mut names = Vec::new();
    for one in repo.tables(list)?.iter() {
        let one = one?;
        let name = one.text(0)?.unwrap_or_default();
        if name == wanted {
            let snapshot = repo.tables(4)?.get(one.u32(1)? as usize)?;
            let id = snapshot.map(|snapshot| snapshot.fixed(0)).transpose()?.flatten();
            return Ok(name_of(&id.ok_or_else(|| damaged!("{at} leads to a snapshot that is not there"))?));
        }
        names.push(name);
    }
    names.truncate(20);
    let names = if names.is_empty() { "none".into() } else { names.join(", ") };
    Err(argument!("the store does not have {at}. Of its {what}, these are the first: {names}"))
}

/// What the store calls the beginnings of the addresses of chunks that are somewhere else.
fn names_of(repo: &Table) -> Result<Vec<(String, String)>> {
    let Some(config) = repo.bytes(9)? else { return Ok(Vec::new()) };
    let Some(places) = Flex::root(config)?.get("virtual_chunk_containers")? else { return Ok(Vec::new()) };
    let mut names = Vec::new();
    for (_, place) in places.values()? {
        let get = |name| place.get(name)?.map_or(Ok(None), |value| value.text());
        if let (Some(name), Some(prefix)) = (get("name")?, get("url_prefix")?) {
            names.push((name.to_owned(), prefix.to_owned()));
        }
    }
    Ok(names)
}

/// Where the groups and arrays are in a snapshot, by the paths that the files with their descriptions would have.
fn nodes_in(snapshot: &[u8]) -> Result<BTreeMap<String, usize>> {
    let (mut nodes, mut bytes) = (BTreeMap::new(), 0);
    for node in Table::root(snapshot)?.tables(2)?.iter() {
        let node = node?;
        let path = node.text(1)?.ok_or_else(|| damaged!("something has no name"))?.trim_matches('/');
        bytes += path.len();
        // Many entries could lead to the same name, which would take more and more memory.
        if bytes > snapshot.len() {
            return Err(damaged!("the names have more bytes than the file"));
        }
        nodes.insert(if path.is_empty() { "zarr.json".into() } else { format!("{path}/zarr.json") }, node.place());
    }
    Ok(nodes)
}

/// The tables in a file, without its head.
fn unpack(file: &[u8], kind: u8) -> Result<Vec<u8>> {
    let is_ours = |(head, _): &(&[u8], &[u8])| head.starts_with(MAGIC);
    let (head, rest) =
        file.split_at_checked(HEAD).filter(is_ours).ok_or_else(|| damaged!("Icechunk has not written this"))?;
    let [version, other, packing] = [36, 37, 38].map(|at| head[at]);
    if version == 0 || version > NEWEST {
        return Err(unsupported!("the version of its format is {version}, and this version reads 1 to {NEWEST}"));
    }
    if other != kind {
        return Err(damaged!("this is another kind of file"));
    }
    match packing {
        0 => Ok(rest.to_vec()),
        1 => unzstd(rest),
        _ => Err(unsupported!("it is packed in a way with the number {packing}")),
    }
}

/// Unpack a file that may not say how long it was.
fn unzstd(packed: &[u8]) -> Result<Vec<u8>> {
    let most = packed.len().saturating_mul(RATIO).saturating_add(1 << 16).min(LONGEST as usize);
    let known = zstd_safe::get_frame_content_size(packed).ok().flatten();
    // One byte more, so that the end comes before the room is full.
    let first = known.map_or(packed.len().saturating_mul(8), |size| usize::try_from(size).unwrap_or(most));
    let (mut desk, mut input) = (DCtx::create(), InBuffer::around(packed));
    let (mut bytes, mut count, mut room) = (Vec::new(), 0, first.saturating_add(1));
    loop {
        room = room.min(most);
        if count == room {
            return Err(damaged!("it has more than {most} bytes, which are too many"));
        }
        let no_room = |_| Error::Memory(format!("there is no room for {room} bytes"));
        bytes.try_reserve_exact(room - bytes.len()).map_err(no_room)?;
        bytes.resize(room, 0);
        let mut output = OutBuffer::around_pos(&mut bytes[..], count);
        let left = desk.decompress_stream(&mut output, &mut input).map_err(wrong)?;
        count = output.pos();
        if left == 0 {
            bytes.truncate(count);
            return Ok(bytes);
        }
        if count < room {
            return Err(damaged!("it is cut off"));
        }
        room = room.saturating_mul(2);
    }
}

pub fn read_only() -> Error {
    unsupported!("nobody can change a store of Icechunk with this version, which only reads them")
}

fn wrong(code: usize) -> Error {
    damaged!("zstd says {}", zstd_safe::get_error_name(code))
}

/// All of a file with tables.
fn file(path: String) -> Wanted {
    Wanted { path, part: Part::Whole(LONGEST) }
}

/// The digits and letters that stand for 5 bits each. Those that look like others are not there.
const LETTERS: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";

/// The name of a file, from its number.
fn name_of(id: &Id) -> String {
    let bit = |i: usize| id.get(i / 8).map_or(0, |byte| byte >> (7 - i % 8) & 1);
    let letter = |i: usize| LETTERS[(0..5).fold(0, |bits, j| bits << 1 | usize::from(bit(5 * i + j)))] as char;
    (0..20).map(letter).collect()
}

/// The number of a file, if this is the name of one.
fn parse_id(name: &str) -> Option<Id> {
    let mut id = [0; 12];
    for (i, letter) in name.bytes().enumerate() {
        let bits = LETTERS.iter().position(|other| *other == letter)?;
        for bit in (0..5).filter(|bit| bits >> (4 - bit) & 1 > 0).map(|bit| 5 * i + bit) {
            *id.get_mut(bit / 8)? |= 128 >> (bit % 8);
        }
    }
    (name.len() == 20).then_some(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_numbers() {
        // What Icechunk calls the first snapshot of each store.
        let first = "1CECHNKREP0F1RSTCMT0";
        assert_eq!(parse_id(first).map(|id| name_of(&id)).as_deref(), Some(first));
        assert_eq!(name_of(&[255; 12]), "ZZZZZZZZZZZZZZZZZZZG");
        for wrong in
            ["", "../../../../../secret", "1CECHNKREP0F1RSTCMT", "1CECHNKREP0F1RSTCMTI", "1cechnkrep0f1rstcmt0"]
        {
            assert_eq!(parse_id(wrong), None, "{wrong}");
        }
    }
}
