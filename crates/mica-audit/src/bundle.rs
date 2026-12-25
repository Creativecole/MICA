//! Little-endian binary archives as specified by Clang's offload bundler.
//! https://clang.llvm.org/docs/ClangOffloadBundler.html#bundled-binary-file-layout

use crate::ElfError;
use mica_isa::Target;

const SIGNATURE: &[u8; 24] = b"__CLANG_OFFLOAD_BUNDLE__";

/// A shrinking view of the directory. All positions in payload descriptors
/// are absolute, while directory fields are consumed sequentially.
struct Directory<'a>(&'a [u8]);

impl<'a> Directory<'a> {
    fn consume(&mut self, length: usize) -> Result<&'a [u8], ElfError> {
        let (field, remaining) = self
            .0
            .split_at_checked(length)
            .ok_or_else(|| ElfError("incomplete bundle directory".into()))?;
        self.0 = remaining;
        Ok(field)
    }

    fn word(&mut self) -> Result<usize, ElfError> {
        let field = self.consume(8)?;
        let value = u64::from_le_bytes(field.try_into().expect("fixed-size field"));
        usize::try_from(value)
            .map_err(|_| ElfError("bundle field exceeds host address space".into()))
    }
}

struct Entry<'a> {
    id: &'a [u8],
    start: usize,
    payload: &'a [u8],
}

impl Entry<'_> {
    fn matches(&self, arch: &[u8]) -> bool {
        // The processor precedes optional colon-delimited target features.
        let processor = self.id.split(|&b| b == b':').next().unwrap_or_default();
        processor == arch
            || processor.strip_suffix(arch).is_some_and(|prefix| {
                prefix.ends_with(b"--")
                    || (prefix.ends_with(b"-")
                        && prefix.iter().filter(|&&b| b == b'-').count() == 5)
            })
    }
}

struct Entries<'a> {
    image: &'a [u8],
    directory: Directory<'a>,
    remaining: usize,
}

impl<'a> Entries<'a> {
    fn parse(image: &'a [u8], fields: &'a [u8]) -> Result<Self, ElfError> {
        let mut directory = Directory(fields);
        let remaining = directory.word()?;
        // Even a zero-length ID needs three words. Never allocate from this count.
        if remaining > directory.0.len() / 24 {
            return Err(ElfError("impossible bundle entry count".into()));
        }
        Ok(Self {
            image,
            directory,
            remaining,
        })
    }

    fn record(&mut self) -> Result<Entry<'a>, ElfError> {
        let start = self.directory.word()?;
        let size = self.directory.word()?;
        let id_size = self.directory.word()?;
        let id = self.directory.consume(id_size)?;
        let payload = self
            .image
            .get(start..)
            .and_then(|tail| tail.get(..size))
            .ok_or_else(|| {
                ElfError(format!(
                    "invalid bundle payload at {start:#x} of size {size}"
                ))
            })?;
        Ok(Entry { id, start, payload })
    }
}

impl<'a> Iterator for Entries<'a> {
    type Item = Result<Entry<'a>, ElfError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.remaining = self.remaining.checked_sub(1)?;
        let entry = self.record();
        if entry.is_err() {
            self.remaining = 0;
        }
        Some(entry)
    }
}

/// Validate the entire directory before exposing even the first matching image.
pub(crate) fn select(image: &[u8], target: Target) -> Result<&[u8], ElfError> {
    select_bundle_slice(image, Some(target)).map(|(payload, _)| payload)
}

/// Validate an optional Clang offload bundle and return `(elf_slice, byte_offset)`.
/// When `target` is `None` for a bundle, accepts it only if exactly one supported target
/// (`gfx942` or `gfx950`) is present.
pub fn select_bundle_slice(
    image: &[u8],
    target: Option<Target>,
) -> Result<(&[u8], usize), ElfError> {
    if image.starts_with(b"CCOB") {
        return Err(ElfError(
            "CCOB compression requires external decompression".into(),
        ));
    }
    let Some(fields) = image.strip_prefix(SIGNATURE) else {
        return Ok((image, 0));
    };
    let mut entries = Entries::parse(image, fields)?;
    let mut first_data = image.len();
    let mut selected = None;
    let mut supported_matches: Vec<(&[u8], usize)> = Vec::new();
    for entry in entries.by_ref() {
        let entry = entry?;
        if !entry.payload.is_empty() {
            first_data = first_data.min(entry.start);
        }
        match target {
            Some(t) => {
                if selected.is_none() && entry.matches(t.name().as_bytes()) {
                    selected = Some((entry.payload, entry.start));
                }
            }
            None => {
                if entry.matches(Target::Gfx942.name().as_bytes())
                    || entry.matches(Target::Gfx950.name().as_bytes())
                {
                    supported_matches.push((entry.payload, entry.start));
                }
            }
        }
    }
    if first_data < image.len() - entries.directory.0.len() {
        return Err(ElfError("bundle payload overlaps its directory".into()));
    }
    if let Some(found) = selected {
        return Ok(found);
    }
    if target.is_none() {
        if supported_matches.len() == 1 {
            return Ok(supported_matches[0]);
        }
        if supported_matches.len() > 1 {
            return Err(ElfError(
                "multiple supported targets in bundle; specify --target".into(),
            ));
        }
    }
    // Bound the diagnostic even for untrusted inputs. Successful lookups
    // never allocate a list of bundle names.
    let mut error = match target {
        Some(t) => format!("no image for {} in bundle; first IDs:", t.name()),
        None => "no supported target image (gfx942/gfx950) in bundle; first IDs:".to_owned(),
    };
    for entry in Entries::parse(image, fields)?.take(8) {
        let id = entry?.id;
        error.push(' ');
        error.extend(id[..id.len().min(128)].escape_ascii().map(char::from));
    }
    Err(ElfError(error))
}

/// Return an owned copy of the first matching architecture, or the raw input.
pub fn unbundle_offload(image: &[u8], target: Target) -> Result<Vec<u8>, ElfError> {
    select(image, target).map(Vec::from)
}

type RewriteMember<'a> = (&'a [u8], usize, Option<Target>);

/// Rewriting touches every supported member. Even host payloads must be disjoint.
pub(crate) fn rewrite_members(image: &[u8]) -> Result<Vec<RewriteMember<'_>>, ElfError> {
    let Some(fields) = image.strip_prefix(SIGNATURE) else {
        select_bundle_slice(image, None)?;
        return Ok(vec![(image, 0, None)]);
    };
    let mut entries = Entries::parse(image, fields)?;
    let mut members = Vec::new();
    let mut ranges = Vec::new();
    for entry in entries.by_ref() {
        let entry = entry?;
        if !entry.payload.is_empty() {
            ranges.push((entry.start, entry.start + entry.payload.len()));
        }
        for arch in [Target::Gfx942, Target::Gfx950] {
            if entry.matches(arch.name().as_bytes()) {
                members.push((entry.payload, entry.start, Some(arch)));
            }
        }
    }
    ranges.sort_unstable();
    let mut end = image.len() - entries.directory.0.len();
    for (start, next) in ranges {
        if start < end {
            return Err(ElfError("overlapping bundle directory or payloads".into()));
        }
        end = next;
    }
    if members.is_empty() {
        return Err(ElfError("no supported bundle members".into()));
    }
    members.sort_by_key(|m| m.1);
    Ok(members)
}
