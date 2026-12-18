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
    if image.starts_with(b"CCOB") {
        return Err(ElfError(
            "CCOB compression requires external decompression".into(),
        ));
    }
    let Some(fields) = image.strip_prefix(SIGNATURE) else {
        return Ok(image);
    };
    let mut entries = Entries::parse(image, fields)?;
    let mut first_data = image.len();
    let mut selected = None;
    for entry in entries.by_ref() {
        let entry = entry?;
        if !entry.payload.is_empty() {
            first_data = first_data.min(entry.start);
        }
        if selected.is_none() && entry.matches(target.name().as_bytes()) {
            selected = Some(entry.payload);
        }
    }
    if first_data < image.len() - entries.directory.0.len() {
        return Err(ElfError("bundle payload overlaps its directory".into()));
    }
    if let Some(payload) = selected {
        return Ok(payload);
    }
    // Bound the diagnostic even for untrusted inputs. Successful lookups
    // never allocate a list of bundle names.
    let mut error = format!("no image for {} in bundle; first IDs:", target.name());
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
