//! Completion boundary for file-backed encoders.
//!
//! A successful encoding establishes only that the buffer accepted the bytes.
//! Return success exactly when both encoding and draining the buffer succeed.
//! Borrowed stream encoders leave flushing to their caller. A flush neither
//! synchronizes the disk nor makes a set of file replacements atomic.
use crate::domain::core::error::{MeshError, MeshResult};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub(super) fn write(
    path: &Path,
    encode: impl FnOnce(&mut BufWriter<File>) -> MeshResult<()>,
) -> MeshResult<()> {
    let mut writer = BufWriter::new(File::create(path).map_err(MeshError::Io)?);
    encode(&mut writer)?;
    writer.flush().map_err(MeshError::Io)
}
