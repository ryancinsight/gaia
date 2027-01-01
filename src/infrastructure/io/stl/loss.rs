//! Opt-in accounting for STL conversions. Counts describe discarded metadata
//! and topology changes, not rounding, source comments, units or solid names.
//! Raw facet I/O remains available for callers requiring unchanged normals.

use super::{append_records, facet, read_ascii_stl, write_stl_ascii, write_stl_binary, StlFormat};
use crate::domain::core::error::{MeshError, MeshResult};
use crate::domain::core::index::RegionId;
use crate::domain::core::scalar::Scalar;
use crate::IndexedMesh;
use std::io::{BufReader, Read, Seek, Write};

/// How to handle counted changes to the data model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Return the counts alongside the successful conversion.
    Report,
    /// Reject any counted change before writing or returning the mesh.
    Strict,
}

/// Counts by category. A regenerated normal is counted even when it coincides
/// with the stored direction, or an abbreviated ASCII facet supplied none.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Report {
    /// Volumetric cells omitted on export.
    pub cells: usize,
    /// Individual per-face scalar entries omitted across all channels.
    pub attribute_values: usize,
    /// Face-to-boundary assignments omitted on export.
    pub boundary_labels: usize,
    /// Faces whose assigned region is not the default region zero.
    pub regions: usize,
    /// Nonzero attribute words discarded during binary import.
    pub attribute_words: usize,
    /// Facets whose normal is derived from geometry on import.
    pub regenerated_normals: usize,
    /// Input corner occurrences merged into existing vertices.
    pub welded_corners: u64,
}

impl Report {
    fn check(self, policy: Policy) -> MeshResult<Self> {
        if policy == Policy::Strict && self != Self::default() {
            return Err(MeshError::Other(format!(
                "strict STL conversion refused: {self:?}"
            )));
        }
        Ok(self)
    }
}

/// Inspect omitted mesh metadata without opening or truncating an output.
#[must_use]
pub fn export_report<T: Scalar>(mesh: &IndexedMesh<T>) -> Report {
    Report {
        cells: mesh.cell_count(),
        boundary_labels: mesh.boundary_labels.len(),
        attribute_values: mesh
            .attributes
            .channel_names()
            .filter_map(|name| mesh.attributes.iter_channel(name))
            .map(Iterator::count)
            .sum(),
        regions: mesh
            .faces
            .iter()
            .filter(|f| f.region != RegionId::new(0))
            .count(),
        ..Report::default()
    }
}

/// Write a borrowed stream with loss accounting. The name is used only for ASCII.
/// The caller retains flush responsibility.
///
/// # Errors
/// Strict refusal emits no bytes. Encoding and I/O errors may leave a prefix.
pub fn write<T: Scalar>(
    writer: &mut impl Write,
    mesh: &IndexedMesh<T>,
    format: StlFormat,
    name: &str,
    policy: Policy,
) -> MeshResult<Report> {
    let report = export_report(mesh).check(policy)?;
    match format {
        StlFormat::Ascii => write_stl_ascii(writer, name, mesh)?,
        StlFormat::Binary => write_stl_binary(writer, mesh)?,
    }
    Ok(report)
}

/// Stream a whole file into one welded mesh. Strict mode refuses any nonempty
/// triangle soup because the indexed adapter necessarily regenerates normals.
///
/// # Errors
/// Returns read, validation or strict-policy failures without exposing a partial mesh.
pub fn read(mut input: impl Read + Seek, policy: Policy) -> MeshResult<(IndexedMesh, Report)> {
    let mut mesh = IndexedMesh::new();
    let mut report = Report::default();
    let region = RegionId::new(0);
    if let Some(count) = facet::probe(&mut input, false)? {
        report.attribute_words = append_records(
            &mut BufReader::new(input),
            count,
            &mut mesh.vertices,
            &mut mesh.faces,
            region,
        )?;
    } else {
        read_ascii_stl(input, &mut mesh.vertices, &mut mesh.faces, region)?;
    }
    report.regenerated_normals = mesh.face_count();
    report.welded_corners = mesh.face_count() as u64 * 3 - mesh.vertex_count() as u64;
    Ok((mesh, report.check(policy)?))
}
