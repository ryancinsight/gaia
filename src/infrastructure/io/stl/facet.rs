//! Streaming STL records, independent of mesh identity, welding and normal generation.
//!
//! Borrowed streams are never flushed. A sink can fail after accepting a prefix.
//! Coordinates must be finite. Normals are payload, including IEEE special values.
//! Binary attributes are opaque words, never lengths or inferred colours.

use crate::domain::core::error::{MeshError, MeshResult};
use crate::domain::core::scalar::{Point3r, Scalar};
use crate::infrastructure::io::parse;
use std::io::{BufRead, Read, Seek, SeekFrom, Write};
use std::str::FromStr;

/// A single triangle in file order. No implicit welding or normalization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Facet<T> {
    /// The stored direction, or zero in geometry-only ASCII mode.
    pub normal: [T; 3],
    /// Three independent corners, even for coincident positions.
    pub vertices: [[T; 3]; 3],
    /// Raw little-endian word, zero for ASCII.
    pub attribute: u16,
}

/// ASCII dialect required by the destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ascii {
    /// Gaia reconstructs normals and accepts abbreviated facets without loop markers.
    Geometry,
    /// Retain three normal components and require one complete outer loop.
    Stored,
}

/// Returns the declared count if the length matches the header exactly.
#[must_use]
pub fn binary_count(prefix: &[u8], len: u64) -> Option<u32> {
    let count = u32::from_le_bytes(prefix.get(80..84)?.try_into().ok()?);
    (len == binary_len(count)).then_some(count)
}

fn binary_len(count: u32) -> u64 {
    84 + u64::from(count) * 50
}

/// Inspect one whole seekable file. On binary success the cursor is at record
/// zero. On ASCII fallback it is at byte zero. A binary header may start with
/// `solid`. Optional padding is shorter than a record and contains only zeros
/// or ASCII whitespace. An entire undeclared record is a count mismatch.
///
/// # Errors
/// Returns seek or read failures. Mismatched sizes fall back to ASCII validation.
pub fn probe<R: Read + Seek>(input: &mut R, allow_padding: bool) -> MeshResult<Option<u32>> {
    let len = input.seek(SeekFrom::End(0))?;
    input.rewind()?;
    if len >= 84 {
        let count = read_header(input)?;
        let expected = binary_len(count);
        if expected == len {
            return Ok(Some(count));
        }
        if allow_padding && let Some(extra @ 1..=49) = len.checked_sub(expected) {
            let mut tail = [0; 49];
            let tail = &mut tail[..usize::try_from(extra).unwrap_or(49)];
            input.seek(SeekFrom::Start(expected))?;
            input.read_exact(tail)?;
            if tail.iter().all(|b| *b == 0 || b.is_ascii_whitespace()) {
                input.seek(SeekFrom::Start(84))?;
                return Ok(Some(count));
            }
        }
        input.rewind()?;
    }
    Ok(None)
}

/// Consume the 80-byte header and little-endian count of a known binary stream.
///
/// # Errors
/// Returns I/O errors, including short headers.
pub fn read_header(input: &mut impl Read) -> MeshResult<u32> {
    let mut header = [0; 84];
    input.read_exact(&mut header)?;
    Ok(u32::from_le_bytes([
        header[80], header[81], header[82], header[83],
    ]))
}

#[inline]
fn finite<T: Scalar>([x, y, z]: [T; 3], ordinal: usize) -> MeshResult<()> {
    if x.is_finite() & y.is_finite() & z.is_finite() {
        return Ok(());
    }
    parse::finite_point(Point3r::new(x.to_f64(), y.to_f64(), z.to_f64()), ordinal).map(|_| ())
}

// Keep error construction off the record path. Report the first bad corner.
#[inline]
fn check_vertices(vertices: &[[f32; 3]; 3], index: usize) -> MeshResult<()> {
    if !vertices
        .as_flattened()
        .iter()
        .fold(true, |ok, x| ok & x.is_finite())
    {
        return bad_record(vertices, index);
    }
    Ok(())
}

#[cold]
fn bad_record(vertices: &[[f32; 3]; 3], index: usize) -> MeshResult<()> {
    for (corner, &p) in vertices.iter().enumerate() {
        finite(p, index.saturating_mul(3).saturating_add(corner))?;
    }
    Ok(())
}

/// Stream exactly `count` records after a binary header. No count-based allocation.
///
/// # Errors
/// Stops on I/O failure, nonfinite coordinates or the first sink error.
pub fn read_records<E: From<MeshError>>(
    input: &mut impl Read,
    count: u32,
    mut accept: impl FnMut(Facet<f32>) -> Result<(), E>,
) -> Result<(), E> {
    let mut bytes = [0; 50];
    for index in 0..count {
        input.read_exact(&mut bytes).map_err(MeshError::Io)?;
        accept(decode(&bytes, index as usize)?)?;
    }
    Ok(())
}

#[inline]
fn decode(bytes: &[u8; 50], index: usize) -> MeshResult<Facet<f32>> {
    let vectors = bytes.as_chunks::<12>().0;
    let vector = |v: &[u8; 12]| {
        let chunks = v.as_chunks::<4>().0;
        std::array::from_fn(|i| f32::from_le_bytes(chunks[i]))
    };
    let normal = vector(&vectors[0]);
    let vertices = std::array::from_fn(|i| vector(&vectors[i + 1]));
    check_vertices(&vertices, index)?;
    Ok(Facet {
        normal,
        vertices,
        attribute: u16::from_le_bytes([bytes[48], bytes[49]]),
    })
}

/// Stream the declared binary records directly from a buffered input. Only
/// records split across refills need a scratch copy. On a failed callback the
/// cursor is just past that record, as for [`read_records`].
///
/// # Errors
/// Stops on short input, a nonfinite vertex or the first sink error.
pub fn read_buffered_records<E: From<MeshError>>(
    input: &mut impl BufRead,
    count: u32,
    mut accept: impl FnMut(Facet<f32>) -> Result<(), E>,
) -> Result<(), E> {
    let mut index = 0usize;
    while index < count as usize {
        let chunk = match input.fill_buf() {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(MeshError::Io(e).into()),
        };
        let records = chunk.as_chunks::<50>().0;
        let take = records.len().min(count as usize - index);
        if take == 0 {
            let mut split = [0; 50];
            input.read_exact(&mut split).map_err(MeshError::Io)?;
            accept(decode(&split, index)?)?;
            index += 1;
            continue;
        }
        for (i, bytes) in records[..take].iter().enumerate() {
            let result = decode(bytes, index + i)
                .map_err(E::from)
                .and_then(&mut accept);
            if let Err(error) = result {
                input.consume((i + 1) * 50);
                return Err(error);
            }
        }
        input.consume(take * 50);
        index += take;
    }
    Ok(())
}

#[inline]
fn triple<T: FromStr>(
    fields: std::str::SplitWhitespace<'_>,
    index: usize,
    kind: &str,
) -> MeshResult<[T; 3]> {
    let ([x, y, z], n) = parse::leading_three(fields);
    if n != 3 {
        return Err(MeshError::Other(format!(
            "ASCII STL facet {index} has a {kind} with {n} coordinates; 3 are required"
        )));
    }
    let number = |s: &str| {
        s.parse().map_err(|_| {
            MeshError::Other(format!("ASCII STL facet {index}: invalid number in {kind}"))
        })
    };
    Ok([number(x)?, number(y)?, number(z)?])
}

#[derive(PartialEq)]
enum Loop {
    Before,
    Open,
    Closed,
}

/// Parse directly at the destination precision. Supports multiple solids, split
/// closing keywords and extension lines. Each physical line is capped at 1 MiB
/// including its terminator. No geometry is emitted before its endfacet.
///
/// # Errors
/// Fails on incomplete solids, invalid records, nonfinite vertices, read or sink errors.
pub fn read_ascii<T: Scalar + FromStr, E: From<MeshError>>(
    input: &mut impl BufRead,
    mode: Ascii,
    mut accept: impl FnMut(Facet<T>) -> Result<(), E>,
) -> Result<usize, E> {
    const LIMIT: u64 = 1 << 20;
    let mut line = String::new();
    let mut count = 0usize;
    let mut solid = false;
    let mut complete = false;
    let mut filled: Option<usize> = None;
    let mut state = Loop::Before;
    let mut normal = [<T as Scalar>::from_f64(0.0); 3];
    let mut vertices = [normal; 3];
    let stored = mode == Ascii::Stored;
    loop {
        line.clear();
        let n = input
            .by_ref()
            .take(LIMIT + 1)
            .read_line(&mut line)
            .map_err(MeshError::Io)?;
        if n == 0 {
            break;
        }
        let bad = |why: &str| MeshError::Other(format!("ASCII STL facet {count} {why}"));
        if n as u64 > LIMIT || line.as_bytes().contains(&0) {
            return Err(bad("has an oversized line or NUL byte").into());
        }
        let mut fields = line.split_whitespace();
        let Some(key) = fields.next() else {
            continue;
        };
        let end = if key.eq_ignore_ascii_case("end") {
            fields.next()
        } else {
            None
        };
        let is = |name: &str| match (end, name.strip_prefix("end")) {
            (Some(word), Some(suffix)) => word.eq_ignore_ascii_case(suffix),
            _ => key.eq_ignore_ascii_case(name),
        };
        if is("vertex") {
            let pos = filled
                .as_mut()
                .ok_or_else(|| bad("has a vertex outside a facet"))?;
            if stored && state != Loop::Open {
                return Err(bad("has a vertex outside the loop").into());
            }
            let slot = vertices
                .get_mut(*pos)
                .ok_or_else(|| bad("has more than 3 vertices"))?;
            *slot = triple(fields, count, "vertex")?;
            finite(*slot, count.saturating_mul(3).saturating_add(*pos))?;
            *pos += 1;
        } else if is("facet") {
            if filled.is_some() {
                return Err(bad("has no endfacet").into());
            }
            if !solid {
                return Err(bad("is outside a solid").into());
            }
            if stored {
                if !fields
                    .next()
                    .is_some_and(|w| w.eq_ignore_ascii_case("normal"))
                {
                    return Err(bad("lacks a normal").into());
                }
                normal = triple(fields, count, "normal")?;
            }
            filled = Some(0usize);
            state = Loop::Before;
        } else if stored && is("outer") {
            if filled.is_none()
                || state != Loop::Before
                || !fields
                    .next()
                    .is_some_and(|w| w.eq_ignore_ascii_case("loop"))
            {
                return Err(bad("has an unexpected outer loop").into());
            }
            state = Loop::Open;
        } else if stored && is("endloop") {
            if state != Loop::Open {
                return Err(bad("has an unexpected endloop").into());
            }
            state = Loop::Closed;
        } else if is("endfacet") {
            let size = filled
                .take()
                .ok_or_else(|| bad("ends without having begun"))?;
            if size != 3 {
                return Err(bad(&format!("has {size} vertices; 3 are required")).into());
            }
            if stored && state != Loop::Closed {
                return Err(bad("has no endloop").into());
            }
            let next = count.checked_add(1).ok_or_else(|| bad("count overflow"))?;
            accept(Facet {
                normal,
                vertices,
                attribute: 0,
            })?;
            count = next;
        } else if is("solid") || is("endsolid") {
            if filled.is_some() {
                return Err(bad("has no endfacet").into());
            }
            if is("solid") == solid {
                return Err(bad("has mismatched solid/endsolid").into());
            }
            solid = !solid;
            complete = !solid;
        }
    }
    if !complete {
        return Err(MeshError::Other("ASCII STL has no closing endsolid".into()).into());
    }
    Ok(count)
}

/// Write one solid, using the original scalar's shortest round-trip decimal.
///
/// # Errors
/// Returns malformed names, unsupported binary attributes, invalid positions,
/// producer failures or I/O errors. Borrowed writers remain unflushed.
pub fn write_ascii<T: Scalar>(
    w: &mut impl Write,
    name: &str,
    facets: impl IntoIterator<Item = MeshResult<Facet<T>>>,
) -> MeshResult<()> {
    if name.contains(['\r', '\n', '\0']) || name.len() > (1 << 20) - 10 {
        return Err(MeshError::Other("invalid STL solid name".into()));
    }
    writeln!(w, "solid {name}")?;
    for (i, facet) in facets.into_iter().enumerate() {
        let Facet {
            normal: [x, y, z],
            vertices,
            attribute,
        } = facet?;
        if attribute != 0 {
            return Err(MeshError::Other(
                "ASCII STL cannot encode binary attributes".into(),
            ));
        }
        writeln!(w, "  facet normal {x} {y} {z}\n    outer loop")?;
        for (j, p) in vertices.into_iter().enumerate() {
            finite(p, i.saturating_mul(3).saturating_add(j))?;
            let [x, y, z] = p;
            writeln!(w, "      vertex {x} {y} {z}")?;
        }
        writeln!(w, "    endloop\n  endfacet")?;
    }
    writeln!(w, "endsolid {name}")?;
    Ok(())
}

/// Write a checked count and one little-endian 50-byte record per facet.
///
/// # Errors
/// Returns a count overflow or mismatch, invalid positions, producer or write failure.
pub fn write_binary(
    w: &mut impl Write,
    header: &[u8; 80],
    count: usize,
    facets: impl IntoIterator<Item = MeshResult<Facet<f32>>>,
) -> MeshResult<()> {
    let n =
        u32::try_from(count).map_err(|_| MeshError::Other("STL facet count exceeds u32".into()))?;
    w.write_all(header)?;
    w.write_all(&n.to_le_bytes())?;
    let mismatch = || MeshError::Other("STL facet count mismatch".into());
    // A bounded batch avoids a virtual or buffered write per triangle.
    let mut batch = [[0u8; 50]; 128];
    let mut used = 0usize;
    let mut remaining = count;
    facets.into_iter().try_for_each(|facet| -> MeshResult<()> {
        let i = count - remaining;
        remaining = remaining.checked_sub(1).ok_or_else(mismatch)?;
        let Facet {
            normal,
            vertices,
            attribute,
        } = facet?;
        let bytes = &mut batch[used];
        check_vertices(&vertices, i)?;
        bytes[..12].copy_from_slice(normal.map(f32::to_le_bytes).as_flattened());
        for (buf, point) in bytes[12..48]
            .as_chunks_mut::<12>()
            .0
            .iter_mut()
            .zip(vertices)
        {
            buf.copy_from_slice(point.map(f32::to_le_bytes).as_flattened());
        }
        bytes[48..].copy_from_slice(&attribute.to_le_bytes());
        used += 1;
        if used == batch.len() {
            w.write_all(batch.as_flattened())?;
            used = 0;
        }
        Ok(())
    })?;
    w.write_all(batch[..used].as_flattened())?;
    if remaining != 0 {
        return Err(mismatch());
    }
    Ok(())
}
