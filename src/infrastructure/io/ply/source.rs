//! Typed access to the records of a PLY body, one source per encoding.
//!
//! The mesh builder is generic over [`RecordSource`], so each encoding is
//! compiled as its own loop and the header's `format` is examined once per
//! file, not once per value.

use std::io::BufRead;

use super::header::{next_line, unexpected_end, Element, IntegerType, Layout, ScalarType};
use crate::domain::core::error::{MeshError, MeshResult};
use crate::domain::core::scalar::Real;
use crate::infrastructure::io::parse;

/// Reads the values of a PLY body in file order.
pub(super) trait RecordSource<'header> {
    /// Move to the next record of `element`.
    fn begin_record(&mut self, element: &'header Element) -> MeshResult<()>;

    /// Read one value as a real number.
    fn real(&mut self, scalar: ScalarType) -> MeshResult<Real>;

    /// Read one value as a count or an index.
    fn unsigned(&mut self, integer: IntegerType) -> MeshResult<usize>;

    /// Step over `count` values.
    fn skip(&mut self, scalar: ScalarType, count: usize) -> MeshResult<()>;

    /// Step over every record of `element`.
    fn skip_element(&mut self, element: &'header Element) -> MeshResult<()>;

    /// Step over one property, whatever its layout.
    fn skip_property(&mut self, layout: Layout) -> MeshResult<()> {
        match layout {
            Layout::Scalar(scalar) => self.skip(scalar, 1),
            Layout::List { count, item } => {
                let count = self.unsigned(count)?;
                self.skip(item, count)
            }
        }
    }
}

/// An ASCII body: one record per line, values separated by white space.
pub(super) struct AsciiSource<'header, R> {
    reader: R,
    line: String,
    /// Byte offset in `line` of the first value not yet read.
    cursor: usize,
    /// Name of the element being read, for diagnostics.
    element: &'header str,
}

impl<R: BufRead> AsciiSource<'_, R> {
    pub(super) fn new(reader: R) -> Self {
        Self {
            reader,
            line: String::new(),
            cursor: 0,
            element: "",
        }
    }

    fn token(&mut self) -> MeshResult<&str> {
        let rest = self.line[self.cursor..].trim_start();
        let start = self.line.len() - rest.len();
        let length = rest.find(char::is_whitespace).unwrap_or(rest.len());
        if length == 0 {
            return Err(MeshError::Other(format!("{} line too short", self.element)));
        }
        self.cursor = start + length;
        Ok(&self.line[start..self.cursor])
    }
}

impl<'header, R: BufRead> RecordSource<'header> for AsciiSource<'header, R> {
    fn begin_record(&mut self, element: &'header Element) -> MeshResult<()> {
        next_line(&mut self.reader, &mut self.line)?;
        self.cursor = 0;
        self.element = &element.name;
        // Taking a blank line for a record would use up one of the declared
        // records, and the element's last one would then be dropped.
        if self.line.trim().is_empty() && !element.properties.is_empty() {
            return Err(MeshError::Other(format!(
                "blank line where a {} was expected",
                element.name
            )));
        }
        Ok(())
    }

    fn real(&mut self, _scalar: ScalarType) -> MeshResult<Real> {
        parse::parse_real(self.token()?)
    }

    fn unsigned(&mut self, _integer: IntegerType) -> MeshResult<usize> {
        let token = self.token()?;
        token
            .parse()
            .map_err(|_| MeshError::Other(format!("bad PLY count or index: {token}")))
    }

    fn skip(&mut self, _scalar: ScalarType, count: usize) -> MeshResult<()> {
        for _ in 0..count {
            self.token()?;
        }
        Ok(())
    }

    fn skip_element(&mut self, element: &'header Element) -> MeshResult<()> {
        for _ in 0..element.count {
            self.begin_record(element)?;
        }
        Ok(())
    }
}

/// A binary body: values packed without padding.
pub(super) struct BinarySource<R, const BIG_ENDIAN: bool> {
    reader: R,
}

impl<R: BufRead, const BIG_ENDIAN: bool> BinarySource<R, BIG_ENDIAN> {
    pub(super) fn new(reader: R) -> Self {
        Self { reader }
    }

    /// The next `N` bytes, least significant first.
    fn little_endian<const N: usize>(&mut self) -> MeshResult<[u8; N]> {
        let mut bytes = [0; N];
        self.reader.read_exact(&mut bytes).map_err(|error| {
            if error.kind() == std::io::ErrorKind::UnexpectedEof {
                unexpected_end()
            } else {
                MeshError::Io(error)
            }
        })?;
        if BIG_ENDIAN {
            bytes.reverse();
        }
        Ok(bytes)
    }

    fn integer(&mut self, integer: IntegerType) -> MeshResult<i128> {
        Ok(match integer {
            IntegerType::I8 => i8::from_le_bytes(self.little_endian()?).into(),
            IntegerType::U8 => u8::from_le_bytes(self.little_endian()?).into(),
            IntegerType::I16 => i16::from_le_bytes(self.little_endian()?).into(),
            IntegerType::U16 => u16::from_le_bytes(self.little_endian()?).into(),
            IntegerType::I32 => i32::from_le_bytes(self.little_endian()?).into(),
            IntegerType::U32 => u32::from_le_bytes(self.little_endian()?).into(),
            IntegerType::I64 => i64::from_le_bytes(self.little_endian()?).into(),
            IntegerType::U64 => u64::from_le_bytes(self.little_endian()?).into(),
        })
    }

    fn skip_bytes(&mut self, mut count: u64) -> MeshResult<()> {
        while count > 0 {
            let available = self.reader.fill_buf().map_err(MeshError::Io)?.len();
            if available == 0 {
                return Err(unexpected_end());
            }
            let step = usize::try_from(count).map_or(available, |count| count.min(available));
            self.reader.consume(step);
            count -= step as u64;
        }
        Ok(())
    }
}

impl<'header, R: BufRead, const BIG_ENDIAN: bool> RecordSource<'header>
    for BinarySource<R, BIG_ENDIAN>
{
    fn begin_record(&mut self, _element: &'header Element) -> MeshResult<()> {
        Ok(())
    }

    fn real(&mut self, scalar: ScalarType) -> MeshResult<Real> {
        Ok(match scalar {
            // Exact up to 53 bits, and to the nearest beyond.
            ScalarType::Integer(integer) => self.integer(integer)? as Real,
            ScalarType::F32 => f32::from_le_bytes(self.little_endian()?).into(),
            ScalarType::F64 => f64::from_le_bytes(self.little_endian()?),
        })
    }

    fn unsigned(&mut self, integer: IntegerType) -> MeshResult<usize> {
        let value = self.integer(integer)?;
        usize::try_from(value)
            .map_err(|_| MeshError::Other(format!("PLY count or index out of range: {value}")))
    }

    fn skip(&mut self, scalar: ScalarType, count: usize) -> MeshResult<()> {
        // No file is long enough for a product that saturates.
        self.skip_bytes(scalar.width().saturating_mul(count as u64))
    }

    fn skip_element(&mut self, element: &'header Element) -> MeshResult<()> {
        // Records of one size are stepped over at once. This is also what
        // makes an element without properties cost nothing, however many
        // records the header claims for it.
        let record_width = element
            .properties
            .iter()
            .map(|property| match property.layout {
                Layout::Scalar(scalar) => Some(scalar.width()),
                Layout::List { .. } => None,
            })
            .sum::<Option<u64>>();
        if let Some(width) = record_width {
            let length = width.checked_mul(element.count as u64).ok_or_else(|| {
                MeshError::Other(format!("PLY element {} is too large", element.name))
            })?;
            return self.skip_bytes(length);
        }
        for _ in 0..element.count {
            for property in &element.properties {
                self.skip_property(property.layout)?;
            }
        }
        Ok(())
    }
}
