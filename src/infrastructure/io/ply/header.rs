//! The PLY header: how the body is encoded and what each record holds.
//!
//! The header is the file's own schema. It names the elements in the order
//! they are stored, how many records each has, and the type of every property,
//! so a reader can find the ones it wants and step over the rest.

use std::io::BufRead;

use crate::domain::core::error::{MeshError, MeshResult};

/// How the records after `end_header` are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Encoding {
    Ascii,
    BinaryLittleEndian,
    BinaryBigEndian,
}

/// An integer property type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IntegerType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
}

/// A property type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScalarType {
    Integer(IntegerType),
    F32,
    F64,
}

impl ScalarType {
    /// Both spellings in use: the original C-like names and the sized ones. The
    /// 64-bit types are not in the original format, but meshio writes them.
    fn parse(name: &str) -> MeshResult<Self> {
        Ok(match name {
            "char" | "int8" => Self::Integer(IntegerType::I8),
            "uchar" | "uint8" => Self::Integer(IntegerType::U8),
            "short" | "int16" => Self::Integer(IntegerType::I16),
            "ushort" | "uint16" => Self::Integer(IntegerType::U16),
            "int" | "int32" => Self::Integer(IntegerType::I32),
            "uint" | "uint32" => Self::Integer(IntegerType::U32),
            "int64" => Self::Integer(IntegerType::I64),
            "uint64" => Self::Integer(IntegerType::U64),
            "float" | "float32" => Self::F32,
            "double" | "float64" => Self::F64,
            _ => {
                return Err(MeshError::Other(format!(
                    "unknown PLY property type: {name}"
                )))
            }
        })
    }

    /// Bytes one value occupies in a binary body.
    pub(super) fn width(self) -> u64 {
        match self {
            Self::Integer(IntegerType::I8 | IntegerType::U8) => 1,
            Self::Integer(IntegerType::I16 | IntegerType::U16) => 2,
            Self::Integer(IntegerType::I32 | IntegerType::U32) | Self::F32 => 4,
            Self::Integer(IntegerType::I64 | IntegerType::U64) | Self::F64 => 8,
        }
    }

    /// The integer type, for the roles that must be one.
    pub(super) fn integer(self, role: &str) -> MeshResult<IntegerType> {
        match self {
            Self::Integer(integer) => Ok(integer),
            Self::F32 | Self::F64 => Err(MeshError::Other(format!(
                "{role} must have an integer type"
            ))),
        }
    }
}

/// How the values of one property are laid out in a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Layout {
    /// One value.
    Scalar(ScalarType),
    /// A count followed by that many values.
    List {
        count: IntegerType,
        item: ScalarType,
    },
}

/// One `property` line.
#[derive(Debug)]
pub(super) struct Property {
    pub(super) name: String,
    pub(super) layout: Layout,
}

impl Property {
    fn parse<'a>(mut tokens: impl Iterator<Item = &'a str>) -> MeshResult<Self> {
        let mut token = || {
            tokens
                .next()
                .ok_or_else(|| MeshError::Other("incomplete PLY property line".to_owned()))
        };
        let kind = token()?;
        let layout = if kind == "list" {
            Layout::List {
                count: ScalarType::parse(token()?)?.integer("a PLY list count")?,
                item: ScalarType::parse(token()?)?,
            }
        } else {
            Layout::Scalar(ScalarType::parse(kind)?)
        };
        Ok(Self {
            name: token()?.to_owned(),
            layout,
        })
    }
}

/// One `element` line and the `property` lines under it.
#[derive(Debug)]
pub(super) struct Element {
    pub(super) name: String,
    pub(super) count: usize,
    pub(super) properties: Vec<Property>,
}

/// A parsed header.
#[derive(Debug)]
pub(super) struct Header {
    pub(super) encoding: Encoding,
    pub(super) elements: Vec<Element>,
}

impl Header {
    /// Read from the `ply` magic up to and including the `end_header` line,
    /// leaving `reader` at the first byte of the body.
    ///
    /// Every line must be one the format defines. A misspelt `property` that
    /// was skipped instead would shift each column after it.
    pub(super) fn read<R: BufRead>(reader: &mut R) -> MeshResult<Self> {
        let mut line = String::new();
        next_line(reader, &mut line)?;
        if line.trim() != "ply" {
            return Err(MeshError::Other("not a PLY file".to_owned()));
        }

        let mut encoding = None;
        let mut elements: Vec<Element> = Vec::new();
        loop {
            next_line(reader, &mut line)?;
            let mut tokens = line.split_whitespace();
            match tokens.next() {
                Some("end_header") => break,
                Some("format") => {
                    encoding = Some(match tokens.next() {
                        Some("ascii") => Encoding::Ascii,
                        Some("binary_little_endian") => Encoding::BinaryLittleEndian,
                        Some("binary_big_endian") => Encoding::BinaryBigEndian,
                        other => {
                            return Err(MeshError::Other(format!(
                                "unknown PLY format: {}",
                                other.unwrap_or("(none)")
                            )))
                        }
                    });
                }
                Some("element") => elements.push(parse_element(tokens)?),
                Some("property") => {
                    let property = Property::parse(tokens)?;
                    elements
                        .last_mut()
                        .ok_or_else(|| {
                            MeshError::Other(format!(
                                "PLY property `{}` declared before any element",
                                property.name
                            ))
                        })?
                        .properties
                        .push(property);
                }
                Some("comment" | "obj_info") | None => {}
                Some(other) => {
                    return Err(MeshError::Other(format!(
                        "unknown PLY header line: {other}"
                    )))
                }
            }
        }

        let encoding =
            encoding.ok_or_else(|| MeshError::Other("PLY header has no format line".to_owned()))?;
        Ok(Self { encoding, elements })
    }
}

fn parse_element<'a>(mut tokens: impl Iterator<Item = &'a str>) -> MeshResult<Element> {
    let name = tokens
        .next()
        .ok_or_else(|| MeshError::Other("PLY element without a name".to_owned()))?;
    let count = tokens
        .next()
        .and_then(|count| count.parse().ok())
        .ok_or_else(|| MeshError::Other(format!("bad {name} count")))?;
    Ok(Element {
        name: name.to_owned(),
        count,
        properties: Vec::new(),
    })
}

/// Replace `line` with the next line of the file.
pub(super) fn next_line<R: BufRead>(reader: &mut R, line: &mut String) -> MeshResult<()> {
    line.clear();
    if reader.read_line(line).map_err(MeshError::Io)? == 0 {
        return Err(unexpected_end());
    }
    Ok(())
}

/// The body ends before the header's counts are met.
pub(super) fn unexpected_end() -> MeshError {
    MeshError::Other("unexpected end of PLY file".to_owned())
}
