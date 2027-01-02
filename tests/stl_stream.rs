//! Independent fixtures for the facet and welded adapters.
use gaia::domain::core::error::{MeshError, MeshResult};
use gaia::domain::core::index::{FaceId, RegionId};
use gaia::domain::topology::Cell;
use gaia::infrastructure::io::stl::{
    self,
    facet::{self, Ascii, Facet},
    loss::{self, Policy},
    StlFormat,
};
use std::io::{self, BufReader, Cursor, Read, Write};

fn record() -> Facet<f32> {
    Facet {
        normal: [-0.0, -7.0, 0.25],
        vertices: [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        attribute: 0xabcd,
    }
}

fn fixture() -> Vec<u8> {
    let mut bytes = vec![0; 80];
    bytes[..5].copy_from_slice(b"solid");
    bytes.extend(2_u32.to_le_bytes());
    for word in [0xcd, 0] {
        for value in [-0.0_f32, -7., 0.25, 0., 0., 0., 1., 0., 0., 0., 1., 0.] {
            bytes.extend(value.to_le_bytes());
        }
        bytes.extend([word, if word == 0 { 0 } else { 0xab }]);
    }
    bytes
}

#[test]
fn binary_words_normals_and_welds() -> MeshResult<()> {
    let bytes = fixture();
    let mut cursor = Cursor::new(&bytes);
    assert_eq!(facet::probe(&mut cursor, false)?, Some(2));
    let mut seen = Vec::new();
    facet::read_records::<MeshError>(&mut cursor, 2, |f| {
        seen.push(f);
        Ok(())
    })?;
    assert_eq!(
        seen,
        [
            record(),
            Facet {
                attribute: 0,
                ..record()
            }
        ]
    );
    let mut out = Vec::new();
    let mut header = [0; 80];
    header[..5].copy_from_slice(b"solid");
    facet::write_binary(&mut out, &header, 2, seen.into_iter().map(Ok))?;
    assert_eq!(bytes, out);
    let (mesh, report) = loss::read(Cursor::new(&bytes), Policy::Report)?;
    assert_eq!((mesh.face_count(), mesh.vertex_count()), (2, 3));
    assert_eq!(
        (
            report.attribute_words,
            report.welded_corners,
            report.regenerated_normals
        ),
        (1, 3, 2)
    );
    assert!(loss::read(Cursor::new(&bytes), Policy::Strict).is_err());
    out.clear();
    stl::write_stl_binary(&mut out, &mesh)?;
    assert_eq!(&out[84..96], &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 63]);
    assert_eq!(&out[132..134], &[0, 0]);
    Ok(())
}

#[test]
fn strict_reports_metadata_before_writes() -> MeshResult<()> {
    let mut mesh = stl::read_stl_bytes(&fixture())?;
    mesh.add_cell(Cell::tetrahedron(0, 1, 0, 1));
    mesh.mark_boundary(FaceId(0), "outlet");
    mesh.attributes.set("pressure", FaceId(0), 2.0);
    mesh.attributes.set("pressure", FaceId(1), 3.0);
    mesh.attributes.set("speed", FaceId(0), 4.0);
    mesh.faces
        .iter_mut_enumerated()
        .next()
        .expect("two faces")
        .1
        .region = RegionId::new(4);
    for format in [StlFormat::Ascii, StlFormat::Binary] {
        let mut out = Vec::new();
        assert!(loss::write(&mut out, &mesh, format, "x", Policy::Strict).is_err());
        assert!(out.is_empty());
        let report = loss::write(&mut out, &mesh, format, "x", Policy::Report)?;
        assert_eq!(
            (
                report.cells,
                report.attribute_values,
                report.boundary_labels,
                report.regions
            ),
            (1, 3, 1, 1)
        );
        assert!(!out.is_empty());
    }
    Ok(())
}

#[test]
fn count_and_prefix_guards() {
    let bytes = fixture();
    for end in 0..bytes.len() {
        assert!(
            stl::read_stl_seekable(Cursor::new(&bytes[..end])).is_err(),
            "{end}"
        );
    }
    let mut out = Vec::new();
    if let Some(too_many) = (u32::MAX as usize).checked_add(1) {
        assert!(facet::write_binary(&mut out, &[0; 80], too_many, []).is_err());
        assert!(out.is_empty());
    }
    assert!(facet::write_binary(&mut out, &[0; 80], 1, []).is_err());
    assert!(facet::write_binary(&mut out, &[0; 80], 0, [Ok(record())]).is_err());
    assert!(facet::write_ascii(&mut out, "x", [Ok(record())]).is_err());
    let mut huge = [0; 84];
    huge[80..].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        facet::binary_count(&huge, 84 + 50 * u64::from(u32::MAX)),
        Some(u32::MAX)
    );
    assert!(stl::read_stl_seekable(Cursor::new(huge)).is_err());
}

#[test]
fn bounded_text_and_precision() -> MeshResult<()> {
    let body = b"solid a\nfacet normal 1 -0 9\nouter loop\nvertex 1.0000000000000002 0 0\nvertex 0 0 0\nvertex 0 0 0\nend loop\nend facet\nend solid a";
    let mut small = BufReader::with_capacity(1, &body[..]);
    let n = facet::read_ascii::<f64, MeshError>(&mut small, Ascii::Stored, |f| {
        assert_eq!(f.vertices[0][0].to_bits(), 1.0_f64.to_bits() + 1);
        assert_eq!(f.normal[1].to_bits(), (-0.0_f64).to_bits());
        Ok(())
    })?;
    assert_eq!(n, 1);
    let oversized = vec![b' '; (1 << 20) + 1];
    let mut stream = oversized.as_slice();
    assert!(facet::read_ascii::<f32, MeshError>(&mut stream, Ascii::Stored, |_| Ok(())).is_err());
    let mut data = fixture();
    data[96..100].copy_from_slice(&f32::INFINITY.to_le_bytes());
    assert!(matches!(
        stl::read_stl_bytes(&data),
        Err(MeshError::InvalidCoordinate { .. })
    ));
    Ok(())
}

struct Broken;
impl Read for Broken {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
        Err(io::Error::other("read failed"))
    }
}
impl Write for Broken {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::other("write failed"))
    }
    fn flush(&mut self) -> io::Result<()> {
        panic!("borrowed writer flushed")
    }
}
#[test]
fn stream_failures_are_propagated() {
    let binary = facet::read_records::<MeshError>(&mut Broken, 1, |_| Ok(()));
    let ascii =
        facet::read_ascii::<f32, MeshError>(&mut BufReader::new(Broken), Ascii::Stored, |_| Ok(()));
    assert!(matches!(binary, Err(MeshError::Io(_))));
    assert!(matches!(ascii, Err(MeshError::Io(_))));
    assert!(matches!(
        facet::write_ascii::<f32>(&mut Broken, "x", []),
        Err(MeshError::Io(_))
    ));
    assert!(matches!(
        facet::write_binary(&mut Broken, &[0; 80], 0, []),
        Err(MeshError::Io(_))
    ));
    let bytes = fixture();
    let mut records = &bytes[84..];
    let failure = facet::read_records(&mut records, 2, |_| Err(MeshError::Other("sink".into())));
    assert!(matches!(failure, Err(MeshError::Other(ref message)) if message == "sink"));
    assert_eq!(records.len(), 50);
}

#[test]
fn record_batches_cross_refills_and_leave_unread_data() -> MeshResult<()> {
    for count in [0_u16, 1, 127, 128, 129, 257] {
        let mut data = Vec::new();
        let source = (0..count).map(|attribute| {
            Ok(Facet {
                attribute,
                ..record()
            })
        });
        facet::write_binary(&mut data, &[0; 80], usize::from(count), source)?;
        assert_eq!(data.len(), 84 + 50 * usize::from(count));
        data.extend_from_slice(b"tail");
        for size in [1, 49, 50, 51, 83, 4096, 16384] {
            let mut input = BufReader::with_capacity(size, data.as_slice());
            let declared = facet::read_header(&mut input)?;
            let mut seen = 0;
            facet::read_buffered_records::<MeshError>(&mut input, declared, |f| {
                assert_eq!(
                    f,
                    Facet {
                        attribute: seen,
                        ..record()
                    }
                );
                seen += 1;
                Ok(())
            })?;
            assert_eq!(seen, count);
            let mut tail = [0; 4];
            input.read_exact(&mut tail)?;
            assert_eq!(&tail, b"tail");
        }
    }
    Ok(())
}

#[test]
fn buffered_failure_consumes_only_the_failed_record() {
    let data = fixture();
    let mut stream = &data[84..];
    let failure = facet::read_buffered_records(&mut stream, 2, |_| {
        Err(MeshError::Other("consumer stopped".into()))
    });
    assert!(matches!(failure, Err(MeshError::Other(ref message)) if message == "consumer stopped"));
    assert_eq!(stream.len(), 50);
    let mut short = &data[84..133];
    let result = facet::read_buffered_records::<MeshError>(&mut short, 1, |_| Ok(()));
    assert!(matches!(result,Err(MeshError::Io(e)) if e.kind()==io::ErrorKind::UnexpectedEof));
}
