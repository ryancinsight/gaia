//! Test file ownership with real filesystem writes, including delayed errors.
use gaia::domain::core::scalar::Point3r;
use gaia::domain::geometry::primitives::PrimitiveMesh;
use gaia::infrastructure::io::openfoam::write_openfoam_polymesh;
use gaia::{Cube, IndexedMesh};
use tracing::info_span;

const PARTS: [&str; 5] = ["points", "faces", "owner", "neighbour", "boundary"];

fn traced(test: impl FnOnce()) {
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    test();
}

fn solid() -> IndexedMesh {
    Cube {
        origin: Point3r::new(-1., 2., 3.),
        width: 2.,
        height: 3.,
        depth: 5.,
    }
    .build()
    .expect("valid rectangular solid")
}

#[test]
fn complete_poly_mesh() {
    traced(|| {
        let (mesh, dir) = info_span!("arrange")
            .in_scope(|| (solid(), tempfile::tempdir().expect("private directory")));
        info_span!("act")
            .in_scope(|| write_openfoam_polymesh(&mesh, dir.path(), &[]))
            .expect("write polyMesh");
        info_span!("assert").in_scope(|| {
            let expected = [
                include_str!("fixtures/mesh_files/points"),
                include_str!("fixtures/mesh_files/faces"),
                include_str!("fixtures/mesh_files/owner"),
                include_str!("fixtures/mesh_files/neighbour"),
                include_str!("fixtures/mesh_files/boundary"),
            ];
            for (part, reference) in PARTS.into_iter().zip(expected) {
                let text =
                    std::fs::read_to_string(dir.path().join(part)).expect("read complete list");
                assert_eq!(text, reference.replace("\r\n", "\n"), "{part}");
            }
        });
    });
}

#[cfg(unix)]
mod limited {
    use super::*;
    use gaia::domain::core::error::MeshError;
    use std::os::unix::fs::symlink;
    use std::process::Command;

    // Constrain only the subprocess. The ignored signal makes write(2) return
    // EFBIG instead of terminating the process. Character devices are exempt.
    fn check(name: &str, test: impl FnOnce()) {
        if std::env::var_os("GAIA_FILE_LIMIT_CHILD").is_some() {
            test();
            return;
        }
        let exe =
            info_span!("arrange").in_scope(|| std::env::current_exe().expect("test executable"));
        let output = info_span!("act").in_scope(|| {
            Command::new("/bin/sh")
                .args([
                    "-ec",
                    "trap '' XFSZ; ulimit -f 0; exec \"$@\"",
                    "gaia-limit",
                ])
                .arg(exe)
                .args(["--exact", name, "--nocapture"])
                .env("GAIA_FILE_LIMIT_CHILD", "1")
                .output()
                .expect("run limited child")
        });
        info_span!("assert").in_scope(|| {
            let out = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && out.contains("1 passed"),
                "{out}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        });
    }

    fn assert_limited(path: &std::path::Path, result: gaia::domain::core::error::MeshResult<()>) {
        assert_eq!(
            std::fs::metadata(path).expect("output was created").len(),
            0
        );
        let Err(MeshError::Io(error)) = result else {
            panic!(
                "expected a write error at {}, got {result:?}",
                path.display()
            );
        };
        assert_eq!(error.kind(), std::io::ErrorKind::FileTooLarge);
    }

    #[test]
    fn binary_file_reports_write_failure() {
        traced(|| {
            check("limited::binary_file_reports_write_failure", || {
                let (mesh, dir) = info_span!("arrange")
                    .in_scope(|| (solid(), tempfile::tempdir().expect("private directory")));
                let path = dir.path().join("solid.stl");
                let result = info_span!("act")
                    .in_scope(|| gaia::infrastructure::io::stl::write_binary_file(&mesh, &path));
                info_span!("assert").in_scope(|| assert_limited(&path, result));
            });
        });
    }

    #[test]
    fn each_poly_mesh_file_reports_write_failure() {
        traced(|| {
            check("limited::each_poly_mesh_file_reports_write_failure", || {
                let mesh = solid();
                for target in PARTS {
                    let dir = info_span!("arrange", target).in_scope(|| {
                        let dir = tempfile::tempdir().expect("private directory");
                        for part in PARTS {
                            if part != target {
                                symlink("/dev/null", dir.path().join(part))
                                    .expect("redirect non-target part");
                            }
                        }
                        dir
                    });
                    let result = info_span!("act", target)
                        .in_scope(|| write_openfoam_polymesh(&mesh, dir.path(), &[]));
                    info_span!("assert", target)
                        .in_scope(|| assert_limited(&dir.path().join(target), result));
                }
            });
        });
    }
}

#[test]
fn binary_file_matches_borrowed_encoder() {
    traced(|| {
        use gaia::infrastructure::io::stl;
        let (mesh, dir) = info_span!("arrange")
            .in_scope(|| (solid(), tempfile::tempdir().expect("private directory")));
        let path = dir.path().join("solid.stl");
        let mut reference = Vec::new();
        stl::write_stl_binary(&mut reference, &mesh).expect("borrowed encoding");
        info_span!("act")
            .in_scope(|| stl::write_binary_file(&mesh, &path))
            .expect("complete file");
        info_span!("assert").in_scope(|| {
            let bytes = std::fs::read(path).expect("read binary STL");
            assert_eq!(bytes.len(), 84 + 50 * 12);
            assert_eq!(&bytes[80..84], &12_u32.to_le_bytes());
            assert_eq!(bytes, reference);
        });
    });
}
