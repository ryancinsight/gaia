//! The `inspect_stl` binary reports the mesh the library loads (#338).
//!
//! Its exit code is what scripts read, so every case checks that as well as
//! the report. Expected volumes are closed forms.

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

type Triangle = [[f64; 3]; 3];

/// The twelve outward triangles of the cube `[low, low + side]^3`.
fn cube(low: f64, side: f64) -> Vec<Triangle> {
    let corner = |index: usize| {
        [(1, 2), (2, 3), (4, 8)].map(|(from, _)| if index & from == 0 { low } else { low + side })
    };
    [
        [0, 2, 1],
        [1, 2, 3],
        [4, 5, 6],
        [5, 7, 6],
        [0, 1, 4],
        [1, 5, 4],
        [2, 6, 3],
        [3, 6, 7],
        [0, 4, 2],
        [2, 4, 6],
        [1, 3, 5],
        [3, 7, 5],
    ]
    .map(|triangle| triangle.map(corner))
    .to_vec()
}

fn reversed(mut triangles: Vec<Triangle>) -> Vec<Triangle> {
    for triangle in &mut triangles {
        triangle.swap(1, 2);
    }
    triangles
}

fn binary(header: &[u8], triangles: &[Triangle]) -> Vec<u8> {
    let mut file = header.to_vec();
    file.resize(80, b' ');
    file.extend(u32::try_from(triangles.len()).expect("few").to_le_bytes());
    for triangle in triangles {
        file.extend([0; 12]);
        for coordinate in triangle.iter().flatten() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "binary STL stores single-precision coordinates"
            )]
            file.extend((*coordinate as f32).to_le_bytes());
        }
        file.extend([0; 2]);
    }
    file
}

fn ascii(triangles: &[Triangle]) -> Vec<u8> {
    let mut file = "solid t\n".to_owned();
    for triangle in triangles {
        file.push_str("facet normal 0 0 0\nouter loop\n");
        for [x, y, z] in triangle {
            writeln!(file, "vertex {x} {y} {z}").expect("writing to a string");
        }
        file.push_str("endloop\nendfacet\n");
    }
    (file + "endsolid t\n").into_bytes()
}

/// Run the inspector on `file`; its exit code and what it printed.
fn inspect(name: &str, file: &[u8]) -> (Option<i32>, String) {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, file).expect("write the STL under test");
    let output = Command::new(env!("CARGO_BIN_EXE_inspect_stl"))
        .arg(&path)
        .output()
        .expect("run inspect_stl");
    let report =
        [output.stdout, output.stderr].map(|text| String::from_utf8_lossy(&text).into_owned());
    (output.status.code(), report.concat())
}

/// The value the report prints after `label`.
fn value<'a>(report: &'a str, label: &str) -> &'a str {
    report
        .lines()
        .find_map(|line| line.trim_start().strip_prefix(label))
        .and_then(|rest| rest.trim_start().strip_prefix(':'))
        .unwrap_or_else(|| panic!("no {label:?} in:\n{report}"))
        .trim()
}

/// `solid` opens many CAD exporters' binary headers. With side 2 every float
/// byte is below 0x80, so the file is also valid UTF-8 and used to pass as a
/// watertight ASCII mesh of no triangles.
#[test]
fn binary_files_are_recognised_whatever_the_header_says() {
    for (side, volume) in [(1.0, "1.000000"), (2.0, "8.000000")] {
        for header in [&b"solid part"[..], b"exported"] {
            let file = binary(header, &cube(0.0, side));
            let (code, report) = inspect("header.stl", &file);
            assert_eq!(code, Some(0), "{report}");
            assert_eq!(value(&report, "Format"), "Binary");
            assert_eq!(value(&report, "Triangles"), "12");
            assert_eq!(value(&report, "Vertices"), "8");
            assert_eq!(value(&report, "Volume"), volume);
        }
    }
}

#[test]
fn files_without_geometry_never_pass() {
    for (name, file, message) in [
        ("empty.stl", ascii(&[]), "No geometry"),
        ("blank.stl", Vec::new(), "endsolid"),
        (
            "prose.stl",
            b"solid ground\nno facets here\n".to_vec(),
            "endsolid",
        ),
        ("no_faces.stl", binary(b"solid", &[]), "No geometry"),
    ] {
        let (code, report) = inspect(name, &file);
        assert_eq!(code, Some(1), "{name}: {report}");
        assert!(report.contains(message), "{name}: {report}");
        assert!(!report.contains('✓'), "{name}: {report}");
    }
}

/// A third of a torus's faces point toward its centroid; all of them point out
/// of the solid. The volume of the 48 by 24 facet torus with radii 2 and 1 is
/// that of its inscribed cross-section swept around:
/// `nu * nv * R * r^2 * sin(tau / nu) * sin(tau / nv) / 2 = 38.917629`, near
/// the smooth torus's `2 * pi^2 * R * r^2 = 39.478`.
#[test]
fn an_outward_torus_has_no_inward_shell() {
    let (nu, nv) = (48_u32, 24_u32);
    let point = |i: u32, j: u32| {
        let tau = std::f64::consts::TAU;
        let (sin_u, cos_u) = (tau * f64::from(i % nu) / f64::from(nu)).sin_cos();
        let (sin_v, cos_v) = (tau * f64::from(j % nv) / f64::from(nv)).sin_cos();
        let radius = 2.0 + cos_v;
        [radius * cos_u, radius * sin_u, sin_v]
    };
    let mut torus: Vec<Triangle> = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let [a, b, c, d] =
                [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)].map(|(i, j)| point(i, j));
            torus.extend([[a, b, c], [a, c, d]]);
        }
    }

    let (code, report) = inspect("torus.stl", &ascii(&torus));
    assert_eq!(code, Some(0), "{report}");
    assert_eq!(value(&report, "Format"), "ASCII");
    assert_eq!(value(&report, "Triangles"), "2304");
    assert_eq!(value(&report, "Inward shells"), "0 of 1");
    assert_eq!(value(&report, "Volume"), "38.917629");

    let (code, report) = inspect("torus_inverted.stl", &ascii(&reversed(torus)));
    assert_eq!(code, Some(1), "{report}");
    assert!(
        value(&report, "Inward shells").starts_with("1 of 1"),
        "{report}"
    );
    assert_eq!(value(&report, "Volume"), "-38.917629 ⚠ INVERTED");
}

/// The unit cavity in a cube of side 3 faces inward, as it must.
#[test]
fn a_cavity_is_an_inward_shell_of_a_sound_mesh() {
    let mut hollow = cube(0.0, 3.0);
    hollow.extend(reversed(cube(1.0, 1.0)));
    let (code, report) = inspect("hollow.stl", &binary(b"", &hollow));
    assert_eq!(code, Some(0), "{report}");
    assert_eq!(value(&report, "Inward shells"), "1 of 2 (cavities)");
    assert_eq!(value(&report, "Volume"), "26.000000");
}

/// The total volume is positive in both cases, which is all that
/// `check_watertight` looks at.
#[test]
fn one_shell_the_wrong_way_round_is_an_issue() {
    let mut beside = cube(0.0, 3.0);
    beside.extend(reversed(cube(5.0, 1.0)));
    let (code, report) = inspect("beside.stl", &binary(b"", &beside));
    assert_eq!(code, Some(1), "{report}");
    assert!(value(&report, "Watertight").starts_with("YES"), "{report}");
    assert_eq!(
        value(&report, "Inward shells"),
        "1 of 2 ⚠ 12 faces point into the solid"
    );

    let mut filled = cube(0.0, 3.0);
    filled.extend(cube(1.0, 1.0));
    let (code, report) = inspect("filled.stl", &binary(b"", &filled));
    assert_eq!(code, Some(1), "{report}");
    assert_eq!(
        value(&report, "Inward shells"),
        "0 of 2 ⚠ 12 faces point into the solid"
    );
}

#[test]
fn defects_of_the_surface_are_reported() {
    let mut flipped = cube(0.0, 1.0);
    flipped[0].swap(1, 2);
    let (code, report) = inspect("flipped.stl", &ascii(&flipped));
    assert_eq!(code, Some(1), "{report}");
    assert!(
        value(&report, "Winding consistent").starts_with("NO"),
        "{report}"
    );
    assert!(
        value(&report, "Inward shells").starts_with("undefined"),
        "{report}"
    );

    let (code, report) = inspect("open.stl", &ascii(&cube(0.0, 1.0)[1..]));
    assert_eq!(code, Some(1), "{report}");
    assert_eq!(value(&report, "Open edges"), "3");

    // A triangle narrower than the weld distance loses a corner on import.
    let mut collapsed = cube(0.0, 1.0);
    collapsed.push([[5.0, 0.0, 0.0], [5.0, 1e-7, 0.0], [6.0, 0.0, 0.0]]);
    let (code, report) = inspect("collapsed.stl", &ascii(&collapsed));
    assert_eq!(code, Some(1), "{report}");
    assert_eq!(value(&report, "Degenerate faces"), "1");
}
