//! Hex-to-tet conversion: structured grids, boundary orientation, branching.

#[cfg(test)]
mod tests {
    use crate::application::hierarchy::hex_to_tet::HexToTetConverter;
    use crate::domain::core::index::FaceId;
    use crate::domain::grid::StructuredHexGridBuilder;
    use crate::domain::mesh::IndexedMesh;
    use crate::domain::topology::ElementType;

    fn tet_six_volume(mesh: &IndexedMesh<f64>, cell: &crate::domain::topology::Cell) -> f64 {
        let mut vertices = Vec::new();
        let mut seen: hashbrown::HashSet<_> = hashbrown::HashSet::new();
        for &f_idx_raw in &cell.faces {
            let f_idx = FaceId::from_usize(f_idx_raw);
            let face = mesh.faces.get(f_idx);
            for &v_idx in &face.vertices {
                if seen.insert(v_idx) {
                    vertices.push(v_idx);
                }
            }
        }
        assert_eq!(
            vertices.len(),
            4,
            "Converted tetrahedron must have 4 unique vertices"
        );

        let p0 = *mesh.vertices.position(vertices[0]).coords();
        let p1 = *mesh.vertices.position(vertices[1]).coords();
        let p2 = *mesh.vertices.position(vertices[2]).coords();
        let p3 = *mesh.vertices.position(vertices[3]).coords();
        (p1 - p0).cross(p2 - p0).dot(p3 - p0).abs()
    }

    fn assert_no_degenerate_tets(mesh: &IndexedMesh<f64>) {
        let bounds = mesh.bounding_box();
        let length_scale = (bounds.max - bounds.min).norm();
        let volume_tol = length_scale.powi(3) * 1e-12;

        for (i, cell) in mesh.cells().iter().enumerate() {
            if cell.element_type != ElementType::Tetrahedron {
                continue;
            }
            let six_v = tet_six_volume(mesh, cell);
            assert!(
                six_v > volume_tol,
                "Degenerate tetrahedron at cell {i} with 6V={six_v:.3e}, tol={volume_tol:.3e}"
            );
        }
    }

    #[test]
    fn structured_hex_mesh_converts_to_non_degenerate_tets() {
        let hex_mesh = StructuredHexGridBuilder::new(4, 4, 4).build();
        let tet_mesh = HexToTetConverter::convert(&hex_mesh);

        assert_eq!(tet_mesh.cell_count(), 4 * 4 * 4 * 6);
        assert!(tet_mesh
            .cells()
            .iter()
            .all(|c| c.element_type == ElementType::Tetrahedron));
        assert_no_degenerate_tets(&tet_mesh);
    }

    /// The corner of the tetrahedron behind each boundary face is on its inner
    /// side. For a grid of 2 cells per side this held for 56 of 80 faces. The
    /// report on normals said otherwise, because it was asked about the volume
    /// mesh, whose inner faces have material on both sides.
    #[test]
    fn hex_to_tet_boundary_faces_are_outward_oriented() {
        use crate::domain::geometry::predicates::{orient_3d_pts, Orientation};
        for cells in 1..=3 {
            let hex_mesh = StructuredHexGridBuilder::new(cells, cells, cells).build();
            let tet_mesh = HexToTetConverter::convert(&hex_mesh);
            let boundary = tet_mesh.boundary_faces();
            for cell in tet_mesh.cells() {
                let corners = cell
                    .faces
                    .iter()
                    .flat_map(|&face| tet_mesh.faces.get(FaceId::from_usize(face)).vertices);
                for &face in &cell.faces {
                    let face = FaceId::from_usize(face);
                    if !boundary.contains(&face) {
                        continue;
                    }
                    let vertices = tet_mesh.faces.get(face).vertices;
                    let behind = corners
                        .clone()
                        .find(|corner| !vertices.contains(corner))
                        .expect("a tetrahedron has a corner off each face");
                    let [a, b, c] = vertices.map(|vertex| tet_mesh.vertices.position(vertex));
                    let side = orient_3d_pts(a, b, c, tet_mesh.vertices.position(behind));
                    assert_eq!(side, Orientation::Negative, "{cells} cells, face {face:?}");
                }
            }
        }
    }

    #[test]
    fn branching_mesh_conversion_avoids_degenerate_tets() {
        // Use a larger structured grid to exercise non-trivial tet conversion.
        let hex_mesh = StructuredHexGridBuilder::new(6, 4, 4).build();
        let tet_mesh = HexToTetConverter::convert(&hex_mesh);

        assert_eq!(tet_mesh.cell_count(), 6 * 4 * 4 * 6);
        assert!(tet_mesh
            .cells()
            .iter()
            .all(|c| c.element_type == ElementType::Tetrahedron));
        assert_no_degenerate_tets(&tet_mesh);
    }

    /// Neighbouring cells share the triangles of their common side, so the
    /// tetrahedra meet face to face. Splitting each cell into five tetrahedra
    /// cut every shared side along the other diagonal: 2 × 2 × 2 cells had 80
    /// boundary triangles instead of 48.
    #[test]
    fn neighbouring_cells_share_their_faces() {
        for (nx, ny, nz) in [(1, 1, 1), (2, 1, 1), (2, 2, 2), (3, 2, 4)] {
            let tet_mesh =
                HexToTetConverter::convert(&StructuredHexGridBuilder::new(nx, ny, nz).build());
            let sides = 2 * (nx * ny + ny * nz + nz * nx);
            assert_eq!(tet_mesh.boundary_faces().len(), 2 * sides, "{nx}x{ny}x{nz}");

            let mut uses = vec![0_usize; tet_mesh.faces.len()];
            let mut volume = 0.0;
            for cell in tet_mesh.cells() {
                for &face in &cell.faces {
                    uses[face] += 1;
                }
                volume += tet_six_volume(&tet_mesh, cell) / 6.0;
            }
            assert!(uses.iter().all(|&count| count == 1 || count == 2));
            assert!(
                (volume - 1.0).abs() < 1e-12,
                "{nx}x{ny}x{nz}: volume {volume}"
            );
        }
    }
}

#[cfg(test)]
mod twisted {
    use crate::application::hierarchy::hex_to_tet::HexToTetConverter;
    use crate::domain::core::index::FaceId;
    use crate::domain::mesh::IndexedMesh;
    use crate::domain::topology::{Cell, ElementType};
    use leto::geometry::Point3;

    /// A cube whose side diagonals leave no corner with all three: each
    /// corner has at most two. Every five- or six-tetrahedron split cuts some
    /// side along the other diagonal, so a neighbour sharing the given
    /// triangles would meet it with a crack. The centroid cone keeps all
    /// twelve.
    #[test]
    fn cell_without_a_qualifying_corner_keeps_its_triangles() {
        let mut mesh = IndexedMesh::<f64>::new();
        let ids: Vec<_> = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
        .iter()
        .map(|&[x, y, z]| mesh.add_vertex_pos(Point3::new(x, y, z)))
        .collect();
        let triangles = [
            [0, 1, 3],
            [1, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 4],
            [1, 5, 4],
            [3, 2, 6],
            [3, 6, 7],
            [0, 3, 7],
            [0, 7, 4],
            [1, 2, 5],
            [2, 6, 5],
        ];
        let faces = triangles.map(|[a, b, c]| mesh.add_face(ids[a], ids[b], ids[c]).as_usize());
        mesh.add_cell(Cell {
            faces: faces.to_vec(),
            element_type: ElementType::Hexahedron,
            vertex_ids: Vec::new(),
        });

        let tet_mesh = HexToTetConverter::convert(&mesh);
        let mut boundary: Vec<[usize; 3]> = tet_mesh
            .boundary_faces()
            .iter()
            .map(|&face| {
                let mut key = tet_mesh
                    .faces
                    .get(face)
                    .vertices
                    .map(crate::domain::core::index::VertexId::as_usize);
                key.sort_unstable();
                key
            })
            .collect();
        boundary.sort_unstable();
        let mut expected: Vec<[usize; 3]> = triangles
            .iter()
            .map(|t| {
                let mut key = t.map(|i| ids[i].as_usize());
                key.sort_unstable();
                key
            })
            .collect();
        expected.sort_unstable();
        assert_eq!(boundary, expected);

        let volume: f64 = tet_mesh
            .cells()
            .iter()
            .map(|cell| {
                let mut corners = Vec::new();
                for &face in &cell.faces {
                    for vertex in tet_mesh.faces.get(FaceId::from_usize(face)).vertices {
                        if !corners.contains(&vertex) {
                            corners.push(vertex);
                        }
                    }
                }
                let [p0, p1, p2, p3] =
                    [0, 1, 2, 3].map(|i| *tet_mesh.vertices.position(corners[i]));
                (p1 - p0).cross(p2 - p0).dot(p3 - p0).abs() / 6.0
            })
            .sum();
        assert_eq!(tet_mesh.cell_count(), 12);
        assert!((volume - 1.0).abs() < 1e-12, "volume {volume}");
    }
}
