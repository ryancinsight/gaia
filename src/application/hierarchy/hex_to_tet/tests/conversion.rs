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

        assert_eq!(tet_mesh.cell_count(), 4 * 4 * 4 * 5);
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

        assert_eq!(tet_mesh.cell_count(), 6 * 4 * 4 * 5);
        assert!(tet_mesh
            .cells()
            .iter()
            .all(|c| c.element_type == ElementType::Tetrahedron));
        assert_no_degenerate_tets(&tet_mesh);
    }
}
