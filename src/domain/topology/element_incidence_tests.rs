use super::*;
use ElementLayout::*;

#[test]
fn two_triangles_retain_face_slots_edge_owners_and_vertex_neighbors() {
    let rows = [
        (Triangle, [0, 1, 2].as_slice()),
        (Triangle, [1, 3, 2].as_slice()),
        (Triangle, [0, 4, 5].as_slice()),
    ];
    let connectivity = build_element_connectivity(6, rows).expect("valid triangles");
    assert_eq!(connectivity.element_neighbors[&0], [1, 2]);
    assert_eq!(connectivity.element_neighbors[&1], [0]);
    assert_eq!(connectivity.element_neighbors[&2], [0]);
    assert_eq!(
        connectivity
            .boundary_faces
            .iter()
            .filter(|face| face.element < 2)
            .map(|face| (face.element, face.local_index, face.nodes.as_slice()))
            .collect::<Vec<_>>(),
        [
            (0, 0, [0, 1].as_slice()),
            (0, 2, &[2, 0]),
            (1, 0, &[1, 3]),
            (1, 1, &[3, 2])
        ]
    );
    let edges = build_element_edges(6, rows).expect("valid edges");
    assert_eq!(
        edges
            .edges
            .iter()
            .find(|e| e.endpoints() == [1, 2])
            .map(|e| e.elements.as_slice()),
        Some([0, 1].as_slice())
    );
}

#[test]
fn quadratic_tetrahedra_share_a_face_without_losing_edge_middle_nodes() {
    let rows = [
        (Tetrahedron10, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].as_slice()),
        (Tetrahedron10, [0, 2, 1, 10, 6, 5, 4, 11, 12, 13].as_slice()),
    ];
    let result = build_element_connectivity(14, rows).expect("valid quadratic cells");
    assert_eq!(result.boundary_faces.len(), 6);
    assert_eq!(result.boundary_faces[0].nodes, [0, 1, 3, 4, 8, 7]);
    let edges = build_element_edges(14, rows).expect("valid quadratic edges");
    let edge = &edges.edges[edges.node_to_edges[&4][0]];
    assert_eq!(
        (edge.endpoints(), edge.midside, edge.elements.as_slice()),
        ([0, 1], Some(4), [0, 1].as_slice())
    );
}

#[test]
fn mixed_volume_cells_share_their_common_boundary_face() {
    let rows = [
        (Hexahedron, [0, 1, 2, 3, 4, 5, 6, 7].as_slice()),
        (Pyramid, [4, 5, 6, 7, 8].as_slice()),
    ];
    let result = build_element_connectivity(9, rows).expect("valid shared quadrilateral");
    assert_eq!(result.boundary_faces.len(), 9);
    assert!(result
        .boundary_faces
        .iter()
        .all(|face| (face.element, face.local_index) != (0, 1)
            && (face.element, face.local_index) != (1, 0)));
}

#[test]
fn nonmanifold_faces_are_interior_to_boundary_extraction() {
    let rows = [
        (Tetrahedron, [0, 1, 2, 3].as_slice()),
        (Tetrahedron, [0, 2, 1, 4].as_slice()),
        (Tetrahedron, [0, 1, 2, 5].as_slice()),
    ];
    let result = build_element_connectivity(6, rows).expect("multiple face owners are legal");
    assert_eq!(result.boundary_faces.len(), 9);
    let edges = build_element_edges(6, rows).expect("valid edge owners");
    assert_eq!(edges.edges[0].elements, [0, 1, 2]);
}

#[test]
fn all_local_layouts_produce_in_range_reference_facets() {
    for (layout, facets, edges, width) in [
        (Line, 2, 1, 1),
        (Line3, 2, 1, 1),
        (Triangle, 3, 3, 2),
        (Triangle6, 3, 3, 3),
        (Quadrilateral, 4, 4, 2),
        (Quadrilateral9, 4, 4, 3),
        (Tetrahedron, 4, 6, 3),
        (Tetrahedron10, 4, 6, 6),
        (Hexahedron, 6, 12, 4),
        (Hexahedron20, 6, 12, 8),
        (Pyramid, 5, 8, 4),
        (Prism, 5, 9, 3),
    ] {
        let nodes = (0..layout.node_count()).collect::<Vec<_>>();
        let one = [(layout, nodes.as_slice())];
        let result = build_element_connectivity(nodes.len(), one).expect("valid local nodes");
        assert_eq!(result.boundary_faces.len(), facets);
        assert_eq!(result.boundary_faces[0].nodes.len(), width);
        assert_eq!(
            build_element_edges(nodes.len(), one)
                .expect("valid edges")
                .edges
                .len(),
            edges
        );
    }
}

#[test]
fn malformed_and_coincident_identity_cases_are_explicit() {
    assert_eq!(
        build_element_edges(3, [(Triangle, [0, 1, 8].as_slice())]),
        Err(IncidenceError::UnknownNode {
            element: 0,
            node: 8
        })
    );
    assert_eq!(
        build_element_connectivity(3, [(Triangle, [0, 1, 1].as_slice())]),
        Err(IncidenceError::RepeatedNode {
            element: 0,
            node: 1
        })
    );
    assert!(matches!(
        build_element_edges(4, [(Triangle6, [0, 1, 2, 3].as_slice())]),
        Err(IncidenceError::NodeCount {
            expected: 6,
            actual: 4,
            ..
        })
    ));
    // Separate IDs keep interfaces separate even if embedding coordinates coincide.
    let rows = [
        (Triangle, [0, 1, 2].as_slice()),
        (Triangle, [3, 4, 5].as_slice()),
    ];
    let result = build_element_connectivity(6, rows).expect("separate node IDs");
    assert_eq!(result.boundary_faces.len(), 6);
    assert!(result.element_neighbors[&0].is_empty());
}

#[test]
fn a_quadratic_surface_edge_does_not_hide_a_volume_facet() {
    // The edge [0, 1, 2] shares IDs with one tetrahedral facet. The two
    // objects have different dimensions and both remain on their boundary.
    let rows = [
        (Tetrahedron, [0, 1, 2, 3].as_slice()),
        (Triangle6, [0, 1, 4, 2, 5, 6].as_slice()),
    ];
    let connectivity = build_element_connectivity(7, rows).expect("mixed-dimensional interface");
    assert_eq!(connectivity.boundary_faces.len(), 7);
    assert_eq!(connectivity.element_neighbors[&0], [1]);
}
