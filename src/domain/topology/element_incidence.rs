//! Connectivity derived from element IDs and local node layouts.

use std::collections::{HashMap, HashSet};
use std::fmt;

use super::element_layout::ElementLayout;

/// Failure while reading an element's node connectivity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IncidenceError {
    /// The element does not supply the number of nodes required by its layout.
    NodeCount {
        /// Element index.
        element: usize,
        /// Required node count.
        expected: usize,
        /// Supplied node count.
        actual: usize,
    },
    /// The element references a nonexistent node.
    UnknownNode {
        /// Element index.
        element: usize,
        /// Invalid node index.
        node: usize,
    },
    /// The element lists the same node more than once.
    RepeatedNode {
        /// Element index.
        element: usize,
        /// Repeated node index.
        node: usize,
    },
}

impl fmt::Display for IncidenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NodeCount {
                element,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "element {element} has {actual} nodes but needs {expected}"
                )
            }
            Self::UnknownNode { element, node } => write!(
                f,
                "element {element} refers to node {node} outside the mesh"
            ),
            Self::RepeatedNode { element, node } => {
                write!(f, "element {element} repeats node {node}")
            }
        }
    }
}

impl std::error::Error for IncidenceError {}

/// Codimension-one facet owned by exactly one element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundaryFacet {
    /// Original element ID, given by input order.
    pub element: usize,
    /// Facet position in the owner's reference layout.
    pub local_index: usize,
    /// Original node IDs in owner-oriented order.
    pub nodes: Vec<usize>,
}

/// Node, element-neighbor, and boundary-facet connectivity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElementConnectivity {
    /// Elements incident to each original node in input order.
    pub node_to_elements: HashMap<usize, Vec<usize>>,
    /// Other elements sharing at least one node, sorted by original ID.
    pub element_neighbors: HashMap<usize, Vec<usize>>,
    /// Facets with one owner, ordered by owner and local facet index.
    pub boundary_faces: Vec<BoundaryFacet>,
}

/// Edge identified by its endpoint IDs and optional midside node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElementEdge {
    /// Lower endpoint ID.
    pub start: usize,
    /// Higher endpoint ID.
    pub end: usize,
    /// Original midpoint ID for a quadratic edge.
    pub midside: Option<usize>,
    /// Distinct element owners in input order.
    pub elements: Vec<usize>,
}

impl ElementEdge {
    /// Return the endpoint IDs in ascending order.
    #[must_use]
    pub const fn endpoints(&self) -> [usize; 2] {
        [self.start, self.end]
    }
}

/// Edge ownership and reverse node incidence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElementEdges {
    /// Topological edges in order of first encounter.
    pub edges: Vec<ElementEdge>,
    /// Edge indices incident to each corner or midside node.
    pub node_to_edges: HashMap<usize, Vec<usize>>,
}

const MAX_FACET_NODES: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FacetKey {
    parent_rank: usize,
    len: usize,
    nodes: [usize; MAX_FACET_NODES],
}

struct FirstFacet<'a> {
    element: usize,
    local_index: usize,
    nodes: &'a [usize],
    local_nodes: &'static [usize],
    shared: bool,
}

/// Build vertex-sharing adjacency and element-owned boundary facets.
///
/// An element ID is its position in `elements`. Facets match by parent
/// dimension and the set of original node IDs, including midside nodes.
/// Coincident coordinates have no effect. A facet shared by two or more
/// elements of the same dimension is interior to this boundary extraction.
/// Different-dimensional elements still participate in vertex adjacency.
///
/// # Errors
/// Returns an error for unsupported node counts, out-of-range nodes, or
/// repeated node IDs within an element.
pub fn build_element_connectivity<'a>(
    node_count: usize,
    elements: impl IntoIterator<Item = (ElementLayout, &'a [usize])>,
) -> Result<ElementConnectivity, IncidenceError> {
    let mut node_to_elements: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut original = Vec::new();
    let mut facets: HashMap<FacetKey, FirstFacet<'_>> = HashMap::new();

    for (element, (layout, nodes)) in elements.into_iter().enumerate() {
        validate_element_nodes(node_count, element, layout, nodes)?;
        original.push(nodes);
        for &node in nodes {
            node_to_elements.entry(node).or_default().push(element);
        }
        for (local_index, &local_nodes) in layout.facets().iter().enumerate() {
            let mut key = FacetKey {
                parent_rank: layout.dimension(),
                len: local_nodes.len(),
                nodes: [0; MAX_FACET_NODES],
            };
            for (target, &local) in key.nodes.iter_mut().zip(local_nodes) {
                *target = nodes[local];
            }
            key.nodes[..key.len].sort_unstable();
            facets
                .entry(key)
                .and_modify(|first| first.shared = true)
                .or_insert(FirstFacet {
                    element,
                    local_index,
                    nodes,
                    local_nodes,
                    shared: false,
                });
        }
    }

    let mut element_neighbors = HashMap::with_capacity(original.len());
    let mut unique = HashSet::new();
    for (element, nodes) in original.into_iter().enumerate() {
        unique.clear();
        for node in nodes {
            unique.extend(node_to_elements[node].iter().copied());
        }
        unique.remove(&element);
        let mut neighbors: Vec<_> = unique.iter().copied().collect();
        neighbors.sort_unstable();
        element_neighbors.insert(element, neighbors);
    }

    let mut boundary_faces: Vec<_> = facets
        .into_values()
        .filter(|face| !face.shared)
        .map(|face| BoundaryFacet {
            element: face.element,
            local_index: face.local_index,
            nodes: face
                .local_nodes
                .iter()
                .map(|&local| face.nodes[local])
                .collect(),
        })
        .collect();
    boundary_faces.sort_unstable_by_key(|face| (face.element, face.local_index));
    Ok(ElementConnectivity {
        node_to_elements,
        element_neighbors,
        boundary_faces,
    })
}

/// Build edge ownership, retaining the original element IDs.
///
/// An edge key includes both corner IDs and the optional midpoint. This
/// preserves separate edges at nonconforming mixed-order interfaces. Owners
/// are retained even when more than two elements share an edge.
///
/// # Errors
/// Returns an error for unsupported node counts, out-of-range nodes, or
/// repeated node IDs within an element.
pub fn build_element_edges<'a>(
    node_count: usize,
    elements: impl IntoIterator<Item = (ElementLayout, &'a [usize])>,
) -> Result<ElementEdges, IncidenceError> {
    let mut edge_indices = HashMap::new();
    let mut edges: Vec<ElementEdge> = Vec::new();
    let mut node_to_edges: HashMap<usize, Vec<usize>> = HashMap::new();
    for (element, (layout, nodes)) in elements.into_iter().enumerate() {
        validate_element_nodes(node_count, element, layout, nodes)?;
        for (local_edge, &[left, right]) in layout.edges().iter().enumerate() {
            let mut endpoints = [nodes[left], nodes[right]];
            endpoints.sort_unstable();
            let midside = layout
                .first_midside()
                .map(|first| nodes[first + local_edge]);
            let index = *edge_indices.entry((endpoints, midside)).or_insert_with(|| {
                let index = edges.len();
                for node in endpoints.into_iter().chain(midside) {
                    node_to_edges.entry(node).or_default().push(index);
                }
                edges.push(ElementEdge {
                    start: endpoints[0],
                    end: endpoints[1],
                    midside,
                    elements: Vec::new(),
                });
                index
            });
            edges[index].elements.push(element);
        }
    }
    Ok(ElementEdges {
        edges,
        node_to_edges,
    })
}

/// Validate the local node IDs for one element layout.
/// # Errors
/// Returns an error for a wrong node count, an out-of-range ID or a repeated ID.
pub fn validate_element_nodes(
    node_count: usize,
    element: usize,
    layout: ElementLayout,
    nodes: &[usize],
) -> Result<(), IncidenceError> {
    let expected = layout.node_count();
    if nodes.len() != expected {
        return Err(IncidenceError::NodeCount {
            element,
            actual: nodes.len(),
            expected,
        });
    }
    for (position, &node) in nodes.iter().enumerate() {
        if node >= node_count {
            return Err(IncidenceError::UnknownNode { element, node });
        }
        if nodes[..position].contains(&node) {
            return Err(IncidenceError::RepeatedNode { element, node });
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "element_incidence_tests.rs"]
mod tests;
