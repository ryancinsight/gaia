//! Constrained Delaunay triangulation of a PSLG.
//!
//! # One representation of a segment
//!
//! The edges of the mesh are the only record of what is constrained. A segment
//! of the PSLG is present as a chain of one or more edges, called subsegments,
//! that run between the vertices on it:
//!
//! - each subsegment is an edge of the mesh, flagged in every triangle that
//!   has it;
//! - `constrained_edges` holds exactly the flagged edges;
//! - every vertex strictly inside a segment knows that segment. A subsegment
//!   that is not a whole segment has such an endpoint, so its segment is known
//!   as well.
//!
//! Vertex insertion hands the flags of the edges it replaces to their
//! successors and flips never touch a flagged edge, so the first point needs no
//! bookkeeping outside the triangulation. Subsegments come into being in
//! `recover_segment`, are divided in `split_constrained_edge`, and disappear
//! when `carve` removes the triangles on both sides. Those three also update
//! the set.
//!
//! # Construction
//!
//! 1. Triangulate all vertices (incremental Delaunay).
//! 2. Recover each segment. Walk along it: where the walk meets a vertex, the
//!    segment is split there, and the triangles crossed on the way to that
//!    vertex are replaced by the constrained Delaunay triangulation of the two
//!    polygons they leave (see `channel`). The triangulation is constrained
//!    Delaunay after every segment. No vertex is ever added.
//! 3. Remove what lies outside the domain (see [`CdtDomain`]) and in holes.
//!
//! # References
//!
//! - Chew, L. P. (1989). Constrained Delaunay triangulations. *Algorithmica* 4.
//! - Shewchuk, J. R. & Brown, B. C. (2015). Fast segment insertion and
//!   incremental construction of constrained Delaunay triangulations.
//!   *Computational Geometry* 48(8).

use hashbrown::HashSet;

use crate::application::delaunay::dim2::pslg::vertex::PslgVertexId;
use crate::application::delaunay::dim2::triangulation::bowyer_watson::DelaunayTriangulation;

/// Constrained Delaunay Triangulation.
///
/// Wraps a [`DelaunayTriangulation`] with the segments of a PSLG as constrained
/// edges. It holds the triangles of the domain only: what lies outside the
/// outline or in a hole is not part of it.
///
/// # Theorem — CDT Uniqueness
///
/// **Statement**: Given a valid PSLG (no crossing segments), the CDT is unique
/// up to co-circular degeneracies.  That is, if no four input points are
/// co-circular, the CDT is the unique triangulation that:
/// 1. Contains all constraint segments as edges.
/// 2. Maximises the minimum angle among all such triangulations.
///
/// **Proof sketch**: Among all triangulations containing the constraints, the
/// CDT is obtained by making every non-constrained edge locally Delaunay.
/// The Delaunay criterion (maximize minimum angle) has a unique optimum when
/// no four points are co-circular.
///
/// # Example
///
/// ```rust,no_run
/// use gaia::application::delaunay::{Pslg, Cdt};
///
/// let mut pslg = Pslg::new();
/// let a = pslg.add_vertex(0.0, 0.0);
/// let b = pslg.add_vertex(1.0, 0.0);
/// let c = pslg.add_vertex(0.5, 1.0);
/// pslg.add_segment(a, b);
/// pslg.add_segment(b, c);
/// pslg.add_segment(c, a);
///
/// let cdt = Cdt::from_pslg(&pslg);
/// assert!(cdt.triangulation().is_delaunay());
/// ```
pub struct Cdt {
    /// The underlying triangulation.
    dt: DelaunayTriangulation,
    /// The constrained edges of the mesh (canonical vertex pairs).
    constrained_edges: HashSet<(PslgVertexId, PslgVertexId)>,
    /// For each vertex strictly inside a segment, the endpoints of that
    /// segment. Vertices past the end are inside none.
    segment_through: Vec<Option<(PslgVertexId, PslgVertexId)>>,
}

mod access;
mod channel;
mod construct;
mod domain;
mod recovery;
mod steiner;

pub use domain::CdtDomain;
pub(crate) use steiner::Probe;
