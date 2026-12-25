//! `Cdt` constructors: Delaunay build plus full constraint enforcement.

use super::{Cdt, CdtDomain};
use crate::application::delaunay::dim2::pslg::graph::Pslg;
use crate::application::delaunay::dim2::pslg::graph::PslgValidationError;
use crate::application::delaunay::dim2::triangulation::bowyer_watson::DelaunayTriangulation;
use hashbrown::HashSet;

impl Cdt {
    /// Build the CDT of the domain that a PSLG outlines.
    ///
    /// 1. Builds the Delaunay triangulation of all PSLG vertices.
    /// 2. Recovers every segment as a chain of constrained edges. Vertices on
    ///    the interior of a segment split it.
    /// 3. Removes the triangles outside the domain and in holes. The domain is
    ///    [`CdtDomain::Enclosed`]; [`Self::try_from_pslg_in`] takes others.
    ///
    /// # Panics
    ///
    /// Panics if the PSLG contains non-finite vertex or hole-seed coordinates,
    /// coincident vertices, degenerate/duplicate segments, out-of-range
    /// endpoints, or segment intersections. Use
    /// [`try_from_pslg`](Self::try_from_pslg) for fallible construction.
    #[must_use]
    #[track_caller]
    pub fn from_pslg(pslg: &Pslg) -> Self {
        Self::try_from_pslg(pslg)
            .unwrap_or_else(|err| panic!("Invalid PSLG for CDT construction: {err}"))
    }

    /// Build a CDT from a PSLG with validation.
    ///
    /// Returns an error if the PSLG contains invalid coordinates, coincident
    /// vertices, degenerate/duplicate segments, out-of-range segment
    /// endpoints, or segment intersections.
    ///
    /// # Errors
    ///
    /// Returns [`PslgValidationError::NonFiniteVertex`] if any vertex or
    /// hole-seed coordinate is NaN or infinite,
    /// [`PslgValidationError::CoincidentVertices`] if two vertices collapse
    /// within tolerance, and the corresponding segment validation variants
    /// for out-of-range endpoints, degenerate segments, duplicate segments, or
    /// intersecting constraints.
    pub fn try_from_pslg(pslg: &Pslg) -> Result<Self, PslgValidationError> {
        Self::try_from_pslg_in(pslg, CdtDomain::default())
    }

    /// Build a CDT that covers `domain`, less the holes of the PSLG.
    ///
    /// # Errors
    ///
    /// The same as [`Self::try_from_pslg`].
    ///
    /// # Example
    ///
    /// ```
    /// use gaia::application::delaunay::{Cdt, CdtDomain, Pslg};
    ///
    /// // An L of three unit squares.
    /// let mut pslg = Pslg::new();
    /// let corners = [(0., 0.), (2., 0.), (2., 1.), (1., 1.), (1., 2.), (0., 2.)]
    ///     .map(|(x, y)| pslg.add_vertex(x, y));
    /// for i in 0..6 {
    ///     pslg.add_segment(corners[i], corners[(i + 1) % 6]);
    /// }
    ///
    /// let inside = Cdt::try_from_pslg(&pslg)?;
    /// assert_eq!(inside.triangulation().triangle_count(), 4);
    /// let hull = Cdt::try_from_pslg_in(&pslg, CdtDomain::ConvexHull)?;
    /// assert_eq!(hull.triangulation().triangle_count(), 5);
    /// # Ok::<(), gaia::application::delaunay::PslgValidationError>(())
    /// ```
    pub fn try_from_pslg_in(pslg: &Pslg, domain: CdtDomain) -> Result<Self, PslgValidationError> {
        pslg.validate()?;

        let mut cdt = Self {
            dt: DelaunayTriangulation::from_vertices(pslg.vertices()),
            constrained_edges: HashSet::with_capacity(pslg.segments().len()),
            segment_through: Vec::new(),
        };
        let ends = pslg.segments().iter().map(|s| (s.start, s.end));
        cdt.recover_segments(ends);
        cdt.carve(domain, pslg.holes());
        Ok(cdt)
    }
}
