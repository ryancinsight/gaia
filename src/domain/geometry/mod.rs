//! Geometric primitives, exact predicates, and mesh builders.

pub mod aabb;
pub mod contour;
pub mod direction_set;
pub mod hull;
pub mod isosurface;
pub mod measure;
pub mod normal;
pub mod plane;
pub(crate) mod polygon;
pub mod polyline;
pub mod predicates;
pub mod ray;

pub use aabb::Aabb;
pub use direction_set::UnitSphereDirectionSet;
pub use hull::convex_hull_2d;
pub use normal::{triangle_area_normal, triangle_centroid, triangle_cross, triangle_normal};
pub use plane::Plane;
pub use polyline::{simplify_polyline, Polyline, PolylineError};
pub use predicates::Orientation;
pub use ray::{Ray, RayError};

pub mod nurbs;
pub use nurbs::{NurbsCurve, NurbsSurface, TessellationOptions};

pub mod primitives;
pub mod tpms;
pub use primitives::{
    Antiprism, BiconcaveDisk, Capsule, Cone, Cube, Cuboctahedron, Cylinder, Disk, Dodecahedron,
    Elbow, Ellipsoid, FischerKochCySphere, FrdSphere, Frustum, GeodesicSphere, GyroidSphere,
    HelixSweep, Icosahedron, IwpSphere, LidinoidSphere, LinearSweep, NeoviusSphere, Octahedron,
    Pipe, Pyramid, RevolutionSweep, RoundedCube, SchwarzDSphere, SchwarzPSphere, SerpentineTube,
    SphericalShell, SplitPSphere, StadiumPrism, Tetrahedron, Torus, TruncatedIcosahedron, UvSphere,
};
