//! Substrate (chip body) generation.
//!
//! Creates the outer chip body as a cuboid, with channels subtracted via CSG.
//! Equivalent to blue2mesh's cuboid substrate generation.

use crate::domain::core::error::MeshResult;
use crate::domain::core::index::RegionId;
use crate::domain::core::length_unit::{mesh_point, untyped_point, LengthUnit};
use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::mesh::IndexedMesh;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;

/// Builder for millifluidic chip substrates. All lengths are in millimetres.
pub struct SubstrateBuilder {
    /// Width of the substrate (X dimension, mm).
    pub width: f64,
    /// Depth of the substrate (Y dimension, mm).
    pub depth: f64,
    /// Height of the substrate (Z dimension, mm).
    pub height: f64,
    /// Origin corner (min X, min Y, min Z, mm).
    pub origin: Point3r,
}

impl SubstrateBuilder {
    /// Create a new substrate builder with the given dimensions in millimetres.
    #[must_use]
    pub fn new(width: f64, depth: f64, height: f64) -> Self {
        Self {
            width,
            depth,
            height,
            origin: Point3r::origin(),
        }
    }

    /// Set the origin corner.
    #[must_use]
    pub fn with_origin(mut self, origin: Point3r) -> Self {
        self.origin = origin;
        self
    }

    /// Create a substrate matching the ANSI SBS 96-well plate footprint.
    ///
    /// The XY footprint is always 127.76 × 85.47 mm (SBS standard block dimensions).
    /// `height_mm` sets the chip thickness (Z dimension).
    ///
    /// Channels should be centered at `y = 42.735 mm` (half of 85.47) and
    /// `z = height_mm / 2.0` so they run through the centre of the block.
    #[must_use]
    pub fn well_plate_96(height_mm: f64) -> Self {
        Self::new(127.76, 85.47, height_mm)
    }

    /// Generate the cuboid substrate mesh.
    ///
    /// Produces 12 triangles (2 per face × 6 faces) with outward normals. The
    /// corners are converted from millimetres to the unit of `vertex_pool`.
    pub fn build(&self, vertex_pool: &mut VertexPool, region: RegionId) -> Vec<FaceData> {
        let origin = self.origin;
        let width = self.width;
        let depth = self.depth;
        let height = self.height;

        // 8 corners of the cuboid
        let corners = [
            Point3r::new(origin.x, origin.y, origin.z), // 0: min
            Point3r::new(origin.x + width, origin.y, origin.z), // 1
            Point3r::new(origin.x + width, origin.y + depth, origin.z), // 2
            Point3r::new(origin.x, origin.y + depth, origin.z), // 3
            Point3r::new(origin.x, origin.y, origin.z + height), // 4
            Point3r::new(origin.x + width, origin.y, origin.z + height), // 5
            Point3r::new(origin.x + width, origin.y + depth, origin.z + height), // 6
            Point3r::new(origin.x, origin.y + depth, origin.z + height), // 7
        ]
        .map(|corner| {
            let corner = mesh_point(&corner);
            untyped_point(LengthUnit::MILLIMETRE.convert_point(corner, vertex_pool.length_unit()))
        });

        let normals = [
            Vector3r::new(0.0, 0.0, -1.0), // bottom
            Vector3r::new(0.0, 0.0, 1.0),  // top
            Vector3r::new(0.0, -1.0, 0.0), // front
            Vector3r::new(0.0, 1.0, 0.0),  // back
            Vector3r::new(-1.0, 0.0, 0.0), // left
            Vector3r::new(1.0, 0.0, 0.0),  // right
        ];

        // Face quads (vertex indices into `corners`), each split into 2 triangles.
        // The quad [a,b,c,d] is fan-triangulated as (a,b,c) + (a,c,d).
        // Winding must be CCW when viewed from outside so both triangles agree.
        let face_quads: [([usize; 4], usize); 6] = [
            ([0, 3, 2, 1], 0), // bottom (-Z): 0→3→2→1
            ([4, 5, 6, 7], 1), // top    (+Z): 4→5→6→7
            ([0, 1, 5, 4], 2), // front  (-Y): 0→1→5→4
            ([2, 3, 7, 6], 3), // back   (+Y): 2→3→7→6
            ([0, 4, 7, 3], 4), // left   (-X): 0→4→7→3
            ([1, 2, 6, 5], 5), // right  (+X): 1→2→6→5
        ];

        let mut faces = Vec::with_capacity(12);

        for (quad, normal_idx) in &face_quads {
            let normal = normals[*normal_idx];
            let vids: Vec<_> = quad
                .iter()
                .map(|&ci| vertex_pool.insert_or_weld(corners[ci], normal))
                .collect();

            faces.push(FaceData {
                vertices: [vids[0], vids[1], vids[2]],
                region,
            });
            faces.push(FaceData {
                vertices: [vids[0], vids[2], vids[3]],
                region,
            });
        }

        faces
    }

    /// Build a watertight [`IndexedMesh`] from this substrate definition.
    ///
    /// Creates a fresh `VertexPool` using millifluidic tolerances, assembles
    /// the face soup, and packs it into an `IndexedMesh` ready for CSG operations.
    ///
    /// # Errors
    ///
    /// This constructor is currently infallible and always returns `Ok`.
    pub fn build_indexed(&self) -> MeshResult<IndexedMesh> {
        let mut pool = VertexPool::default_millifluidic();
        let region = RegionId::from_usize(0);
        let faces = self.build(&mut pool, region);

        let mut mesh = IndexedMesh::new();
        // VertexPool assigns sequential IDs 0..N in insertion order.
        // IndexedMesh::add_vertex also assigns sequential IDs — so face vertex
        // references from the pool are valid in the new mesh.
        for (id, vdata) in pool.iter() {
            mesh.add_vertex(pool.position(id), vdata.normal);
        }
        for face in &faces {
            mesh.add_face_with_region(
                face.vertices[0],
                face.vertices[1],
                face.vertices[2],
                face.region,
            );
        }
        mesh.rebuild_edges();
        Ok(mesh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn well_plate_96_has_sbs_dimensions() {
        let b = SubstrateBuilder::well_plate_96(5.0);
        assert!((b.width - 127.76).abs() < 1e-9);
        assert!((b.depth - 85.47).abs() < 1e-9);
        assert!((b.height - 5.0).abs() < 1e-9);
    }

    #[test]
    fn build_indexed_is_watertight() {
        let mut mesh = SubstrateBuilder::well_plate_96(5.0)
            .build_indexed()
            .expect("build_indexed failed");
        assert!(mesh.is_watertight(), "substrate mesh must be watertight");
    }
}
