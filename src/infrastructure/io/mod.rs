//! Mesh I/O: STL, OBJ, PLY, 3MF, glTF/GLB, DXF, VTK, `OpenFOAM`, and `CFDrs` scheme import.
//!
//! All format modules are built unconditionally: formats with external
//! dependencies (STL, 3MF, VTK, scheme) declare those dependencies directly,
//! and formats with none (OBJ, PLY, glTF, DXF, `OpenFOAM`) need no gate.
//!
//! # Units
//!
//! A writer states the size a mesh has by its
//! [`length_unit`](crate::IndexedMesh::length_unit), as far as the format can:
//!
//! | Format | Unit of its coordinates | Written |
//! |--------|-------------------------|---------|
//! | glTF/GLB, `OpenFOAM` | metre, by definition | converted to metres |
//! | 3MF, DXF | stated in the file | as stored, with the unit of the mesh |
//! | STL, OBJ, PLY, VTK | not stated anywhere | as stored |
//!
//! For the last row the unit has to be agreed on outside the file: call
//! [`convert_to_length_unit`](crate::IndexedMesh::convert_to_length_unit) before
//! writing if the reader expects another one. Readers make a mesh in
//! millimetres; call
//! [`declare_length_unit`](crate::IndexedMesh::declare_length_unit) if the file
//! was in another unit.

/// Field-level primitives shared by the ASCII importers.
///
/// Crate-internal: this is an implementation detail of `obj` and `ply`, not
/// public API.
pub(crate) mod parse;

mod unit_code;

pub mod stl;

pub mod openfoam;

pub mod obj;

pub mod ply;

pub mod gltf_export;

pub mod dxf;

pub mod three_mf;

pub mod vtk;
