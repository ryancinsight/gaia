//! Bounded, scene-scoped GPU buffer cache for static meshes during repeated camera motion.
//!
//! Caches interleaved `(position, normal)` vertex buffers uploaded to `wgpu`, keyed by an
//! explicit caller-provided `u64` mesh identifier and the shading normal mode (`Flat` vs
//! `Smooth`). Camera transforms, colors, opacity, lighting, culling, and depth flags live
//! purely in uniforms / pipeline state and never invalidate a retained mesh buffer.
//!
//! There is no global state and no pointer-identity caching: callers own the cache (e.g.
//! per renderer / per scene) and must call [`RetainedMeshCache::invalidate_mesh`] or
//! [`RetainedMeshCache::clear`] whenever underlying mesh geometry or normals change.

use std::collections::HashMap;
use std::sync::Arc;

use gaia::application::render::ShadingMode;
use gaia::domain::core::scalar::Real;
use gaia::domain::mesh::IndexedMesh;

use crate::math::{append_colored_mesh_vertices, append_mesh_vertices};

/// Default retained GPU vertex-buffer memory budget (64 MiB).
pub(crate) const DEFAULT_RETAINED_BUDGET_BYTES: u64 = 64 * 1024 * 1024;

/// Cache key pairing an explicit caller-supplied scene-scoped mesh ID with shading and color mode.
///
/// Uses `bool` fields rather than `ShadingMode` directly so hashing does not depend on
/// `ShadingMode` deriving `Hash` in `gaia-mesh`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct RetainedMeshKey {
    mesh_key: u64,
    smooth: bool,
    colored: bool,
}

impl RetainedMeshKey {
    /// Construct a key for an uncolored mesh from a stable scene-scoped `u64` ID and shading mode.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn new(mesh_key: u64, shading: ShadingMode) -> Self {
        Self::new_with_color(mesh_key, shading, false)
    }

    /// Construct a key distinguishing uncolored vs per-vertex-colored variants.
    #[must_use]
    pub(crate) const fn new_with_color(mesh_key: u64, shading: ShadingMode, colored: bool) -> Self {
        let smooth = matches!(shading, ShadingMode::Smooth);
        Self {
            mesh_key,
            smooth,
            colored,
        }
    }
}

/// Handle to a retained static mesh vertex buffer on the GPU.
///
/// Cheap to clone so multiple pending draw commands in one frame can keep shared
/// ownership of the buffer even if a subsequent insert, eviction, or invalidation
/// removes the entry from the cache before the render pass submits.
#[derive(Debug, Clone)]
pub(crate) struct RetainedMesh {
    /// Shared GPU vertex buffer containing interleaved `(position, normal)` vertices.
    pub(crate) buffer: Arc<wgpu::Buffer>,
    /// Number of valid vertices stored starting at byte offset 0.
    pub(crate) vertex_count: u32,
    /// Allocated GPU buffer size in bytes (aligned to `wgpu::COPY_BUFFER_ALIGNMENT`).
    pub(crate) byte_len: u64,
}

#[derive(Debug)]
struct StoreEntry<V> {
    value: V,
    byte_len: u64,
    last_used_tick: u64,
}

/// Bounded LRU map keyed by [`RetainedMeshKey`] with explicit byte accounting.
#[derive(Debug)]
struct BoundedLruStore<V> {
    entries: HashMap<RetainedMeshKey, StoreEntry<V>>,
    total_bytes: u64,
    budget_bytes: u64,
    tick: u64,
}

impl<V: Clone> BoundedLruStore<V> {
    fn new(budget_bytes: u64) -> Self {
        Self {
            entries: HashMap::new(),
            total_bytes: 0,
            budget_bytes,
            tick: 0,
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    fn get(&mut self, key: RetainedMeshKey) -> Option<V> {
        let tick = self.next_tick();
        let entry = self.entries.get_mut(&key)?;
        entry.last_used_tick = tick;
        Some(entry.value.clone())
    }

    fn can_fit(&self, byte_len: u64) -> bool {
        byte_len > 0 && byte_len <= self.budget_bytes
    }

    /// Insert `value` with `byte_len`, evicting least-recently-used entries as needed.
    ///
    /// Returns `false` (leaving existing entries untouched) when `byte_len == 0` or
    /// `byte_len > self.budget_bytes`.
    fn insert(&mut self, key: RetainedMeshKey, value: V, byte_len: u64) -> bool {
        if !self.can_fit(byte_len) {
            return false;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.byte_len);
        }
        self.evict_until_fits(byte_len);
        let tick = self.next_tick();
        self.total_bytes = self.total_bytes.saturating_add(byte_len);
        self.entries.insert(
            key,
            StoreEntry {
                value,
                byte_len,
                last_used_tick: tick,
            },
        );
        true
    }

    /// Evict least-recently-used entries until `total_bytes + incoming_bytes <= budget_bytes`.
    fn evict_until_fits(&mut self, incoming_bytes: u64) {
        while !self.entries.is_empty()
            && self.total_bytes.saturating_add(incoming_bytes) > self.budget_bytes
        {
            let Some((&victim_key, _)) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used_tick)
            else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.byte_len);
            }
        }
    }

    /// Remove all cached shading and color variants for `mesh_key`, returning the count removed.
    fn invalidate_mesh(&mut self, mesh_key: u64) -> usize {
        let mut removed_count = 0_usize;
        for shading in [ShadingMode::Flat, ShadingMode::Smooth] {
            for colored in [false, true] {
                let key = RetainedMeshKey::new_with_color(mesh_key, shading, colored);
                if let Some(removed) = self.entries.remove(&key) {
                    self.total_bytes = self.total_bytes.saturating_sub(removed.byte_len);
                    removed_count += 1;
                }
            }
        }
        removed_count
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }

    fn set_budget_bytes(&mut self, budget_bytes: u64) {
        self.budget_bytes = budget_bytes;
        self.evict_until_fits(0);
    }
}

/// Scene-scoped retained static mesh vertex-buffer cache for [`crate::GpuRenderer`].
///
/// Reuses uploaded `(position, normal)` vertex buffers across camera orbits, zooms,
/// tint/alpha changes, lighting updates, and overlay redraws. Callers must invalidate
/// modified meshes via [`Self::invalidate_mesh`] or clear the cache via [`Self::clear`]
/// on scene/patient switches.
#[derive(Debug)]
pub(crate) struct RetainedMeshCache {
    store: BoundedLruStore<RetainedMesh>,
    staging: Vec<u8>,
}

impl RetainedMeshCache {
    /// Create a cache capped at `budget_bytes` of GPU vertex-buffer memory.
    ///
    /// A budget of `0` disables caching and causes [`Self::get_or_upload`] to return
    /// `Ok(None)` so callers fall back to transient per-frame uploads.
    #[must_use]
    pub(crate) fn new(budget_bytes: u64) -> Self {
        Self {
            store: BoundedLruStore::new(budget_bytes),
            staging: Vec::new(),
        }
    }

    /// Create a cache with [`DEFAULT_RETAINED_BUDGET_BYTES`] (64 MiB).
    #[must_use]
    pub(crate) fn with_default_budget() -> Self {
        Self::new(DEFAULT_RETAINED_BUDGET_BYTES)
    }

    /// Return a cached GPU buffer for `(mesh_key, shading)`, uploading on miss.
    ///
    /// Returns `Ok(None)` without evicting existing entries when the mesh has no
    /// non-degenerate triangles or when its aligned vertex buffer exceeds either the
    /// cache byte budget or `device.limits().max_buffer_size`, allowing the caller to
    /// fall back to the transient staging buffer.
    ///
    /// # Errors
    /// Returns an error string if the staged vertex buffer byte length overflows `u64`.
    pub(crate) fn get_or_upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh_key: u64,
        mesh: &IndexedMesh<Real>,
        shading: ShadingMode,
    ) -> Result<Option<RetainedMesh>, String> {
        self.get_or_upload_colored(device, queue, mesh_key, mesh, None, shading)
    }

    /// Return a cached GPU buffer for `(mesh_key, shading, colored)`, uploading on miss.
    ///
    /// Returns `Ok(None)` without evicting existing entries when the mesh has no
    /// non-degenerate triangles or when its aligned vertex buffer exceeds either the
    /// cache byte budget or `device.limits().max_buffer_size`, allowing the caller to
    /// fall back to the transient staging buffer.
    ///
    /// # Errors
    /// Returns an error string if the staged vertex buffer byte length overflows `u64`.
    pub(crate) fn get_or_upload_colored(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh_key: u64,
        mesh: &IndexedMesh<Real>,
        vertex_colors: Option<&[[u8; 3]]>,
        shading: ShadingMode,
    ) -> Result<Option<RetainedMesh>, String> {
        let active_colors =
            vertex_colors.filter(|c| !c.is_empty() && c.len() == mesh.vertex_count());
        let key = RetainedMeshKey::new_with_color(mesh_key, shading, active_colors.is_some());
        if let Some(hit) = self.store.get(key) {
            return Ok(Some(hit));
        }

        // Bound the CPU scratch buffer too. A transient upload re-packs
        // over-budget geometry once, instead of staging it twice.
        let max_bytes = self
            .store
            .budget_bytes()
            .min(device.limits().max_buffer_size);
        let faces = mesh.faces.as_slice().len();
        if faces == 0
            || (faces as u64).saturating_mul(3 * crate::math::VERTEX_STRIDE as u64) > max_bytes
        {
            return Ok(None);
        }

        self.staging.clear();
        let vertex_count = match active_colors {
            Some(colors) => {
                append_colored_mesh_vertices(mesh, Some(colors), shading, &mut self.staging)
            }
            None => append_mesh_vertices(mesh, shading, &mut self.staging),
        };
        if vertex_count == 0 {
            return Ok(None);
        }

        let aligned_len = aligned_upload_size(self.staging.len())?;
        let max_buf = device.limits().max_buffer_size;
        if aligned_len > max_buf || !self.store.can_fit(aligned_len) {
            return Ok(None);
        }

        let pad_target = usize::try_from(aligned_len)
            .map_err(|_| "aligned vertex buffer size overflows usize".to_string())?;
        if self.staging.len() < pad_target {
            self.staging.resize(pad_target, 0);
        }

        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaia_render_wgpu_retained_mesh"),
            size: aligned_len,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, &self.staging);

        let retained = RetainedMesh {
            buffer: Arc::new(buffer),
            vertex_count,
            byte_len: aligned_len,
        };
        let inserted = self.store.insert(key, retained.clone(), aligned_len);
        debug_assert!(inserted);
        Ok(Some(retained))
    }

    /// Explicitly drop cached `Flat` and `Smooth` buffers for `mesh_key`.
    ///
    /// Call whenever geometry or vertex normals change under an existing key.
    pub(crate) fn invalidate_mesh(&mut self, mesh_key: u64) -> usize {
        self.store.invalidate_mesh(mesh_key)
    }

    /// Drop every cached mesh buffer and reset accounted bytes to zero.
    ///
    /// Call on scene/patient switches or device loss recovery.
    pub(crate) fn clear(&mut self) {
        self.store.clear();
        self.staging.clear();
    }

    /// Update the byte budget, immediately evicting LRU entries if shrinking below usage.
    pub(crate) fn set_budget_bytes(&mut self, budget_bytes: u64) {
        self.store.set_budget_bytes(budget_bytes);
    }

    /// Number of retained `(mesh_key, shading)` buffers currently cached.
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.store.len()
    }

    /// Total GPU buffer bytes currently accounted for by retained entries.
    #[must_use]
    pub(crate) fn total_bytes(&self) -> u64 {
        self.store.total_bytes()
    }

    /// Configured maximum retained GPU memory budget in bytes.
    #[must_use]
    pub(crate) fn budget_bytes(&self) -> u64 {
        self.store.budget_bytes()
    }
}

/// Round a staged byte length up to `wgpu::COPY_BUFFER_ALIGNMENT`.
fn aligned_upload_size(raw_len: usize) -> Result<u64, String> {
    let raw = u64::try_from(raw_len)
        .map_err(|_| "staged vertex buffer size overflows u64".to_string())?;
    let align = wgpu::COPY_BUFFER_ALIGNMENT;
    if align <= 1 {
        return Ok(raw);
    }
    let rem = raw % align;
    if rem == 0 {
        Ok(raw)
    } else {
        raw.checked_add(align - rem)
            .ok_or_else(|| "aligned vertex buffer size overflows u64".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::VERTEX_STRIDE;
    use gaia::domain::core::scalar::{Point3r, Vector3r};

    fn single_triangle() -> IndexedMesh<Real> {
        let mut mesh = IndexedMesh::new();
        let a = mesh.add_vertex_unique(Point3r::new(0.0, 0.0, 0.0), Vector3r::new(0.0, 0.0, 1.0));
        let b = mesh.add_vertex_unique(Point3r::new(1.0, 0.0, 0.0), Vector3r::new(0.0, 0.0, 1.0));
        let c = mesh.add_vertex_unique(Point3r::new(0.0, 1.0, 0.0), Vector3r::new(0.0, 0.0, 1.0));
        mesh.add_face(a, b, c);
        mesh
    }

    #[test]
    fn cache_hits_distinguish_flat_and_smooth_for_same_mesh_key() {
        let mut store = BoundedLruStore::new(1024);
        let k_flat = RetainedMeshKey::new(42, ShadingMode::Flat);
        let k_smooth = RetainedMeshKey::new(42, ShadingMode::Smooth);

        assert_ne!(k_flat, k_smooth);
        assert_eq!(k_flat.mesh_key, 42);
        assert_eq!(k_smooth.mesh_key, 42);

        assert!(store.insert(k_flat, "flat", 120));
        assert!(store.insert(k_smooth, "smooth", 240));
        assert_eq!(store.len(), 2);
        assert_eq!(store.total_bytes(), 360);
        assert_eq!(store.get(k_flat), Some("flat"));
        assert_eq!(store.get(k_smooth), Some("smooth"));
    }

    #[test]
    fn lru_eviction_enforces_byte_budget_and_keeps_recently_used() {
        let mut store = BoundedLruStore::new(300);
        let k1 = RetainedMeshKey::new(1, ShadingMode::Smooth);
        let k2 = RetainedMeshKey::new(2, ShadingMode::Smooth);
        let k3 = RetainedMeshKey::new(3, ShadingMode::Smooth);

        assert!(store.insert(k1, "m1", 100));
        assert!(store.insert(k2, "m2", 100));
        assert!(store.insert(k3, "m3", 100));
        assert_eq!(store.total_bytes(), 300);

        // Touch k1 so k2 becomes the least-recently-used entry.
        assert_eq!(store.get(k1), Some("m1"));

        let k4 = RetainedMeshKey::new(4, ShadingMode::Smooth);
        assert!(store.insert(k4, "m4", 100));
        assert_eq!(store.len(), 3);
        assert_eq!(store.total_bytes(), 300);
        assert_eq!(store.get(k2), None);
        assert_eq!(store.get(k1), Some("m1"));
        assert_eq!(store.get(k3), Some("m3"));
        assert_eq!(store.get(k4), Some("m4"));
    }

    #[test]
    fn oversized_entry_is_skipped_without_evicting_existing_entries() {
        let mut store = BoundedLruStore::new(200);
        let k1 = RetainedMeshKey::new(1, ShadingMode::Flat);
        let k_big = RetainedMeshKey::new(9, ShadingMode::Flat);
        let k_zero = RetainedMeshKey::new(10, ShadingMode::Flat);

        assert!(store.insert(k1, "keep", 150));
        assert!(!store.insert(k_big, "too_big", 201));
        assert!(!store.insert(k_zero, "empty", 0));

        assert_eq!(store.len(), 1);
        assert_eq!(store.total_bytes(), 150);
        assert_eq!(store.get(k1), Some("keep"));
    }

    #[test]
    fn invalidate_mesh_removes_both_shading_modes_and_updates_bytes() {
        let mut store = BoundedLruStore::new(1024);
        let k1_flat = RetainedMeshKey::new(7, ShadingMode::Flat);
        let k1_smooth = RetainedMeshKey::new(7, ShadingMode::Smooth);
        let k2_smooth = RetainedMeshKey::new(8, ShadingMode::Smooth);

        assert!(store.insert(k1_flat, "7f", 100));
        assert!(store.insert(k1_smooth, "7s", 120));
        assert!(store.insert(k2_smooth, "8s", 80));

        assert_eq!(store.invalidate_mesh(7), 2);
        assert_eq!(store.invalidate_mesh(7), 0);
        assert_eq!(store.len(), 1);
        assert_eq!(store.total_bytes(), 80);
        assert_eq!(store.get(k1_flat), None);
        assert_eq!(store.get(k1_smooth), None);
        assert_eq!(store.get(k2_smooth), Some("8s"));
    }

    #[test]
    fn clear_drops_all_entries_and_resets_byte_total() {
        let mut store = BoundedLruStore::new(512);
        assert!(store.insert(RetainedMeshKey::new(1, ShadingMode::Flat), 1_u32, 64));
        assert!(store.insert(RetainedMeshKey::new(2, ShadingMode::Smooth), 2_u32, 96));

        store.clear();
        assert!(store.is_empty());
        assert_eq!(store.len(), 0);
        assert_eq!(store.total_bytes(), 0);
        assert_eq!(store.budget_bytes(), 512);
    }

    #[test]
    fn shrinking_budget_evicts_least_recently_used_entries() {
        let mut store = BoundedLruStore::new(400);
        let k1 = RetainedMeshKey::new(1, ShadingMode::Flat);
        let k2 = RetainedMeshKey::new(2, ShadingMode::Flat);
        let k3 = RetainedMeshKey::new(3, ShadingMode::Flat);

        assert!(store.insert(k1, "oldest", 150));
        assert!(store.insert(k2, "middle", 150));
        assert!(store.insert(k3, "newest", 100));

        store.set_budget_bytes(250);
        assert_eq!(store.budget_bytes(), 250);
        assert_eq!(store.total_bytes(), 250);
        assert_eq!(store.get(k1), None);
        assert_eq!(store.get(k2), Some("middle"));
        assert_eq!(store.get(k3), Some("newest"));
    }

    #[test]
    fn retained_entry_clone_survives_cache_eviction_and_invalidation() {
        let mut store = BoundedLruStore::new(100);
        let k1 = RetainedMeshKey::new(1, ShadingMode::Smooth);
        let k2 = RetainedMeshKey::new(2, ShadingMode::Smooth);

        let shared = Arc::new("gpu_buffer_handle".to_string());
        assert!(store.insert(k1, Arc::clone(&shared), 80));
        let Some(pending_draw_handle) = store.get(k1) else {
            panic!("expected cached handle");
        };

        // Evict k1 via insertion of k2 and also invalidate k1.
        assert!(store.insert(k2, Arc::new("other".to_string()), 80));
        assert_eq!(store.get(k1), None);
        assert_eq!(store.invalidate_mesh(1), 0);

        // Existing draw command handle remains valid until dropped.
        assert_eq!(pending_draw_handle.as_str(), "gpu_buffer_handle");
        assert!(Arc::ptr_eq(&pending_draw_handle, &shared));
    }

    #[test]
    fn staged_mesh_vertex_bytes_align_for_gpu_upload() {
        let mesh = single_triangle();
        let mut staging = Vec::new();
        let vertices = append_mesh_vertices(&mesh, ShadingMode::Smooth, &mut staging);
        assert_eq!(vertices, 3);
        assert_eq!(staging.len(), 3 * VERTEX_STRIDE);

        let aligned = aligned_upload_size(staging.len());
        assert_eq!(aligned, Ok(108));
        assert_eq!(aligned_upload_size(25), Ok(28));
    }

    #[test]
    fn cache_keys_distinguish_colored_and_uncolored_and_invalidate_all_four() {
        let mut store = BoundedLruStore::new(1024);
        let k_flat = RetainedMeshKey::new_with_color(11, ShadingMode::Flat, false);
        let k_flat_c = RetainedMeshKey::new_with_color(11, ShadingMode::Flat, true);
        let k_smooth = RetainedMeshKey::new_with_color(11, ShadingMode::Smooth, false);
        let k_smooth_c = RetainedMeshKey::new_with_color(11, ShadingMode::Smooth, true);
        let k_other = RetainedMeshKey::new_with_color(12, ShadingMode::Smooth, true);

        assert_ne!(k_flat, k_flat_c);
        assert_ne!(k_smooth, k_smooth_c);
        assert!(store.insert(k_flat, "f", 100));
        assert!(store.insert(k_flat_c, "fc", 100));
        assert!(store.insert(k_smooth, "s", 100));
        assert!(store.insert(k_smooth_c, "sc", 100));
        assert!(store.insert(k_other, "other", 100));
        assert_eq!(store.len(), 5);
        assert_eq!(store.total_bytes(), 500);

        assert_eq!(store.invalidate_mesh(11), 4);
        assert_eq!(store.len(), 1);
        assert_eq!(store.total_bytes(), 100);
        assert_eq!(store.get(k_flat), None);
        assert_eq!(store.get(k_flat_c), None);
        assert_eq!(store.get(k_smooth), None);
        assert_eq!(store.get(k_smooth_c), None);
        assert_eq!(store.get(k_other), Some("other"));
    }
}
