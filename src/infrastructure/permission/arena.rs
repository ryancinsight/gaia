//! Permissioned arena — a growable pool of `GhostCell`-wrapped elements.
//!
//! This is the building block for vertex/face/edge pools where the data
//! is stored contiguously but access is gated by a branded token.

use super::token::{GhostToken, SharedGhostToken};

/// A contiguous arena of Melinoe-branded values.
///
/// Backed by [`melinoe::BrandedVec`]. Elements are appended and accessed by
/// index or zero-copy slice view. The arena itself can be shared, while
/// reading/writing elements requires a `GhostToken<'brand>`.
pub struct PermissionedArena<'brand, T> {
    elements: melinoe::BrandedVec<'brand, T>,
}

impl<'brand, T> PermissionedArena<'brand, T> {
    /// Create an empty arena.
    #[must_use]
    pub fn new() -> Self {
        Self {
            elements: melinoe::BrandedVec::new(),
        }
    }

    /// Create an arena with pre-allocated capacity.
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            elements: melinoe::BrandedVec::with_capacity(cap),
        }
    }

    /// Number of elements.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.elements.len()
    }

    /// Is the arena empty?
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }

    /// Push a new element, returning its index.
    pub fn push(&mut self, value: T) -> usize {
        let idx = self.elements.len();
        self.elements.push(value);
        idx
    }

    /// View the whole arena as a zero-copy shared slice.
    #[inline]
    #[must_use]
    pub fn as_slice<'a>(&'a self, token: &'a GhostToken<'brand>) -> &'a [T] {
        self.elements.as_slice(&token.inner)
    }

    /// View the whole arena as a zero-copy shared slice using a shared read
    /// token.
    #[inline]
    #[must_use]
    pub fn as_slice_shared<'a>(&'a self, token: SharedGhostToken<'a, 'brand>) -> &'a [T] {
        self.elements.as_slice(token.inner)
    }

    /// View the whole arena as a zero-copy mutable slice.
    #[inline]
    pub fn as_mut_slice<'a>(&'a self, token: &'a mut GhostToken<'brand>) -> &'a mut [T] {
        self.elements.as_mut_slice(&mut token.inner)
    }

    /// Borrow element at `index` immutably.
    ///
    /// # Panics
    /// Panics if `index >= len()`.
    #[inline]
    #[must_use]
    pub fn get<'a>(&'a self, index: usize, token: &'a GhostToken<'brand>) -> &'a T {
        &self.elements.as_slice(&token.inner)[index]
    }

    /// Borrow element at `index` immutably using a shared read token.
    ///
    /// # Panics
    /// Panics if `index >= len()`.
    #[inline]
    #[must_use]
    pub fn get_shared<'a>(&'a self, index: usize, token: SharedGhostToken<'a, 'brand>) -> &'a T {
        &self.elements.as_slice(token.inner)[index]
    }

    /// Borrow element at `index` mutably.
    ///
    /// # Panics
    /// Panics if `index >= len()`.
    #[inline]
    pub fn get_mut<'a>(&'a self, index: usize, token: &'a mut GhostToken<'brand>) -> &'a mut T {
        &mut self.elements.as_mut_slice(&mut token.inner)[index]
    }

    /// Try to borrow element at `index` immutably.
    #[inline]
    #[must_use]
    pub fn try_get<'a>(&'a self, index: usize, token: &'a GhostToken<'brand>) -> Option<&'a T> {
        self.elements.as_slice(&token.inner).get(index)
    }

    /// Try to borrow element at `index` immutably using a shared read token.
    #[inline]
    #[must_use]
    pub fn try_get_shared<'a>(
        &'a self,
        index: usize,
        token: SharedGhostToken<'a, 'brand>,
    ) -> Option<&'a T> {
        self.elements.as_slice(token.inner).get(index)
    }

    /// Iterate over all elements immutably.
    pub fn iter<'a>(
        &'a self,
        token: &'a GhostToken<'brand>,
    ) -> impl Iterator<Item = &'a T> + use<'a, 'brand, T> {
        self.elements.as_slice(&token.inner).iter()
    }

    /// Iterate with indices.
    pub fn iter_enumerated<'a>(
        &'a self,
        token: &'a GhostToken<'brand>,
    ) -> impl Iterator<Item = (usize, &'a T)> + use<'a, 'brand, T> {
        self.elements.as_slice(&token.inner).iter().enumerate()
    }

    /// Clear all elements.
    pub fn clear(&mut self) {
        self.elements.clear();
    }

    /// Reserve additional capacity.
    pub fn reserve(&mut self, additional: usize) {
        self.elements.reserve(additional);
    }

    /// Consume the arena and return the owned values without copying.
    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.elements.into_vec()
    }
}

impl<T> From<Vec<T>> for PermissionedArena<'_, T> {
    #[inline]
    fn from(values: Vec<T>) -> Self {
        Self {
            elements: melinoe::BrandedVec::from(values),
        }
    }
}

impl<T> Default for PermissionedArena<'_, T> {
    fn default() -> Self {
        Self::new()
    }
}

/// Uniform, `Copy`, token-gated access to a [`PermissionedArena`].
///
/// The arena exposes [`as_slice`](PermissionedArena::as_slice) for the exclusive
/// [`GhostToken`] and [`as_slice_shared`](PermissionedArena::as_slice_shared)
/// for the [`SharedGhostToken`] permit.  Any generic traversal that must run
/// under both permits — the BVH query loop, for instance — otherwise has to be
/// written twice, once per accessor.  `TokenAccess` unifies the two behind a
/// single method so the traversal body is monomorphised once and driven by
/// whichever permit the caller holds.
pub(crate) trait TokenAccess<'brand>: Copy {
    /// View the entire arena as a zero-copy shared slice.
    fn as_slice<'a, T>(self, arena: &'a PermissionedArena<'brand, T>) -> &'a [T]
    where
        Self: 'a;
}

impl<'brand> TokenAccess<'brand> for &GhostToken<'brand> {
    #[inline]
    fn as_slice<'a, T>(self, arena: &'a PermissionedArena<'brand, T>) -> &'a [T]
    where
        Self: 'a,
    {
        arena.as_slice(self)
    }
}

impl<'brand> TokenAccess<'brand> for SharedGhostToken<'_, 'brand> {
    #[inline]
    fn as_slice<'a, T>(self, arena: &'a PermissionedArena<'brand, T>) -> &'a [T]
    where
        Self: 'a,
    {
        arena.as_slice_shared(self)
    }
}
