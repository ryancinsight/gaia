//! Contiguous rows addressed by an offset table — the stack's one CSR shape.
//!
//! A relation that maps an entity id to a variable-length list of items is
//! stored here as **one offset table plus one contiguous value buffer**:
//! row `r` occupies `values[offsets[r]..offsets[r + 1]]`. Rows are therefore
//! a slice walk rather than a pointer chase, and `G` rows cost two allocations
//! rather than one `Vec` header *and* one heap allocation per row.
//!
//! # Why one type rather than one per caller
//!
//! [`AdjacencyGraph`](super::AdjacencyGraph) built this shape first for its
//! vertex→vertex, vertex→face and face→face relations, and the mesh repair
//! paths need the same shape for their component grouping, boundary-loop
//! tracing, and connected-component output. Two hand-rolled
//! copies of a counting-sort layout drift apart at the first fix (the exact
//! capacity invariant below is the kind that gets dropped in a copy), so the
//! storage lives here and both callers share it.
//!
//! # Construction contract
//!
//! [`PackedRows::from_counts`] takes the exact length of every row and returns
//! the storage together with one write cursor per row. [`PackedRows::write`]
//! then fills the buffer in row order. The two passes together are a counting
//! sort: `O(rows + items)` time, `O(rows + items)` space, no growth
//! reallocation, and no `Vec` header per row.
//!
//! # Invariant — exact row capacity
//!
//! `write` never grows a row. It asserts that the cursor for `row` is still
//! below `offsets[row + 1]`, so a caller that writes more items into a row than
//! it declared panics in debug builds instead of silently overwriting the next
//! row. A row's `counts` argument is a promise, and this is where it is
//! checked.
//!
//! When row lengths are only known as the rows are produced (a traversal that
//! emits one loop or component at a time), the producer appends to a value
//! `Vec` and an offset `Vec` directly and hands both to
//! [`PackedRows::try_from_parts`], which checks the offset table once.
//! External streaming producers can instead use [`PackedRowsBuilder`].

/// Contiguous rows addressed by an offset table.
///
/// The row count is `offsets.len() - 1`; row `r` occupies
/// `values[offsets[r]..offsets[r + 1]]`. The generic storage is independent of
/// mesh scalar precision and is instantiated only for the index types its
/// callers store.
///
/// Iterating `&PackedRows<T>` yields each row as a `&[T]` in row order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedRows<T> {
    offsets: Box<[usize]>,
    values: Box<[T]>,
}

mod builder;

pub use builder::PackedRowsBuilder;

/// Invalid offset table supplied to [`PackedRows::try_from_parts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedRowsError {
    /// Missing initial zero sentinel.
    MissingOffset,
    /// Initial offset is not zero.
    NonZeroStart {
        /// Actual first offset.
        actual: usize,
    },
    /// An offset is smaller than its predecessor.
    DecreasingOffset {
        /// Index of the decreasing offset.
        index: usize,
        /// Previous offset.
        previous: usize,
        /// Actual offset.
        actual: usize,
    },
    /// The terminal offset does not equal the number of values.
    EndMismatch {
        /// Actual terminal offset.
        offset: usize,
        /// Number of stored values.
        values: usize,
    },
}

impl std::fmt::Display for PackedRowsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::MissingOffset => write!(f, "offset table is empty"),
            Self::NonZeroStart { actual } => write!(f, "first offset {actual} is not zero"),
            Self::DecreasingOffset {
                index,
                previous,
                actual,
            } => {
                write!(f, "offset {index} decreases from {previous} to {actual}")
            }
            Self::EndMismatch { offset, values } => {
                write!(f, "final offset {offset} differs from value count {values}")
            }
        }
    }
}

impl std::error::Error for PackedRowsError {}

impl<T> Default for PackedRows<T> {
    fn default() -> Self {
        Self {
            offsets: Box::new([0]),
            values: Box::new([]),
        }
    }
}

impl<T: Copy + Default> PackedRows<T> {
    /// Allocate one value buffer from exact row capacities and return cursors
    /// positioned at each row's start.
    pub(crate) fn from_counts(counts: Vec<usize>) -> (Self, Vec<usize>) {
        let mut offsets = Vec::with_capacity(counts.len() + 1);
        offsets.push(0);

        let mut total = 0usize;
        for count in counts {
            total = total
                .checked_add(count)
                .expect("invariant: packed-row storage size fits usize");
            offsets.push(total);
        }

        let cursors = offsets[..offsets.len() - 1].to_vec();
        let values = vec![T::default(); total].into_boxed_slice();

        (
            Self {
                offsets: offsets.into_boxed_slice(),
                values,
            },
            cursors,
        )
    }

    /// Write the next value in a row during the fill pass.
    #[inline]
    pub(crate) fn write(&mut self, cursors: &mut [usize], row: usize, value: T) {
        let cursor = cursors.get_mut(row).expect("invariant: packed row exists");
        let end = *self
            .offsets
            .get(row + 1)
            .expect("invariant: packed row end exists");
        let index = *cursor;
        debug_assert!(index < end, "invariant: packed row capacity is exact");
        *self
            .values
            .get_mut(index)
            .expect("invariant: packed row has remaining capacity") = value;
        *cursor = index + 1;
    }
}

impl<T> PackedRows<T> {
    /// Pack owned rows in their original order, moving their values.
    ///
    /// Rows can be arrays, vectors, or boxed slices. Empty rows, duplicate
    /// entries, and each row's ordering are preserved.
    ///
    /// # Panics
    ///
    /// Panics if the row lengths cannot be represented by one contiguous buffer.
    #[must_use]
    pub fn from_rows<R>(rows: Vec<R>) -> Self
    where
        R: AsRef<[T]> + IntoIterator<Item = T>,
    {
        let total = rows
            .iter()
            .try_fold(0usize, |total, row| total.checked_add(row.as_ref().len()))
            .expect("packed rows exceed addressable length");
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        let mut values = Vec::with_capacity(total);
        offsets.push(0);

        for row in rows {
            values.extend(row);
            offsets.push(values.len());
        }

        Self {
            offsets: offsets.into_boxed_slice(),
            values: values.into_boxed_slice(),
        }
    }

    /// Return the row offsets and the flat values without copying either buffer.
    #[must_use]
    pub fn into_parts(self) -> (Vec<usize>, Vec<T>) {
        (self.offsets.into_vec(), self.values.into_vec())
    }

    /// Adopt rows already laid out by a producer that appended them in order.
    ///
    /// `offsets` starts at `0`, never decreases, and ends at `values.len()`;
    /// row `r` is `values[offsets[r]..offsets[r + 1]]`.
    ///
    /// # Panics
    ///
    /// Panics when `offsets` violates that layout, since every later row slice
    /// would otherwise be wrong or out of bounds.
    pub(crate) fn from_parts(offsets: Vec<usize>, values: Vec<T>) -> Self {
        Self::try_from_parts(offsets, values).expect("invariant: valid packed rows")
    }

    /// Adopt an offset table and flat values after validating their layout.
    ///
    /// The table starts at zero, is non-decreasing, and ends at the value
    /// count. Repeated offsets represent empty rows; `[0]` is the empty
    /// relation. The buffers are adopted without element-wise copies,
    /// although boxing may shrink excess capacity.
    ///
    /// # Errors
    ///
    /// Returns a layout error if any of these invariants is violated.
    pub fn try_from_parts(offsets: Vec<usize>, values: Vec<T>) -> Result<Self, PackedRowsError> {
        let first = *offsets.first().ok_or(PackedRowsError::MissingOffset)?;
        if first != 0 {
            return Err(PackedRowsError::NonZeroStart { actual: first });
        }
        for (i, pair) in offsets.windows(2).enumerate() {
            if pair[0] > pair[1] {
                return Err(PackedRowsError::DecreasingOffset {
                    index: i + 1,
                    previous: pair[0],
                    actual: pair[1],
                });
            }
        }
        let last = offsets[offsets.len() - 1];
        if last != values.len() {
            return Err(PackedRowsError::EndMismatch {
                offset: last,
                values: values.len(),
            });
        }
        Ok(Self {
            offsets: offsets.into_boxed_slice(),
            values: values.into_boxed_slice(),
        })
    }

    /// Return a row, or an empty slice for an out-of-range ID.
    #[inline]
    #[must_use]
    pub fn get(&self, row: usize) -> &[T] {
        let Some(next) = row.checked_add(1) else {
            return &[];
        };

        match (self.offsets.get(row), self.offsets.get(next)) {
            (Some(&start), Some(&end)) => &self.values[start..end],
            _ => &[],
        }
    }

    /// Number of rows in the packed relation.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Whether the relation has no rows.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Iterate the rows in order, each as a contiguous slice.
    #[inline]
    #[must_use]
    pub fn iter(&self) -> Rows<'_, T> {
        Rows {
            bounds: self.offsets.windows(2),
            values: &self.values,
        }
    }

    /// The row offsets: `values[offsets()[r]..offsets()[r + 1]]` is row `r`.
    ///
    /// Exposed so a caller can index a *second* buffer laid out by the same
    /// partition (the component grouping keeps prepared face geometry beside
    /// its face indices) without duplicating the offset table.
    #[inline]
    #[must_use]
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// The flat value buffer, in row order.
    #[inline]
    #[must_use]
    pub fn values(&self) -> &[T] {
        &self.values
    }
}

impl<T> std::ops::Index<usize> for PackedRows<T> {
    type Output = [T];

    /// Row `row`; panics when `row >= self.len()`, as slice indexing does.
    #[inline]
    fn index(&self, row: usize) -> &[T] {
        &self.values[self.offsets[row]..self.offsets[row + 1]]
    }
}

impl<'rows, T> IntoIterator for &'rows PackedRows<T> {
    type Item = &'rows [T];
    type IntoIter = Rows<'rows, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Row iterator over a [`PackedRows`], yielding each row as a slice.
#[derive(Debug, Clone)]
pub struct Rows<'rows, T> {
    bounds: std::slice::Windows<'rows, usize>,
    values: &'rows [T],
}

impl<'rows, T> Iterator for Rows<'rows, T> {
    type Item = &'rows [T];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let bounds = self.bounds.next()?;
        Some(&self.values[bounds[0]..bounds[1]])
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.bounds.size_hint()
    }
}

impl<T> ExactSizeIterator for Rows<'_, T> {}

impl<T: Copy + Ord> PackedRows<T> {
    /// Sort and deduplicate every row, compacting the value buffer in place.
    pub(crate) fn sort_dedup(&mut self) {
        let row_count = self.len();
        let mut offsets = Vec::with_capacity(row_count + 1);
        offsets.push(0);
        let mut compacted = 0usize;

        for row in 0..row_count {
            let start = self.offsets[row];
            let end = self.offsets[row + 1];
            let unique_len = {
                let row_values = &mut self.values[start..end];
                row_values.sort_unstable();
                dedup_sorted(row_values)
            };

            if compacted != start {
                self.values
                    .copy_within(start..start + unique_len, compacted);
            }
            compacted += unique_len;
            offsets.push(compacted);
        }

        let values = std::mem::replace(&mut self.values, Vec::<T>::new().into_boxed_slice());
        let mut values = values.into_vec();
        values.truncate(compacted);
        self.values = values.into_boxed_slice();
        self.offsets = offsets.into_boxed_slice();
    }
}

/// Return the unique prefix length of a sorted slice while compacting it.
fn dedup_sorted<T: Copy + Eq>(values: &mut [T]) -> usize {
    let mut unique_len = 0usize;
    for read in 0..values.len() {
        if unique_len == 0 || values[read] != values[unique_len - 1] {
            if read != unique_len {
                values.swap(read, unique_len);
            }
            unique_len += 1;
        }
    }
    unique_len
}

#[cfg(test)]
mod tests {
    use super::{PackedRows, PackedRowsError};

    #[test]
    fn checked_parts_preserve_empty_rows_and_duplicates() {
        let packed = PackedRows::try_from_parts(vec![0, 0, 3, 3, 4], vec![2, 1, 2, 0])
            .expect("valid layout");
        assert_eq!(packed.offsets(), &[0, 0, 3, 3, 4]);
        assert_eq!(packed.values(), &[2, 1, 2, 0]);
        assert_eq!(
            packed.iter().collect::<Vec<_>>(),
            vec![&[][..], &[2, 1, 2][..], &[][..], &[0][..]]
        );
        assert_eq!(PackedRows::<u32>::default().into_parts(), (vec![0], vec![]));
    }

    #[test]
    fn checked_parts_reject_invalid_layouts() {
        assert_eq!(
            PackedRows::<u32>::try_from_parts(vec![], vec![]),
            Err(PackedRowsError::MissingOffset)
        );
        assert_eq!(
            PackedRows::try_from_parts(vec![1, 1], vec![0]),
            Err(PackedRowsError::NonZeroStart { actual: 1 })
        );
        assert_eq!(
            PackedRows::try_from_parts(vec![0, 2, 1], vec![0]),
            Err(PackedRowsError::DecreasingOffset {
                index: 2,
                previous: 2,
                actual: 1,
            })
        );
        assert_eq!(
            PackedRows::try_from_parts(vec![0, 2], vec![0]),
            Err(PackedRowsError::EndMismatch {
                offset: 2,
                values: 1,
            })
        );
        assert!(PackedRows::try_from_parts(vec![0], vec![1]).is_err());
    }

    #[test]
    fn pack_owned_rows_preserves_order_empty_rows_and_duplicates() {
        let rows = PackedRows::from_rows(vec![vec![3, 1, 3], vec![], vec![2]]);
        assert_eq!(rows.get(0), &[3, 1, 3]);
        assert!(rows.get(1).is_empty());
        assert_eq!(rows.get(2), &[2]);
        assert_eq!(rows.into_parts(), (vec![0, 3, 3, 4], vec![3, 1, 3, 2]));
        assert_eq!(
            PackedRows::<usize>::from_rows(Vec::<[usize; 0]>::new()).into_parts(),
            (vec![0], vec![])
        );
        let arrays = PackedRows::from_rows(vec![[1, 2], [3, 4]]);
        assert_eq!(arrays.into_parts(), (vec![0, 2, 4], vec![1, 2, 3, 4]));
    }
}
