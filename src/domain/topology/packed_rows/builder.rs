//! Streaming construction of contiguous row relations.

use super::PackedRows;
use std::collections::TryReserveError;

/// Append complete rows into two growable buffers, then freeze the relation.
///
/// Empty rows, duplicate values and insertion order are preserved. A failed
/// fallible row append restores the previous logical state (capacity may grow).
#[derive(Debug)]
pub struct PackedRowsBuilder<T> {
    offsets: Vec<usize>,
    values: Vec<T>,
}

impl<T> Default for PackedRowsBuilder<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> PackedRowsBuilder<T> {
    /// Create an empty builder for trusted in-memory producers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            offsets: vec![0],
            values: Vec::new(),
        }
    }

    /// Reserve for known row and value counts.
    ///
    /// Callers must bound speculative reserves derived from external inputs.
    ///
    /// # Errors
    ///
    /// Returns a reservation error if either buffer cannot be reserved.
    pub fn try_with_capacity(rows: usize, values: usize) -> Result<Self, TryReserveError> {
        let mut offsets = Vec::new();
        offsets.try_reserve(rows.saturating_add(1))?;
        offsets.push(0);
        let mut data = Vec::new();
        data.try_reserve(values)?;
        Ok(Self {
            offsets,
            values: data,
        })
    }

    /// Reserve space for additional rows.
    ///
    /// # Errors
    ///
    /// Returns a reservation error if the offset buffer cannot grow.
    pub fn try_reserve_rows(&mut self, additional: usize) -> Result<(), TryReserveError> {
        self.offsets.try_reserve(additional)
    }

    /// Append a row from a trusted producer without a per-row allocation.
    ///
    /// # Panics
    ///
    /// Panics if reservation fails. Use the fallible variants at import boundaries.
    pub fn push_row(&mut self, row: impl IntoIterator<Item = T>) {
        self.try_push_row(row)
            .expect("packed-row allocation failed");
    }

    /// Append a row, without trusting its iterator's size hint.
    ///
    /// # Errors
    ///
    /// Returns a reservation error and rolls back a partially appended row.
    pub fn try_push_row(
        &mut self,
        row: impl IntoIterator<Item = T>,
    ) -> Result<(), TryReserveError> {
        self.try_push_results(row.into_iter().map(Ok))
    }

    /// Append a row directly from a fallible producer.
    ///
    /// No per-row temporary buffer is allocated. A producer error or unwind
    /// rolls back the incomplete row, preserving existing values and offsets.
    ///
    /// # Errors
    ///
    /// Returns the first producer error or a converted reservation error.
    pub fn try_push_results<E>(
        &mut self,
        row: impl IntoIterator<Item = Result<T, E>>,
    ) -> Result<(), E>
    where
        E: From<TryReserveError>,
    {
        self.offsets.try_reserve(1)?;
        let start = self.values.len();
        let mut guard = RowRollback {
            values: &mut self.values,
            start,
            committed: false,
        };
        for value in row {
            let value = value?;
            if guard.values.len() == guard.values.capacity() {
                guard.values.try_reserve(1)?;
            }
            guard.values.push(value);
        }
        self.offsets.push(guard.values.len());
        guard.committed = true;
        Ok(())
    }

    /// Append a borrowed row, reserving its exact additional value count once.
    ///
    /// # Errors
    ///
    /// Returns a reservation error without changing the logical state.
    pub fn try_push_slice(&mut self, row: &[T]) -> Result<(), TryReserveError>
    where
        T: Copy,
    {
        self.offsets.try_reserve(1)?;
        self.values.try_reserve(row.len())?;
        self.values.extend_from_slice(row);
        self.offsets.push(self.values.len());
        Ok(())
    }

    /// Freeze the two buffers without revalidating the maintained invariant.
    ///
    /// Boxing may shrink excess capacity; allocator-level OOM during that
    /// shrink is not represented by the fallible append APIs.
    #[must_use]
    pub fn finish(self) -> PackedRows<T> {
        PackedRows {
            offsets: self.offsets.into_boxed_slice(),
            values: self.values.into_boxed_slice(),
        }
    }
}

struct RowRollback<'a, T> {
    values: &'a mut Vec<T>,
    start: usize,
    committed: bool,
}

impl<T> Drop for RowRollback<'_, T> {
    fn drop(&mut self) {
        if !self.committed {
            self.values.truncate(self.start);
        }
    }
}

impl<T, R: IntoIterator<Item = T>> FromIterator<R> for PackedRows<T> {
    fn from_iter<I: IntoIterator<Item = R>>(iter: I) -> Self {
        let mut builder = PackedRowsBuilder::new();
        for row in iter {
            builder.push_row(row);
        }
        builder.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::{PackedRows, PackedRowsBuilder, TryReserveError};

    #[derive(Debug)]
    enum TestError {
        Parse,
        Reserve,
    }

    impl From<TryReserveError> for TestError {
        fn from(_: TryReserveError) -> Self {
            Self::Reserve
        }
    }

    #[test]
    fn append_and_failed_row_are_transactional() {
        let mut builder = PackedRowsBuilder::try_with_capacity(4, 8).expect("reserve");
        builder.try_push_slice(&[3_u32, 1, 3]).expect("row");
        builder.try_push_row([]).expect("empty row");
        let fail = builder.try_push_results([Ok(9), Err(TestError::Parse)]);
        assert!(matches!(fail, Err(TestError::Parse)));
        builder.try_push_row([2]).expect("row after failure");
        assert_eq!(
            builder.finish().into_parts(),
            (vec![0, 3, 3, 4], vec![3, 1, 3, 2])
        );
    }

    #[test]
    fn unwind_rolls_back_row() {
        #[derive(Debug, PartialEq, Eq)]
        struct InjectedUnwind(u32);

        let mut builder = PackedRowsBuilder::new();
        builder.push_row([1_u32]);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            builder.push_row((0..3).inspect(|&i| {
                if i == 2 {
                    std::panic::panic_any(InjectedUnwind(i));
                }
            }));
        }));
        let payload = result.expect_err("the third item must interrupt the row");
        assert_eq!(
            payload.downcast_ref::<InjectedUnwind>(),
            Some(&InjectedUnwind(2))
        );
        builder.push_row([5]);
        assert_eq!(builder.finish().into_parts(), (vec![0, 1, 2], vec![1, 5]));
    }

    #[test]
    fn reserve_failure_preserves_existing_rows() {
        assert!(PackedRowsBuilder::<u32>::try_with_capacity(usize::MAX, 0).is_err());
        let mut builder = PackedRowsBuilder::new();
        builder.push_row([4_u32, 5]);
        assert!(builder.try_reserve_rows(usize::MAX).is_err());
        builder.push_row([6]);
        assert_eq!(
            builder.finish().into_parts(),
            (vec![0, 2, 3], vec![4, 5, 6])
        );
    }

    #[test]
    fn collect_moves_non_copy_values_in_order() {
        let packed: PackedRows<String> = [
            vec![String::from("one"), String::from("two")],
            Vec::new(),
            vec![String::from("three")],
        ]
        .into_iter()
        .collect();
        assert_eq!(packed.offsets(), &[0, 2, 2, 3]);
        assert_eq!(packed.values(), &["one", "two", "three"]);
    }
}
