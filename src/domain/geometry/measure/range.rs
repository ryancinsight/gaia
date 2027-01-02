//! Evaluate the projected shoelace sums directly. Rounding an edge first
//! can discard a small offset before two enormous products cancel.
use crate::domain::core::scalar::Scalar;
use leto::geometry::Point3;

/// A nonzero value is m × 2^e with 1/2 ≤ |m| < 1. Exponents of two
/// binary64 factors, their residues and a six-term sum fit easily in i32.
#[derive(Clone, Copy)]
struct Binary<T> {
    m: T,
    e: i32,
}

impl<T: Scalar> Binary<T> {
    fn normalized(value: T, shift: i32) -> Self {
        let e = value.binary_exponent().map_or(0, |power| power + 1);
        Self {
            m: value.scale_binary(-e),
            e: e + shift,
        }
    }

    /// `FastTwoSum` in a common binade, returning the sum and exact residual.
    /// When alignment underflows, the smaller addend is below half an ulp
    /// and the unchanged sum branch retains its original exponent.
    fn add(self, rhs: Self) -> (Self, Self) {
        if self.m == T::ZERO {
            return (rhs, self);
        }
        if rhs.m == T::ZERO {
            return (self, rhs);
        }
        let (large, small) = if self.e > rhs.e || (self.e == rhs.e && self.m.abs() >= rhs.m.abs()) {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let aligned = small.m.scale_binary(small.e - large.e);
        let sum = large.m + aligned;
        if sum == large.m {
            return (large, small);
        }
        let error = aligned - (sum - large.m);
        (
            Self::normalized(sum, large.e),
            Self::normalized(error, large.e),
        )
    }
}

/// Grow a nonoverlapping expansion in increasing magnitude. Each addition
/// emits at most one low part per old term and one final carry. Six products
/// split by fused multiply-add therefore need at most twelve stack slots.
struct Expansion<T> {
    parts: [Binary<T>; 12],
    len: usize,
}

impl<T: Scalar> Expansion<T> {
    fn new() -> Self {
        Self {
            parts: [Binary { m: T::ZERO, e: 0 }; 12],
            len: 0,
        }
    }

    fn estimate(&self) -> Binary<T> {
        self.parts[..self.len]
            .iter()
            .fold(Binary { m: T::ZERO, e: 0 }, |sum, &term| sum.add(term).0)
    }

    fn push(&mut self, mut carry: Binary<T>) {
        let mut written = 0;
        for index in 0..self.len {
            let (sum, error) = carry.add(self.parts[index]);
            if error.m != T::ZERO {
                self.parts[written] = error;
                written += 1;
            }
            carry = sum;
        }
        if carry.m != T::ZERO {
            self.parts[written] = carry;
            written += 1;
        }
        self.len = written;
    }

    fn product(&mut self, x: Binary<T>, y: Binary<T>) {
        // Nonzero mantissa products have magnitude in [1/4, 1). Their
        // rounding residuals fit in the native format without underflow.
        let hi = x.m * y.m;
        let lo = x.m.scalar_fmadd(y.m, -hi);
        self.push(Binary::normalized(lo, x.e + y.e));
        self.push(Binary::normalized(hi, x.e + y.e));
    }
}

fn projected<T: Scalar>(points: &[[Binary<T>; 3]; 3], i: usize, j: usize) -> Binary<T> {
    let mut det = Expansion::new();
    for (start, end) in [(0, 1), (1, 2), (2, 0)] {
        det.product(points[start][i], points[end][j]);
        let neg = points[start][j];
        det.product(Binary { m: -neg.m, ..neg }, points[end][i]);
    }
    det.estimate()
}

#[cold]
pub(super) fn area<T: Scalar>(a: &Point3<T>, b: &Point3<T>, c: &Point3<T>, nonfinite: T) -> T {
    let vertices = [a, b, c];
    if vertices
        .iter()
        .any(|p| p.coords().as_array().iter().any(|x| !x.is_finite()))
    {
        return nonfinite;
    }
    let points = vertices.map(|p| p.coords().as_array().map(|x| Binary::normalized(x, 0)));
    let components = [(1, 2), (2, 0), (0, 1)].map(|(i, j)| projected(&points, i, j));
    let mut squares = Expansion::new();
    for component in components {
        squares.product(component, component);
    }
    // For the estimated squared norm m·2^(2q+r), r ∈ {0,1}, the area
    // is sqrt(m·2^r)·2^(q-1). The radicand is zero or in [1/2,2).
    // No division by the largest component or overflowing doubled area.
    let estimate = squares.estimate();
    let q = estimate.e.div_euclid(2);
    estimate
        .m
        .scale_binary(estimate.e.rem_euclid(2))
        .sqrt()
        .scale_binary(q - 1)
}
