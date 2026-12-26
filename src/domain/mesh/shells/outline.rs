//! Where a shell lies: a box along its own axes, and points that stand for it.

use super::rays::Surface;
use super::Shape;
use crate::domain::core::scalar::{Point3r, Scalar, Vector3r};
use crate::domain::geometry::normal::triangle_centroid;
use eunomia::FloatElement;

/// Sides of the box of a shell: up and down each axis.
const SIDES: usize = 6;

/// Cells that the directions on each side are divided into.
const CELLS: usize = 9;

/// Of all cells, those with the largest area that are looked at.
const FLATS: usize = 6;

/// Steps of the iteration for the axes. Each brings them closer by the ratio of
/// the squares of two extents: 1e-5 in all for a rod twice as long as wide. If
/// the extents are about the same, any axis is as good.
const AXIS_STEPS: usize = 8;

/// A box around a shell that is turned with it.
///
/// Its axes are the principal axes of the corners, from the longest to the
/// shortest. So the box of a long rod is narrow in any position, unlike its
/// [`Aabb`](super::Aabb), and its ends are what faces along the first axis.
pub(super) struct Outline {
    /// Points are measured from here in units of the size of the shell, so that
    /// no product leaves the range of `f64`.
    origin: Point3r,
    unit: f64,
    axes: [Vector3r; 3],
    /// Extents along the axes in these units.
    spans: [(f64, f64); 3],
}

impl Outline {
    pub(super) fn of<T: Scalar>(surface: &Surface<'_, T>, shape: &Shape) -> Self {
        let (origin, unit) = (shape.bounds.min, shape.unit());
        let points = || {
            let corners = surface
                .members
                .iter()
                .flat_map(|&face| surface.corners(face));
            corners.map(|corner| (corner - origin) * unit)
        };
        let mut sum = Vector3r::zeros();
        let mut moments = [Vector3r::zeros(); 3];
        for point in points() {
            sum += point;
            for (axis, moment) in moments.iter_mut().enumerate() {
                *moment += point * point[axis];
            }
        }
        let count = f64::from_count(3 * surface.members.len());
        let mean = sum / count;
        for (axis, moment) in moments.iter_mut().enumerate() {
            *moment = *moment / count - mean * mean[axis];
        }
        let long = principal_axis(&moments, Vector3r::zeros());
        let wide = principal_axis(&moments, long);
        let axes = [long, wide, long.cross(wide)];
        let mut spans = [(f64::INFINITY, f64::NEG_INFINITY); 3];
        for point in points() {
            for (span, axis) in spans.iter_mut().zip(axes) {
                let along = point.dot(axis);
                *span = (span.0.min(along), span.1.max(along));
            }
        }
        Self {
            origin,
            unit,
            axes,
            spans,
        }
    }

    /// The second largest extent: the diameter of a rod and of a disc.
    pub(super) fn width(&self) -> f64 {
        let mut widths = self.spans.map(|(low, high)| high - low);
        widths.sort_unstable_by(f64::total_cmp);
        widths[1] / self.unit
    }

    /// Whether a point is in the box or within `slack` of its sides.
    pub(super) fn holds(&self, point: Point3r, slack: f64) -> bool {
        let point = (point - self.origin) * self.unit;
        let slack = slack * self.unit;
        self.spans
            .iter()
            .zip(self.axes)
            .all(|(&(low, high), axis)| {
                let along = point.dot(axis);
                low - slack <= along && along <= high + slack
            })
    }

    /// Points on the faces that are most likely to be clear of a body that this
    /// one touches, if only at the ends of a pin in a hole: at most
    /// [`SIDES`]` + `[`FLATS`].
    ///
    /// Faces are sorted by the direction that they look to, 3 x 3 cells on each
    /// side of the box. On each side the cell with the largest area is chosen,
    /// which finds the ends of a long pin, and then the cells with the largest
    /// areas of all, which finds those of a short one. Of the centres, corners
    /// and edges of the faces in a cell, the point nearest to the middle of all
    /// of them is taken.
    ///
    /// Also returns the area of the shell for [`Self::scatter`].
    pub(super) fn landmarks<T: Scalar>(&self, surface: &Surface<'_, T>) -> (Vec<Point3r>, f64) {
        let cell_of = |normal: Vector3r| {
            let normal = self.axes.map(|axis| normal.dot(axis));
            let axis = (1..3).fold(0, |most, axis| {
                if normal[axis].abs() > normal[most].abs() {
                    axis
                } else {
                    most
                }
            });
            let third = |x: f64| match 3.0 * x / normal[axis].abs() {
                x if x < -1.0 => 0,
                x if x > 1.0 => 2,
                _ => 1,
            };
            let side = 2 * axis + usize::from(normal[axis] < 0.0);
            CELLS * side + 3 * third(normal[(axis + 1) % 3]) + third(normal[(axis + 2) % 3])
        };
        let centre = |face: u32| {
            let [a, b, c] = surface.corners(face);
            triangle_centroid(&a, &b, &c)
        };
        let mut cells = [(0.0_f64, Vector3r::zeros()); SIDES * CELLS];
        for &face in surface.members {
            let normal = self.area_normal(surface, face);
            let area = normal.norm_squared().sqrt();
            let cell = &mut cells[cell_of(normal)];
            cell.0 += area;
            cell.1 += (centre(face) - self.origin) * (area * self.unit);
        }

        let mut ranked: Vec<usize> = (0..cells.len()).filter(|&i| cells[i].0 > 0.0).collect();
        ranked.sort_by(|&a, &b| cells[b].0.total_cmp(&cells[a].0));
        let mut is_chosen = [false; SIDES * CELLS];
        for side in 0..SIDES {
            if let Some(&cell) = ranked.iter().find(|&&cell| cell / CELLS == side) {
                is_chosen[cell] = true;
            }
        }
        for &cell in ranked.iter().take(FLATS) {
            is_chosen[cell] = true;
        }

        let mut landmarks = [None::<(f64, Point3r)>; SIDES * CELLS];
        for &face in surface.members {
            let cell = cell_of(self.area_normal(surface, face));
            if !is_chosen[cell] {
                continue;
            }
            let (area, moment) = cells[cell];
            let middle = moment / area;
            let [a, b, c] = surface.corners(face);
            // The middle of a side may be a corner, as of a disc, or on an edge.
            let between = |a: Point3r, b: Point3r| a + (b - a) * 0.5;
            let edges = [between(a, b), between(b, c), between(c, a)];
            for point in [centre(face), a, b, c].into_iter().chain(edges) {
                let distance = ((point - self.origin) * self.unit - middle).norm_squared();
                if landmarks[cell].is_none_or(|(nearest, _)| distance < nearest) {
                    landmarks[cell] = Some((distance, point));
                }
            }
        }
        let landmarks = landmarks
            .iter()
            .flatten()
            .map(|&(_, point)| point)
            .collect();
        (landmarks, cells.iter().map(|&(area, _)| area).sum())
    }

    /// `count` points from all over the shell, one from each equal share of its
    /// `area`.
    ///
    /// A point is anywhere in its share, lest it always hit the same kind of
    /// face where faces take turns, and anywhere in the unit square, which is
    /// folded into the triangle. For this, multiples of `1/g`, `1/g²` and `1/g³`
    /// for the `g` with `g⁴ = g + 1` cover the unit cube evenly (Roberts, "The
    /// Unreasonable Effectiveness of Quasirandom Sequences", 2018).
    pub(super) fn scatter<T: Scalar>(
        &self,
        surface: Surface<'_, T>,
        area: f64,
        count: usize,
    ) -> impl Iterator<Item = Point3r> {
        let share = area / f64::from_count(count);
        let mut faces = surface.members.iter();
        let mut face = surface.members[0];
        let mut passed = 0.0;
        (0..count).map(move |count| {
            let count = f64::from_count(count);
            let [within, right, up] = [
                0.819_172_513_396_164_4,
                0.671_043_606_703_789_2,
                0.549_700_477_901_970_3,
            ]
            .map(|step| ((count + 0.5) * step).fract());
            while passed <= (count + within) * share {
                let Some(&next) = faces.next() else { break };
                face = next;
                passed += self.area_normal(&surface, face).norm_squared().sqrt();
            }
            let (right, up) = if right + up > 1.0 {
                (1.0 - right, 1.0 - up)
            } else {
                (right, up)
            };
            let [a, b, c] = surface.corners(face);
            a + (b - a) * right + (c - a) * up
        })
    }

    /// The normal of a face as it counts, with a length of twice its area in our
    /// units.
    fn area_normal<T: Scalar>(&self, surface: &Surface<'_, T>, face: u32) -> Vector3r {
        let [a, b, c] = surface.corners(face);
        let normal = ((b - a) * self.unit).cross((c - a) * self.unit);
        if surface.agrees[face as usize] {
            normal
        } else {
            -normal
        }
    }
}

/// The direction across `other` in which a set of points with these second
/// moments extends most. Any direction will do if they extend in none.
fn principal_axis(moments: &[Vector3r; 3], other: Vector3r) -> Vector3r {
    let across = |vector: Vector3r| vector - other * vector.dot(other);
    let longest = |vectors: [Vector3r; 3]| {
        vectors.into_iter().fold(Vector3r::zeros(), |a, b| {
            if b.norm_squared() > a.norm_squared() {
                b
            } else {
                a
            }
        })
    };
    let any = longest([Vector3r::x(), Vector3r::y(), Vector3r::z()].map(across));
    let mut axis = any / any.norm_squared().sqrt();
    let mut next = longest(moments.map(across));
    for _ in 0..AXIS_STEPS {
        let length = next.norm_squared().sqrt();
        if length <= 0.0 {
            break;
        }
        // What rounding leaves of points on a line is not across any more.
        let direction = across(next / length);
        let length = direction.norm_squared().sqrt();
        if length < 0.5 {
            break;
        }
        axis = direction / length;
        next = across(Vector3r::from(moments.map(|moment| moment.dot(axis))));
    }
    axis
}

#[cfg(test)]
mod tests;
