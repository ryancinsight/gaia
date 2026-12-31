//! Spatial welding and deterministic insertion order for BCC seeds.

use crate::domain::core::scalar::Scalar;
use hashbrown::HashMap;
use leto::geometry::Point3;
use tyche_core::sampling::{Counter, Seed, SplitMix64, UserDomain};

type LatticeSeedDomain = UserDomain<0x4741_4941_4C41_5454>; // "GAIALATT"

struct LatticeRng {
    seed: Seed,
    draw: u64,
}

impl LatticeRng {
    const fn new(seed: u64) -> Self {
        Self {
            seed: Seed::new(seed),
            draw: 0,
        }
    }

    fn next_word(&mut self) -> u64 {
        let word = Counter::<LatticeSeedDomain, SplitMix64>::word(self.seed, self.draw, 0);
        self.draw = self.draw.wrapping_add(1);
        word
    }

    fn shuffle<U>(&mut self, slice: &mut [U]) {
        for i in (1..slice.len()).rev() {
            let j = usize::try_from(self.next_word() % ((i + 1) as u64)).unwrap_or(0);
            slice.swap(i, j);
        }
    }

    fn unit_signed(&mut self) -> f64 {
        let u = Counter::<LatticeSeedDomain, SplitMix64>::unit::<f64>(self.seed, self.draw, 0);
        self.draw = self.draw.wrapping_add(1);
        2.0 * u - 1.0
    }
}

use super::truncate_floor_to_int;

/// Convert a floating-point grid coordinate into the corresponding hash-cell index.
fn floor_to_isize(value: f64) -> isize {
    isize::try_from(truncate_floor_to_int(value.floor())).expect("grid coordinate fits in isize")
}

/// Derive a deterministic shuffle seed from the meshing bounds and lattice spacing.
fn deterministic_point_seed<T: Scalar>(points: &[Point3<T>], h: T) -> u64 {
    let Some(&first) = points.first() else {
        return eunomia::NumericElement::to_f64(h).to_bits();
    };

    let seed_component = |value: T| eunomia::NumericElement::to_f64(value).to_bits();
    let (mut min, mut max) = (first, first);
    for point in points {
        min = Point3::new(min.x.min(point.x), min.y.min(point.y), min.z.min(point.z));
        max = Point3::new(max.x.max(point.x), max.y.max(point.y), max.z.max(point.z));
    }
    seed_component(min.x)
        ^ seed_component(min.y).rotate_left(7)
        ^ seed_component(min.z).rotate_left(13)
        ^ seed_component(max.x).rotate_left(19)
        ^ seed_component(max.y).rotate_left(29)
        ^ seed_component(max.z).rotate_left(37)
        ^ seed_component(h).rotate_left(43)
}

fn lattice_cell<T: Scalar>(point: Point3<T>, size: f64) -> [isize; 3] {
    [point.x, point.y, point.z]
        .map(|coordinate| floor_to_isize(eunomia::NumericElement::to_f64(coordinate) / size))
}

/// Keep the first representative of each welded seed in the input buffer.
fn weld_points<T: Scalar>(points: &mut Vec<Point3<T>>, h: T) {
    // Vec indices for Point3 always fall below usize::MAX. One list head per
    // occupied cell and one link per kept point replace per-cell allocations.
    const END_OF_CELL: usize = usize::MAX;
    let weld_tol = <T as Scalar>::from_f64(1e-4) * h;
    let weld_tol_sq = weld_tol * weld_tol;
    let cell_size = eunomia::NumericElement::to_f64(weld_tol * T::from_int(2));
    let mut heads = HashMap::with_capacity(points.len());
    let mut links = Vec::with_capacity(points.len());

    'seed: for read in 0..points.len() {
        let point = points[read];
        let [cx, cy, cz] = lattice_cell(point, cell_size);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(&head) = heads.get(&[cx + dx, cy + dy, cz + dz]) {
                        let mut index = head;
                        while index != END_OF_CELL {
                            if point.distance_squared(points[index]) < weld_tol_sq {
                                continue 'seed;
                            }
                            index = links[index];
                        }
                    }
                }
            }
        }

        let write = links.len();
        points[write] = point;
        links.push(heads.insert([cx, cy, cz], write).unwrap_or(END_OF_CELL));
    }
    points.truncate(links.len());
}

/// Deduplicate BCC seeds, restore spatial locality, and apply deterministic perturbation.
pub(super) fn weld_and_order_points<T: Scalar>(mut points: Vec<Point3<T>>, h: T) -> Vec<Point3<T>> {
    if points.is_empty() {
        return Vec::new();
    }
    weld_points(&mut points, h);

    let unique_count = points.len();
    let mut rng = LatticeRng::new(deterministic_point_seed(&points, h));
    let macro_h = eunomia::NumericElement::to_f64(T::from_int(5) * h);
    let mut blocks: HashMap<[isize; 3], Vec<Point3<T>>> =
        HashMap::with_capacity((unique_count / 32).max(16));
    for point in points {
        blocks
            .entry(lattice_cell(point, macro_h))
            .or_insert_with(|| Vec::with_capacity(32))
            .push(point);
    }

    let mut block_list: Vec<_> = blocks.into_iter().collect();
    block_list.sort_unstable_by_key(|(key, _)| *key);
    rng.shuffle(&mut block_list);

    let mut ordered_points = Vec::with_capacity(unique_count);
    for (_, mut block) in block_list {
        rng.shuffle(&mut block);
        ordered_points.extend(block);
    }

    let jitter_magnitude = <T as Scalar>::from_f64(1e-7) * h;
    for p in &mut ordered_points {
        p.x += <T as Scalar>::from_f64(rng.unit_signed()) * jitter_magnitude;
        p.y += <T as Scalar>::from_f64(rng.unit_signed()) * jitter_magnitude;
        p.z += <T as Scalar>::from_f64(rng.unit_signed()) * jitter_magnitude;
    }

    ordered_points
}

#[cfg(test)]
mod tests {
    use super::weld_points;
    use crate::domain::core::scalar::Scalar;
    use leto::geometry::Point3;

    fn weld_keeps_first_across_cell_boundaries<T: Scalar>() {
        let point = |x| Point3::new(<T as Scalar>::from_f64(x), T::from_int(0), T::from_int(0));
        let a = point(0.000_01);
        let b = point(0.000_18);
        let far = point(0.001);
        let mut points = vec![
            a,
            b,
            point(0.000_005), // Matches `a`, which is behind `b` in the same cell.
            point(0.000_21),  // Matches `b` across the positive cell boundary.
            point(-0.000_01), // Matches `a` across the negative cell boundary.
            far,
        ];
        weld_points(&mut points, T::from_int(1));
        assert_eq!(points, [a, b, far]);

        let origin = point(0.0);
        let threshold = point(0.000_1);
        let mut points = vec![origin, threshold];
        weld_points(&mut points, T::from_int(1));
        assert_eq!(points, [origin, threshold]);
    }

    #[test]
    fn first_representative_and_strict_distance_hold_in_both_precisions() {
        weld_keeps_first_across_cell_boundaries::<f32>();
        weld_keeps_first_across_cell_boundaries::<f64>();
    }
}
