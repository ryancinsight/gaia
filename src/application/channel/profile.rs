//! Cross-section profiles for channels.

use aequitas::systems::si::quantities::Length;

use crate::domain::core::constants;
use crate::domain::core::length_unit::LengthUnit;
use eunomia::FloatElement;

/// Cross-section shape for a channel.
#[derive(Clone, Debug)]
pub enum ChannelProfile {
    /// Circular cross-section with a given radius.
    Circular {
        /// Channel radius.
        radius: Length<f64>,
        /// Number of segments around the circle.
        segments: usize,
    },
    /// Rectangular cross-section.
    Rectangular {
        /// Width of the channel.
        width: Length<f64>,
        /// Height of the channel.
        height: Length<f64>,
    },
    /// Rounded rectangular (stadium) cross-section.
    RoundedRectangular {
        /// Width of the channel.
        width: Length<f64>,
        /// Height of the channel.
        height: Length<f64>,
        /// Corner radius.
        corner_radius: Length<f64>,
        /// Segments per corner arc.
        corner_segments: usize,
    },
}

impl ChannelProfile {
    /// Generate 2D profile points in the local XY plane, centered at origin, in
    /// metres.
    ///
    /// Returns points in CCW winding order.
    #[must_use]
    pub fn generate_points(&self) -> Vec<[f64; 2]> {
        self.generate_points_in(LengthUnit::METRE)
    }

    /// Generate the points of [`Self::generate_points`] in `unit`.
    #[must_use]
    pub fn generate_points_in(&self, unit: LengthUnit) -> Vec<[f64; 2]> {
        let value = |length: &Length<f64>| unit.value_of(*length);
        match self {
            ChannelProfile::Circular { radius, segments } => {
                let radius = value(radius);
                let n = *segments;
                (0..n)
                    .map(|i| {
                        let angle = constants::TAU * f64::from_count(i) / f64::from_count(n);
                        [radius * angle.cos(), radius * angle.sin()]
                    })
                    .collect()
            }
            ChannelProfile::Rectangular { width, height } => {
                let hw = value(width) / 2.0;
                let hh = value(height) / 2.0;
                vec![[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]]
            }
            ChannelProfile::RoundedRectangular {
                width,
                height,
                corner_radius,
                corner_segments,
            } => {
                let width = value(width);
                let height = value(height);
                let corner_radius = value(corner_radius);
                let hw = width / 2.0 - corner_radius;
                let hh = height / 2.0 - corner_radius;
                let n = *corner_segments;
                let mut points = Vec::with_capacity(4 * (n + 1));

                // Four corners: bottom-right, top-right, top-left, bottom-left
                let corners = [
                    (hw, -hh, 3.0 * constants::FRAC_PI_2), // bottom-right → 270°
                    (hw, hh, 0.0),                         // top-right → 0°
                    (-hw, hh, constants::FRAC_PI_2),       // top-left → 90°
                    (-hw, -hh, constants::PI),             // bottom-left → 180°
                ];

                for (cx, cy, start_angle) in &corners {
                    for i in 0..=n {
                        let angle = start_angle
                            + constants::FRAC_PI_2 * f64::from_count(i) / f64::from_count(n);
                        points.push([
                            cx + corner_radius * angle.cos(),
                            cy + corner_radius * angle.sin(),
                        ]);
                    }
                }

                points
            }
        }
    }

    /// Default circular profile for millifluidics.
    #[must_use]
    pub fn default_millifluidic() -> Self {
        Self::Circular {
            radius: constants::DEFAULT_CHANNEL_RADIUS,
            segments: 16,
        }
    }
}
