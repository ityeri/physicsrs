//! Level of Detail (LOD) system for rendering millions of bodies efficiently
//!
//! This module provides view frustum culling and subtle LOD that maintains
//! visual quality while enabling smooth rendering of 1M+ bodies.

use glam::DVec2;
use rayon::prelude::*;

use crate::Body;

/// Represents a visible area in world space
#[derive(Clone, Copy, Debug)]
pub struct ViewFrustum {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

impl ViewFrustum {
    /// Create a view frustum from camera position, zoom, and screen dimensions
    pub fn from_camera(
        camera_pos: DVec2,
        zoom: f64,
        screen_width: f64,
        screen_height: f64,
    ) -> Self {
        let half_width = screen_width / 2.0 / zoom;
        let half_height = screen_height / 2.0 / zoom;

        Self {
            min_x: camera_pos.x - half_width,
            min_y: camera_pos.y - half_height,
            max_x: camera_pos.x + half_width,
            max_y: camera_pos.y + half_height,
        }
    }

    /// Check if a point is inside the frustum (with margin for body radius)
    #[inline]
    pub fn contains(&self, pos: DVec2, margin: f64) -> bool {
        pos.x + margin >= self.min_x
            && pos.x - margin <= self.max_x
            && pos.y + margin >= self.min_y
            && pos.y - margin <= self.max_y
    }

    /// Check if a rectangular region intersects the frustum
    #[inline]
    pub fn intersects_rect(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> bool {
        self.max_x >= min_x && self.min_x <= max_x && self.max_y >= min_y && self.min_y <= max_y
    }

    /// Get the width of the visible area
    #[inline]
    pub fn width(&self) -> f64 {
        self.max_x - self.min_x
    }

    /// Get the height of the visible area
    #[inline]
    pub fn height(&self) -> f64 {
        self.max_y - self.min_y
    }
}

/// Represents what to render for a body
#[derive(Clone, Copy, Debug)]
pub enum RenderItem {
    /// Render as a full circle (most bodies)
    Circle { x: f32, y: f32, radius: f32 },
    /// Render as a bright point (sub-pixel bodies)
    Point { x: f32, y: f32, brightness: f32 },
}

/// LOD Manager for efficient rendering of large numbers of bodies
///
/// This implementation focuses on visual quality over aggressive optimization.
/// Bodies are rendered as circles whenever possible, only switching to points
/// when they would be sub-pixel sized.
pub struct LodManager {
    /// Screen-space size threshold below which bodies become points (in pixels)
    pub point_threshold_pixels: f32,
    /// Minimum brightness for sub-pixel bodies (0-1)
    pub min_point_brightness: f32,
    /// Maximum number of items to render
    pub render_budget: usize,
    /// Pre-allocated buffer for render items
    render_items: Vec<RenderItem>,
}

impl LodManager {
    /// Create a new LOD manager with default settings optimized for visual quality
    pub fn new() -> Self {
        Self {
            point_threshold_pixels: 1.5, // Only use points when smaller than 1.5 pixels
            min_point_brightness: 0.3,   // Minimum brightness for distant bodies
            render_budget: 2_000_000,    // Allow up to 2M items
            render_items: Vec::with_capacity(500_000),
        }
    }

    /// Create with custom settings
    pub fn with_settings(
        point_threshold_pixels: f32,
        min_point_brightness: f32,
        render_budget: usize,
    ) -> Self {
        Self {
            point_threshold_pixels,
            min_point_brightness,
            render_budget,
            render_items: Vec::with_capacity(render_budget.min(500_000)),
        }
    }

    /// Process bodies and generate render items
    ///
    /// This uses a simple, quality-focused approach:
    /// 1. Frustum culling (remove off-screen bodies)
    /// 2. Size-based LOD (circles for visible bodies, points for sub-pixel)
    pub fn process_bodies(
        &mut self,
        bodies: &[Body],
        frustum: &ViewFrustum,
        zoom: f64,
        _screen_width: f64,
        _screen_height: f64,
    ) -> &[RenderItem] {
        self.render_items.clear();

        let pixels_per_unit = zoom as f32;
        let point_threshold = self.point_threshold_pixels;
        let min_brightness = self.min_point_brightness;

        // For very large body counts, use chunked parallel processing to reduce allocation overhead
        const CHUNK_SIZE: usize = 16384;

        if bodies.len() > CHUNK_SIZE * 4 {
            // Large dataset: process in chunks to reduce per-item allocation overhead
            let chunk_results: Vec<Vec<RenderItem>> = bodies
                .par_chunks(CHUNK_SIZE)
                .map(|chunk| {
                    let mut local_items = Vec::with_capacity(chunk.len());
                    for body in chunk {
                        let radius = (body.mass.sqrt() * 0.2) as f32;
                        let margin = radius as f64;

                        // Frustum culling
                        if !frustum.contains(body.position, margin) {
                            continue;
                        }

                        let screen_radius = radius * pixels_per_unit;

                        if screen_radius >= point_threshold {
                            local_items.push(RenderItem::Circle {
                                x: body.position.x as f32,
                                y: body.position.y as f32,
                                radius,
                            });
                        } else {
                            let brightness = if screen_radius >= point_threshold * 0.5 {
                                1.0
                            } else if screen_radius >= point_threshold * 0.1 {
                                (screen_radius / (point_threshold * 0.5)).max(min_brightness)
                            } else {
                                min_brightness
                            };

                            local_items.push(RenderItem::Point {
                                x: body.position.x as f32,
                                y: body.position.y as f32,
                                brightness,
                            });
                        }
                    }
                    local_items
                })
                .collect();

            // Merge chunks
            let total_items: usize = chunk_results.iter().map(|v| v.len()).sum();
            self.render_items.reserve(total_items);
            for chunk in chunk_results {
                self.render_items.extend(chunk);
            }
        } else {
            // Smaller dataset: use simple parallel collect
            let items: Vec<RenderItem> = bodies
                .par_iter()
                .filter_map(|body| {
                    let radius = (body.mass.sqrt() * 0.2) as f32;
                    let margin = radius as f64;

                    if !frustum.contains(body.position, margin) {
                        return None;
                    }

                    let screen_radius = radius * pixels_per_unit;

                    if screen_radius >= point_threshold {
                        Some(RenderItem::Circle {
                            x: body.position.x as f32,
                            y: body.position.y as f32,
                            radius,
                        })
                    } else {
                        let brightness = if screen_radius >= point_threshold * 0.5 {
                            1.0
                        } else if screen_radius >= point_threshold * 0.1 {
                            (screen_radius / (point_threshold * 0.5)).max(min_brightness)
                        } else {
                            min_brightness
                        };

                        Some(RenderItem::Point {
                            x: body.position.x as f32,
                            y: body.position.y as f32,
                            brightness,
                        })
                    }
                })
                .collect();

            self.render_items = items;
        }

        // Apply render budget if needed
        if self.render_items.len() > self.render_budget {
            let stride = (self.render_items.len() / self.render_budget).max(1);
            let mut i = 0;
            self.render_items.retain(|_| {
                let keep = i % stride == 0;
                i += 1;
                keep
            });
            self.render_items.truncate(self.render_budget);
        }

        &self.render_items
    }

    /// Get statistics about the last render
    pub fn stats(&self) -> LodStats {
        let mut circles = 0;
        let mut points = 0;

        for item in &self.render_items {
            match item {
                RenderItem::Circle { .. } => circles += 1,
                RenderItem::Point { .. } => points += 1,
            }
        }

        LodStats {
            total_render_items: self.render_items.len(),
            circles,
            points,
        }
    }
}

impl Default for LodManager {
    fn default() -> Self {
        Self::new()
    }
}

/// Statistics about LOD rendering
#[derive(Clone, Debug)]
pub struct LodStats {
    pub total_render_items: usize,
    pub circles: usize,
    pub points: usize,
}
