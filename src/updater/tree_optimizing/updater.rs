use std::sync::Arc;

use glam::DVec2;
use rayon::iter::IndexedParallelIterator;
use rayon::iter::IntoParallelIterator;
use rayon::iter::IntoParallelRefIterator;
use rayon::iter::ParallelIterator;

use crate::Body;
use crate::World;
use crate::metrics::start_clock;
use crate::updater::BaseUpdater;

#[derive(Clone, Copy)]
pub struct Rect {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

impl Rect {
    fn new(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Rect {
        Rect {
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }

    #[inline]
    fn contain(&self, v: DVec2) -> bool {
        self.min_x <= v.x && v.x <= self.max_x && self.min_y <= v.y && v.y <= self.max_y
    }
}

pub struct Node {
    pub region: Rect,
    pub center: DVec2,
    pub radius: f64,
    pub mass: f64,
    pub children: Option<Vec<Arc<Node>>>,
}

/// Minimum bodies to use parallel tree construction
const PARALLEL_THRESHOLD: usize = 1000;

impl Node {
    pub fn create_node(bodies: Vec<&Body>, region: Rect) -> Node {
        if bodies.is_empty() {
            return Node {
                region,
                center: DVec2::new(
                    (region.min_x + region.max_x) / 2.0,
                    (region.min_y + region.max_y) / 2.0,
                ),
                radius: 0.0,
                mass: 0.0,
                children: None,
            };
        }

        // Calculate center of mass and total mass in a single pass
        let mut position_sum = DVec2::ZERO;
        let mut mass = 0.0;

        for body in &bodies {
            position_sum += body.position * body.mass;
            mass += body.mass;
        }

        let center = position_sum / mass;

        // Calculate radius (max distance from center)
        let radius = bodies
            .iter()
            .map(|body| center.distance(body.position))
            .max_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap_or(0.0);

        let children = if bodies.len() <= 1 {
            None
        } else {
            let center_x = (region.min_x + region.max_x) / 2.0;
            let center_y = (region.min_y + region.max_y) / 2.0;

            let quadrants = [
                Rect::new(region.min_x, region.min_y, center_x, center_y),
                Rect::new(center_x, region.min_y, region.max_x, center_y),
                Rect::new(region.min_x, center_y, center_x, region.max_y),
                Rect::new(center_x, center_y, region.max_x, region.max_y),
            ];

            // Only use parallel processing for large body counts
            if bodies.len() >= PARALLEL_THRESHOLD {
                // Pre-partition bodies into quadrants to avoid repeated filtering
                let mut quadrant_bodies: [Vec<&Body>; 4] = [
                    Vec::with_capacity(bodies.len() / 4),
                    Vec::with_capacity(bodies.len() / 4),
                    Vec::with_capacity(bodies.len() / 4),
                    Vec::with_capacity(bodies.len() / 4),
                ];

                for body in bodies {
                    let idx = if body.position.x < center_x {
                        if body.position.y < center_y { 0 } else { 2 }
                    } else {
                        if body.position.y < center_y { 1 } else { 3 }
                    };
                    quadrant_bodies[idx].push(body);
                }

                // Process quadrants in parallel
                Some(
                    quadrant_bodies
                        .into_par_iter()
                        .zip(quadrants)
                        .map(|(bodies, region)| Arc::new(Node::create_node(bodies, region)))
                        .collect::<Vec<Arc<Node>>>(),
                )
            } else {
                // For small body counts, sequential is faster (avoids parallel overhead)
                Some(
                    quadrants
                        .into_iter()
                        .map(|region| {
                            Arc::new(Node::create_node(
                                bodies
                                    .iter()
                                    .copied()
                                    .filter(|body| region.contain(body.position))
                                    .collect::<Vec<&Body>>(),
                                region,
                            ))
                        })
                        .collect::<Vec<Arc<Node>>>(),
                )
            }
        };

        Node {
            region,
            center,
            radius,
            mass,
            children,
        }
    }
}

pub struct Updater {
    gravitational_consistance: f64,
    distance_softening: f64,
    max_node_radius_ratio: f64,
}

impl Updater {
    pub fn new(
        gravitational_consistance: f64,
        distance_softening: f64,
        max_node_radius_ratio: f64,
    ) -> Updater {
        Updater {
            gravitational_consistance,
            distance_softening,
            max_node_radius_ratio,
        }
    }

    fn update_body(&self, body: &Body, root_node: Arc<Node>, dt: f64) -> Body {
        // F = ma -> a = F / m
        let acceleration = self.calculate_force(body, root_node) / body.mass;
        let new_position = body.position * 2.0 - body.position_old + acceleration * dt.powi(2);

        Body {
            position_old: body.position,
            position: new_position,
            mass: body.mass,
        }
    }

    fn calculate_force(&self, body: &Body, node: Arc<Node>) -> DVec2 {
        let distance = body.position.distance(node.center);

        if node.radius < distance * self.max_node_radius_ratio || node.children.is_none() {
            let distance = distance + self.distance_softening;
            let force = self.gravitational_consistance * (body.mass * node.mass / distance.powi(2));
            (node.center - body.position).normalize_or_zero() * force
        } else {
            node.children
                .clone()
                .unwrap()
                .into_iter()
                .map(|child| self.calculate_force(body, child))
                .sum::<DVec2>()
        }
    }

    pub fn update_with_node(&self, world: &World, dt: f64, root_node: Arc<Node>) -> World {
        let _guard = start_clock();

        World::new(
            world
                .bodies
                .par_iter()
                .map(|body| self.update_body(&body, root_node.clone(), dt))
                .collect::<Vec<Body>>(),
        )
    }

    pub fn create_root_node(&self, world: &World) -> Node {
        let first_body_position = if !world.bodies.is_empty() {
            world.bodies.get(0).unwrap().position
        } else {
            DVec2::ZERO
        };

        let mut min_x = first_body_position.x;
        let mut min_y = first_body_position.y;
        let mut max_x = first_body_position.x;
        let mut max_y = first_body_position.y;

        for position in world.bodies.iter().map(|body| body.position) {
            if position.x < min_x {
                min_x = position.x
            } else if max_x < position.x {
                max_x = position.x
            }

            if position.y < min_y {
                min_y = position.y
            } else if max_y < position.y {
                max_y = position.y
            }
        }

        Node::create_node(
            world.bodies.iter().collect::<Vec<&Body>>(),
            Rect::new(min_x, min_y, max_x, max_y),
        )
    }
}

impl BaseUpdater for Updater {
    fn update(&self, world: &World, dt: f64) -> World {
        let root_node = self.create_root_node(world);
        self.update_with_node(world, dt, Arc::new(root_node))
    }
}
