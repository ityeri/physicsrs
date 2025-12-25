use std::sync::Arc;
use std::sync::RwLock;

use glam::DVec2;
use rayon::iter::IntoParallelRefIterator;
use rayon::iter::ParallelIterator;

use crate::Body;
use crate::World;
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

    fn contain(&self, v: DVec2) -> bool {
        self.min_x <= v.x && v.x < self.max_x && self.min_y <= v.y && v.y < self.max_y
    }
}

pub struct Node {
    pub bodies: Vec<Body>,
    pub rect: Rect,
    pub center: DVec2,
    pub radius: f64,
    pub mass: f64,
    pub children: Option<[Arc<RwLock<Node>>; 4]>,
}

impl Node {
    pub fn new(bodies: Vec<Body>, rect: Rect) -> Node {
        let mut position_sum = DVec2::ZERO;
        let mut mass = 0.0;

        for body in bodies.clone() {
            position_sum += body.position * body.mass;
            mass += body.mass
        }

        let center = if bodies.is_empty() {
            DVec2::new(
                (rect.min_x + rect.max_x) / 2.0,
                (rect.min_y + rect.max_y) / 2.0,
            )
        } else {
            position_sum / mass
        };

        let radius = bodies
            .clone()
            .iter()
            .map(|body| center.distance(body.position))
            .max_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap_or(0.0);

        Node {
            bodies,
            rect,
            center,
            radius,
            mass,
            children: Option::None,
        }
    }

    pub fn get_children(&self) -> Option<[Arc<RwLock<Node>>; 4]> {
        self.children.clone()
    }

    pub fn get_children_or_generate(&mut self) -> [Arc<RwLock<Node>>; 4] {
        // ㅗㅗㅗㅗㅗㅗㅗㅗㅗㅗㅗㅗㅗㅗㅗㅗㅗㅗ
        if self.children.is_none() {
            let middle_x = (self.rect.min_x + self.rect.max_x) / 2.0;
            let middle_y = (self.rect.min_y + self.rect.max_y) / 2.0;

            let rects = [
                Rect::new(self.rect.min_x, self.rect.min_y, middle_x, middle_y),
                Rect::new(middle_x, self.rect.min_y, self.rect.max_x, middle_y),
                Rect::new(self.rect.min_x, middle_y, middle_x, self.rect.max_y),
                Rect::new(middle_x, middle_y, self.rect.max_x, self.rect.max_y),
            ];

            self.children = Some(rects.map(|rect| {
                Arc::new(RwLock::new(Node::new(
                    self.bodies
                        .iter()
                        .cloned()
                        .filter(|body| rect.contain(body.position))
                        .collect::<Vec<Body>>(),
                    rect,
                )))
            }));
        }

        self.children.clone().unwrap()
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

    fn update_body(&self, body: &Body, root_node: Arc<RwLock<Node>>, dt: f64) -> Body {
        // F = ma -> a = F / m
        let acceleration = self.calculate_force(body, root_node) / body.mass;
        let new_position = body.position * 2.0 - body.position_old + acceleration * dt.powi(2);

        Body {
            position_old: body.position,
            position: new_position,
            mass: body.mass,
        }
    }

    fn calculate_force(&self, body: &Body, node: Arc<RwLock<Node>>) -> DVec2 {
        let is_far_enough = {
            let readed_node = node.read().unwrap();
            if readed_node.bodies.len() == 1 {
                if body.position == readed_node.bodies[0].position {
                    return DVec2::ZERO;
                }
            }

            let distance = body.position.distance(readed_node.center);
            // println!("{} {}", body.position, readed_node.center);
            readed_node.radius / distance < self.max_node_radius_ratio
        };

        if is_far_enough {
            let readed_node = node.read().unwrap();
            let distance = body.position.distance(readed_node.center) + self.distance_softening;
            let force =
                self.gravitational_consistance * (body.mass * readed_node.mass / distance.powi(2));
            (readed_node.center - body.position).normalize_or_zero() * force
        } else {
            let children = {
                if let Some(children) = node.read().unwrap().get_children() {
                    children
                } else {
                    node.write().unwrap().get_children_or_generate()
                }
            };

            children
                .map(|child| self.calculate_force(body, child))
                .iter()
                .sum::<DVec2>()
        }
    }

    pub fn update_with_node(
        &self,
        world: &World,
        dt: f64,
        root_node_wrapper: Arc<RwLock<Node>>,
    ) -> World {
        World::new(
            world
                .bodies
                // .iter()
                .par_iter()
                .map(|body| self.update_body(&body, root_node_wrapper.clone(), dt))
                .collect::<Vec<Body>>(),
        )
    }

    pub fn create_node(&self, world: &World) -> Node {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;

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

        Node::new(
            world.bodies.iter().cloned().collect::<Vec<Body>>(),
            Rect::new(min_x, min_y, max_x, max_y),
        )
    }
}

impl BaseUpdater for Updater {
    fn update(&self, world: &World, dt: f64) -> World {
        let root_node_wrapper = Arc::new(RwLock::new(self.create_node(world)));

        self.update_with_node(world, dt, root_node_wrapper)
    }
}
