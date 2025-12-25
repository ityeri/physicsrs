use glam::DVec2;
use rayon::iter::IntoParallelRefIterator;
use rayon::iter::ParallelIterator;

use crate::Body;
use crate::World;
use crate::updater::BaseUpdater;

pub struct Updater {
    gravitational_consistance: f64,
    distance_softening: f64,
}

impl Updater {
    pub fn new(gravitational_consistance: f64, distance_softening: f64) -> Updater {
        Updater {
            gravitational_consistance,
            distance_softening,
        }
    }

    fn update_body(&self, world: &World, body: &Body, dt: f64) -> Body {
        let mut force_sum = DVec2::ZERO;

        for other_body in world.bodies.iter() {
            if std::ptr::eq(body, other_body) {
                continue;
            }

            let distance = body.position.distance(other_body.position) + self.distance_softening;
            let force =
                self.gravitational_consistance * (body.mass * other_body.mass / distance.powi(2));
            // 1.0;

            force_sum += (other_body.position - body.position).normalize_or_zero() * force;
        }

        // F = ma -> a = F / m
        let acceleration = force_sum / body.mass;
        let new_position = body.position * 2.0 - body.position_old + acceleration * dt.powi(2);

        Body {
            position_old: body.position,
            position: new_position,
            mass: body.mass,
        }
    }
}

impl BaseUpdater for Updater {
    fn update(&self, world: &World, dt: f64) -> World {
        World::new(
            world
                .bodies
                .par_iter()
                .map(|body| self.update_body(world, body, dt))
                .collect::<Vec<Body>>(),
        )
    }
}
