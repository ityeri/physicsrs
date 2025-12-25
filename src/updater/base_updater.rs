use crate::World;

pub trait BaseUpdater {
    fn update(&self, world: &World, dt: f64) -> World;
}
