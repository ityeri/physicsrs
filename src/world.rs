use crate::Body;

#[derive(Clone)]
pub struct World {
    pub bodies: Vec<Body>,
}

impl World {
    pub fn new(bodies: Vec<Body>) -> World {
        World { bodies }
    }
}
