use glam::DVec2;

#[derive(Clone)]
pub struct Body {
    pub position_old: DVec2,
    pub position: DVec2,
    pub mass: f64,
}

impl Body {
    pub fn new(position_old: DVec2, position: DVec2, mass: f64) -> Body {
        Body {
            position_old,
            position,
            mass,
        }
    }

    pub fn one_mass() -> Body {
        Body {
            position_old: DVec2::ZERO,
            position: DVec2::ZERO,
            mass: 1.0,
        }
    }
}
