use clock::Clock;
use ::glam::DVec2;
use macroquad::prelude::*;
use physicsrs::Body;
use physicsrs::World;
use physicsrs::updater;
use physicsrs::updater::BaseUpdater;
use ::rand::Rng as _;
use scrollrs::ScrollAdaptor;
use scrollrs::{self, Projector};

fn window_conf() -> Conf {
    Conf {
        window_title: "wasans".to_owned(),
        window_width: 500,
        window_height: 500,
        window_resizable: true,
        ..Default::default()
    }
}

#[macroquad::main(window_conf)]
async fn main() {
    // window setup
    let mut window_width: u32 = 500;
    let mut window_height: u32 = 500;
    let fps: f64 = 120000000000000.0;
    let mut dt: f64 = 1.0 / fps;

    let mut clock = Clock::new(1.0 / fps);

    // scroll adaptor setup
    let mut adaptor =
        ScrollAdaptor::new(window_width as f64, window_height as f64, None, None, None);
    let wheel_sensitivity = 0.1;
    let mut prev_mouse_position = DVec2::new(mouse_position().0 as f64, mouse_position().1 as f64);

    // simulator setup

    /* test setup:
     * bodies: 10000
     * generate_radius: 50
     * dt: 1 / 300
     * loops: single loops
     */
    let mut world = World::new(vec![]);
    let updater = updater::intime_split_tree_optimizing::Updater::new(0.3, 0.1, 0.4);
    let mut running = false;

    let generate_radius = 50.0;
    let mut rng = ::rand::rng();

    for _ in 0..10000 {
        let position = loop {
            let temp_position = DVec2::new(
                rng.random_range(-generate_radius..generate_radius),
                rng.random_range(-generate_radius..generate_radius),
            );

            if temp_position.length() <= generate_radius {
                break temp_position;
            }
        };

        let velocity = DVec2::from_angle(position.to_angle() - std::f64::consts::PI / 2.0 * 1.1)
            * position.length()
            * 0.0;

        world
            .bodies
            .push(Body::new(position - velocity, position, 2.0));
    }

    loop {
        dt = clock.last_dt;

        let current_width = screen_width() as u32;
        let current_height = screen_height() as u32;
        if current_width != window_width || current_height != window_height {
            window_width = current_width;
            window_height = current_height;
            adaptor = adaptor.resized(window_width as f64, window_height as f64, None, None);
        }

        let current_mouse_position =
            DVec2::new(mouse_position().0 as f64, mouse_position().1 as f64);
        if is_mouse_button_down(MouseButton::Left) {
            let mouse_delta = current_mouse_position - prev_mouse_position;
            let camera_delta = adaptor.unproject_scalev(mouse_delta);
            adaptor = adaptor.moved(-camera_delta);
        }
        prev_mouse_position = current_mouse_position;

        let (_, wheel_y) = mouse_wheel();
        if wheel_y != 0.0 {
            adaptor = adaptor.zoom(wheel_y as f64 * wheel_sensitivity);
        }

        if is_key_pressed(KeyCode::Space) {
            running = !running;
        }

        if running {
            world = updater.update(&world, 1.0 / 300.0);
        }

        clear_background(BLACK);

        for body in world.bodies.iter() {
            let center_position = adaptor.project(body.position);
            let radius = body.mass.sqrt() * 0.2;
            let size = adaptor.project_scalev(DVec2::new(radius, -radius));
            let rect_position = center_position - size / 2.0;

            draw_rectangle(
                rect_position.x as f32,
                rect_position.y as f32,
                size.x as f32,
                size.y as f32,
                WHITE,
            );
        }

        adaptor = adaptor.updated(dt);

        clock = clock.tick(fps);

        next_frame().await
    }
}
