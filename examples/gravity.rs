use clock::Clock;
use glam::DVec2;
use physicsrs::Body;
use physicsrs::World;
use physicsrs::updater;
use physicsrs::updater::BaseUpdater;
use rand::Rng;
use scrollrs::ScrollAdaptor;
use scrollrs::{self, Projector};
use sdl2::event::Event;
use sdl2::event::WindowEvent;
use sdl2::keyboard::Keycode;
use sdl2::mouse::MouseWheelDirection;
use sdl2::pixels::Color;
use sdl2::rect::Rect;

fn main() {
    // window setup
    let mut screen_width: u32 = 500;
    let mut screen_height: u32 = 500;
    let fps: f64 = 120000000000000.0;
    let mut dt: f64 = 1.0 / fps;

    // sdl setup
    let sdl = sdl2::init().unwrap();
    let mut event_pump = sdl.event_pump().unwrap();
    let video = sdl.video().unwrap();
    let window = video
        .window("wasans", screen_width, screen_height)
        .position_centered()
        .resizable()
        .build()
        .unwrap();
    let mut canvas = window.into_canvas().build().unwrap();
    let mut clock = Clock::new(1.0 / fps);

    // scroll adaptor setup
    let mut adaptor =
        ScrollAdaptor::new(screen_width as f64, screen_height as f64, None, None, None);
    let wheel_sensitivity = 0.1;

    // simulator setup

    /* test setup:
     * bodies: 10000
     * generate_radius: 50
     * dt: 1 / 300
     * loops: single loops
     */

    let mut world = World::new(vec![]);
    let updater = updater::default::Updater::new(2.0, 0.1);
    let mut running = false;

    let generate_radius = 50.0;
    let mut rng = rand::rng();

    let n = std::env::var("NUM_BODIES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(10000);

    for _ in 0..n {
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

    'running: loop {
        dt = clock.last_dt;

        let mouse_state = event_pump.mouse_state();

        for event in event_pump.poll_iter() {
            match event {
                Event::Quit { .. } => break 'running,
                Event::Window { win_event, .. } => {
                    if let WindowEvent::Resized(width, height) = win_event {
                        screen_width = width as u32;
                        screen_height = height as u32;
                        adaptor =
                            adaptor.resized(screen_width as f64, screen_height as f64, None, None);
                    }
                }
                Event::MouseMotion {
                    x, y, xrel, yrel, ..
                } => {
                    if mouse_state.left() {
                        let camera_delta =
                            adaptor.unproject_scalev(DVec2::new(xrel as f64, yrel as f64));
                        adaptor = adaptor.moved(-camera_delta);
                    }
                }
                Event::MouseWheel {
                    x, y, direction, ..
                } => {
                    let amount = match direction {
                        MouseWheelDirection::Normal => y,
                        MouseWheelDirection::Flipped => -y,
                        _ => 0,
                    };
                    adaptor = adaptor.zoom(amount as f64 * wheel_sensitivity);
                }
                Event::KeyDown {
                    keycode: Some(key), ..
                } => {
                    if key == Keycode::Space {
                        running = !running;
                    }
                }

                _ => {}
            }
        }

        if running {
            world = updater.update(&world, 1.0 / 100.0);
        }

        canvas.set_draw_color(Color::RGB(0, 0, 0));
        canvas.clear();

        for body in world.bodies.iter() {
            let center_position = adaptor.project(body.position);
            let radius = body.mass.sqrt() * 0.2;
            let size = adaptor.project_scalev(DVec2::new(radius, -radius));
            let rect_position = center_position - size / 2.0;

            let rect = Rect::new(
                rect_position.x as i32,
                rect_position.y as i32,
                size.x as u32,
                size.y as u32,
            );

            canvas.set_draw_color(Color::RGB(255, 255, 255));
            canvas.fill_rect(rect).unwrap();
        }

        adaptor = adaptor.updated(dt);

        canvas.present();
        clock = clock.tick(fps);
    }
}
