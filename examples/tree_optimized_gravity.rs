use clock::Clock;
use glam::DVec2;
use physicsrs::Body;
use physicsrs::World;
use physicsrs::updater;
use physicsrs::updater::tree_optimizing::Node;
use rand::Rng;
use scrollrs::ScrollAdaptor;
use scrollrs::{self, Projector};
use sdl2::event::Event;
use sdl2::event::WindowEvent;
use sdl2::keyboard::Keycode;
use sdl2::mouse::MouseWheelDirection;
use sdl2::pixels::Color;
use sdl2::rect::Point;
use sdl2::rect::Rect;
use sdl2::render::WindowCanvas;
use std::sync::Arc;

fn main() {
    // window setup
    let mut screen_width: u32 = 500;
    let mut screen_height: u32 = 500;
    let fps: f64 = 120000000000000.0;
    let mut dt: f64;

    physicsrs::metrics::start_logger(std::time::Duration::from_secs(2));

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
    let updater = updater::tree_optimizing::Updater::new(0.3, 0.1, 0.4);
    let mut running = false;
    let show_nodes: bool = false;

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
                Event::MouseMotion { xrel, yrel, .. } => {
                    if mouse_state.left() {
                        let camera_delta =
                            adaptor.unproject_scalev(DVec2::new(xrel as f64, yrel as f64));
                        adaptor = adaptor.moved(-camera_delta);
                    }
                }
                Event::MouseWheel { y, direction, .. } => {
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

        let root_node = Arc::new(updater.create_root_node(&world));
        if running {
            world = updater.update_with_node(&world, 1.0 / 300.0, root_node.clone());
        }

        canvas.set_draw_color(Color::RGB(0, 0, 0));
        canvas.clear();

        if show_nodes {
            canvas.set_draw_color(Color::RGB(255, 0, 0));
            draw_node(&root_node, &adaptor, &mut canvas, true);

            canvas.set_draw_color(Color::RGB(255, 255, 0));
            draw_node(&root_node, &adaptor, &mut canvas, false);
        }

        canvas.set_draw_color(Color::RGB(255, 255, 255));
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

            canvas.fill_rect(rect).unwrap();
        }

        adaptor = adaptor.updated(dt);

        canvas.present();
        clock = clock.tick(fps);
    }
}

fn draw_node(node: &Node, adaptor: &ScrollAdaptor, canvas: &mut WindowCanvas, recursive: bool) {
    if let Some(chilcren) = node.children.clone()
        && recursive
    {
        if chilcren.len() != 4 {
            println!("...?");
        }
        chilcren
            .into_iter()
            .for_each(|child| draw_node(child.as_ref(), adaptor, canvas, true));
    } else {
        let center = adaptor.project(node.center);
        let left_top = adaptor.project(DVec2::new(node.region.min_x, node.region.max_y));
        let right_bottom = adaptor.project(DVec2::new(node.region.max_x, node.region.min_y));

        canvas
            .draw_point(Point::new(center.x as i32, center.y as i32))
            .unwrap();

        canvas
            .draw_rect(Rect::new(
                left_top.x as i32,
                left_top.y as i32,
                (right_bottom.x - left_top.x) as u32,
                (right_bottom.y - left_top.y) as u32,
            ))
            .unwrap();
    }
}
