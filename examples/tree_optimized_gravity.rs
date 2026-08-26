use ::glam::DVec2;
use ::rand::Rng as _;
use clock::Clock;
use macroquad::prelude::*;
use physicsrs::Body;
use physicsrs::World;
use physicsrs::updater;
use physicsrs::updater::tree_optimizing::Node;
use scrollrs::ScrollAdaptor;
use scrollrs::{self, Projector};
use std::sync::Arc;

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
    let fps: f64 = 1200000000000000000.0;
    let mut dt: f64 = 1.0 / fps;

    let mut clock = Clock::new(1.0 / fps);

    // scroll adaptor setup
    let mut adaptor =
        ScrollAdaptor::new(window_width as f64, window_height as f64, None, None, None);
    let wheel_sensitivity = 0.03;
    let mut prev_mouse_position = DVec2::new(mouse_position().0 as f64, mouse_position().1 as f64);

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
    let mut rng = ::rand::rng();

    for _ in 0..100000 {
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

        let root_node = Arc::new(updater.create_root_node(&world));
        if running {
            world = updater.update_with_node(&world, 1.0 / 70.0, root_node.clone());
        }

        clear_background(BLACK);

        if show_nodes {
            draw_node(&root_node, &adaptor, true, RED);
            draw_node(&root_node, &adaptor, false, YELLOW);
        }

        for body in world.bodies.iter() {
            let center_position = adaptor.project(body.position);
            let radius = body.mass.sqrt() * 0.2;
            let size = {
                let projected_size = adaptor.project_scalev(DVec2::new(radius, -radius));

                if projected_size.length() < 0.5 {
                    DVec2::new(0.5, 0.5)
                } else {
                    projected_size
                }
            };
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

fn draw_node(node: &Node, adaptor: &ScrollAdaptor, recursive: bool, color: Color) {
    if let Some(children) = node.children.clone()
        && recursive
    {
        if children.len() != 4 {
            println!("...?");
        }
        children
            .into_iter()
            .for_each(|child| draw_node(child.as_ref(), adaptor, true, color));
    } else {
        let center = adaptor.project(node.center);
        let left_top = adaptor.project(DVec2::new(node.region.min_x, node.region.max_y));
        let right_bottom = adaptor.project(DVec2::new(node.region.max_x, node.region.min_y));

        draw_circle(center.x as f32, center.y as f32, 1.0, color);

        draw_rectangle_lines(
            left_top.x as f32,
            left_top.y as f32,
            (right_bottom.x - left_top.x) as f32,
            (right_bottom.y - left_top.y) as f32,
            1.0,
            color,
        );
    }
}
