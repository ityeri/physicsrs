use clock::Clock;
use glam::DVec2;
use parking_lot::RwLock;
use physicsrs::Body;
use physicsrs::World;
use physicsrs::updater;
use physicsrs::updater::tree_optimizing::Node;
use physicsrs::{GpuRenderer, LodManager, ViewFrustum, rect_to_line_vertices};
use rand::Rng;
use sdl2::event::Event;
use sdl2::event::WindowEvent;
use sdl2::keyboard::Keycode;
use sdl2::mouse::MouseWheelDirection;
use sdl2::video::GLProfile;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

/// Double-buffered world state to minimize lock contention
struct DoubleBufferedWorld {
    buffers: [RwLock<World>; 2],
    /// Index of the buffer currently being read by the renderer (0 or 1)
    read_index: AtomicUsize,
}

impl DoubleBufferedWorld {
    fn new(world: World) -> Self {
        Self {
            buffers: [RwLock::new(world.clone()), RwLock::new(world)],
            read_index: AtomicUsize::new(0),
        }
    }

    /// Get a read lock on the current render buffer (non-blocking for simulation)
    fn read_for_render(&self) -> parking_lot::RwLockReadGuard<'_, World> {
        let idx = self.read_index.load(Ordering::Acquire);
        self.buffers[idx].read()
    }

    /// Simulation writes to the back buffer, then swaps
    fn write_and_swap(&self, new_world: World) {
        let read_idx = self.read_index.load(Ordering::Acquire);
        let write_idx = 1 - read_idx;

        // Write to back buffer
        *self.buffers[write_idx].write() = new_world;

        // Swap buffers (renderer will pick up new buffer on next frame)
        self.read_index.store(write_idx, Ordering::Release);
    }

    /// Get a clone of the current world for simulation to work on
    fn clone_for_simulation(&self) -> World {
        let idx = self.read_index.load(Ordering::Acquire);
        self.buffers[idx].read().clone()
    }
}

fn main() {
    // Window setup
    let mut screen_width: u32 = 900;
    let mut screen_height: u32 = 900;
    let render_fps: f64 = 1e15; // Uncapped rendering

    physicsrs::metrics::start_logger(std::time::Duration::from_secs(2));

    // SDL + OpenGL setup
    let sdl = sdl2::init().unwrap();
    let mut event_pump = sdl.event_pump().unwrap();
    let video = sdl.video().unwrap();

    let gl_attr = video.gl_attr();
    gl_attr.set_context_profile(GLProfile::Core);
    gl_attr.set_context_version(3, 3);
    gl_attr.set_double_buffer(true);

    let window = video
        .window(
            "N-Body Simulation (GPU + LOD + Threaded)",
            screen_width,
            screen_height,
        )
        .position_centered()
        .resizable()
        .opengl()
        .build()
        .unwrap();

    let _gl_context = window.gl_create_context().unwrap();
    window.gl_make_current(&_gl_context).unwrap();
    gl::load_with(|s| video.gl_get_proc_address(s) as *const _);

    // VSync off for max performance
    video
        .gl_set_swap_interval(sdl2::video::SwapInterval::Immediate)
        .ok();

    // Create renderer and LOD manager
    let mut renderer = unsafe { GpuRenderer::new(screen_width, screen_height).unwrap() };
    let mut lod_manager = LodManager::with_settings(1.5, 0.4, 2_000_000);

    let mut clock = Clock::new(1.0 / render_fps);

    // Camera
    let mut camera_pos = DVec2::ZERO;
    let zoom_sensitivity = 0.12;
    let min_zoom = 0.0001;
    let max_zoom = 50000.0;

    // Body count
    let n = std::env::var("NUM_BODIES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1_000_000);

    println!("Generating {} bodies...", n);
    let gen_start = Instant::now();

    let generate_radius = (n as f64).sqrt() * 1.2;
    let mut rng = rand::rng();

    let mut bodies = Vec::with_capacity(n);
    for i in 0..n {
        if i % 250_000 == 0 && i > 0 {
            println!("  {} bodies...", i);
        }

        let position = loop {
            let p = DVec2::new(
                rng.random_range(-generate_radius..generate_radius),
                rng.random_range(-generate_radius..generate_radius),
            );
            if p.length() <= generate_radius {
                break p;
            }
        };

        bodies.push(Body::new(position, position, 2.0));
    }

    println!(
        "Generated {} bodies in {:.2}s",
        n,
        gen_start.elapsed().as_secs_f64()
    );
    println!();
    println!("Controls:");
    println!("  Space     - Start/stop simulation");
    println!("  S         - Toggle stats");
    println!("  Mouse     - Drag to pan, wheel to zoom");
    println!();
    println!("Environment variables:");
    println!("  NUM_BODIES=1000000  - Number of bodies (default: 1000000)");
    println!("  TIME_SCALE=1.0      - Simulation speed multiplier (default: 1.0)");
    println!();

    // Shared state between threads - double-buffered for minimal lock contention
    let world = Arc::new(DoubleBufferedWorld::new(World::new(bodies)));
    let running = Arc::new(AtomicBool::new(false));
    let shutdown = Arc::new(AtomicBool::new(false));
    let physics_step_count = Arc::new(AtomicU64::new(0));

    // Simulation thread
    let sim_world = Arc::clone(&world);
    let sim_running = Arc::clone(&running);
    let sim_shutdown = Arc::clone(&shutdown);
    let sim_step_count = Arc::clone(&physics_step_count);

    let sim_thread = std::thread::spawn(move || {
        let updater = updater::tree_optimizing::Updater::new(0.3, 0.1, 0.4);

        // Time scale: higher = faster simulation (default 1.0)
        let time_scale = std::env::var("TIME_SCALE")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(1.0);
        let dt = (1.0 / 300.0) * time_scale;

        loop {
            if sim_shutdown.load(Ordering::Relaxed) {
                break;
            }

            if sim_running.load(Ordering::Relaxed) {
                // Get current world state (non-blocking read)
                let current_world = sim_world.clone_for_simulation();
                let root = Arc::new(updater.create_root_node(&current_world));
                let new_world = updater.update_with_node(&current_world, dt, root);

                // Write to back buffer and swap (minimal lock time)
                sim_world.write_and_swap(new_world);
                sim_step_count.fetch_add(1, Ordering::Relaxed);
            } else {
                // Sleep when paused to not burn CPU
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
    });

    // Initial zoom
    let mut zoom = (screen_width as f64 / generate_radius / 2.5).max(min_zoom);

    // FPS tracking
    let mut frame_count = 0u64;
    let mut last_fps_time = Instant::now();
    let mut fps_display = 0.0f64;
    let mut sps_display = 0.0f64;
    let mut last_step_count = 0u64;
    let mut show_stats = true;
    let show_nodes = false;

    'running: loop {
        let mouse = event_pump.mouse_state();

        for event in event_pump.poll_iter() {
            match event {
                Event::Quit { .. } => break 'running,

                Event::Window {
                    win_event: WindowEvent::Resized(w, h),
                    ..
                } => {
                    screen_width = w as u32;
                    screen_height = h as u32;
                    renderer.resize(screen_width, screen_height);
                }

                Event::MouseMotion { xrel, yrel, .. } if mouse.left() => {
                    camera_pos.x -= xrel as f64 / zoom;
                    camera_pos.y += yrel as f64 / zoom;
                }

                Event::MouseWheel { y, direction, .. } => {
                    let dir = match direction {
                        MouseWheelDirection::Normal => y,
                        MouseWheelDirection::Flipped => -y,
                        _ => 0,
                    };
                    zoom =
                        (zoom * (1.0_f64 + zoom_sensitivity).powi(dir)).clamp(min_zoom, max_zoom);
                }

                Event::KeyDown {
                    keycode: Some(Keycode::Space),
                    ..
                } => {
                    let was_running = running.load(Ordering::Relaxed);
                    running.store(!was_running, Ordering::Relaxed);
                    println!(
                        "Simulation {}",
                        if !was_running { "STARTED" } else { "PAUSED" }
                    );
                }
                Event::KeyDown {
                    keycode: Some(Keycode::S),
                    ..
                } => show_stats = !show_stats,

                _ => {}
            }
        }

        // Render - read world state
        renderer.clear(0.01, 0.01, 0.02);

        let vp = renderer.build_view_projection_matrix(
            camera_pos,
            zoom,
            screen_width as f64,
            screen_height as f64,
        );

        let frustum =
            ViewFrustum::from_camera(camera_pos, zoom, screen_width as f64, screen_height as f64);

        // Read world for rendering (fast, doesn't block simulation)
        let world_snapshot = world.read_for_render();

        let lod_start = Instant::now();
        let items = lod_manager.process_bodies(
            &world_snapshot.bodies,
            &frustum,
            zoom,
            screen_width as f64,
            screen_height as f64,
        );
        let lod_ms = lod_start.elapsed().as_secs_f64() * 1000.0;

        let render_start = Instant::now();
        renderer.render_lod_items(items, &vp, [1.0, 1.0, 1.0], zoom);
        let render_ms = render_start.elapsed().as_secs_f64() * 1000.0;

        let body_count = world_snapshot.bodies.len();

        // Debug: tree nodes
        if show_nodes && !world_snapshot.bodies.is_empty() {
            let updater = updater::tree_optimizing::Updater::new(0.3, 0.1, 0.4);
            let root = Arc::new(updater.create_root_node(&world_snapshot));
            drop(world_snapshot); // Release lock before line collection
            let mut lines = Vec::new();
            collect_node_lines(&root, &mut lines, &frustum, 4);
            renderer.render_lines(&lines, &vp, [0.3, 0.1, 0.1]);
        } else {
            drop(world_snapshot); // Release lock
        }

        // FPS
        frame_count += 1;
        let now = Instant::now();
        if now.duration_since(last_fps_time).as_secs_f64() >= 0.5 {
            let elapsed = now.duration_since(last_fps_time).as_secs_f64();
            fps_display = frame_count as f64 / elapsed;

            // Calculate physics steps per second
            let current_steps = physics_step_count.load(Ordering::Relaxed);
            sps_display = (current_steps - last_step_count) as f64 / elapsed;
            last_step_count = current_steps;

            frame_count = 0;
            last_fps_time = now;

            if show_stats {
                let stats = lod_manager.stats();
                let is_running = running.load(Ordering::Relaxed);
                println!(
                    "FPS: {:5.1} | SPS: {:5.1} | {} | Bodies: {:7} | Visible: {:7} (circles: {:6}, points: {:6}) | LOD: {:5.2}ms | GPU: {:5.2}ms",
                    fps_display,
                    sps_display,
                    if is_running { "RUN " } else { "STOP" },
                    body_count,
                    stats.total_render_items,
                    stats.circles,
                    stats.points,
                    lod_ms,
                    render_ms,
                );
            }
        }

        window.gl_swap_window();
        clock = clock.tick(render_fps);
    }

    // Shutdown simulation thread
    shutdown.store(true, Ordering::Relaxed);
    sim_thread.join().unwrap();
}

fn collect_node_lines(node: &Node, lines: &mut Vec<f32>, frustum: &ViewFrustum, depth: u32) {
    if depth == 0 {
        return;
    }
    if !frustum.intersects_rect(
        node.region.min_x,
        node.region.min_y,
        node.region.max_x,
        node.region.max_y,
    ) {
        return;
    }

    lines.extend_from_slice(&rect_to_line_vertices(
        node.region.min_x,
        node.region.min_y,
        node.region.max_x,
        node.region.max_y,
    ));

    if let Some(children) = &node.children {
        for c in children {
            collect_node_lines(c.as_ref(), lines, frustum, depth - 1);
        }
    }
}
