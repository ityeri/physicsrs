//! GPU-accelerated renderer using OpenGL + SDL2
//!
//! High-performance rendering with crisp, realistic visuals for n-body simulations.

use gl::types::*;
use glam::{DVec2, Mat4};
use std::ffi::CString;
use std::ptr;

use crate::lod::RenderItem;

/// Vertex shader for instanced circle rendering
const CIRCLE_VERTEX_SHADER: &str = r#"
#version 330 core
layout (location = 0) in vec2 aQuadPos;       // Quad vertex position [-1, 1]
layout (location = 1) in vec2 aWorldPos;      // Instance world position
layout (location = 2) in float aRadius;       // Instance radius

uniform mat4 uViewProjection;

out vec2 vLocalPos;

void main() {
    vec2 worldPos = aQuadPos * aRadius + aWorldPos;
    gl_Position = uViewProjection * vec4(worldPos, 0.0, 1.0);
    vLocalPos = aQuadPos;
}
"#;

/// Fragment shader for crisp circle rendering with subtle glow
const CIRCLE_FRAGMENT_SHADER: &str = r#"
#version 330 core
in vec2 vLocalPos;

out vec4 FragColor;

uniform vec3 uColor;

void main() {
    float dist = length(vLocalPos);
    
    // Hard circle edge with subtle anti-aliasing
    float alpha = 1.0 - smoothstep(0.85, 1.0, dist);
    
    // Slight brightness variation for depth effect
    float brightness = 1.0 - dist * 0.2;
    
    if (alpha < 0.01) {
        discard;
    }
    
    FragColor = vec4(uColor * brightness, alpha);
}
"#;

/// Vertex shader for point rendering (sub-pixel bodies)
const POINT_VERTEX_SHADER: &str = r#"
#version 330 core
layout (location = 0) in vec2 aWorldPos;
layout (location = 1) in float aBrightness;

uniform mat4 uViewProjection;
uniform float uPointSize;

out float vBrightness;

void main() {
    gl_Position = uViewProjection * vec4(aWorldPos, 0.0, 1.0);
    gl_PointSize = uPointSize;
    vBrightness = aBrightness;
}
"#;

/// Fragment shader for point rendering - bright, star-like points
const POINT_FRAGMENT_SHADER: &str = r#"
#version 330 core
in float vBrightness;

out vec4 FragColor;

uniform vec3 uColor;

void main() {
    // Distance from point center (gl_PointCoord is 0-1)
    vec2 coord = gl_PointCoord * 2.0 - 1.0;
    float dist = length(coord);
    
    // Sharp bright core with soft falloff
    float core = 1.0 - smoothstep(0.0, 0.3, dist);
    float glow = 1.0 - smoothstep(0.2, 1.0, dist);
    float alpha = (core * 0.8 + glow * 0.4) * vBrightness;
    
    if (alpha < 0.01) {
        discard;
    }
    
    // Bright white-ish color for star-like appearance
    vec3 color = mix(uColor, vec3(1.0), core * 0.5);
    
    FragColor = vec4(color, alpha);
}
"#;

/// Vertex shader for line rendering (debug)
const LINE_VERTEX_SHADER: &str = r#"
#version 330 core
layout (location = 0) in vec2 aPos;

uniform mat4 uViewProjection;

void main() {
    gl_Position = uViewProjection * vec4(aPos, 0.0, 1.0);
}
"#;

/// Fragment shader for line rendering
const LINE_FRAGMENT_SHADER: &str = r#"
#version 330 core
out vec4 FragColor;

uniform vec3 uColor;

void main() {
    FragColor = vec4(uColor, 1.0);
}
"#;

/// Instance data for circle rendering
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BodyInstance {
    pub position: [f32; 2],
    pub size: f32,
}

/// Instance data for point rendering
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PointInstance {
    pub position: [f32; 2],
    pub brightness: f32,
}

/// GPU Renderer for high-performance body rendering
pub struct GpuRenderer {
    // Circle rendering
    circle_shader: GLuint,
    circle_vao: GLuint,
    circle_quad_vbo: GLuint,
    circle_instance_vbo: GLuint,
    circle_capacity: usize,

    // Point rendering
    point_shader: GLuint,
    point_vao: GLuint,
    point_vbo: GLuint,
    point_capacity: usize,

    // Line rendering (debug)
    line_shader: GLuint,
    line_vao: GLuint,
    line_vbo: GLuint,
    line_capacity: usize,

    // Screen dimensions
    screen_width: f32,
    screen_height: f32,

    // Reusable buffers
    circle_buffer: Vec<BodyInstance>,
    point_buffer: Vec<PointInstance>,
}

impl GpuRenderer {
    /// Create a new GPU renderer
    ///
    /// # Safety
    /// Must be called after OpenGL context is created and made current
    pub unsafe fn new(screen_width: u32, screen_height: u32) -> Result<Self, String> {
        unsafe {
            // Compile shaders
            let circle_shader = Self::create_program(CIRCLE_VERTEX_SHADER, CIRCLE_FRAGMENT_SHADER)?;
            let point_shader = Self::create_program(POINT_VERTEX_SHADER, POINT_FRAGMENT_SHADER)?;
            let line_shader = Self::create_program(LINE_VERTEX_SHADER, LINE_FRAGMENT_SHADER)?;

            // Create buffers
            let (circle_vao, circle_quad_vbo, circle_instance_vbo) = Self::create_circle_buffers();
            let (point_vao, point_vbo) = Self::create_point_buffers();
            let (line_vao, line_vbo) = Self::create_line_buffers();

            // Enable blending and point sprites
            gl::Enable(gl::BLEND);
            gl::BlendFunc(gl::SRC_ALPHA, gl::ONE_MINUS_SRC_ALPHA);
            gl::Enable(gl::PROGRAM_POINT_SIZE);

            Ok(Self {
                circle_shader,
                circle_vao,
                circle_quad_vbo,
                circle_instance_vbo,
                circle_capacity: 0,
                point_shader,
                point_vao,
                point_vbo,
                point_capacity: 0,
                line_shader,
                line_vao,
                line_vbo,
                line_capacity: 0,
                screen_width: screen_width as f32,
                screen_height: screen_height as f32,
                circle_buffer: Vec::with_capacity(500_000),
                point_buffer: Vec::with_capacity(500_000),
            })
        }
    }

    unsafe fn create_program(vert_src: &str, frag_src: &str) -> Result<GLuint, String> {
        unsafe {
            let vert = Self::compile_shader(vert_src, gl::VERTEX_SHADER)?;
            let frag = Self::compile_shader(frag_src, gl::FRAGMENT_SHADER)?;

            let program = gl::CreateProgram();
            gl::AttachShader(program, vert);
            gl::AttachShader(program, frag);
            gl::LinkProgram(program);

            let mut success = 0;
            gl::GetProgramiv(program, gl::LINK_STATUS, &mut success);
            if success != gl::TRUE as GLint {
                let mut len = 0;
                gl::GetProgramiv(program, gl::INFO_LOG_LENGTH, &mut len);
                let mut buf = vec![0u8; len as usize];
                gl::GetProgramInfoLog(program, len, ptr::null_mut(), buf.as_mut_ptr() as *mut _);
                return Err(format!("Link error: {}", String::from_utf8_lossy(&buf)));
            }

            gl::DeleteShader(vert);
            gl::DeleteShader(frag);

            Ok(program)
        }
    }

    unsafe fn compile_shader(src: &str, shader_type: GLenum) -> Result<GLuint, String> {
        unsafe {
            let shader = gl::CreateShader(shader_type);
            let c_str = CString::new(src).unwrap();
            gl::ShaderSource(shader, 1, &c_str.as_ptr(), ptr::null());
            gl::CompileShader(shader);

            let mut success = 0;
            gl::GetShaderiv(shader, gl::COMPILE_STATUS, &mut success);
            if success != gl::TRUE as GLint {
                let mut len = 0;
                gl::GetShaderiv(shader, gl::INFO_LOG_LENGTH, &mut len);
                let mut buf = vec![0u8; len as usize];
                gl::GetShaderInfoLog(shader, len, ptr::null_mut(), buf.as_mut_ptr() as *mut _);
                let name = if shader_type == gl::VERTEX_SHADER {
                    "Vertex"
                } else {
                    "Fragment"
                };
                return Err(format!(
                    "{} shader error: {}",
                    name,
                    String::from_utf8_lossy(&buf)
                ));
            }

            Ok(shader)
        }
    }

    unsafe fn create_circle_buffers() -> (GLuint, GLuint, GLuint) {
        unsafe {
            let mut vao = 0;
            let mut quad_vbo = 0;
            let mut instance_vbo = 0;

            gl::GenVertexArrays(1, &mut vao);
            gl::GenBuffers(1, &mut quad_vbo);
            gl::GenBuffers(1, &mut instance_vbo);

            gl::BindVertexArray(vao);

            // Quad vertices
            let quad: [f32; 12] = [
                -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
            ];

            gl::BindBuffer(gl::ARRAY_BUFFER, quad_vbo);
            gl::BufferData(
                gl::ARRAY_BUFFER,
                (quad.len() * 4) as GLsizeiptr,
                quad.as_ptr() as *const _,
                gl::STATIC_DRAW,
            );

            // Quad position attribute
            gl::VertexAttribPointer(0, 2, gl::FLOAT, gl::FALSE, 8, ptr::null());
            gl::EnableVertexAttribArray(0);

            // Instance buffer setup
            gl::BindBuffer(gl::ARRAY_BUFFER, instance_vbo);

            // World position (vec2)
            gl::VertexAttribPointer(1, 2, gl::FLOAT, gl::FALSE, 12, ptr::null());
            gl::EnableVertexAttribArray(1);
            gl::VertexAttribDivisor(1, 1);

            // Radius (float)
            gl::VertexAttribPointer(2, 1, gl::FLOAT, gl::FALSE, 12, 8 as *const _);
            gl::EnableVertexAttribArray(2);
            gl::VertexAttribDivisor(2, 1);

            gl::BindVertexArray(0);

            (vao, quad_vbo, instance_vbo)
        }
    }

    unsafe fn create_point_buffers() -> (GLuint, GLuint) {
        unsafe {
            let mut vao = 0;
            let mut vbo = 0;

            gl::GenVertexArrays(1, &mut vao);
            gl::GenBuffers(1, &mut vbo);

            gl::BindVertexArray(vao);
            gl::BindBuffer(gl::ARRAY_BUFFER, vbo);

            // Position (vec2)
            gl::VertexAttribPointer(0, 2, gl::FLOAT, gl::FALSE, 12, ptr::null());
            gl::EnableVertexAttribArray(0);

            // Brightness (float)
            gl::VertexAttribPointer(1, 1, gl::FLOAT, gl::FALSE, 12, 8 as *const _);
            gl::EnableVertexAttribArray(1);

            gl::BindVertexArray(0);

            (vao, vbo)
        }
    }

    unsafe fn create_line_buffers() -> (GLuint, GLuint) {
        unsafe {
            let mut vao = 0;
            let mut vbo = 0;

            gl::GenVertexArrays(1, &mut vao);
            gl::GenBuffers(1, &mut vbo);

            gl::BindVertexArray(vao);
            gl::BindBuffer(gl::ARRAY_BUFFER, vbo);

            gl::VertexAttribPointer(0, 2, gl::FLOAT, gl::FALSE, 8, ptr::null());
            gl::EnableVertexAttribArray(0);

            gl::BindVertexArray(0);

            (vao, vbo)
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.screen_width = width as f32;
        self.screen_height = height as f32;
        unsafe {
            gl::Viewport(0, 0, width as GLsizei, height as GLsizei);
        }
    }

    pub fn clear(&self, r: f32, g: f32, b: f32) {
        unsafe {
            gl::ClearColor(r, g, b, 1.0);
            gl::Clear(gl::COLOR_BUFFER_BIT);
        }
    }

    pub fn build_view_projection_matrix(
        &self,
        camera_pos: DVec2,
        zoom: f64,
        screen_width: f64,
        screen_height: f64,
    ) -> Mat4 {
        let half_w = (screen_width / 2.0 / zoom) as f32;
        let half_h = (screen_height / 2.0 / zoom) as f32;
        let cx = camera_pos.x as f32;
        let cy = camera_pos.y as f32;

        Mat4::orthographic_rh(
            cx - half_w,
            cx + half_w,
            cy - half_h,
            cy + half_h,
            -1.0,
            1.0,
        )
    }

    /// Render LOD items with crisp, realistic appearance
    pub fn render_lod_items(
        &mut self,
        items: &[RenderItem],
        view_projection: &Mat4,
        color: [f32; 3],
        zoom: f64,
    ) {
        // Sort into buffers
        self.circle_buffer.clear();
        self.point_buffer.clear();

        for item in items {
            match item {
                RenderItem::Circle { x, y, radius } => {
                    self.circle_buffer.push(BodyInstance {
                        position: [*x, *y],
                        size: *radius,
                    });
                }
                RenderItem::Point { x, y, brightness } => {
                    self.point_buffer.push(PointInstance {
                        position: [*x, *y],
                        brightness: *brightness,
                    });
                }
            }
        }

        // Render points first (background)
        if !self.point_buffer.is_empty() {
            self.render_points(view_projection, color, zoom);
        }

        // Render circles on top (foreground)
        if !self.circle_buffer.is_empty() {
            self.render_circles(view_projection, color);
        }
    }

    fn render_circles(&mut self, vp: &Mat4, color: [f32; 3]) {
        let instances = &self.circle_buffer;
        if instances.is_empty() {
            return;
        }

        unsafe {
            gl::BindBuffer(gl::ARRAY_BUFFER, self.circle_instance_vbo);

            if instances.len() > self.circle_capacity {
                let cap = instances.len().max(self.circle_capacity * 2).max(10000);
                gl::BufferData(
                    gl::ARRAY_BUFFER,
                    (cap * std::mem::size_of::<BodyInstance>()) as GLsizeiptr,
                    ptr::null(),
                    gl::DYNAMIC_DRAW,
                );
                self.circle_capacity = cap;
            }

            gl::BufferSubData(
                gl::ARRAY_BUFFER,
                0,
                (instances.len() * std::mem::size_of::<BodyInstance>()) as GLsizeiptr,
                instances.as_ptr() as *const _,
            );

            gl::UseProgram(self.circle_shader);

            let vp_loc = gl::GetUniformLocation(
                self.circle_shader,
                b"uViewProjection\0".as_ptr() as *const _,
            );
            gl::UniformMatrix4fv(vp_loc, 1, gl::FALSE, vp.to_cols_array().as_ptr());

            let color_loc =
                gl::GetUniformLocation(self.circle_shader, b"uColor\0".as_ptr() as *const _);
            gl::Uniform3f(color_loc, color[0], color[1], color[2]);

            gl::BindVertexArray(self.circle_vao);
            gl::DrawArraysInstanced(gl::TRIANGLES, 0, 6, instances.len() as GLsizei);
            gl::BindVertexArray(0);
        }
    }

    fn render_points(&mut self, vp: &Mat4, color: [f32; 3], zoom: f64) {
        let instances = &self.point_buffer;
        if instances.is_empty() {
            return;
        }

        unsafe {
            gl::BindBuffer(gl::ARRAY_BUFFER, self.point_vbo);

            if instances.len() > self.point_capacity {
                let cap = instances.len().max(self.point_capacity * 2).max(10000);
                gl::BufferData(
                    gl::ARRAY_BUFFER,
                    (cap * std::mem::size_of::<PointInstance>()) as GLsizeiptr,
                    ptr::null(),
                    gl::DYNAMIC_DRAW,
                );
                self.point_capacity = cap;
            }

            gl::BufferSubData(
                gl::ARRAY_BUFFER,
                0,
                (instances.len() * std::mem::size_of::<PointInstance>()) as GLsizeiptr,
                instances.as_ptr() as *const _,
            );

            gl::UseProgram(self.point_shader);

            let vp_loc = gl::GetUniformLocation(
                self.point_shader,
                b"uViewProjection\0".as_ptr() as *const _,
            );
            gl::UniformMatrix4fv(vp_loc, 1, gl::FALSE, vp.to_cols_array().as_ptr());

            let color_loc =
                gl::GetUniformLocation(self.point_shader, b"uColor\0".as_ptr() as *const _);
            gl::Uniform3f(color_loc, color[0], color[1], color[2]);

            // Point size - slightly larger at higher zoom for visibility
            let point_size = (2.0 + (zoom.log2() * 0.3).max(0.0) as f32).min(6.0);
            let size_loc =
                gl::GetUniformLocation(self.point_shader, b"uPointSize\0".as_ptr() as *const _);
            gl::Uniform1f(size_loc, point_size);

            gl::BindVertexArray(self.point_vao);
            gl::DrawArrays(gl::POINTS, 0, instances.len() as GLsizei);
            gl::BindVertexArray(0);
        }
    }

    /// Legacy API for direct body rendering (no LOD)
    pub fn render_bodies(&mut self, instances: &[BodyInstance], vp: &Mat4, color: [f32; 3]) {
        if instances.is_empty() {
            return;
        }

        unsafe {
            gl::BindBuffer(gl::ARRAY_BUFFER, self.circle_instance_vbo);

            if instances.len() > self.circle_capacity {
                let cap = instances.len().max(self.circle_capacity * 2).max(10000);
                gl::BufferData(
                    gl::ARRAY_BUFFER,
                    (cap * std::mem::size_of::<BodyInstance>()) as GLsizeiptr,
                    ptr::null(),
                    gl::DYNAMIC_DRAW,
                );
                self.circle_capacity = cap;
            }

            gl::BufferSubData(
                gl::ARRAY_BUFFER,
                0,
                (instances.len() * std::mem::size_of::<BodyInstance>()) as GLsizeiptr,
                instances.as_ptr() as *const _,
            );

            gl::UseProgram(self.circle_shader);

            let vp_loc = gl::GetUniformLocation(
                self.circle_shader,
                b"uViewProjection\0".as_ptr() as *const _,
            );
            gl::UniformMatrix4fv(vp_loc, 1, gl::FALSE, vp.to_cols_array().as_ptr());

            let color_loc =
                gl::GetUniformLocation(self.circle_shader, b"uColor\0".as_ptr() as *const _);
            gl::Uniform3f(color_loc, color[0], color[1], color[2]);

            gl::BindVertexArray(self.circle_vao);
            gl::DrawArraysInstanced(gl::TRIANGLES, 0, 6, instances.len() as GLsizei);
            gl::BindVertexArray(0);
        }
    }

    /// Render lines for debugging
    pub fn render_lines(&mut self, vertices: &[f32], vp: &Mat4, color: [f32; 3]) {
        if vertices.is_empty() {
            return;
        }

        let count = vertices.len() / 2;

        unsafe {
            gl::BindBuffer(gl::ARRAY_BUFFER, self.line_vbo);

            if vertices.len() > self.line_capacity {
                let cap = vertices.len().max(self.line_capacity * 2).max(1000);
                gl::BufferData(
                    gl::ARRAY_BUFFER,
                    (cap * 4) as GLsizeiptr,
                    ptr::null(),
                    gl::DYNAMIC_DRAW,
                );
                self.line_capacity = cap;
            }

            gl::BufferSubData(
                gl::ARRAY_BUFFER,
                0,
                (vertices.len() * 4) as GLsizeiptr,
                vertices.as_ptr() as *const _,
            );

            gl::UseProgram(self.line_shader);

            let vp_loc =
                gl::GetUniformLocation(self.line_shader, b"uViewProjection\0".as_ptr() as *const _);
            gl::UniformMatrix4fv(vp_loc, 1, gl::FALSE, vp.to_cols_array().as_ptr());

            let color_loc =
                gl::GetUniformLocation(self.line_shader, b"uColor\0".as_ptr() as *const _);
            gl::Uniform3f(color_loc, color[0], color[1], color[2]);

            gl::BindVertexArray(self.line_vao);
            gl::DrawArrays(gl::LINES, 0, count as GLsizei);
            gl::BindVertexArray(0);
        }
    }
}

impl Drop for GpuRenderer {
    fn drop(&mut self) {
        unsafe {
            gl::DeleteProgram(self.circle_shader);
            gl::DeleteProgram(self.point_shader);
            gl::DeleteProgram(self.line_shader);
            gl::DeleteVertexArrays(1, &self.circle_vao);
            gl::DeleteVertexArrays(1, &self.point_vao);
            gl::DeleteVertexArrays(1, &self.line_vao);
            gl::DeleteBuffers(1, &self.circle_quad_vbo);
            gl::DeleteBuffers(1, &self.circle_instance_vbo);
            gl::DeleteBuffers(1, &self.point_vbo);
            gl::DeleteBuffers(1, &self.line_vbo);
        }
    }
}

/// Helper to generate line vertices for rectangles
pub fn rect_to_line_vertices(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> [f32; 16] {
    let (min_x, min_y, max_x, max_y) = (min_x as f32, min_y as f32, max_x as f32, max_y as f32);
    [
        min_x, min_y, max_x, min_y, max_x, min_y, max_x, max_y, max_x, max_y, min_x, max_y, min_x,
        max_y, min_x, min_y,
    ]
}
