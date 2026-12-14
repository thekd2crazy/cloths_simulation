// Shader pour la boite en fil de fer (12 aretes, topologie line_list)
// Reutilise le meme uniform que render.wgsl (binding 0) : on n'a besoin que de view/proj.
struct RenderParams {
    light: vec4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> params: RenderParams;

@vertex
fn vs_box(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return params.proj * params.view * vec4<f32>(position, 1.0);
}

@fragment
fn fs_box() -> @location(0) vec4<f32> {
    return vec4<f32>(0.1, 0.1, 0.1, 1.0); // gris fonce
}
