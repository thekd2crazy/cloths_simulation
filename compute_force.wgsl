// Simulation de tissu masse-ressort.
// Un thread = une particule. A chaque sous-pas :
//   1. somme des forces : gravite + ressorts (forces de rappel) + amortissement
//   2. integration Euler semi-implicite : v += F/m * dt, puis p += v * dt
//   3. collisions : le cube plein (obstacle) et le sol
// Ping-pong : on lit src (etat precedent), on ecrit dst[index] uniquement.

struct Particle {
    position: vec4<f32>,
    velocity: vec4<f32>,
};

// Un ressort vu depuis la particule a : b = l'autre extremite.
// Chaque particule possede MAX_SPRINGS emplacements : springs[a * MAX_SPRINGS + s].
// Emplacement vide : k = 0 (et b = a).
struct Spring {
    a: u32,
    b: u32,
    rest_length: f32,
    k: f32,
};

struct SimulationParams {
    delta_time: f32,      // pas de temps d'UN sous-pas
    particle_count: u32,
    box_size: f32,        // demi-cote du cube obstacle (centre en 0)
    gravity: f32,
    friction: f32,        // 0 = glisse, 1 = colle (sur le cube et le sol)
    max_speed: f32,
    spring_damping: f32,  // amortissement le long des ressorts
    air_damping: f32,     // frottement de l'air
};

@group(0) @binding(0) var<storage, read> src: array<Particle>;
@group(0) @binding(1) var<storage, read_write> dst: array<Particle>;
@group(0) @binding(2) var<uniform> sim: SimulationParams;
@group(0) @binding(3) var<storage, read> springs: array<Spring>;

const MAX_SPRINGS: u32 = 12u;   // 4 structurels + 4 cisaillement + 4 flexion
const RADIUS: f32 = 0.6;        // rayon des spheres (primitives.Sphere)
const MASS: f32 = 1.0;

// Collision avec une surface de normale n : on supprime la vitesse qui rentre
// dans la surface, puis on freine la vitesse tangentielle (frottement).
fn collide(vel: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    var v = vel;
    let vn = dot(v, n);
    if (vn < 0.0) {
        v = v - vn * n;
    }
    let vt = v - dot(v, n) * n;
    return v - vt * sim.friction;
}

@compute @workgroup_size(64)
fn cs_cloth(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if (index >= sim.particle_count) {
        return;
    }

    var pos = src[index].position.xyz;
    var vel = src[index].velocity.xyz;

    // ---------- 1. Forces ----------
    var force = vec3<f32>(0.0, -sim.gravity * MASS, 0.0);

    // Forces de rappel (loi de Hooke) : F = k * (L - L0) * dir
    //   L > L0 (etire)    -> force vers l'autre particule
    //   L < L0 (comprime) -> force qui repousse
    // + amortissement : kd * (vitesse relative projetee sur dir) * dir
    for (var s = 0u; s < MAX_SPRINGS; s++) {
        let spring = springs[index * MAX_SPRINGS + s];
        if (spring.k == 0.0) {
            continue;
        }
        let d = src[spring.b].position.xyz - pos;
        let len = length(d);
        if (len < 1e-6) {
            continue;
        }
        let dir = d / len;
        let stretch = len - spring.rest_length;
        let rel_vel = dot(src[spring.b].velocity.xyz - vel, dir);
        force += (spring.k * stretch + sim.spring_damping * rel_vel) * dir;
    }

    force -= sim.air_damping * vel;

    // ---------- 2. Integration (Euler semi-implicite) ----------
    vel += force / MASS * sim.delta_time;

    let speed = length(vel);
    if (speed > sim.max_speed) {
        vel = vel * (sim.max_speed / speed);
    }

    pos += vel * sim.delta_time;

    // ---------- 3. Collisions ----------
    // Cube plein : la sphere ne doit pas rentrer dans [-B, B]^3 avec B = box_size + rayon.
    // Si elle est dedans, on la ressort par la face la plus proche.
    let B = sim.box_size + RADIUS;
    let p_abs = abs(pos);
    if (all(p_abs < vec3<f32>(B))) {
        let pen = vec3<f32>(B) - p_abs;   // profondeur de penetration par axe
        var axis = 0;
        if (pen.y < pen[axis]) { axis = 1; }
        if (pen.z < pen[axis]) { axis = 2; }
        var n = vec3<f32>(0.0);
        n[axis] = select(-1.0, 1.0, pos[axis] >= 0.0);
        pos[axis] = n[axis] * B;
        vel = collide(vel, n);
    }

    // Sol : au niveau du bas du cube
    let ground = -sim.box_size + RADIUS;
    if (pos.y < ground) {
        pos.y = ground;
        vel = collide(vel, vec3<f32>(0.0, 1.0, 0.0));
    }

    dst[index] = Particle(
        vec4<f32>(pos, 1.0),
        vec4<f32>(vel, 0.0),
    );
}
