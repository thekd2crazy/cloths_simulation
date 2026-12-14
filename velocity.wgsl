struct Particle {
    position: vec4<f32>,
    velocity: vec4<f32>,
};

// Double buffering (ping-pong) :
//   - src : etat de la frame precedente, en LECTURE SEULE (aucun thread ne le modifie)
//   - dst : nouvel etat, chaque thread n'ecrit QUE dans dst[index]
// -> pas de race condition : un thread peut lire src[j] sans risque que le thread j l'ecrase.
// Python echange src et dst a chaque frame.

@group(0) @binding(0)
var<storage, read> src: array<Particle>;

@group(0) @binding(1)
var<storage, read_write> dst: array<Particle>;

// Paramètres de simulation
struct SimulationParams {
    delta_time: f32,
    particle_count: u32,
    box_size : f32,
    gravity : f32,
    coef_dumping : f32,
    max_speed : f32,        // borne sur la NORME de la vitesse (m/s)
};

@group(0) @binding(2)
var<uniform> sim: SimulationParams;

// Rayon des spheres (doit correspondre a Sphere(radius=0.6) dans primitives.py)
const RADIUS: f32 = 0.6;


@compute @workgroup_size(64)
fn cs_velocity(@builtin(global_invocation_id) id: vec3<u32>) {

    let index = id.x;

    // Vérification des limites du buffer
    if (index >= sim.particle_count) {
        return;
    }

    var pos = src[index].position.xyz;
    var vel = src[index].velocity.xyz;

    // Claude
    // ---------- 1. Collisions balle-balle (O(N^2)) ----------
    // Choc elastique entre masses egales : on echange la composante de vitesse
    // le long de la normale n ; la composante tangentielle ne change pas.
    // Chaque thread ne modifie QUE sa propre balle.

    for (var j = 0u; j < sim.particle_count; j++) {
        if (j == index) {
            continue;
        }

        let d = pos - src[j].position.xyz;     // vecteur j -> i
        let dist = length(d);

        if (dist < 2.0 * RADIUS && dist > 1e-5) {
            let n = d / dist;                  // normale unitaire du contact

            // Vitesse relative le long de n : < 0 => les balles se rapprochent.
            // Si elles s'eloignent deja, on ne touche pas a la vitesse
            // (sinon elles restent collees, meme principe que abs() sur les parois).
            let rel = dot(vel - src[j].velocity.xyz, n);
            if (rel < 0.0) {
                vel = vel - rel * n;
            }

            // Separation : on repousse i de la moitie du chevauchement
            // (le thread j fait l'autre moitie de son cote)
            pos = pos + n * (2.0 * RADIUS - dist) * 0.5;
        }
    }

    //  Gravite : v = v - g * dt (uniquement sur y) 
    vel.y = vel.y - sim.gravity * sim.delta_time;

    //  Borne de vitesse : si |v| > max_speed, on remet v a la norme max_speed
    //  en gardant sa direction (v * max/|v|). Un clamp par composante
    //  changerait la direction de la balle.
    let speed = length(vel);
    if (speed > sim.max_speed) {
        vel = vel * (sim.max_speed / speed);
    }

    //  3. Integration : p = p + v * dt 
    pos = pos + vel * sim.delta_time;

    //  4. Collisions avec les parois, axe par axe 
    // Limite pour le CENTRE de la sphere : paroi - rayon

    let bound = sim.box_size - RADIUS;

    for (var i = 0; i < 3; i++) {
        if (pos[i] > bound) {
            pos[i] = bound;          // on replace la sphere contre la paroi
            vel[i] = -abs(vel[i]) * sim.coef_dumping;
        } else if (pos[i] < -bound) {
            pos[i] = -bound;
            vel[i] = abs(vel[i])  * sim.coef_dumping;
        }
    }

    // Écriture dans le buffer de sortie
    dst[index] = Particle(
        vec4<f32>(pos, src[index].position.w),
        vec4<f32>(vel, src[index].velocity.w),
    );
}
