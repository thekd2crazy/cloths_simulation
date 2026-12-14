from imgui_bundle import imgui
from rendercanvas.auto import RenderCanvas, loop
import wgpu
from wgpu.utils.imgui import ImguiRenderer
import numpy as np
import PIL.Image as Image
from primitives import cube, Sphere
from camera import Camera
from scipy.spatial.transform import Rotation
import compute_data 
import time

class App:
    def __init__(self):
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        self.device = adapter.request_device_sync()

        # Parametres du drap (doivent exister AVANT de calculer instance_count)
        # Cube obstacle (plein) centre en 0, demi-cote box_size : le drap tombe DESSUS
        self.box_size = 20.0
        self.y_position = self.box_size + 10   # hauteur de depart du drap, 10 au-dessus du cube
        self.spacing = 1.2                     # = 2 * rayon des spheres : elles se touchent
        self.width_cloth = 60                  # 60 * 1.2 = ~71 de cote, plus large que le cube (40)
        self.height_cloth = 60
        self.instance_count = self.width_cloth * self.height_cloth
        self.size = (0, 0)
        self.index_count = 0
        self.canvas = RenderCanvas(
            size=(640, 480),
            title="WebGPU Example",
            update_mode="continuous",
            max_fps=60,
        )
        self.context = self.canvas.get_wgpu_context()

        render_texture_format = self.context.get_preferred_format(self.device.adapter)
        self.context.configure(device=self.device, format=render_texture_format)

        vertex_data, index_data = Sphere()

        self.index_count = len(index_data)
        
        self.vertex_buffer = self.device.create_buffer_with_data(
            data=vertex_data, usage=wgpu.BufferUsage.VERTEX
        )

        self.index_buffer = self.device.create_buffer_with_data(
            data=index_data, usage=wgpu.BufferUsage.INDEX
        )

        # - Cube 
        # 8 coins ; une arete relie deux coins qui different sur UNE seule coordonnee
        # -> 12 aretes = 24 sommets (topologie line_list : 2 sommets par segment)
        
        b = self.box_size
        
        box_data = compute_data.compute_data_box(box_size=b)
        self.box_vertex_count = len(box_data)  # 24
        self.box_vertex_buffer = self.device.create_buffer_with_data(
            data=box_data, usage=wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_DST  # COPY_DST : requis pour write_buffer
        )
        
        # parametres de simulation  :
        self.delta = 16e-3
        self.particule_count = self.instance_count
        self.gravity = 9.81
        self.coef_dumping = 0.8     # frottement au contact du cube / du sol (0 = glisse, 1 = colle)
        self.max_speed = 50.0       # borne sur la norme de la vitesse (securite numerique)
        self.spring_damping = 10.0  # amortissement le long des ressorts
        self.air_damping = 0.5      # frottement de l'air
        self.substeps = 20          # sous-pas par frame : ressorts raides -> petit dt sinon ca explose
        self.previous_time = time.perf_counter()  # pour mesurer delta_time dans loop()
        data = self.sim_params_bytes()
        self.velocity = 7
        instance_data = b"" # String de bit : important
        
        
        # Chaque particule = [position (vec4), velocite (vec4)] = 8 floats = 32 octets,
        # entrelaces particule par particule (comme struct Particle dans velocity.wgsl).
        # Drap horizontal (plan XZ, parallele aux faces haut/bas de la boite),
        # centre en x et z : decalage de la moitie de la largeur totale.
        
        offset_x = (self.width_cloth - 1) * self.spacing / 2
        offset_z = (self.height_cloth - 1) * self.spacing / 2
        particles = []
        for i in range(self.width_cloth):
            for j in range(self.height_cloth):
                position = [i * self.spacing - offset_x, self.y_position, j * self.spacing - offset_z, 1.0]
                velocity = [0.0, 0.0, 0.0, 0.0]   # le drap part immobile, la gravite le fait tomber
                particles.append(position + velocity)

        instance_data = np.array(particles, dtype=np.float32).tobytes()
        self.initial_particles = instance_data  # pour le bouton "Relancer le drap"
        
        # ---------- Ressorts ----------
        # struct Spring { a: u32, b: u32, rest_length: f32, k: f32 } = 16 octets
        # Chaque thread GPU calcule la force sur SA particule : il doit donc trouver
        # tous ses ressorts. On reserve MAX_SPRINGS emplacements par particule :
        #   springs[a * MAX_SPRINGS + s]  (a = la particule, b = l'autre extremite)
        # Un ressort a-b apparait donc deux fois (vu depuis a et vu depuis b).
        # Emplacement vide (bord du tissu) : b = a, k = 0 -> ignore par le shader.
        # Raideurs elevees car masse = 1 : avec k ~ 1 le tissu s'etirerait a l'infini sous la gravite.
        self.k_struct = 5000.0  # voisins directs     : resiste a l'etirement
        self.k_shear = 2000.0   # diagonales          : resiste au cisaillement
        self.k_bend = 500.0     # voisins a 2 cases   : resiste a la flexion (pliage)
        self.max_springs = 12   # doit valoir MAX_SPRINGS dans compute_force.wgsl

        def idx(i, j):
            return i * self.height_cloth + j

        spring_dtype = np.dtype([("a", np.uint32), ("b", np.uint32),
                                 ("rest", np.float32), ("k", np.float32)])

        s = self.spacing
        W, H = self.width_cloth, self.height_cloth
        # (di, dj, raideur) : 4 structurels, 4 cisaillements, 4 flexions
        neighbours = [
            (1, 0, self.k_struct), (-1, 0, self.k_struct), (0, 1, self.k_struct), (0, -1, self.k_struct),
            (1, 1, self.k_shear), (1, -1, self.k_shear), (-1, 1, self.k_shear), (-1, -1, self.k_shear),
            (2, 0, self.k_bend), (-2, 0, self.k_bend), (0, 2, self.k_bend), (0, -2, self.k_bend),
        ]
        assert len(neighbours) == self.max_springs

        springs = np.zeros(W * H * self.max_springs, dtype=spring_dtype)
        for i in range(W):
            for j in range(H):
                a = idx(i, j)
                for slot, (di, dj, k) in enumerate(neighbours):
                    ii, jj = i + di, j + dj
                    if 0 <= ii < W and 0 <= jj < H:
                        springs[a * self.max_springs + slot] = (a, idx(ii, jj), s * np.hypot(di, dj), k)
                    else:
                        springs[a * self.max_springs + slot] = (a, a, 0.0, 0.0)

        self.num_springs = int(np.count_nonzero(springs["k"]) // 2)  # chaque ressort compte deux fois
        self.spring_buffer = self.device.create_buffer_with_data(
            data=springs.tobytes(), usage=wgpu.BufferUsage.STORAGE
        )

        # Double buffering (ping-pong) : deux buffers identiques au depart.
        # A chaque frame le compute lit l'un (src) et ecrit l'autre (dst), puis on echange.
        particle_usage = wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.STORAGE
        self.particle_buffers = [
            self.device.create_buffer_with_data(data=instance_data, usage=particle_usage),
            self.device.create_buffer_with_data(data=instance_data, usage=particle_usage),
        ]
        self.frame = 0
        self.current = 0  # indice du buffer qui contient l'etat le plus recent

        self.sim_params_buffer = self.device.create_buffer_with_data(data=data , usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST )

        bg_layout = self.device.create_bind_group_layout(
            entries=[
                {
                    "binding": 0,
                    "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
                    "buffer": {"type": wgpu.BufferBindingType.uniform},
                },
                {
                    "binding": 1,
                    "visibility": wgpu.ShaderStage.FRAGMENT,
                    "texture": {},
                },
                {
                    "binding": 2,
                    "visibility": wgpu.ShaderStage.FRAGMENT,
                    "sampler": {},
                },
            ]
        )
        
        # Decrit quel ressource le Shader peut obtenir
        bg_layout_compute = self.device.create_bind_group_layout(
            entries = [
                # Une entree (un dict) PAR binding
                {
                    "binding": 0,
                    "visibility" : wgpu.ShaderStage.COMPUTE,
                    "buffer": {"type": wgpu.BufferBindingType.read_only_storage},  # var<storage, read> src
                },
                {
                    "binding": 1,
                    "visibility" : wgpu.ShaderStage.COMPUTE,
                    "buffer": {"type": wgpu.BufferBindingType.storage},  # var<storage, read_write> dst
                },
                {
                    "binding": 2,
                    "visibility" : wgpu.ShaderStage.COMPUTE,
                    "buffer": {"type": wgpu.BufferBindingType.uniform},  # var<uniform> sim
                },
                {
                    "binding": 3,
                    "visibility" : wgpu.ShaderStage.COMPUTE,
                    "buffer": {"type": wgpu.BufferBindingType.read_only_storage},  # var<storage, read> springs
                },
            ]
        )

        p_layout = self.device.create_pipeline_layout(bind_group_layouts=[bg_layout])
        
        # Organise les ressources pour un compute piplines.
        
        p_layout_compute =  self.device.create_pipeline_layout(bind_group_layouts=[bg_layout_compute])

        self.render_params_buffer = self.device.create_buffer(
            size=4 * 4 + 2 * 4 * 4 * 4,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )

        img = Image.open("./basket.png")
        texture_size = img.size + (1,)
        texture = self.device.create_texture(
            size=texture_size,
            format=wgpu.TextureFormat.rgba8unorm_srgb,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        self.device.queue.write_texture(
            destination={
                "texture": texture,
            },
            data=np.asarray(img),
            data_layout={
                "bytes_per_row": img.size[0] * 4, # la taille d'une ligne x4 octets
            },
            size=texture_size,
        )
        
        sampler = self.device.create_sampler()

        self.render_params_bind_group = self.device.create_bind_group(
            layout=bg_layout,
            entries=[
                {
                    "binding": 0,
                    "resource": {
                        "buffer": self.render_params_buffer,
                        "offset": 0,
                        "size": self.render_params_buffer.size,
                    },
                },
                {
                    "binding": 1,
                    "resource": texture.create_view(),
                },
                {
                    "binding": 2,
                    "resource": sampler,
                },
            ],
        )

        # Pour le calcul de la velocite je dois faire le calcul dans un  pipline compute, 
        # donc j'ai besoin d'un Compute bindgroup layout.
        # Bind_group assoicient correctement la ressource au bon binding defini dans le layout 
        # Deux bind groups pour le ping-pong :
        #   compute_bind_groups[0] : src = buffers[0], dst = buffers[1]
        #   compute_bind_groups[1] : src = buffers[1], dst = buffers[0]
        self.compute_bind_groups = []
        for k in range(2):
            src_buf = self.particle_buffers[k]
            dst_buf = self.particle_buffers[1 - k]
            self.compute_bind_groups.append(
                self.device.create_bind_group(
                    layout=bg_layout_compute,
                    entries=[
                        {
                            "binding": 0,
                            "resource": {"buffer": src_buf, "offset": 0, "size": src_buf.size},
                        },
                        {
                            "binding": 1,
                            "resource": {"buffer": dst_buf, "offset": 0, "size": dst_buf.size},
                        },
                        {
                            "binding": 2,
                            "resource": {
                                "buffer": self.sim_params_buffer,
                                "offset": 0,
                                "size": self.sim_params_buffer.size,
                            },
                        },
                        {
                            "binding": 3,
                            "resource": {"buffer": self.spring_buffer, "offset": 0, "size": self.spring_buffer.size},
                        },
                    ],
                )
            )

        self.canvas.add_event_handler(
            self.process_event, "pointer_up", "pointer_down", "pointer_move", "wheel"
        )  # type: ignore

        # Camera : near = 1 (meilleure precision de profondeur), far = 400 (> distance + rayon de la scene)
        self.camera = Camera(45, 640 / 480, 1.0, 400, 230, np.pi / 4, np.pi / 6)
        self.set_camera_overview()

        vertex_buffer_descriptor = {
            "array_stride": 8 * 4,
            "step_mode": wgpu.VertexStepMode.vertex,
            "attributes": [
                {
                    "format": wgpu.VertexFormat.float32x3,
                    "offset": 0,
                    "shader_location": 0,
                },
                {
                    "format": wgpu.VertexFormat.float32x3,
                    "offset": 3 * 4,
                    "shader_location": 1,
                },
                {
                    "format": wgpu.VertexFormat.float32x2,
                    "offset": 6 * 4,
                    "shader_location": 2,
                },
            ],
        }
        
        # Uniquenemt pour les REnder piplines pas pour les computes piplines
        instance_buffer_descriptor = {
        "array_stride": 8 * 4, # Une instance = position (vec4) + velocite (vec4) = 32 octets
        "step_mode": wgpu.VertexStepMode.instance,
        "attributes": [
            {
                "format": wgpu.VertexFormat.float32x4,
                "offset": 0,
                "shader_location": 3,
            },
            # {
            #     "format": wgpu.VertexFormat.float32x4, # Pour la velocity 
            #     "offset": 4 * 4,
            #     "shader_location": 4,
            # },
            # {
            #     "format": wgpu.VertexFormat.float32x4,
            #     "offset": 8 * 4,
            #     "shader_location": 5,
            # },
            # {
            #     "format": wgpu.VertexFormat.float32x4,
            #     "offset": 12 * 4,
            #     "shader_location": 6,
            # },
        ],
        }

        with open("./render.wgsl") as file:
            shader_module = self.device.create_shader_module(code=file.read())

        self.pipeline = self.device.create_render_pipeline(
            layout=p_layout,
            vertex={
            "module": shader_module,
            "entry_point": "vs_main",
            "buffers": [vertex_buffer_descriptor, instance_buffer_descriptor],
            },
            primitive={
                "topology": wgpu.PrimitiveTopology.triangle_list,
                "front_face": wgpu.FrontFace.ccw,
                "cull_mode": wgpu.CullMode.back,
            },
            depth_stencil={
                "format": wgpu.TextureFormat.depth32float,
                "depth_write_enabled": True,
                "depth_compare": wgpu.CompareFunction.less,
            },
            multisample=None,
            fragment={
                "module": shader_module,
                "entry_point": "fs_main",
                "targets": [
                    {
                        "format": render_texture_format,
                        "blend": {
                            "color": {},
                            "alpha": {},
                        },
                    },
                ],
            },
        )
        
        # Pipeline de la boite : meme layout que les spheres (on reutilise le bind group,
        # le shader n'utilise que le binding 0), mais topologie line_list et pas de culling
        with open("./box.wgsl") as file:
            box_shader = self.device.create_shader_module(code=file.read())

        self.box_pipeline = self.device.create_render_pipeline(
            layout=p_layout,
            vertex={
                "module": box_shader,
                "entry_point": "vs_box",
                "buffers": [
                    {
                        "array_stride": 3 * 4,
                        "step_mode": wgpu.VertexStepMode.vertex,
                        "attributes": [
                            {"format": wgpu.VertexFormat.float32x3, "offset": 0, "shader_location": 0},
                        ],
                    }
                ],
            },
            primitive={
                "topology": wgpu.PrimitiveTopology.line_list,
                "cull_mode": wgpu.CullMode.none,
            },
            depth_stencil={
                "format": wgpu.TextureFormat.depth32float,  # meme format que la depth du render pass
                "depth_write_enabled": True,
                "depth_compare": wgpu.CompareFunction.less,
            },
            multisample=None,
            fragment={
                "module": box_shader,
                "entry_point": "fs_box",
                "targets": [{"format": render_texture_format}],
            },
        )

        # Simulation du tissu (ressorts + collisions cube/sol). velocity.wgsl = ancienne version (balles).
        with open("./compute_force.wgsl") as file:
            shader_module_compute = self.device.create_shader_module(code=file.read())

        self.pipeline2 = self.device.create_compute_pipeline(
            layout=p_layout_compute,
            compute={"module": shader_module_compute, "entry_point": "cs_cloth"},
        )
        
        self.imgui_renderer = ImguiRenderer(self.device, self.canvas)
        
    def sim_params_bytes(self):
        # Doit suivre EXACTEMENT l'ordre et les types de SimulationParams dans compute_force.wgsl :
        # delta_time f32, particle_count u32, box_size f32, gravity f32, friction f32,
        # max_speed f32, spring_damping f32, air_damping f32
        # delta_time = pas d'UN sous-pas
        return (
            np.array([self.delta / self.substeps], dtype=np.float32).tobytes()
            + np.array([self.particule_count], dtype=np.uint32).tobytes()
            + np.array([self.box_size, self.gravity, self.coef_dumping, self.max_speed,
                        self.spring_damping, self.air_damping], dtype=np.float32).tobytes()
        )

    def process_event(self, event):
        self.camera.process_event(event)

    def loop(self):
        # Mesure des valeurs de delta_time : 
        # serait recreee a chaque appel et n'existerait pas a la 1ere lecture.
        
        current_time = time.perf_counter()

        # dt, plafonne a 1/30 s : si la fenetre est deplacee/figee, dt devient enorme
        # et les balles traverseraient les parois en une seule frame.
        
        self.delta = min(current_time - self.previous_time, 1.0 / 30.0)

        self.previous_time = current_time

        screen_texture: wgpu.GPUTexture = self.context.get_current_texture()  # type: ignore
        size = screen_texture.size
        if size[:2] != self.size:
            self.depth_texture = self.device.create_texture(
                size=size,
                format=wgpu.TextureFormat.depth32float,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT
                | wgpu.TextureUsage.TEXTURE_BINDING,
            )
            self.size = size[:2]
            self.camera.aspect = size[0] / size[1]

        # light_position must be vec4 for memory alignement
        light_position = np.array([-10, 10, 10, 0], dtype=np.float32)

        proj_matrix, view_matrix = self.camera.get_matrices()

        render_params_data = light_position.tobytes()
        # Must send transpose version of matrices, because GPU expect matrices
        # in column major order
        render_params_data += view_matrix.T.tobytes()
        render_params_data += proj_matrix.T.tobytes()

        self.device.queue.write_buffer(
            buffer=self.render_params_buffer, data=render_params_data, buffer_offset=0
        )
        
        # Encode and submit commands
        self.device.queue.write_buffer(self.sim_params_buffer, 0, self.sim_params_bytes())

        compute_encoder = self.device.create_command_encoder()
        pass_enc = compute_encoder.begin_compute_pass()
        pass_enc.set_pipeline(self.pipeline2)
        # Plusieurs sous-pas par frame. Ping-pong a chaque sous-pas :
        # compute_bind_groups[k] lit buffers[k] et ecrit buffers[1 - k].
        # WebGPU garantit que chaque dispatch voit les ecritures du precedent.
        for _ in range(self.substeps):
            pass_enc.set_bind_group(0, self.compute_bind_groups[self.current])
            pass_enc.dispatch_workgroups((self.particule_count + 63) // 64)  # workgroup_size(64)
            self.current = 1 - self.current
        pass_enc.end()

        self.device.queue.submit([compute_encoder.finish()])
        
        command_encoder = self.device.create_command_encoder()

        render_pass = command_encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": screen_texture.create_view(),
                    "resolve_target": None,
                    "clear_value": (0.9, 0.9, 0.9, 1.0),
                    "load_op": wgpu.LoadOp.clear,
                    "store_op": wgpu.StoreOp.store,
                }
            ],
            depth_stencil_attachment={
                "view": self.depth_texture.create_view(),
                "depth_clear_value": 1.0,
                "depth_load_op": wgpu.LoadOp.clear,
                "depth_store_op": wgpu.StoreOp.store,
            },
        )

        render_pass.set_pipeline(self.pipeline)
        render_pass.set_vertex_buffer(1, self.particle_buffers[self.current])  # etat le plus recent
        render_pass.set_vertex_buffer(0, self.vertex_buffer)
        render_pass.set_index_buffer(self.index_buffer, wgpu.IndexFormat.uint32)
        render_pass.set_bind_group(0, self.render_params_bind_group)
        render_pass.draw_indexed(self.index_count, self.instance_count)

        # Boite en fil de fer (meme render pass, donc meme depth buffer)
        render_pass.set_pipeline(self.box_pipeline)
        render_pass.set_vertex_buffer(0, self.box_vertex_buffer)
        render_pass.set_bind_group(0, self.render_params_bind_group)
        render_pass.draw(self.box_vertex_count)
        # render_pass.draw_indexed(36)
        render_pass.end()
        
        # ENVOIE DE DATA pour le box_pipeline
        box_data = compute_data.compute_data_box(self.box_size)
        self.device.queue.write_buffer(self.box_vertex_buffer, 0, box_data)
        
        self.device.queue.submit([command_encoder.finish()])
        self.imgui_renderer.render()

        self.frame += 1  # echange src/dst pour la prochaine frame
        
    def set_camera_overview(self):
        # Vue d'ensemble : cube [-20, 20]^3 + drap de ~71 de large au-dessus
        # -> la scene tient dans une sphere de rayon ~50 -> distance ~ 50 / sin(22.5 deg) ~ 130
        self.camera.target = np.array([0.0, 0.0, 0.0])
        self.camera.radius = 130.0
        self.camera.latitude = np.pi / 6

    def set_camera_cloth(self):
        # Vue rapprochee : on vise le dessus du cube, la ou le drap se pose
        self.camera.target = np.array([0.0, self.box_size, 0.0])
        self.camera.radius = 90.0
        self.camera.latitude = np.pi / 6

    def reset_cloth(self):
        # Remet le drap a plat au-dessus du cube (meme donnees qu'au demarrage)
        for buf in self.particle_buffers:
            self.device.queue.write_buffer(buf, 0, self.initial_particles)

    def update_gui(self):
        imgui.begin("Window", None)
        imgui.text("Camera :")
        if imgui.button("Vue d'ensemble"):
            self.set_camera_overview()
        imgui.same_line()
        if imgui.button("Vue drap"):
            self.set_camera_cloth()
        imgui.text("Parameters :")
        _, self.gravity  = imgui.slider_float("Gravity", self.gravity, 0.0, 20.0)
        _, self.box_size = imgui.slider_float("Taille du cube", self.box_size, 1.0, 30.0)
        _, self.coef_dumping = imgui.slider_float("Frottement", self.coef_dumping, 0.0, 1)
        _, self.spring_damping = imgui.slider_float("Amortissement ressorts", self.spring_damping, 0.0, 50.0)
        _, self.air_damping = imgui.slider_float("Frottement air", self.air_damping, 0.0, 5.0)
        _, self.max_speed = imgui.slider_float("Vitesse max", self.max_speed, 1.0, 100.0)
        if imgui.button("Relancer le drap"):
            self.reset_cloth()
        if imgui.button("Gratification"):
            print("Tu es un champion")
        imgui.end()

    def run(self):
        self.canvas.request_draw(self.loop)
        self.imgui_renderer.set_gui(self.update_gui)
        loop.run()

App().run()