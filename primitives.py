import numpy as np

# ---------- 1. Géométrie : sphère UV indexée (sommets partagés) ----------
N_LAT, N_LON = 12, 28   # bandes de latitude / longitude

def Sphere(radius=0.6, n_lat=N_LAT, n_lon=N_LON):
    
    phi = np.linspace(0.0, np.pi, n_lat + 1)          # angle polaire   : 0 -> 180°
    theta = np.linspace(0.0, 2.0 * np.pi, n_lon + 1)  # azimut          : 0 -> 360°
    P, T = np.meshgrid(phi, theta, indexing="ij")     # grille (n_lat+1, n_lon+1)

    # y vers le haut (convention de la caméra)
    n = np.stack([np.sin(P) * np.cos(T), np.cos(P), -np.sin(P) * np.sin(T)], axis=-1) # axis = -1 en x
    pos = radius * n
    u = T / (2.0 * np.pi)
    v = P / np.pi
    vertex_data = np.concatenate([pos, n, u[..., None], v[..., None]], axis=-1)
    vertex_data = vertex_data.reshape(-1, 8).astype(np.float32)

    i = np.arange(n_lat)[:, None]
    j = np.arange(n_lon)[None, :]
    A = i * (n_lon + 1) + j      # haut-gauche
    B = A + 1                    # haut-droite
    C = A + (n_lon + 1)          # bas-gauche
    D = C + 1                    # bas-droite
    index_data = np.stack([A, C, D, A, D, B], axis=-1).reshape(-1).astype(np.uint32)
    #index_data = np.stack([A, D, C, A, B, D], axis=-1).reshape(-1).astype(np.uint32)

    return vertex_data, index_data

def cube() : 
    vertex_data = np.array(
    [
        #   x,    y,    z,   xn,   yn,   zn,    u,    v
        [ 0.5,  0.5,  0.5,  0.0,  0.0,  1.0,  0.0,  0.0],
        [-0.5,  0.5,  0.5,  0.0,  0.0,  1.0,  0.0,  1.0],
        [-0.5, -0.5,  0.5,  0.0,  0.0,  1.0,  1.0,  1.0],
        [ 0.5, -0.5,  0.5,  0.0,  0.0,  1.0,  1.0,  0.0],

        [ 0.5,  0.5,  0.5,  1.0,  0.0,  0.0,  0.0,  0.0],
        [ 0.5, -0.5,  0.5,  1.0,  0.0,  0.0,  0.0,  1.0],
        [ 0.5, -0.5, -0.5,  1.0,  0.0,  0.0,  1.0,  1.0],
        [ 0.5,  0.5, -0.5,  1.0,  0.0,  0.0,  1.0,  0.0],

        [ 0.5,  0.5, -0.5,  0.0,  0.0, -1.0,  0.0,  0.0],
        [ 0.5, -0.5, -0.5,  0.0,  0.0, -1.0,  0.0,  1.0],
        [-0.5, -0.5, -0.5,  0.0,  0.0, -1.0,  1.0,  1.0],
        [-0.5,  0.5, -0.5,  0.0,  0.0, -1.0,  1.0,  0.0],

        [-0.5,  0.5,  0.5, -1.0,  0.0,  0.0,  0.0,  0.0],
        [-0.5,  0.5, -0.5, -1.0,  0.0,  0.0,  0.0,  1.0],
        [-0.5, -0.5, -0.5, -1.0,  0.0,  0.0,  1.0,  1.0],
        [-0.5, -0.5,  0.5, -1.0,  0.0,  0.0,  1.0,  0.0],

        [ 0.5,  0.5,  0.5,  0.0,  1.0,  0.0,  0.0,  0.0],
        [ 0.5,  0.5, -0.5,  0.0,  1.0,  0.0,  0.0,  1.0],
        [-0.5,  0.5, -0.5,  0.0,  1.0,  0.0,  1.0,  1.0],
        [-0.5,  0.5,  0.5,  0.0,  1.0,  0.0,  1.0,  0.0],

        [ 0.5, -0.5,  0.5,  0.0, -1.0,  0.0,  0.0,  0.0],
        [-0.5, -0.5,  0.5,  0.0, -1.0,  0.0,  0.0,  1.0],
        [-0.5, -0.5, -0.5,  0.0, -1.0,  0.0,  1.0,  1.0],
        [ 0.5, -0.5, -0.5,  0.0, -1.0,  0.0,  1.0,  0.0],
    ],
    dtype=np.float32,
    )

    index_data = np.array(
    [
        0,  1,  2,  0,  2,  3,
        4,  5,  6,  4,  6,  7,
        8,  9, 10,  8, 10, 11,
        12, 13, 14, 12, 14, 15,
        16, 17, 18, 16, 18, 19,
        20, 21, 22, 20, 22, 23,
    ],
    dtype=np.uint32,
    )
    
    return vertex_data ,  index_data