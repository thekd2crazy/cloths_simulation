import numpy as np 

def compute_data_box(box_size) : 
    b = box_size
    corners = [np.array([x, y, z]) for x in (- b, b) for y in (-b, b) for z in (-b, b)]
    box_lines = []
    for i in range(8):
        for j in range(i + 1, 8):
            if np.count_nonzero(corners[i] != corners[j]) == 1:
                box_lines += [corners[i], corners[j]]
    return np.array(box_lines, dtype=np.float32)
        