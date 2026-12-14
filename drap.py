import numpy as np
z = 20
spacing = 3
width = 10
height = 10

x = 0
y = 0 
trans = []
for x in range(width) : 
    for y in range(height) : 
        trans.append([x * spacing , y * spacing, z, 1])

trans = np.array(trans).astype(np.float32)
#print(trans)        


y_position = 50 
offset_x = (width - 1) * spacing / 2
offset_z = (height - 1) * spacing / 2
particles = []
positions = [] 
for i in range(width):
    for j in range(height):
        position = [i * spacing - offset_x, y_position, j * spacing - offset_z, 1.0]
        velocity = [0.0, 0.0, 0.0, 0.0]   # le drap part immobile, la gravite le fait tomber
        positions.append(position)
        particles.append(position + velocity)

instance_data = np.array(particles, dtype=np.float32).tobytes()

for i in range(width-1):
    print(positions[0][i])