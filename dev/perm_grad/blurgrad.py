"""
Gradient and check for blur
"""

import numpy as np

from gradcheck import eval_numerical_gradient_array, rel_error

M = 5
vd = 2
pd1 = 2
datatype = np.float64
reversal = False

inp = np.random.rand((M + 2) * vd)
for i in range(vd):
    inp[0 * vd + i] = 0
    inp[(M + 1) * vd + i] = 0
blur_neighbors = np.random.randint(1, M + 1, size=pd1 * M * 2)

def blur(inp):
    buffer = np.zeros((M + 2) * vd, dtype=datatype)
    out = inp.copy()

    for j in range(pd1): 
        for i in range(M):
            n1 = blur_neighbors[j * M * 2 + i * 2 + 0]
            n2 = blur_neighbors[j * M * 2 + i * 2 + 1]
            
            for v in range(vd):
                buffer[(i + 1) * vd + v] = out[(i + 1) * vd + v] + 0.5 * (out[n1 * vd + v] + out[n2 * vd + v])

        buffer, out = out, buffer

    del buffer

    return out

# def dblur_dx(dout):
#     dbuffer = np.zeros_like(dout)
#     dinp = np.zeros_like(dout)

#     for j in range(pd1 - 1, -1, -1):
#         for i in range(M):
#             n1 = blur_neighbors[j * M * 2 + i * 2 + 0]
#             n2 = blur_neighbors[j * M * 2 + i * 2 + 1]

#             for v in range(vd):
#                 dbuffer[n1 * vd + v] += 0.5 
#                 dbuffer[n2 * vd + v] += 0.5 
#                 dbuffer[(i + 1) * vd + v] += 1

#     for i in range(M):
#         for v in range(vd):
#             dinp[(i + 1) * vd + v] = dout[(i + 1) * vd + v] * dbuffer[(i + 1) * vd + v]

#     del dbuffer

#     return dinp

def dblur_dx(dout):
    dbuffer = np.zeros_like(dout)
    dinp = dout.copy()

    for j in range(pd1 - 1, -1, -1):
        dbuffer.fill(0)
        for i in range(M):
            n1 = blur_neighbors[j * M * 2 + i * 2 + 0]
            n2 = blur_neighbors[j * M * 2 + i * 2 + 1]

            for v in range(vd):
                dbuffer[n1 * vd + v] += 0.5 * dinp[(i + 1) * vd + v]
                dbuffer[n2 * vd + v] += 0.5 * dinp[(i + 1) * vd + v]
                dbuffer[(i + 1) * vd + v] += 1 * dinp[(i + 1) * vd + v]

        dinp[:] = dbuffer

    del dbuffer

    return dinp

print(inp)
print(blur_neighbors)
out = blur(inp)
print("blur out", out)

dout = np.random.rand((M + 2) * vd)
for v in range(vd):
    dout[0 * vd + v] = 0
    dout[(M + 1) * vd + v] = 0

print("dout", dout)

dinp = dblur_dx(dout)
print("dinp", dinp)

# dinp_v2 = dblur_dx_v2(dout)
# print("dinp v2", dinp_v2)

# x = np.ones((M + 2) * vd, dtype=datatype)
# for v in range(vd):
#     x[0 * vd + v] = 0
#     x[(M + 1) * vd + v] = 0

ngrad_inp = eval_numerical_gradient_array(blur, inp, dout)
print("ngrad_inp", ngrad_inp)

print(rel_error(dinp, ngrad_inp))