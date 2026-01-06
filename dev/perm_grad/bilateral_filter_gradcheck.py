"""
Docstring for bilateral_filter_gradcheck
"""

import numpy as np
from PIL import Image

import matplotlib.pyplot as plt
import cv2
import time

from pypermutohedralx import PyPermutohedralX as PyPermutohedral

from gradcheck import eval_numerical_gradient_array, rel_error

size = 64

im = Image.open('E:/Research/experiment_data/lenna.png').resize((size, size))
im = np.array(im) / 255.

h, w, n_channels = im.shape

invSpatialStdev = 1. / 5.
invColorStdev = 1. / .25

features = np.zeros((h, w, 5), dtype=np.float32)
spatial_feat = np.mgrid[0:h, 0:w][::-1].transpose((1, 2, 0)) * invSpatialStdev
color_feat = im * invColorStdev
features[..., :2] = spatial_feat
features[..., 2:] = color_feat
features = features.reshape((-1, 5))

start = time.time()
N, d = features.shape[0], features.shape[1]
lattice = PyPermutohedral(N, d)

features = features.reshape((-1, ))
lattice.init(features)

print('Lattice of TF initialized.')
print(lattice.M)

# Column-major inputs and outputs
all_ones = np.ones((N, 1), dtype=np.float64)
all_ones = all_ones.reshape((-1, ))
norms = np.zeros_like(all_ones, dtype=np.float64)

print(all_ones.shape, norms.shape)
lattice.vdspec(1)
lattice.compute_v2(all_ones, 1, False, norms)
lattice.despec()

norms = norms.reshape((h, w, 1))

src = im.reshape((-1, n_channels)).astype(np.float64)
src = src.reshape((-1, ))
dst = np.zeros_like(src, dtype=np.float64)

lattice.vdspec(n_channels)
lattice.compute_v2(src, n_channels, False, dst)
lattice.despec()

dst = dst.reshape((h, w, n_channels))
dst = dst / (norms + 1e-20)
dst = (dst - dst.min()) / (dst.max() - dst.min() + 1e-5)
print("Time:", time.time() - start)

cv2.imshow('im', im[..., ::-1])
cv2.imshow('dst', dst[..., ::-1])
cv2.waitKey()


# ==============
# | grad check |
# ==============

vd = 1
x = np.ones((N, ), dtype=np.float64)
M = lattice.M

lattice.vdspec(vd)

# splat
# =====

# forward
# -------

def splat_fn(x):
    y = np.zeros(((M + 2) * vd, ), dtype=np.float64)
    lattice.splat(x)
    y[:] = lattice.value
    return y

# check
# -----

dsplat = np.ones((M + 2, ), dtype=np.float64)
dinp = np.zeros((N, ), dtype=np.float64)
lattice.dvalue[:] = dsplat
lattice.dsplat_dx(dinp)
ngrad_splat = eval_numerical_gradient_array(splat_fn, x, dsplat)
print(np.allclose(dinp, ngrad_splat))
print(rel_error(dinp, ngrad_splat))

# slice
# =====

# forward
# -------

x = np.ones((M + 2) * vd, dtype=np.float64)

def slice_fn(x):
    y = np.zeros((N * vd, ), dtype=np.float64)
    lattice.value[:] = x
    lattice.slice(y)
    return y

# check
# -----

dslice = np.ones((N * vd), dtype=np.float64)
dvalue = np.zeros((M + 2) * vd, dtype=np.float64)
lattice.dslice_dx(dslice)
dvalue[:] = lattice.dvalue
ngrad_slice = eval_numerical_gradient_array(slice_fn, x, dslice)
print(np.allclose(dvalue, ngrad_slice))
print(rel_error(dvalue, ngrad_slice))

# blur
# ====

# forward
# -------

x = np.ones((M + 2) * vd, dtype=np.float64)

def blur_fn(x):
    y = np.zeros_like(x, dtype=np.float64)
    lattice.value[:] = x
    lattice.blur()
    y[:] = lattice.value
    return y

# check
# -----

dblur = np.ones((M + 2) * vd, dtype=np.float64)
for v in range(vd):
    dblur[0 * vd + v] = 0
    dblur[(M + 1) * vd + v] = 0
dvalue = np.zeros((M + 2) * vd, dtype=np.float64)
lattice.dblur_dx()
dvalue[:] = lattice.dvalue
ngrad_blur = eval_numerical_gradient_array(blur_fn, x, dblur)
# print(np.allclose(dvalue, ngrad_blur))
# for i in range((M + 2) * vd):
#     if not dvalue[i] == ngrad_blur[i]:
#         print(dvalue[i], ngrad_blur[i])
print(rel_error(dvalue, ngrad_blur))

# # == slice ==
# def slice_fn(x):
#     vd = 1
#     out = np.zeros_like(x, dtype=np.float64)
#     lattice.slice(vd, out)
    
#     return out

# dslice = np.ones((N * 1), dtype=np.float64)
# ngrad_slice = eval_numerical_gradient_array(slice_fn, )

# dfn = np.ones_like(all_ones, dtype=np.float32)
# dnorm = np.zeros_like(norms, dtype=np.float32)

# lattice.gradient(dfn, 1, False, dnorm)
# numgrad_compute = eval_numerical_gradient_array(fn, all_ones, dfn)

# print(np.allclose(dnorm, numgrad_compute))
# print(rel_error(dnorm, numgrad_compute))



lattice.despec()