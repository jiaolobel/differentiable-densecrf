"""
Docstring for bilateral_filter_gradcheck

gradient checking for bilateral filter with perm lattice. 

input: `lenna.jpg` as reference, `dout` as partial derivative of loss w.r.t. out
output: `dinp` as partial derivative of loss w.r.t. inp, `gradinp` as numerical derivative of loss w.r.t. inp
assessment: np.allclose and rel_error
"""

import numpy as np
from PIL import Image

import matplotlib.pyplot as plt
import cv2
import time

# from pypermutohedralx import PyPermutohedralX as PyPermutohedral
from pydiffpermutohedralx import PyPermutohedral

from gradchecker import rel_error

size = 256 # critical param, leading to time inefficiency.

n_thread = 8
reversal = False

im = Image.open('E:/Research/experiment_data/lenna.png').resize((size, size))
im = np.array(im) / 255.

# =====================
# | multi-channel try |
# =====================
# im = np.concatenate([im, im], axis=-1)
# print(im.shape)

h, w, n_channels = im.shape

invSpatialStdev = 1. / 5.
invColorStdev = 1. / .25

pd = n_channels + 2

features = np.zeros((h, w, pd), dtype=np.float32)
spatial_feat = np.mgrid[0:h, 0:w][::-1].transpose((1, 2, 0)) * invSpatialStdev
color_feat = im * invColorStdev
features[..., :2] = spatial_feat
features[..., 2:] = color_feat
features = features.reshape((-1, pd))

start = time.time()
N, pd = features.shape[0], features.shape[1]
lattice = PyPermutohedral(N, pd, n_thread, reversal)

features = features.reshape((-1, ))
lattice.seqinit(features)

print('Lattice of TF initialized.')

# Column-major inputs and outputs
all_ones = np.ones((N, 1), dtype=np.float64)
all_ones = all_ones.reshape((-1, ))
norms = np.zeros_like(all_ones, dtype=np.float64)

lattice.ffseqcompute(all_ones, 1, norms)

norms = norms.reshape((h, w, 1))

im = im[..., :3]
vd = 3

src = im.reshape((-1, vd)).astype(np.float64)
src = src.reshape((-1, ))
dst = np.zeros_like(src, dtype=np.float64)

lattice.ffseqcompute(src, vd, dst)

dst = dst.reshape((h, w, vd))
dst = dst / (norms + 1e-20)
dst = (dst - dst.min()) / (dst.max() - dst.min() + 1e-5)
print("Time:", time.time() - start)

# cv2.imshow('im', im[..., ::-1])
# cv2.imshow('dst', dst[..., ::-1])
# cv2.waitKey()

# ==================
# | grad and check |
# ==================

vd = 1

inp = np.ones(N, dtype=np.float64)
dout = np.ones_like(inp, dtype=np.float64)

out = np.zeros_like(inp, dtype=np.float64)
dinp = np.zeros_like(inp, dtype=np.float64)
gradinp = np.zeros_like(inp, dtype=np.float64)

lattice.ffseqgradient(dout, vd, dinp)

# lattice.eval_ffcompute_numerical_gradient(inp, vd, reversal, dout, gradinp)

print(np.allclose(dinp, gradinp))
print(rel_error(dinp, gradinp))

print(dinp.max(), dinp.min())

# dinp_nonrev = np.zeros_like(dinp, dtype=np.float64)

# lattice.ffgradient_nonrev(dout, vd, reversal, dinp_nonrev)

# print(np.allclose(dinp_nonrev, gradinp))
# print(rel_error(dinp_nonrev, gradinp))

# diff = (dinp - dinp_nonrev).copy()

dinp /= (dinp.max() + 1e-5)
# dinp_nonrev /= (dinp_nonrev.max() + 1e-5)
gradinp /= (gradinp.max() + 1e-5)

# diff /= (diff.max() + 1e-5)

# cv2.imshow('im', im[..., ::-1])
# cv2.imshow('dst', dst[..., ::-1])
# cv2.imshow("dinp", dinp.reshape([h, w])[..., ::-1])
# cv2.imshow("gradinp", gradinp.reshape([h, w])[..., ::-1])
# # cv2.imshow("dinp_nonrev", dinp_nonrev.reshape([h, w])[..., ::-1])
# # cv2.imshow("diff", diff.reshape([h, w])[..., ::-1])
# cv2.waitKey()

# ==========================
# | grad and check, visual |
# ==========================


# ================================
# | grad and check, random input |
# ================================

# inp[:] = np.random.randn(N) * 5
# dout[:] = np.random.randn(N) * 5
# inp = np.random.randn(N)
# dout = np.random.randn(N)
inp[:] = np.random.rand(N) * 100
dout[:] = np.random.rand(N) * 100

print(np.abs(inp).min(), np.abs(dout).min(), inp.dtype, dout.dtype)

lattice.ffseqgradient(dout, vd, dinp)
# lattice.eval_ffseqcompute_numerical_gradient(inp, vd, dout, gradinp)
# gradinp[:] = eval_numerical_gradient_array(pyffcompute, inp, dout, h=1e-4)

gradinp2 = np.zeros_like(gradinp, dtype=gradinp.dtype)

# Attn! too slow
lattice.mteval_ffseqcompute_numerical_gradient(inp, vd, dout, gradinp2) 

print("np.allclose(dinp, gradinp)", np.allclose(dinp, gradinp))
print("rel_error(dinp, gradinp)", rel_error(dinp, gradinp))

print("np.allclose(dinp, gradinp2)", np.allclose(dinp, gradinp2))
print("rel_error(dinp, gradinp2)", rel_error(dinp, gradinp2))

print("np.allclose(gradinp, gradinp2)", np.allclose(gradinp, gradinp2))

# for i in range(N):
#     if not np.allclose(dinp[i], gradinp[i]):
#         print(dinp[i], gradinp[i])


# ->> multi-thread gradient checking
dinp_mt = np.zeros_like(dinp, dtype=dinp.dtype)
lattice.ffmtgradient(dout, vd, dinp_mt)

print("np.allclose(dinp, dinp_mt)", np.allclose(dinp, dinp_mt))
print("rel_error(dinp, dinp_mt)", rel_error(dinp, dinp_mt))

print("np.allclose(dinp_mt, gradinp2)", np.allclose(dinp_mt, gradinp2))
print("rel_error(dinp_mt, gradinp2)", rel_error(dinp_mt, gradinp2))


dinp /= (dinp.max() + 1e-5)
# dinp_nonrev /= (dinp_nonrev.max() + 1e-5)
gradinp /= (gradinp.max() + 1e-5)
gradinp2 /= (gradinp2.max() + 1e-5)


dinp_mt /= (dinp_mt.max() + 1e-5)

cv2.imshow('im', im[..., ::-1])
cv2.imshow('dst', dst[..., ::-1])
cv2.imshow("dinp", dinp.reshape([h, w])[..., ::-1])
cv2.imshow("gradinp", gradinp.reshape([h, w])[..., ::-1])
cv2.imshow("gradinp2", gradinp2.reshape([h, w])[..., ::-1])
cv2.imshow("dinp_mt", dinp_mt.reshape((h, w))[..., ::-1])
# cv2.imshow("dinp_nonrev", dinp_nonrev.reshape([h, w])[..., ::-1])
# cv2.imshow("diff", diff.reshape([h, w])[..., ::-1])
cv2.waitKey()

# =========================
# | grad and check, float |
# =========================

# # finp = np.random.randn(N).astype(np.float32) * 0.1
# # fdout = np.random.randn(N).astype(np.float32) * 0.1
# finp = np.ones(N, dtype=np.float32)
# fdout = np.ones(N, dtype=np.float32)
# fdinp = np.zeros_like(fdout, dtype=np.float32)
# gradinp2 = np.zeros_like(fdout, dtype=np.float64)

# lattice.gradient(fdout, vd, reversal, fdinp)
# # lattice.eval_ffcompute_numerical_gradient(finp.astype(np.float64), vd, reversal, fdout.astype(np.float64), gradinp2)

# print("grad and check, float")
# # print(np.allclose(fdinp, gradinp2.astype(np.float32)))
# # print(rel_error(fdinp, gradinp2.astype(np.float32)))

# # for i in range(N):
# #     if not np.allclose(fdinp[i], gradinp2.astype(np.float32)[i]):
# #         print(fdinp[i], gradinp2.astype(np.float32)[i])

# fdinp = (fdinp - fdinp.min()) / (fdinp.max() - fdinp.min() + 1e-5)
# fdinp = fdinp.reshape((h, w))

# cv2.imshow('im', im[..., ::-1])
# cv2.imshow('dst', dst[..., ::-1])
# cv2.imshow("fdinp", fdinp[..., ::-1])
# cv2.waitKey()



