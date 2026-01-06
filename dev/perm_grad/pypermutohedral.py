
import numpy as np

from pypermutohedralext import PyPermutohedralExt

class PyPermutohedral:
    def __init__(self, N, pd):
        self.N, self.pd = N, pd
        self.pd1 = pd + 1
        self.os = np.zeros((self.N * self.pd1), dtype=np.int32)
        self.ws = np.zeros((self.N * self.pd1), dtype=np.float32)
        self.blur_neighbors = np.zeros((self.N * self.pd1 * 2), dtype=np.int32)

        self.lattice = PyPermutohedralExt(self.N, self.pd, self.os, self.ws, self.blur_neighbors)

        self.M = 0
        self.alpha = 1. / (1 + pow(2, -self.pd))

    def init(self, feature):
        self.lattice.init(feature)
        self.M = self.lattice.get_M_()

    def compute(self, inp: np.ndarray, vd: int, reversal: bool, out: np.ndarray):
        value = np.zeros((self.M + 2) * vd, dtype=np.float32)
        buffer = np.zeros((self.M + 2) * vd, dtype=np.float32)

        # Splatting
        for i in range(self.N):
            for j in range(self.pd1):
                o = self.os[i * self.pd1 + j]
                w = self.ws[i * self.pd1 + j]

                for v in range(vd):
                    value[o * vd + v] += w * inp[i * vd + v]

        # Blurring
        jrange = range(self.pd, -1) if reversal else range(0, self.pd1)
        for j in jrange:
            for i in range(self.M):
                n1 = self.blur_neighbors[j * self.M * 2 + i * 2 + 0]
                n2 = self.blur_neighbors[j * self.M * 2 + i * 2 + 1]

                for v in range(vd):
                    buffer[(i + 1) * vd + v] = value[(i + 1) * vd + v] + 0.5 * (value[n1 * vd + v] + value[n2 * vd + v])

            buffer, value = value, buffer

        out.fill(0)

        for i in range(self.N):
            for j in range(self.pd1):
                o = self.os[i * self.pd1 + j]
                w = self.ws[i * self.pd1 + j]

                for v in range(vd):
                    out[i * vd + v] += w * value[o * vd + v] * self.alpha