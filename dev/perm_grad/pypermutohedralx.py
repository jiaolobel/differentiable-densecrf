import numpy as np

from pypermutohedralext import PyPermutohedralExt


class PyPermutohedralX:
    def __init__(self, N, pd):
        self.N, self.pd = N, pd
        self.pd1 = pd + 1
        self.os = np.zeros((self.N * self.pd1), dtype=np.int32)
        self.ws = np.zeros((self.N * self.pd1), dtype=np.float32)
        self.blur_neighbors = np.zeros((self.N * self.pd1 * 2), dtype=np.int32)

        self.lattice = PyPermutohedralExt(
            self.N, self.pd, self.os, self.ws, self.blur_neighbors
        )

        self.M = 0
        self.alpha = 1.0 / (1 + pow(2, -self.pd))
        self.reversal = False

        # self.value = None 
        # self.buffer = None

        self.vd = 0
        self.value = None
        self.dvalue = None 

    def init(self, feature: np.ndarray):
        self.lattice.init(feature)
        self.M = self.lattice.get_M_()
        
    def vdspec(self, vd: int):
        self.vd = vd
        self.value = np.zeros((self.M + 2) * vd, dtype=np.float64)
        self.dvalue = np.zeros((self.M + 2) * vd, dtype=np.float64)

    def despec(self):
        del self.value
        del self.dvalue

    def compute(self, inp: np.ndarray, vd: int, reversal: bool, out: np.ndarray):
        self.lattice.compute(inp, vd, self.reversal, out)

    def splat(self, inp: np.ndarray):
        self.lattice.splat(inp, self.vd, self.value)

    def dsplat_dx(self, dinp: np.ndarray):
        self.lattice.dsplat_dx(self.dvalue, self.vd, dinp)

    def blur(self):
        self.lattice.blur(self.value, self.vd, self.reversal)

    def dblur_dx(self):
        self.lattice.dblur_dx(self.dvalue, self.vd, self.reversal)

    def slice(self, out: np.ndarray):
        self.lattice.slice(self.value, self.vd, out)

    def dslice_dx(self, dout: np.ndarray):
        self.lattice.dslice_dx(dout, self.vd, self.dvalue)

    def compute_v2(self, inp: np.ndarray, vd: int, reversal: bool, out: np.ndarray):
        self.splat(inp)
        self.blur()
        self.slice(out)

    # def pycompute(self, inp: np.ndarray, vd: int, reversal: bool, out: np.ndarray):
    #     value = np.zeros((self.M + 2) * vd, dtype=np.float64)
    #     buffer = np.zeros((self.M + 2) * vd, dtype=np.float64)

    #     # Splatting
    #     for i in range(self.N):
    #         for j in range(self.pd1):
    #             o = self.os[i * self.pd1 + j]
    #             w = self.ws[i * self.pd1 + j]

    #             for v in range(vd):
    #                 value[o * vd + v] += w * inp[i * vd + v]

    #     # Blurring
    #     jrange = range(self.pd, -1) if self.reversal else range(0, self.pd1)
    #     for j in jrange:
    #         for i in range(self.M):
    #             n1 = self.blur_neighbors[j * self.M * 2 + i * 2 + 0]
    #             n2 = self.blur_neighbors[j * self.M * 2 + i * 2 + 1]

    #             for v in range(vd):
    #                 buffer[(i + 1) * vd + v] = value[(i + 1) * vd + v] + 0.5 * (
    #                     value[n1 * vd + v] + value[n2 * vd + v]
    #                 )

    #         buffer, value = value, buffer

    #     out.fill(0)

    #     for i in range(self.N):
    #         for j in range(self.pd1):
    #             o = self.os[i * self.pd1 + j]
    #             w = self.ws[i * self.pd1 + j]

    #             for v in range(vd):
    #                 out[i * vd + v] += w * value[o * vd + v] * self.alpha

    # def pysplat(self, inp: np.ndarray, vd: int):
    #     self.value = np.zeros((self.M + 2) * vd, dtype=np.float64)
    #     # Splatting
    #     for i in range(self.N):
    #         for j in range(self.pd1):
    #             o = self.os[i * self.pd1 + j]
    #             w = self.ws[i * self.pd1 + j]

    #             for v in range(vd):
    #                 self.value[o * vd + v] += w * inp[i * vd + v]

    
        # return self.value

    # def eval_dsplat_dx(self, dx: np.ndarray):
        # === dsplat/dx ===
        # dx.fill(0)
        # for i in range(self.N):
        #     for j in range(self.pd1):
        #         o = self.os[i * self.pd1 + j]
        #         w = self.ws[i * self.pd1 + j]

        #         for v in range(self.vd):
        #             dx[i * self.vd + v] += w * self.dvalue[o * self.vd + v]
    
    

    # def pyblur(self):
    #     buffer = np.zeros((self.M + 2) * self.vd, dtype=np.float64)
    #     # Blurring
    #     jrange = range(self.pd, -1) if self.reversal else range(0, self.pd1)
    #     for j in jrange:
    #         for i in range(self.M):
    #             n1 = self.blur_neighbors[j * self.M * 2 + i * 2 + 0]
    #             n2 = self.blur_neighbors[j * self.M * 2 + i * 2 + 1]

    #             for v in range(self.vd):
    #                 buffer[(i + 1) * self.vd + v] = self.value[
    #                     (i + 1) * self.vd + v
    #                 ] + 0.5 * (
    #                     self.value[n1 * self.vd + v] + self.value[n2 * self.vd + v]
    #                 )

    #         buffer, self.value = self.value, buffer

    

    # def eval_dblur_dx(self):
    #     # === dblur/dsplat ===
    #     jrange = range(0, self.pd1) if self.reversal else range(self.pd, -1)
    #     for j in jrange:
    #         for i in range(self.M):
    #             n1 = self.blur_neighbors[j * self.M * 2 + i * 2 + 0]
    #             n2 = self.blur_neighbors[j * self.M * 2 + i * 2 + 1]

    #             for v in range(self.vd):
    #                 self.dbuffer[n1 * self.vd + v] += (
    #                     0.5 * self.dvalue[(i + 1) * self.vd + v]
    #                 )
    #                 self.dbuffer[n2 * self.vd + v] += (
    #                     0.5 * self.dvalue[(i + 1) * self.vd + v]
    #                 )
    #                 self.dbuffer[(i + 1) * self.vd + v] += self.dvalue[
    #                     (i + 1) * self.vd + v
    #                 ]

    #         self.dbuffer, self.dvalue = self.dvalue, self.dbuffer

    # def pyslice(self, out: np.ndarray):
    #     out.fill(0)

    #     for i in range(self.N):
    #         for j in range(self.pd1):
    #             o = self.os[i * self.pd1 + j]
    #             w = self.ws[i * self.pd1 + j]

    #             for v in range(self.vd):
    #                 out[i * self.vd + v] += w * self.value[o * self.vd + v] * self.alpha

    # def eval_dslice_dx(self, dout: np.ndarray):
    #     # === dslice/dblur ===
    #     for i in range(self.N):
    #         for j in range(self.pd1):
    #             o = self.os[i * self.pd1 + j]
    #             w = self.ws[i * self.pd1 + j]

    #             for v in range(self.vd):
    #                 self.dvalue[o * self.vd + v] += (
    #                     w * dout[i * self.vd + v] * self.alpha
    #                 )

    

    # def compute_v2(self, inp: np.ndarray, vd: int, reversal: bool, out: np.ndarray):
    #     self.splat(inp)
    #     self.blur()
    #     self.slice(out)

    def gradient(self, dout: np.ndarray, vd: int, reversal: bool, dinp: np.ndarray):
        dvalue = np.zeros((self.M + 2) * vd, dtype=np.float64)
        dbuffer = np.zeros((self.M + 2) * vd, dtype=np.float64)
        
        # ======
        # dout/dinp = dslice/dblur * dblur/dsplat * dsplat/dx
        # ======

        # === dslice/dblur ===
        for i in range(self.N):
            for j in range(self.pd1):
                o = self.os[i * self.pd1 + j]
                w = self.ws[i * self.pd1 + j]

                for v in range(vd):
                    dvalue[o * vd + v] += w * dout[i * vd + v] * self.alpha

        # === dblur/dsplat ===
        jrange = range(0, self.pd1) if self.reversal else range(self.pd, -1)
        for j in jrange:
            for i in range(self.M):
                n1 = self.blur_neighbors[j * self.M * 2 + i * 2 + 0]
                n2 = self.blur_neighbors[j * self.M * 2 + i * 2 + 1]

                for v in range(vd):
                    dbuffer[n1 * vd + v] += 0.5 * dvalue[(i + 1) * vd + v]
                    dbuffer[n2 * vd + v] += 0.5 * dvalue[(i + 1) * vd + v]
                    dbuffer[(i + 1) * vd + v] += dvalue[(i + 1) * vd + v]

            dbuffer, dvalue = dvalue, dbuffer

        # === dsplat/dx ===
        dinp.fill(0)
        for i in range(self.N):
            for j in range(self.pd1):
                o = self.os[i * self.pd1 + j]
                w = self.ws[i * self.pd1 + j]

                for v in range(vd):
                    dinp[i * vd + v] += w * dvalue[o * vd + v]
