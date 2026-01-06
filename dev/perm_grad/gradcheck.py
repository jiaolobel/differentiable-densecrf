
import numpy as np

alpha = 1. 
N = 5
M = 6
pd1 = 2
vd = 1

# ws = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float64)
os = np.random.randint(0, M - 1, N * pd1, dtype=np.int32)
ws = np.random.random(N * pd1) * 10

def eval_numerical_gradient_array(f, x, df, h=1e-5):
    """
    Evaluate a numeric gradient for a function that accepts a numpy
    array and returns a numpy array.
    """
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        ix = it.multi_index

        oldval = x[ix]
        x[ix] = oldval + h
        pos = f(x).copy()
        x[ix] = oldval - h
        neg = f(x).copy()
        x[ix] = oldval

        grad[ix] = np.sum((pos - neg) * df) / (2 * h)
        it.iternext()
    return grad

def rel_error(x, y):
    """ returns relative error """
    return np.max(np.abs(x - y) / (np.maximum(1e-8, np.abs(x) + np.abs(y))))

# def f(x):
#     return x * x

# x = np.array([1, 2], dtype=np.float64)
# df = np.array([1, 1], dtype=np.float64)

# def eval_dx(x, df):
#     return 2 * x * df

# print(eval_numerical_gradient_array(f, x, df))
# print(eval_dx(x, df))

def slice(x):
    """
    Docstring for slice
    
    :param x: slice input, shape M x vd.
    
    :return y: slice output, shape N x vd.
    """
    y = np.zeros(N * vd, dtype=np.float64)
    
    for i in range(N):
        for j in range(pd1):
            o = os[i * pd1 + j]
            w = ws[i * pd1 + j]

            for v in range(vd):
                y[i * vd + v] += w * x[o * vd + v] * alpha

    return y


def eval_dslice_dx(dslice):
    """
    Docstring for eval_dslice_dx
    
    :param dslice: gradient w.r.t. slice output, shape N x vd.
    
    :return dx: gradient w.r.t. slice input, shape M x vd.
    """
    dx = np.zeros(M * vd, dtype=np.float64)

    for i in range(N):
        for j in range(pd1):
            o = os[i * pd1 + j]
            w = ws[i * pd1 + j]

            for v in range(vd):
                dx[o * vd + v] += w * dslice[i * vd + v] * alpha

    return dx


def blur(x):
    """
    Docstring for blur
    
    :param x: blur input, shape M x vd
    
    :return y: blur output, shape M x vd
    """
    y = np.zeros(M * vd, dtype=np.float64)
    
    for i in range(1, M - 1):
        y[i] = x[i] + 0.5 * (x[i - 1] + x[i + 1])

    return y


def eval_dblur_dx(dblur):
    """
    Docstring for eval_dblur_dx.
    
    :param dblur: gradient w.r.t. blur output, shape M x vd.
    
    :return dx: gradient w.r.t. blur input, shape M x vd.
    """
    dx = np.zeros(M * vd, dtype=np.float64)
    
    for i in range(1, M - 1):
        dx[i - 1] += dblur[i] * 0.5
        dx[i + 1] += dblur[i] * 0.5
        dx[i] += dblur[i]

    return dx


def splat(x):
    """
    Docstring for splat.
    
    :param x: input, shape N x vd.
    
    :return y: output, shape M x vd.
    """
    y = np.zeros(M * vd, dtype=np.float64)
    
    for i in range(N):
        for j in range(pd1):
            o = os[i * pd1 + j]
            w = ws[i * pd1 + j]

            for v in range(vd):
                y[o * vd + v] += w * x[i * vd + v]

    return y


def eval_dsplat_dx(dsplat):
    """
    Docstring for eval_dsplat_dx.
    
    :param dsplat: gradient w.r.t. splat output, shape M x vd.
    
    :return dx: gradient w.r.t. splat input, shape N x vd.
    """
    dx = np.zeros(N * vd, dtype=np.float64)
    
    for i in range(N):
        for j in range(pd1):
            o = os[i * pd1 + j]
            w = ws[i * pd1 + j]

            for v in range(vd):
                dx[i * vd + v] += w * dsplat[o * vd + v]

    return dx

# == slice and dslice/dx ==
# x = np.array([1, 2, 3, 4, 5, 6], dtype=np.float64)
# print(f(x))
# df = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float64)[:5]
# print(eval_numerical_gradient_array(f, x, df))
# print(eval_df_dx(df, x))

# == blur and dblur/dx ==
# x2 = np.arange(9, dtype=np.float64).reshape((3, 3))
# jrange = range(0, 2)
# print(x2)
# print(f2(x2))
# # df2 = np.array([1, 1, 1, 1, 1, 1], dtype=np.float64)
# df2 = np.ones(9, dtype=np.float64).reshape((3, 3))
# print(eval_numerical_gradient_array(f2, x2, df2))
# print(eval_df2_dx2(df2, x2))

# == splat and dsplat/dx ==
# x3 = np.array([1, 2, 3, 4, 5, 6], dtype=np.float64)
# print(x3)
# print(f3(x3))
# df3 = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float64)[:M]
# print(eval_numerical_gradient_array(f3, x3, df3))
# print(eval_df3_dx3(df3, x3))



# os = np.array([0, 1, 2, 3, 4, 4, 3, 2, 1, 0], dtype=np.int32)


def test0():
    print(os)
    print(ws)
    
    # == splat and dsplat/dx ==
    print("== splat and dsplat/dx ==")
    x_splat = np.array([1, 2, 3, 4, 5], dtype=np.float64) # shape N x vd
    y_splat = splat(x_splat)
    print(y_splat)
    
    # dsplat = np.random.rand(*y_splat.shape)
    dsplat = np.ones_like(y_splat, dtype=np.float64)
    dx_splat = eval_dsplat_dx(dsplat)
    numgrad_splat = eval_numerical_gradient_array(splat, x_splat, dsplat)
    print(dx_splat)
    print(numgrad_splat)
    print(np.allclose(dx_splat, numgrad_splat))


    # == blur and dblur/dx ==
    print("== blur and dblur/dx ==")
    x_blur = y_splat
    y_blur = blur(x_blur)
    print(y_blur)

    dblur = np.ones_like(y_blur, dtype=np.float64)
    dx_blur = eval_dblur_dx(dblur)
    numgrad_blur = eval_numerical_gradient_array(blur, x_blur, dblur)
    print(dx_blur)
    print(numgrad_blur)
    print(np.allclose(dx_blur, numgrad_blur))

    # == slice and dslice/dx ==
    print("== slice and dslice/dx ==")
    x_slice = y_blur
    y_slice = slice(x_slice)
    print(y_slice)

    dslice = np.ones_like(y_slice, dtype=np.float64)
    dx_slice = eval_dslice_dx(dslice)
    numgrad_slice = eval_numerical_gradient_array(slice, x_slice, dslice)
    print(dx_slice)
    print(numgrad_slice)
    print(np.allclose(dx_slice, numgrad_slice))

def test():
    print(os)
    print(ws)

    def f(x):
        return slice(blur(splat(x)))

    # === Forward ===
    print("=== Forward ===")
    x = np.array([1, 2, 3, 4, 5], dtype=np.float64) # shape N x vd
    y = f(x)
    print(y)

    # === Backward ===
    print("=== Backward ===")
    dy = np.ones_like(y, dtype=np.float64)
    dx_slice = eval_dslice_dx(dy)
    dx_blur = eval_dblur_dx(dx_slice)
    dx_splat = eval_dsplat_dx(dx_blur)

    numgrad_splat = eval_numerical_gradient_array(f, x, dy)

    print(dx_splat)
    print(numgrad_splat)
    print(np.allclose(dx_splat, numgrad_splat))
    print(rel_error(dx_splat, numgrad_splat))


if __name__ == "__main__":
    test()
