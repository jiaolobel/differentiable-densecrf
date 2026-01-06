import numpy as np
import tensorflow as tf

params = tf.constant([1, 2, 3, 4, 5, 6])
params[3].numpy()

tf.gather(params, 3).numpy()