"""What arithmetic JAX's float32 products use on this device at each precision request (the requests FastSAR's
policies make: fp32_fast None, fp32_high 'high', fp32 'highest'), against float64, for a matrix product and for the
strided convolution of the JAX program's 'conv' filter; and the same product with operands cast to bfloat16 by hand
(what FastSAR's TPU kernels do). Relative rms errors near 1e-7 mean float32, near 1e-4 TF32 (10-bit mantissa),
near 2e-3 one bfloat16 pass (7-bit mantissa).

  python -I jax_precision_probe.py <out.json>
"""
import json
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

rng = np.random.default_rng(0)
a = rng.standard_normal((512, 1024)).astype(np.float32)
b = rng.standard_normal((1024, 512)).astype(np.float32)
x = rng.standard_normal((64, 1, 1, 4096)).astype(np.float32)
k = rng.standard_normal((1, 1, 1, 63)).astype(np.float32)
ref_mm = a.astype(np.float64) @ b.astype(np.float64)
ref_cv = np.stack([np.convolve(x[i, 0, 0].astype(np.float64), k[0, 0, 0, ::-1].astype(np.float64), 'valid')[::4] for i in range(64)])


def rel(y, r):
    return float(np.sqrt(np.mean((np.asarray(y, np.float64) - r) ** 2) / np.mean(r ** 2)))


out = dict(device=str(jax.devices()[0]), jax=jax.__version__, date=time.strftime('%Y-%m-%d'))
for name, prec in (('None (fp32_fast)', None), ('high (fp32_high)', lax.Precision.HIGH), ('highest (fp32)', lax.Precision.HIGHEST)):
    mm = jnp.matmul(jnp.asarray(a), jnp.asarray(b), precision=prec, preferred_element_type=jnp.float32)
    cv = lax.conv_general_dilated(jnp.asarray(x), jnp.asarray(k), (1, 4), ((0, 0), (0, 0)), precision=prec,
                                  preferred_element_type=jnp.float32)[:, 0, 0, :]
    out[name] = dict(matmul_rel_rms=rel(mm, ref_mm), conv_rel_rms=rel(cv, ref_cv[:, :cv.shape[1]]))
mm = lax.dot_general(jnp.asarray(a).astype(jnp.bfloat16), jnp.asarray(b).astype(jnp.bfloat16), (((1,), (0,)), ((), ())),
                     preferred_element_type=jnp.float32)
out['explicit bfloat16 operands'] = dict(matmul_rel_rms=rel(mm, ref_mm))
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[1], 'w'), indent=1)
