import time

import numpy as np
from scipy import linalg

from eval_metrics import frechet

rng = np.random.default_rng(0)
a = rng.normal(size=(300, 2048))
b = rng.normal(size=(120, 2048))
s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
m1, m2 = a.mean(0), b.mean(0)

t = time.time()
f_fast = frechet(m1, s1, m2, s2)
t1 = time.time() - t

t = time.time()
cm, _ = linalg.sqrtm(s1.dot(s2), disp=False)
cm = cm.real if np.iscomplexobj(cm) else cm
f_ref = float((m1 - m2).dot(m1 - m2) + np.trace(s1) + np.trace(s2) - 2 * np.trace(cm))
t2 = time.time() - t

print(f"fast {f_fast:.6f} ({t1:.2f}s)  ref {f_ref:.6f} ({t2:.2f}s)  diff {abs(f_fast - f_ref):.2e}")
