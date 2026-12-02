import sys
import matplotlib.pyplot as plt
import numpy as np

s = np.load(sys.argv[1])
fig, ax = plt.subplots(2, 1, sharex=True)
for eye in (0, 1):
    e = s[s[:, 0] == eye]
    ax[0].plot(e[:, 1], label=f"ojo {eye+1}")
    ax[1].plot(e[:, 2])
ax[0].set_ylabel("x"); ax[1].set_ylabel("y"); ax[1].set_xlabel("frame")
ax[0].legend(); plt.show()