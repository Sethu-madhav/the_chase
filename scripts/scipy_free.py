"""small helpers for Blender's Python, which has numpy but no scipy"""
import numpy as np
def nearest(P,Q): return np.array([int(np.argmin(((P-q)**2).sum(1))) for q in Q])
