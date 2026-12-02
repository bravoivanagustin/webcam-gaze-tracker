# preliminaries/summary_calibs.py
import pickle, sys
import numpy as np
from gaze_tracker.calibration.fit import _loo_errors, aggregate_points
from gaze_tracker.mapping.poly import PolyMapper, PolyMapperConfig

lineal = lambda: PolyMapper(PolyMapperConfig(degree=1))
for path in sys.argv[1:]:
    idx, X, Y, _ = aggregate_points(pickle.load(open(path, "rb")))
    check = _loo_errors(X, Y, lineal)
    final = _loo_errors(X, Y, PolyMapper)
    print(f"{path}: deteccion max {check.max():4.0f} | grado 2 mediana {np.median(final):4.0f}, max {final.max():4.0f}")