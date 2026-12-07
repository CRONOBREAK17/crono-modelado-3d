"""Convierte cualquier formato que Blender lea a GLB."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import _common as c  # noqa: E402

try:
    a = c.args()
    c.clean_scene()
    objs = c.import_any(a["input"])
    c.export_glb(a["output"])
    c.result(output=a["output"], objects=len(objs))
except BaseException as exc:  # noqa: BLE001
    c.fail(exc)
