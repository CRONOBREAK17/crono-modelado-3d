"""blender --background --python export_fbx.py -- '{"input": ..., "output": ..., "target": "ue5"}'"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import _common as c  # noqa: E402

try:
    a = c.args()
    c.clean_scene()
    objs = c.import_any(a["input"])
    c.export_fbx(a["output"], a.get("target", "ue5"), embed=a.get("embed", True))
    c.result(output=a["output"], objects=len(objs))
except BaseException as exc:  # noqa: BLE001
    c.fail(exc)
