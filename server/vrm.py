"""GLB con esqueleto y shape keys (de blender_scripts/vtuber.py) -> avatar .vrm (VRM 0.x).

VRM 0.x es lo que abren VSeeFace, Warudo, VMagicMirror, VNyan y la mayoría de apps de VTuber.
Lo que hace:
  * Normaliza el esqueleto: sin rotaciones ni escalas en los huesos (sólo traslaciones), como UniVRM.
  * Gira el modelo 180° (VRM 0.x mira hacia -Z).
  * Añade la extensión "VRM": humanoide, expresiones (A I U E O, parpadeo, mirar, emociones),
    primera persona, física del pelo (spring bones con colisiones en cabeza y pecho) y licencia.
Sólo usa la biblioteca estándar y numpy.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

HUMAN = ["hips", "spine", "chest", "upperChest", "neck", "head"] + [
    f"{s}{b}" for s in ("left", "right")
    for b in ("Shoulder", "UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot", "Toes")]

# shape key de Blender -> preset de VRM 0.x
PRESETS = {
    "A": "a", "I": "i", "U": "u", "E": "e", "O": "o",
    "Blink": "blink", "Blink_L": "blink_l", "Blink_R": "blink_r",
    "LookUp": "lookup", "LookDown": "lookdown", "LookLeft": "lookleft", "LookRight": "lookright",
    "Joy": "joy", "Angry": "angry", "Sorrow": "sorrow", "Fun": "fun",
}
COMP = {5126: ("f", 4), 5125: ("I", 4), 5123: ("H", 2), 5121: ("B", 1), 5122: ("h", 2), 5120: ("b", 1)}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


# ------------------------------------------------------------------ GLB
def read_glb(path: Path) -> tuple[dict, bytearray]:
    data = Path(path).read_bytes()
    magic, _ver, _len = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError("No es un GLB")
    off, gltf, binc = 12, None, bytearray()
    while off < len(data):
        clen, ctype = struct.unpack_from("<I4s", data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == b"JSON":
            gltf = json.loads(chunk.decode("utf-8"))
        elif ctype == b"BIN\x00":
            binc = bytearray(chunk)
        off += 8 + clen
    return gltf, binc


def write_glb(path: Path, gltf: dict, binc: bytearray) -> None:
    gltf["buffers"] = [{"byteLength": len(binc)}]
    js = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    js += b" " * (-len(js) % 4)
    binc = bytes(binc) + b"\x00" * (-len(binc) % 4)
    total = 12 + 8 + len(js) + 8 + len(binc)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(js), b"JSON") + js)
        fh.write(struct.pack("<I4s", len(binc), b"BIN\x00") + binc)


def _acc_view(gltf, binc, ai):
    acc = gltf["accessors"][ai]
    if "sparse" in acc:
        raise ValueError("Accesores dispersos no soportados (exporta sin «sparse shape keys»)")
    bv = gltf["bufferViews"][acc["bufferView"]]
    fmt, size = COMP[acc["componentType"]]
    nc = NCOMP[acc["type"]]
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride") or size * nc
    return acc, fmt, size, nc, start, stride


def get_acc(gltf, binc, ai) -> np.ndarray:
    acc, fmt, size, nc, start, stride = _acc_view(gltf, binc, ai)
    dt = np.dtype("<" + fmt)
    if stride == size * nc:
        arr = np.frombuffer(binc, dt, acc["count"] * nc, start).reshape(acc["count"], nc)
    else:
        arr = np.stack([np.frombuffer(binc, dt, nc, start + i * stride) for i in range(acc["count"])])
    return arr.astype(np.float64 if fmt == "f" else np.int64)


def set_acc(gltf, binc, ai, arr: np.ndarray) -> None:
    acc, fmt, size, nc, start, stride = _acc_view(gltf, binc, ai)
    a = np.ascontiguousarray(arr.reshape(acc["count"], nc).astype("<" + fmt))
    if stride == size * nc:
        binc[start:start + a.nbytes] = a.tobytes()
    else:
        for i in range(acc["count"]):
            binc[start + i * stride: start + i * stride + size * nc] = a[i].tobytes()
    if "min" in acc and fmt == "f":
        acc["min"] = [float(x) for x in a.min(0)]
        acc["max"] = [float(x) for x in a.max(0)]


def add_acc(gltf, binc, arr: np.ndarray, typ: str) -> int:
    binc += b"\x00" * (-len(binc) % 16)
    raw = np.ascontiguousarray(arr.astype("<f4")).tobytes()
    gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(binc), "byteLength": len(raw)})
    binc += raw
    gltf["accessors"].append({"bufferView": len(gltf["bufferViews"]) - 1, "componentType": 5126,
                              "count": int(arr.shape[0]), "type": typ})
    return len(gltf["accessors"]) - 1


# ------------------------------------------------------------------ nodos
def _trs(n: dict) -> np.ndarray:
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    t = np.array(n.get("translation", [0, 0, 0]), float)
    x, y, z, w = n.get("rotation", [0, 0, 0, 1])
    s = np.array(n.get("scale", [1, 1, 1]), float)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R * s
    M[:3, 3] = t
    return M


def world_matrices(gltf) -> tuple[list[np.ndarray], dict]:
    nodes = gltf["nodes"]
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    W: list = [None] * len(nodes)

    def w(i):
        if W[i] is None:
            W[i] = (w(parent[i]) if i in parent else np.eye(4)) @ _trs(nodes[i])
        return W[i]
    for i in range(len(nodes)):
        w(i)
    return W, parent


def convert(src: Path, dst: Path, meta: dict | None = None, hair_chains: list | None = None,
            spring: dict | None = None, head_len: float | None = None) -> dict:
    """Convierte el GLB de Blender en .vrm. Devuelve un resumen."""
    gltf, binc = read_glb(src)
    nodes = gltf["nodes"]
    name_to = {n.get("name"): i for i, n in enumerate(nodes)}
    missing = [b for b in ("hips", "spine", "chest", "neck", "head", "leftUpperArm", "rightUpperArm",
                           "leftLowerArm", "rightLowerArm", "leftHand", "rightHand", "leftUpperLeg",
                           "rightUpperLeg", "leftLowerLeg", "rightLowerLeg", "leftFoot", "rightFoot")
               if b not in name_to]
    if missing:
        raise ValueError("Faltan huesos del humanoide: " + ", ".join(missing))

    # 1) Posiciones en el mundo y giro de 180° alrededor de Y (VRM 0.x mira a -Z).
    W, parent = world_matrices(gltf)
    flip = np.array([-1.0, 1.0, -1.0])
    pos = [W[i][:3, 3] * flip for i in range(len(nodes))]
    mesh_nodes = {i for i, n in enumerate(nodes) if "mesh" in n}
    for i, n in enumerate(nodes):
        for k in ("matrix", "rotation", "scale"):
            n.pop(k, None)
        if i in mesh_nodes:
            n.pop("translation", None)  # las mallas con piel quedan en el origen
            continue
        p = pos[i] - (pos[parent[i]] if i in parent else 0)
        n["translation"] = [float(x) for x in p]
    # Las mallas no tienen transformación: sus vértices ya están en el mundo (Blender: objeto en el origen).
    done = set()
    for m in gltf["meshes"]:
        for prim in m["primitives"]:
            attrs = [prim["attributes"].get(k) for k in ("POSITION", "NORMAL", "TANGENT")]
            for t in prim.get("targets", []):
                attrs += [t.get("POSITION"), t.get("NORMAL"), t.get("TANGENT")]
            for ai in attrs:
                if ai is None or ai in done:
                    continue
                a = get_acc(gltf, binc, ai)
                a[:, 0] *= -1
                a[:, 2] *= -1
                set_acc(gltf, binc, ai, a)
                done.add(ai)

    # 2) Matrices de enlace: sólo traslación (huesos sin rotación).
    for skin in gltf.get("skins", []):
        ibm = np.zeros((len(skin["joints"]), 16))
        for k, j in enumerate(skin["joints"]):
            M = np.eye(4)
            M[:3, 3] = -pos[j]
            ibm[k] = M.T.ravel()  # glTF guarda las matrices por columnas
        skin["inverseBindMatrices"] = add_acc(gltf, binc, ibm, "MAT4")
        skin.pop("skeleton", None)

    # 3) Extensión VRM 0.x
    hb = [{"bone": b, "node": name_to[b], "useDefaultValues": True} for b in HUMAN if b in name_to]
    body_mesh = None
    groups = [{"name": "Neutral", "presetName": "neutral", "binds": [], "materialValues": [], "isBinary": False}]
    for mi, m in enumerate(gltf["meshes"]):
        names = (m.get("extras") or {}).get("targetNames") or []
        if names:
            body_mesh = mi
        for ti, tn in enumerate(names):
            preset = PRESETS.get(tn, "unknown")
            groups.append({"name": tn, "presetName": preset,
                           "binds": [{"mesh": mi, "index": ti, "weight": 100}],
                           "materialValues": [], "isBinary": tn.startswith("Blink")})
    head = name_to["head"]
    top = pos[name_to["head"]]
    L = 0.18
    for c in nodes[head].get("children", []):
        if not str(nodes[c].get("name", "")).startswith("hair_"):
            L = max(np.linalg.norm(pos[c] - top), 0.05)
    neck_l = np.linalg.norm(pos[head] - pos[name_to["neck"]])
    head_len = head_len or max(L, neck_l * 2.2, 0.12)

    def collider(node, y, r):
        # VRM 0.x guarda el desplazamiento con z invertida (sistema de Unity).
        return {"node": node, "colliders": [{"offset": {"x": 0.0, "y": float(y), "z": 0.0}, "radius": float(r)}]}

    shw = float(np.linalg.norm(pos[name_to["leftUpperArm"]] - pos[name_to["rightUpperArm"]]))
    coll = [collider(head, head_len * 0.45, head_len * 0.5)]
    chest = name_to.get("upperChest", name_to["chest"])
    coll.append(collider(chest, 0.0, shw * 0.42))
    for s in ("left", "right"):
        coll.append(collider(name_to[f"{s}UpperArm"], 0.0, shw * 0.18))
    sp = {"stiffiness": 0.8, "gravityPower": 0.25, "dragForce": 0.4, "hitRadius": 0.02, **(spring or {})}
    roots = [name_to[ch[0]] for ch in (hair_chains or []) if ch and ch[0] in name_to]
    bone_groups = []
    if roots:
        bone_groups.append({"comment": "Pelo", "stiffiness": sp["stiffiness"], "gravityPower": sp["gravityPower"],
                            "gravityDir": {"x": 0.0, "y": -1.0, "z": 0.0}, "dragForce": sp["dragForce"],
                            "center": -1, "hitRadius": sp["hitRadius"], "bones": roots,
                            "colliderGroups": list(range(len(coll)))})
    curve = {"curve": [0, 0, 0, 1, 1, 1, 1, 0], "xRange": 90, "yRange": 1}
    meta = {"title": "Avatar", "version": "1.0", "author": "", "contactInformation": "", "reference": "",
            "allowedUserName": "OnlyAuthor", "violentUssageName": "Disallow", "sexualUssageName": "Disallow",
            "commercialUssageName": "Allow", "otherPermissionUrl": "", "licenseName": "Redistribution_Prohibited",
            "otherLicenseUrl": "", **(meta or {})}
    gltf.setdefault("extensionsUsed", [])
    if "VRM" not in gltf["extensionsUsed"]:
        gltf["extensionsUsed"].append("VRM")
    gltf.setdefault("extensions", {})["VRM"] = {
        "exporterVersion": "CRONO3D-VRM-0.1", "specVersion": "0.0", "meta": meta,
        "humanoid": {"humanBones": hb, "armStretch": 0.05, "legStretch": 0.05, "upperArmTwist": 0.5,
                     "lowerArmTwist": 0.5, "upperLegTwist": 0.5, "lowerLegTwist": 0.5, "feetSpacing": 0,
                     "hasTranslationDoF": False},
        "firstPerson": {"firstPersonBone": head, "firstPersonBoneOffset": {"x": 0, "y": 0.06, "z": 0},
                        "meshAnnotations": [{"mesh": i, "firstPersonFlag": "Auto"} for i in range(len(gltf["meshes"]))],
                        "lookAtTypeName": "BlendShape", "lookAtHorizontalInner": curve,
                        "lookAtHorizontalOuter": curve, "lookAtVerticalDown": curve, "lookAtVerticalUp": curve},
        "blendShapeMaster": {"blendShapeGroups": groups},
        "secondaryAnimation": {"boneGroups": bone_groups, "colliderGroups": coll},
        "materialProperties": [{"name": m.get("name", f"mat{i}"), "shader": "VRM_USE_GLTFSHADER", "renderQueue": 2000,
                                "floatProperties": {}, "vectorProperties": {}, "textureProperties": {},
                                "keywordMap": {}, "tagMap": {}} for i, m in enumerate(gltf.get("materials", []))],
    }
    gltf.setdefault("asset", {})["generator"] = "CRONO MODELADO 3D (VRM 0.x)"
    write_glb(dst, gltf, binc)
    return {"bones": len(hb), "expressions": [g["name"] for g in groups[1:]], "hair_chains": len(roots),
            "body_mesh": body_mesh}
