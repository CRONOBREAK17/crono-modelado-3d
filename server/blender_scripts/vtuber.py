"""Avatar VTuber: esqueleto humanoide VRM, pose T, pesos, pelo con huesos de física, boca abierta con
interior y expresiones (shape keys). Exporta un GLB que server/vrm.py convierte en .vrm.

Entrada (args): guide (guide.json de server/pipelines/vtuber.py), dir (carpeta con body.glb/hair.glb),
output (GLB), hair_chains (0 = automático), fingers (no usado aún).
Coordenadas de la guía: glTF (Y arriba, frente +Z, izquierda del personaje +X). En Blender:
(x, y, z)_gltf -> (x, -z, y), así que el personaje mira a -Y y su izquierda es +X.
"""
import json
import os
import sys
from math import radians

sys.path.insert(0, os.path.dirname(__file__))

import bmesh  # type: ignore  # noqa: E402
import bpy  # type: ignore  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Quaternion, Vector  # type: ignore  # noqa: E402

import _common as c  # noqa: E402
import creature_lib as CL  # noqa: E402

UP = np.array([0.0, 0.0, 1.0])


def B(p) -> np.ndarray:
    """glTF -> Blender."""
    return np.array([p[0], -p[2], p[1]], dtype=float)


# (hueso VRM, cabeza, cola, padre). Las claves son las de guide["joints"].
BONES = [
    ("hips", "hips", "spine", None),
    ("spine", "spine", "chest", "hips"),
    ("chest", "chest", "upperChest", "spine"),
    ("upperChest", "upperChest", "neck", "chest"),
    ("neck", "neck", "head", "upperChest"),
    ("head", "head", "headTop", "neck"),
]
for S in ("left", "right"):
    BONES += [
        (f"{S}Shoulder", f"{S}Shoulder", f"{S}UpperArm", "upperChest"),
        (f"{S}UpperArm", f"{S}UpperArm", f"{S}LowerArm", f"{S}Shoulder"),
        (f"{S}LowerArm", f"{S}LowerArm", f"{S}Hand", f"{S}UpperArm"),
        (f"{S}Hand", f"{S}Hand", f"{S}HandTip", f"{S}LowerArm"),
        (f"{S}UpperLeg", f"{S}UpperLeg", f"{S}LowerLeg", "hips"),
        (f"{S}LowerLeg", f"{S}LowerLeg", f"{S}Foot", f"{S}UpperLeg"),
        (f"{S}Foot", f"{S}Foot", f"{S}Toes", f"{S}LowerLeg"),
        (f"{S}Toes", f"{S}Toes", f"{S}ToesTip", f"{S}Foot"),
    ]


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / max(e1 - e0, 1e-9), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def import_part(path: str, name: str):
    objs = c.import_any(path)
    # Cada nodo es una parte del cuerpo: se marca en un grupo "part:<parte>" antes de unir.
    for o in objs:
        if o.type == "MESH":
            # Unir vértices repetidos (costuras de UV) dentro de cada parte, nunca entre partes:
            # así el brazo se separa del torso al abrirse en pose T. Las UV viven en las esquinas.
            bm = bmesh.new()
            bm.from_mesh(o.data)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
            bm.to_mesh(o.data)
            bm.free()
            key = o.name.split(".")[0]
            g = o.vertex_groups.new(name="part:" + key)
            g.add(list(range(len(o.data.vertices))), 1.0, "REPLACE")
    obj = c.join_meshes(objs)
    obj.name = name
    obj.data.name = name
    return obj


def build_armature(J: dict):
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.armature_add(enter_editmode=True, location=(0, 0, 0))
    arm = bpy.context.object
    arm.name = arm.data.name = "Armature"
    eb = arm.data.edit_bones
    for b in list(eb):
        eb.remove(b)
    made = {}
    for name, h, t, parent in BONES:
        b = eb.new(name)
        b.head = Vector(B(J[h]))
        b.tail = Vector(B(J[t]))
        if (b.tail - b.head).length < 1e-3:
            b.tail = b.head + Vector((0, 0, 0.03))
        b.roll = 0
        if parent:
            b.parent = made[parent]
        made[name] = b
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def world_pts(obj) -> np.ndarray:
    return CL.mesh_points(obj)


def _segd(Q, a, b):
    ab = b - a
    t = np.clip(((Q - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(Q - (a + t[:, None] * ab), axis=1)


def _chain(Q, joints, bones, blend=0.15):
    """Pesos a lo largo de una cadena de huesos (segmento más cercano, mezcla cerca de las juntas)."""
    J = np.array(joints)
    best = np.full(len(Q), np.inf)
    seg = np.zeros(len(Q), int)
    tt = np.zeros(len(Q))
    for i in range(len(J) - 1):
        a, b = J[i], J[i + 1]
        ab = b - a
        t = ((Q - a) @ ab) / max(ab @ ab, 1e-12)
        tc = np.clip(t, 0, 1)
        d = np.linalg.norm(Q - (a + tc[:, None] * ab), axis=1)
        m = d < best
        best[m], seg[m], tt[m] = d[m], i, t[m]
    out = {}
    n = len(bones)
    for i in range(n):
        m = seg == i
        if not m.any():
            continue
        t = tt[m]
        wp = np.where((t < blend) & (i > 0), 0.5 * (1 - np.clip(t, 0, 1) / blend), 0.0)
        wn = np.where((t > 1 - blend) & (i < n - 1), 0.5 * (np.clip(t, 0, 1) - (1 - blend)) / blend, 0.0)
        out.setdefault(bones[i], np.zeros(len(Q)))[m] += 1 - wp - wn
        if i > 0:
            out.setdefault(bones[i - 1], np.zeros(len(Q)))[m] += wp
        if i < n - 1:
            out.setdefault(bones[i + 1], np.zeros(len(Q)))[m] += wn
    return out


def part_weights(obj, arm, iters: int = 6) -> dict:
    """Pesos por parte del cuerpo (de la separación del personaje) y suavizados por la malla.

    Más robusto que los pesos automáticos de Blender en mallas generadas por IA (islas, agujeros):
    la tela del torso nunca sigue al brazo, y la mano no arrastra la cadera."""
    P = world_pts(obj)
    n = len(P)
    jb = {b.name: (np.array(arm.matrix_world @ b.head_local), np.array(arm.matrix_world @ b.tail_local))
          for b in arm.data.bones}
    H = lambda name: jb[name][0]  # noqa: E731
    T = lambda name: jb[name][1]  # noqa: E731
    part = np.full(n, "", dtype=object)
    for g in obj.vertex_groups:
        if not g.name.startswith("part:"):
            continue
        key = g.name[5:]
        for v in obj.data.vertices:
            for gg in v.groups:
                if gg.group == g.index and gg.weight > 0.5:
                    part[v.index] = key
    bones = [b.name for b in arm.data.bones]
    W = np.zeros((n, len(bones)))
    col = {b: i for i, b in enumerate(bones)}

    def put(mask, d):
        for b, w in d.items():
            W[mask, col[b]] += w

    def sel(*keys):
        return np.isin(part, keys)

    torso_j = [H("hips"), H("spine"), H("chest"), H("upperChest"), H("neck"), H("head")]
    torso_b = ["hips", "spine", "chest", "upperChest", "neck"]
    m = sel("torso", "mochila", "falda", "")
    put(m, {k: v[m] for k, v in _chain(P, torso_j, torso_b).items()})
    m = sel("cabeza", "casco", "gafas", "pelo")
    put(m, {k: v[m] for k, v in _chain(P, [H("neck"), H("head"), T("head")], ["neck", "head"]).items()})
    for S, key in (("left", "izq"), ("right", "der")):
        m = sel(f"brazo_{key}")
        arm_j = [H(f"{S}UpperArm"), H(f"{S}LowerArm"), H(f"{S}Hand"), T(f"{S}Hand")]
        put(m, {k: v[m] for k, v in _chain(P, arm_j, [f"{S}UpperArm", f"{S}LowerArm", f"{S}Hand"]).items()})
        m = sel(f"mano_{key}")
        W[m, col[f"{S}Hand"]] += 1
        m = sel(f"pierna_{key}")
        leg_j = [H(f"{S}UpperLeg"), H(f"{S}LowerLeg"), H(f"{S}Foot")]
        put(m, {k: v[m] for k, v in _chain(P, leg_j, [f"{S}UpperLeg", f"{S}LowerLeg"]).items()})
        m = sel(f"pie_{key}")
        put(m, {k: v[m] for k, v in _chain(P, [H(f"{S}Foot"), H(f"{S}Toes"), T(f"{S}Toes")],
                                             [f"{S}Foot", f"{S}Toes"]).items()})
        # Hombros: la parte alta y de fuera del torso sigue un poco a la clavícula.
        sh = H(f"{S}UpperArm")
        nk = H("neck")
        lat = (P[:, 0] - nk[0]) / max(abs(sh[0] - nk[0]), 1e-6)
        w = smoothstep(0.45, 0.95, lat) * smoothstep(H("chest")[2], H("upperChest")[2], P[:, 2])
        w = w * sel("torso")
        W[:, col[f"{S}Shoulder"]] += 0.6 * w
        # Falda: la mitad de cada lado sigue también a su pierna.
        m = sel("falda")
        side = smoothstep(0.0, 0.04, (P[:, 0] - H("hips")[0]) * (1 if S == "left" else -1))
        below = smoothstep(0.0, 0.25, (H("hips")[2] - P[:, 2]) / max(H("hips")[2] - H(f"{S}LowerLeg")[2], 1e-6))
        W[m, col[f"{S}UpperLeg"]] += (0.7 * side * below)[m]
    e = np.empty(len(obj.data.edges) * 2, int)
    obj.data.edges.foreach_get("vertices", e)
    e = e.reshape(-1, 2)
    # Objetos sueltos (espada, escudo…): cada pieza entera sigue al hueso que tiene más cerca
    # (la empuñadura está en la mano).
    oi = np.nonzero(sel("otros"))[0]
    if len(oi):
        parent = np.arange(n)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        ok = np.isin(e[:, 0], oi) & np.isin(e[:, 1], oi)
        for a_, b_ in e[ok]:
            ra, rb = find(a_), find(b_)
            if ra != rb:
                parent[ra] = rb
        roots = np.array([find(x) for x in oi])
        for r in np.unique(roots):
            vs = oi[roots == r]
            # Se agarra por arriba (la empuñadura): manda la parte más alta de la pieza.
            top = vs[P[vs, 2] >= np.percentile(P[vs, 2], 85)]
            dmin = [_segd(P[top], jb[b][0], jb[b][1]).mean() for b in bones]
            W[vs] = 0
            W[vs, int(np.argmin(dmin))] = 1
    # Vértices sin parte conocida: el hueso más cercano.
    empty = W.sum(1) < 1e-6
    if empty.any():
        d = np.stack([_chain(P[empty], [jb[b][0], jb[b][1]], [b])[b] * 0 + _segd(P[empty], jb[b][0], jb[b][1])
                      for b in bones], 1)
        W[empty] = 0
        W[np.nonzero(empty)[0], d.argmin(1)] = 1
    W /= W.sum(1, keepdims=True)
    # Suavizado por las aristas: mezcla en las uniones (hombro, codo, cadera…).
    deg = np.bincount(e.ravel(), minlength=n).astype(float)[:, None] + 1e-9
    for _ in range(iters):
        acc = np.zeros_like(W)
        np.add.at(acc, e[:, 0], W[e[:, 1]])
        np.add.at(acc, e[:, 1], W[e[:, 0]])
        W = 0.5 * W + 0.5 * np.where(deg > 1e-6, acc / deg, W)
    # Las piezas están sueltas: en las articulaciones (hombro, muñeca, cadera, tobillo, cuello) los
    # vértices que coinciden comparten pesos, para que la unión no se abra al moverse.
    shw = float(np.linalg.norm(H("leftUpperArm") - H("rightUpperArm")))
    head_parts = ("cabeza", "casco", "gafas", "pelo")
    trunk = ("torso", "mochila", "falda", "")
    joints = [(H("neck"), 0.35, head_parts + trunk)]
    for S, k in (("left", "izq"), ("right", "der")):
        joints += [(H(f"{S}UpperArm"), 0.4, ("torso", "mochila", f"brazo_{k}")),
                   (H(f"{S}Hand"), 0.18, (f"brazo_{k}", f"mano_{k}")),
                   (H(f"{S}UpperLeg"), 0.45, ("torso", "falda", f"pierna_{k}")),
                   (H(f"{S}Foot"), 0.22, (f"pierna_{k}", f"pie_{k}"))]
    keyq = np.round(P / max(shw, 1e-6) * 2e4).astype(np.int64)
    _, inv, cnt = np.unique(keyq, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    dup = cnt[inv] > 1
    for jpos, r, allowed in joints:
        m = dup & (np.linalg.norm(P - jpos, axis=1) < r * shw) & np.isin(part, allowed)
        if not m.any():
            continue
        sums = np.zeros((cnt.size, W.shape[1]))
        np.add.at(sums, inv[m], W[m])
        num = np.bincount(inv[m], minlength=cnt.size)[:, None]
        W[m] = sums[inv[m]] / np.maximum(num[inv[m]], 1)
    # Hasta 4 huesos por vértice, como piden los motores.
    order = np.argsort(-W, 1)
    W2 = np.zeros_like(W)
    rows = np.arange(n)[:, None]
    W2[rows, order[:, :4]] = W[rows, order[:, :4]]
    W2[W2 < 0.01] = 0
    W2 /= np.maximum(W2.sum(1, keepdims=True), 1e-9)
    for i, b in enumerate(bones):
        wcol = np.round(W2[:, i] * 100) / 100
        nz = np.nonzero(wcol > 0)[0]
        if not len(nz):
            continue
        g = obj.vertex_groups.get(b) or obj.vertex_groups.new(name=b)
        for val in np.unique(wcol[nz]):
            g.add([int(x) for x in nz[wcol[nz] == val]], float(val), "REPLACE")
    for g in [g for g in obj.vertex_groups if g.name.startswith("part:")]:
        obj.vertex_groups.remove(g)
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    obj.parent = arm
    counts = {k: int((part == k).sum()) for k in set(part)}
    return counts


# ------------------------------------------------------------------ pose T
def _aim(arm, name: str, target: np.ndarray) -> None:
    """Gira el hueso (en pose) para que apunte a target, alrededor de su cabeza."""
    pb = arm.pose.bones[name]
    bpy.context.view_layer.update()
    head = arm.matrix_world @ pb.head
    tail = arm.matrix_world @ pb.tail
    cur = (tail - head).normalized()
    rot = cur.rotation_difference(Vector(target).normalized())
    M = Matrix.Translation(head) @ rot.to_matrix().to_4x4() @ Matrix.Translation(-head)
    pb.matrix = arm.matrix_world.inverted() @ M @ arm.matrix_world @ pb.matrix
    bpy.context.view_layer.update()


def t_pose(arm, meshes) -> None:
    """Brazos en horizontal y piernas rectas; la pose queda como la de reposo."""
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    for S, sx in (("left", 1.0), ("right", -1.0)):
        for n in (f"{S}UpperArm", f"{S}LowerArm", f"{S}Hand"):
            _aim(arm, n, np.array([sx, 0.0, 0.0]))
        for n in (f"{S}UpperLeg", f"{S}LowerLeg"):
            _aim(arm, n, np.array([0.0, 0.0, -1.0]))
    bpy.ops.object.mode_set(mode="OBJECT")
    for m in meshes:
        bpy.context.view_layer.objects.active = m
        for mod in [x for x in m.modifiers if x.type == "ARMATURE"]:
            bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    for m in meshes:
        mod = m.modifiers.new("Armature", "ARMATURE")
        mod.object = arm


# ------------------------------------------------------------------ pelo
def hair_bones(arm, hair, J: dict, chains: int = 0) -> list[list[str]]:
    """Cadenas de huesos para el pelo que cuelga y sus pesos. Devuelve los nombres por cadena."""
    P = world_pts(hair)
    head = B(J["head"])
    top = B(J["headTop"])
    neck = B(J["neck"])
    root_z = head[2] + (top[2] - head[2]) * 0.25  # por debajo de esto el pelo "cuelga"
    hang = P[:, 2] < root_z
    if hang.sum() < 30:
        g = hair.vertex_groups.get("head") or hair.vertex_groups.new(name="head")
        g.add(list(range(len(P))), 1.0, "REPLACE")
        return []
    ang = np.arctan2(P[:, 0] - head[0], P[:, 1] - head[1])
    span = (root_z - P[hang, 2].min())
    k = chains or int(np.clip(round(hang.sum() / 400), 4, 10))
    # k-medias sobre el ángulo alrededor de la cabeza (pelo de delante, lados y espalda).
    cs = np.linspace(-np.pi, np.pi, k, endpoint=False)
    a_h = ang[hang]
    for _ in range(20):
        d = np.abs(np.angle(np.exp(1j * (a_h[:, None] - cs[None]))))
        lab = d.argmin(1)
        for j in range(k):
            if (lab == j).any():
                cs[j] = np.angle(np.exp(1j * a_h[lab == j]).mean())
    keep = [j for j in range(k) if (lab == j).sum() >= 15]
    nb = 3 if span < 0.35 else 4
    eb = None
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    chains_out, polylines = [], []
    hi = np.nonzero(hang)[0]
    for ci, j in enumerate(keep):
        idx = hi[lab == j]
        pts = P[idx]
        zmin = np.percentile(pts[:, 2], 3)
        levels = np.linspace(root_z, zmin, nb + 1)
        line = []
        for z in levels:
            near = pts[np.abs(pts[:, 2] - z) < max(span / (nb * 2), 0.01)]
            xy = np.median(near[:, :2], 0) if len(near) >= 3 else np.median(pts[:, :2], 0)
            line.append([xy[0], xy[1], z])
        line = np.array(line)
        # La raíz se acerca a la cabeza para que la cadena cuelgue de ella.
        line[0, :2] = head[:2] + (line[0, :2] - head[:2]) * 0.6
        names, parent = [], eb["head"]
        for bi in range(nb):
            b = eb.new(f"hair_{ci:02d}_{bi}")
            b.head, b.tail = Vector(line[bi]), Vector(line[bi + 1])
            b.parent = parent
            b.use_connect = bi > 0
            parent = b
            names.append(b.name)
        chains_out.append(names)
        polylines.append(line)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Pesos: cada vértice a su cadena (por ángulo), repartido a lo largo; arriba, la cabeza.
    groups = {n: hair.vertex_groups.new(name=n) for ch in chains_out for n in ch}
    gh = hair.vertex_groups.get("head") or hair.vertex_groups.new(name="head")
    gh.remove(list(range(len(P))))
    if not chains_out:
        gh.add(list(range(len(P))), 1.0, "REPLACE")
        return []
    cang = np.array([np.arctan2(l[1:, 0].mean() - head[0], l[1:, 1].mean() - head[1]) for l in polylines])
    da = np.abs(np.angle(np.exp(1j * (ang[:, None] - cang[None]))))
    near = da.argmin(1)
    for vi in range(len(P)):
        z = P[vi, 2]
        line = polylines[near[vi]]
        t = np.clip((line[0, 2] - z) / max(line[0, 2] - line[-1, 2], 1e-6), 0, 1)  # 0 raíz, 1 punta
        if z >= root_z + 0.02:
            gh.add([vi], 1.0, "REPLACE")
            continue
        x = t * nb
        b0 = int(min(np.floor(x), nb - 1))
        f = x - b0
        ch = chains_out[near[vi]]
        w_head = float(1 - smoothstep(0.0, 0.18, t))  # la raíz sigue a la cabeza
        w0, w1 = (1 - f) * (1 - w_head), f * (1 - w_head)
        groups[ch[b0]].add([vi], max(w0, 1e-4), "REPLACE")
        if b0 + 1 < nb and w1 > 1e-3:
            groups[ch[b0 + 1]].add([vi], w1, "REPLACE")
        if w_head > 1e-3:
            gh.add([vi], w_head, "REPLACE")
    _ = neck
    return chains_out


# ------------------------------------------------------------------ cara
class Face:
    """Marco de la cara y desplazamientos para las expresiones (en metros, coordenadas de Blender)."""

    def __init__(self, f: dict, P: np.ndarray, skip: np.ndarray):
        m = f["mouth"]
        self.cr, self.cl = B(m["corner_right"]), B(m["corner_left"])
        self.mc = B(m["center"])
        self.mw = float(np.linalg.norm(self.cl - self.cr))
        self.P = P
        self.skip = skip  # vértices que no se mueven (interior de la boca)
        self.d = P - self.mc
        self.chin = B(f["chin"])
        self.eyes = {s: {k: B(v) for k, v in e.items()} for s, e in f["eyes"].items()}
        self.brows = {s: np.array([B(p) for p in b]) for s, b in f["brows"].items()}
        # Sólo la mitad de delante de la cabeza.
        self.front = 1 - smoothstep(0.35 * self.mw, 1.4 * self.mw, P[:, 1] - self.mc[1])

    def z(self) -> np.ndarray:
        return np.zeros_like(self.P)

    def _mask(self, D):
        D[self.skip] = 0
        return D

    def jaw(self, deg: float) -> np.ndarray:
        """Mandíbula abierta: lo de debajo de la línea de los labios gira hacia abajo."""
        d = self.d
        chin_d = max(self.mc[2] - self.chin[2], 0.6 * self.mw)
        fx = 1 - smoothstep(0.6 * self.mw, 1.5 * self.mw, np.abs(d[:, 0]))
        below = -d[:, 2]
        fz = smoothstep(-0.02 * self.mw, 0.06 * self.mw, below) * (1 - smoothstep(chin_d + 0.1 * self.mw, chin_d + 0.8 * self.mw, below))
        w = fx * fz * self.front
        pivot = self.mc + np.array([0, 1.3 * self.mw, 0.55 * self.mw])
        R = np.array(Matrix.Rotation(radians(deg), 3, "X"))
        q = self.P - pivot
        moved = q @ R.T + pivot
        return self._mask((moved - self.P) * w[:, None])

    def _mouth_w(self, r0=0.45, r1=1.25):
        r = np.hypot(self.d[:, 0], self.d[:, 2] * 1.3) / self.mw
        return (1 - smoothstep(r0, r1, r)) * self.front

    def widen(self, k: float) -> np.ndarray:
        D = self.z()
        D[:, 0] = self.d[:, 0] * k * self._mouth_w()
        return self._mask(D)

    def pucker(self, k: float) -> np.ndarray:
        w = self._mouth_w()
        D = self.z()
        D[:, 0] = -self.d[:, 0] * 0.45 * k * w
        D[:, 1] = -0.18 * self.mw * k * w
        return self._mask(D)

    def corners(self, k: float) -> np.ndarray:
        """Comisuras arriba (k>0, sonrisa) o abajo (k<0)."""
        D = self.z()
        for c0 in (self.cl, self.cr):
            r = np.linalg.norm((self.P - c0)[:, [0, 2]], axis=1) / self.mw
            w = (1 - smoothstep(0.1, 0.55, r)) * self.front
            D[:, 2] += k * 0.16 * self.mw * w
            D[:, 0] += np.sign(c0[0] - self.mc[0]) * abs(k) * 0.05 * self.mw * w * (k > 0)
        return self._mask(D)

    def _eye_w(self, e, up=1.4, down=0.7, rx=0.8):
        ew = np.linalg.norm(e["corner_a"] - e["corner_b"])
        eh = max(np.linalg.norm(e["upper"] - e["lower"]), 0.25 * ew)
        q = self.P - e["center"]
        rz = np.where(q[:, 2] > 0, up * eh + 0.2 * ew, down * eh + 0.15 * ew)
        r = np.hypot(q[:, 0] / (rx * ew), q[:, 2] / rz)
        depth = 1 - smoothstep(0.25 * ew, 0.9 * ew, self.P[:, 1] - e["center"][1])
        return (1 - smoothstep(0.55, 1.0, r)) * depth, ew, eh, q

    def blink(self, side: str, k: float = 1.0) -> np.ndarray:
        e = self.eyes[side]
        w, ew, eh, q = self._eye_w(e)
        z0 = e["lower"][2] + 0.15 * eh - e["center"][2]  # línea donde se cierra el ojo
        D = self.z()
        dz = np.where(q[:, 2] > z0, (z0 - q[:, 2]), (z0 - q[:, 2]) * 0.25)
        D[:, 2] = dz * w * k
        D[:, 1] = -0.03 * ew * w * k  # el párpado abulta un poco hacia delante
        return self._mask(D)

    def squint(self, k: float) -> np.ndarray:
        """Ojos de sonrisa: sube el párpado de abajo."""
        D = self.z()
        for e in self.eyes.values():
            w, ew, eh, q = self._eye_w(e, up=0.5, down=1.2)
            low = q[:, 2] < 0
            D[:, 2] += np.where(low, 0.55 * eh, 0.25 * eh) * w * k
        return self._mask(D)

    def look(self, dx: float, dz: float) -> np.ndarray:
        """Mueve el iris (la textura del centro del ojo) sin mover las comisuras."""
        D = self.z()
        for e in self.eyes.values():
            ew = np.linalg.norm(e["corner_a"] - e["corner_b"])
            q = self.P - e["center"]
            r = np.hypot(q[:, 0], q[:, 2]) / ew
            depth = 1 - smoothstep(0.2 * ew, 0.6 * ew, self.P[:, 1] - e["center"][1])
            w = (1 - smoothstep(0.12, 0.45, r)) * depth
            D[:, 0] += dx * 0.2 * ew * w
            D[:, 2] += dz * 0.12 * ew * w
        return self._mask(D)

    def brows_move(self, up: float = 0.0, inner_up: float = 0.0, inward: float = 0.0) -> np.ndarray:
        D = self.z()
        for side, b in self.brows.items():
            ew = np.linalg.norm(self.eyes[side]["corner_a"] - self.eyes[side]["corner_b"])
            dist = np.full(len(self.P), np.inf)
            tpos = np.zeros(len(self.P))
            for i in range(len(b) - 1):
                a, c2 = b[i], b[i + 1]
                ab = c2 - a
                t = np.clip(((self.P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
                dd = np.linalg.norm(self.P - (a + t[:, None] * ab), axis=1)
                better = dd < dist
                dist[better] = dd[better]
                tpos[better] = (i + t[better]) / (len(b) - 1)
            # tpos 0..1 a lo largo de la ceja; "dentro" = hacia el centro de la cara.
            inner = b[0] if abs(b[0][0] - self.mc[0]) < abs(b[-1][0] - self.mc[0]) else b[-1]
            ti = np.clip(1 - np.linalg.norm(self.P - inner, axis=1) / (0.9 * ew), 0, 1)
            depth = 1 - smoothstep(0.2 * ew, 0.8 * ew, self.P[:, 1] - b[:, 1].min())
            w = (1 - smoothstep(0.15 * ew, 0.55 * ew, dist)) * depth
            D[:, 2] += (up + inner_up * ti) * 0.22 * ew * w
            D[:, 0] += -np.sign(inner[0] - self.mc[0]) * 0 + np.sign(self.mc[0] - inner[0]) * inward * 0.08 * ew * w * ti
            D[:, 2] -= inward * 0.12 * ew * w * ti
        return self._mask(D)


def cut_mouth(body, f: dict) -> int:
    """Corta la línea de los labios (sin llegar a las comisuras) para que la boca pueda abrirse."""
    cr, cl, mc = B(f["mouth"]["corner_right"]), B(f["mouth"]["corner_left"]), B(f["mouth"]["center"])
    mw = float(np.linalg.norm(cl - cr))
    n = np.cross(cl - cr, np.array([0.0, 1.0, 0.0]))
    n = n / np.linalg.norm(n)
    if n[2] < 0:
        n = -n
    bm = bmesh.new()
    bm.from_mesh(body.data)
    lo_x, hi_x = min(cr[0], cl[0]), max(cr[0], cl[0])
    pad = 0.12 * (hi_x - lo_x)

    def in_box(co):
        return (lo_x - 0.2 * mw < co.x < hi_x + 0.2 * mw and abs(co.z - mc[2]) < 0.45 * mw
                and co.y < mc[1] + 0.35 * mw)

    faces = [fc for fc in bm.faces if in_box(fc.calc_center_median()) and fc.normal.y < 0.2]
    if not faces:
        bm.free()
        return 0
    geom = list({v for fc in faces for v in fc.verts}) + list({e for fc in faces for e in fc.edges}) + faces
    res = bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-7, plane_co=Vector(mc), plane_no=Vector(n))
    cut = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
    cut = [e for e in cut if all(lo_x + pad < v.co.x < hi_x - pad for v in e.verts)
           and all(v.co.y < mc[1] + 0.25 * mw for v in e.verts)]
    if cut:
        bmesh.ops.split_edges(bm, edges=cut)
    bm.to_mesh(body.data)
    bm.free()
    body.data.update()
    return len(cut)


def mouth_cavity(body, f: dict) -> tuple[int, int]:
    """Interior oscuro de la boca (se ve al abrirla). Devuelve el rango de vértices añadidos."""
    mc = B(f["mouth"]["center"])
    mw = float(np.linalg.norm(B(f["mouth"]["corner_left"]) - B(f["mouth"]["corner_right"])))
    n0 = len(body.data.vertices)
    bm = bmesh.new()
    bm.from_mesh(body.data)
    mat = bpy.data.materials.new("MouthInside")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.09, 0.015, 0.02, 1)
        bsdf.inputs["Roughness"].default_value = 0.8
    body.data.materials.append(mat)
    mi = len(body.data.materials) - 1
    ret = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=1.0)
    sv = ret["verts"]
    S = Matrix.Diagonal((0.55 * mw, 0.55 * mw, 0.42 * mw, 1.0))
    T = Matrix.Translation(Vector(mc) + Vector((0, 0.62 * mw, -0.12 * mw)))
    bmesh.ops.transform(bm, matrix=T @ S, verts=sv)
    sf = list({fc for v in sv for fc in v.link_faces})
    bmesh.ops.reverse_faces(bm, faces=sf)  # se ve por dentro
    # Que no asome por la cara: se empuja hacia atrás hasta que todo quede detrás de la piel.
    from mathutils.bvhtree import BVHTree  # type: ignore
    skin = BVHTree.FromBMesh(bm) if False else None
    body_bm = bmesh.new()
    body_bm.from_mesh(body.data)
    tree = BVHTree.FromBMesh(body_bm)
    for _ in range(12):
        out = 0
        for v in sv:
            hit = tree.ray_cast(v.co, Vector((0, -1, 0)), 3 * mw)
            if hit[0] is None:
                out += 1
        if out == 0:
            break
        bmesh.ops.translate(bm, vec=Vector((0, 0.08 * mw, 0)), verts=sv)
    body_bm.free()
    _ = skin
    for fc in sf:
        fc.material_index = mi
    bm.to_mesh(body.data)
    bm.free()
    return n0, len(body.data.vertices)


def add_keys(obj, shapes: dict) -> None:
    if not obj.data.shape_keys:
        obj.shape_key_add(name="Basis", from_mix=False)
    base = world_pts(obj)
    inv = np.array(obj.matrix_world.inverted())
    for name, D in shapes.items():
        k = obj.shape_key_add(name=name, from_mix=False)
        co = (base + D) @ inv[:3, :3].T + inv[:3, 3]
        k.data.foreach_set("co", co.astype(np.float32).ravel())


def face_shapes(F: Face) -> dict:
    J = F.jaw
    s = {
        # Vocales (visemas) para la boca.
        "A": J(17) + F.widen(0.05),
        "I": J(5) + F.widen(0.22),
        "U": J(6) + F.pucker(0.9),
        "E": J(9) + F.widen(0.14),
        "O": J(12) + F.pucker(0.55),
        # Ojos.
        "Blink": F.blink("left") + F.blink("right"),
        "Blink_L": F.blink("left"),
        "Blink_R": F.blink("right"),
        "LookLeft": F.look(1, 0), "LookRight": F.look(-1, 0),
        "LookUp": F.look(0, 1), "LookDown": F.look(0, -1),
        # Emociones.
        "Joy": F.corners(1.0) + F.widen(0.1) + F.squint(0.6) + J(3),
        "Angry": F.brows_move(up=-0.6, inward=1.0) + F.corners(-0.4),
        "Sorrow": F.brows_move(inner_up=1.0) + F.corners(-0.7) + F.blink("left", 0.2) + F.blink("right", 0.2),
        "Fun": F.corners(0.7) + F.squint(0.3),
        "Surprised": F.brows_move(up=1.0) + J(10) + F.pucker(0.3),
    }
    return s


try:
    a = c.args()
    guide = json.load(open(a["guide"], encoding="utf-8"))
    J = guide["joints"]
    c.clean_scene()
    body = import_part(os.path.join(a["dir"], guide["files"]["body"]), "Body")
    hair = import_part(os.path.join(a["dir"], guide["files"]["hair"]), "Hair") if "hair" in guide["files"] else None
    arm = build_armature(J)
    parts_seen = part_weights(body, arm)
    meshes = [body]
    if hair:
        bpy.ops.object.select_all(action="DESELECT")
        hair.select_set(True)
        arm.select_set(True)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.parent_set(type="ARMATURE_NAME")
        for g in [g for g in hair.vertex_groups if g.name.startswith("part:")]:
            hair.vertex_groups.remove(g)
        hair.vertex_groups["head"].add(list(range(len(hair.data.vertices))), 1.0, "REPLACE")
        meshes.append(hair)
    t_pose(arm, meshes)

    chains = hair_bones(arm, hair, J, int(a.get("hair_chains") or 0)) if hair else []

    info = {"mouth_cut": 0, "shapes": []}
    f = guide.get("face")
    if f:
        info["mouth_cut"] = cut_mouth(body, f)
        n0, n1 = mouth_cavity(body, f)
        g = body.vertex_groups.get("head") or body.vertex_groups.new(name="head")
        g.add(list(range(n0, n1)), 1.0, "REPLACE")
        P = world_pts(body)
        skip = np.zeros(len(P), bool)
        skip[n0:n1] = True
        shapes = face_shapes(Face(f, P, skip))
        add_keys(body, shapes)
        info["shapes"] = list(shapes)

    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.export_scene.gltf(filepath=a["output"], export_format="GLB", export_yup=True,
                              export_skins=True, export_morph=True, export_morph_normal=False,
                              export_animations=False, export_apply=False, export_try_sparse_sk=False)
    c.result(bones=len(arm.data.bones), hair_chains=[ch for ch in chains], parts=parts_seen, **info)
except Exception as exc:  # noqa: BLE001
    c.fail(exc)
