"""Esqueletos para cualquier criatura, ajustados a la forma real de la malla (sin IA, sin GPU).

Tipos: cuadrúpedo, ave, serpiente, pez, araña (8 patas), insecto (6 patas), dragón (cuadrúpedo
con alas) y cadena genérica. El humanoide vive en humanoid_lib (nombres del maniquí de UE5).

Cómo se ajusta:
  1. Eje del cuerpo = eje principal horizontal de los vértices (PCA en XY); "lado" = Z × eje.
  2. Patas = manchas separadas en la franja más baja del modelo (cada mancha es un pie).
  3. Columna, cuello, cola y cadena = línea central de cortes transversales a lo largo del eje.
  4. Cabeza = el extremo más alto (o el más grueso en serpientes y peces); se puede invertir.
El tipo se detecta contando pies y mirando las proporciones, o se elige a mano.
"""
from __future__ import annotations

from math import cos, pi, radians, sin

import bpy  # type: ignore
import numpy as np
from mathutils import Quaternion, Vector  # type: ignore

SPECIES = ("humanoid", "quadruped", "bird", "snake", "fish", "spider", "insect", "dragon", "generic")
SPECIES_LABEL = {"humanoid": "Humanoide", "quadruped": "Cuadrúpedo", "bird": "Ave", "snake": "Serpiente",
                 "fish": "Pez", "spider": "Araña", "insect": "Insecto", "dragon": "Dragón",
                 "generic": "Cadena genérica"}
# Clips que tiene cada tipo (los pedidos que no apliquen se ignoran).
CLIPS = {
    "humanoid": ("idle", "walk", "run", "jump", "climb", "swim", "flex"),
    "quadruped": ("idle", "walk", "run", "jump", "flex"),
    "dragon": ("idle", "walk", "run", "jump", "fly", "flex"),
    "bird": ("idle", "walk", "run", "fly", "flex"),
    "snake": ("idle", "crawl", "swim", "flex"),
    "fish": ("idle", "swim", "flex"),
    "generic": ("idle", "crawl", "swim", "flex"),
    "spider": ("idle", "walk", "run", "flex"),
    "insect": ("idle", "walk", "run", "flex"),
}
Z = np.array([0.0, 0.0, 1.0])


# ================================================================ geometría
def mesh_points(mesh) -> np.ndarray:
    n = len(mesh.data.vertices)
    co = np.empty(n * 3, dtype=np.float64)
    mesh.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    m = np.array(mesh.matrix_world)
    return co @ m[:3, :3].T + m[:3, 3]


def surface_points(mesh, n: int = 60000, seed: int = 0) -> np.ndarray:
    """Puntos repartidos por el área de la superficie (no depende de la densidad de vértices)."""
    me = mesh.data
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    if nt == 0:
        return mesh_points(mesh)
    tri = np.empty(nt * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", tri)
    tri = tri.reshape(-1, 3)
    V = mesh_points(mesh)
    a, b, c = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    if area.sum() <= 0:
        return V
    rng = np.random.default_rng(seed)
    pick = rng.choice(nt, size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    sq = np.sqrt(r1)
    pts = (1 - sq)[:, None] * a[pick] + (sq * (1 - r2))[:, None] * b[pick] + (sq * r2)[:, None] * c[pick]
    return np.vstack([pts, V[:: max(1, len(V) // 20000)]])


class Frame:
    """Ejes del cuerpo: u = hacia la cabeza, s = izquierda del animal (Z × u), z = arriba."""

    def __init__(self, pts: np.ndarray, u: np.ndarray):
        self.u = u / np.linalg.norm(u)
        self.s = np.cross(Z, self.u)
        self.pts = pts
        self.t = pts @ self.u
        self.w = pts @ self.s
        self.z = pts[:, 2]
        self.z0, self.z1 = self.z.min(), self.z.max()
        self.H = max(self.z1 - self.z0, 1e-6)
        self.t0, self.t1 = self.t.min(), self.t.max()
        self.L = max(self.t1 - self.t0, 1e-6)
        self.W = max(self.w.max() - self.w.min(), 1e-6)

    def flip(self) -> "Frame":
        return Frame(self.pts, -self.u)

    def P(self, t: float, w: float, z: float) -> Vector:
        p = t * self.u + w * self.s
        return Vector((p[0], p[1], z))

    def center(self, t: float, zmin: float | None = None, band: float | None = None) -> tuple[float, float]:
        """(w, z) del centro del corte transversal en t (sólo vértices por encima de zmin)."""
        band = band or self.L / 30
        for k in (1, 2, 4, 8):
            sel = np.abs(self.t - t) < band * k
            if zmin is not None:
                sel &= self.z >= zmin
            if sel.sum() >= 6:
                zz = self.z[sel]
                return float(np.median(self.w[sel])), float((zz.min() + zz.max()) / 2)
        return 0.0, float((self.z0 + self.z1) / 2)

    def section(self, t: float, band: float | None = None) -> float:
        """Grosor (alto + ancho) del corte en t."""
        sel = np.abs(self.t - t) < (band or self.L / 20)
        if sel.sum() < 4:
            return 0.0
        return float(np.ptp(self.z[sel]) + np.ptp(self.w[sel]))


def principal_axis(pts: np.ndarray) -> np.ndarray:
    xy = pts[:, :2] - pts[:, :2].mean(0)
    vals, vecs = np.linalg.eigh(np.cov(xy.T))
    v = vecs[:, np.argmax(vals)]
    return np.array([v[0], v[1], 0.0])


def blobs(fr: Frame, frac: float = 0.1, grid: int = 90) -> list[dict]:
    """Manchas separadas en la franja baja: cada una es un pie (t, w, tamaño)."""
    sel = fr.z < fr.z0 + frac * fr.H
    t, w = fr.t[sel], fr.w[sel]
    if len(t) < 8:
        return []
    span = max(fr.L, fr.W)
    cell = span / grid
    ti = np.floor((t - fr.t0) / cell).astype(int)
    wi = np.floor((w - fr.w.min()) / cell).astype(int)
    occ: dict[tuple[int, int], list[int]] = {}
    for k, key in enumerate(zip(ti, wi)):
        occ.setdefault(key, []).append(k)
    seen, comps = set(), []
    for start in occ:
        if start in seen:
            continue
        stack, cells = [start], []
        seen.add(start)
        while stack:
            c = stack.pop()
            cells.append(c)
            for dx in (-2, -1, 0, 1, 2):
                for dy in (-2, -1, 0, 1, 2):
                    nb = (c[0] + dx, c[1] + dy)
                    if nb in occ and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        idx = [i for c in cells for i in occ[c]]
        comps.append({"t": float(t[idx].mean()), "w": float(w[idx].mean()), "n": len(idx),
                      "ext": float(max(np.ptp(t[idx]), np.ptp(w[idx])))})
    total = sum(c["n"] for c in comps)
    return sorted([c for c in comps if c["n"] > 0.03 * total], key=lambda c: -c["n"])


def has_wings(fr: Frame, feet: list[dict]) -> bool:
    """Alas = superficie en la mitad alta que sale hacia los LADOS mucho más allá de los pies.

    El eje del cuerpo sale del rectángulo de los pies (su lado largo), así la cabeza, el cuello
    y la cola (que salen hacia delante/atrás) no cuentan como alas.
    """
    top = feet[:4]
    ft = np.array([[f["t"], f["w"]] for f in top])
    c = ft.mean(0)
    vals, vecs = np.linalg.eigh(np.cov((ft - c).T)) if len(ft) >= 3 else (None, np.eye(2))
    body = vecs[:, -1]  # dirección larga del rectángulo de pies
    side = np.array([-body[1], body[0]])
    feet_half = float(np.max(np.abs((ft - c) @ side))) + 1e-6
    body_len = float(np.ptp((ft - c) @ body)) + 1e-6
    high = fr.z > fr.z0 + 0.45 * fr.H
    if high.sum() < 50:
        return False
    off = np.abs((np.stack([fr.t[high], fr.w[high]], 1) - c) @ side)
    reach = float(np.percentile(off, 99))
    share = float((off > 2.5 * feet_half).mean())
    return reach > max(4.0 * feet_half, 1.0 * body_len) and share > 0.08


def wings_span(fr: Frame, belly: float) -> float:
    """Cuánto sobresale lo más ancho del cuerpo respecto a su anchura típica (≥2.2 = alas abiertas)."""
    up = fr.z > belly
    if up.sum() < 20:
        return 0.0
    w = np.abs(fr.w[up] - np.median(fr.w[up]))
    typical = np.percentile(w, 50) + 1e-6
    return float(np.percentile(w, 99.5) / typical)


# ================================================================ detección
def detect(pts: np.ndarray) -> tuple[str, Frame, list[dict]]:
    fr = Frame(pts, principal_axis(pts))
    feet = blobs(fr)
    n = len(feet)
    elong = fr.L / max(fr.H, fr.W * 0.5, 1e-6)
    if n == 2:
        a, b = feet[0], feet[1]
        along_u = abs(a["t"] - b["t"]) > abs(a["w"] - b["w"])
        if along_u and fr.H > 0.6 * fr.L:
            return "humanoid", fr, feet
        return "bird", fr, feet
    if 3 <= n <= 5:
        return ("dragon" if has_wings(fr, feet) else "quadruped"), fr, feet
    if n == 6:
        return "insect", fr, feet
    if n >= 7:
        return "spider", fr, feet
    # Sin pies separados: cuerpo alargado (serpiente / pez) o cadena genérica.
    if fr.L > 3.0 * max(fr.H, 1e-6) and fr.H / fr.L < 0.2:
        return "snake", fr, feet
    if fr.H / fr.L < 0.7:
        return "fish", fr, feet
    return "generic", fr, feet


def belly_z(fr: Frame, feet: list[dict]) -> float:
    """Altura de la panza: lo más bajo del cuerpo entre las patas delanteras y traseras."""
    if len(feet) >= 2:
        ts = sorted(f["t"] for f in feet)
        tm = (ts[0] + ts[-1]) / 2
        span = max(abs(ts[-1] - ts[0]) / 6, fr.L / 40)
        sel = (np.abs(fr.t - tm) < span) & (np.abs(fr.w - np.median(fr.w)) < fr.W / 3)
        if sel.sum() > 8:
            return float(np.percentile(fr.z[sel], 3))
    return float(fr.z0 + 0.45 * fr.H)


def choose_head(fr: Frame, species: str) -> Frame:
    """Devuelve el marco con u apuntando hacia la cabeza."""
    band = 0.2 * fr.L
    if species in ("snake", "fish", "generic"):
        front = fr.section(fr.t1 - band / 2, band / 2)
        back = fr.section(fr.t0 + band / 2, band / 2)
    else:
        front_sel = fr.t > fr.t1 - band
        back_sel = fr.t < fr.t0 + band
        front = fr.z[front_sel].max() if front_sel.any() else 0
        back = fr.z[back_sel].max() if back_sel.any() else 0
    return fr if front >= back else fr.flip()


# ================================================================ construcción
class Builder:
    def __init__(self, fr: Frame):
        self.fr = fr
        bpy.ops.object.armature_add(enter_editmode=True, location=(0, 0, 0))
        self.arm = bpy.context.object
        self.arm.name = "Armature"
        self.arm.data.name = "Armature"
        self.eb = self.arm.data.edit_bones
        for b in list(self.eb):
            self.eb.remove(b)
        self.roles: dict = {"spine": [], "neck": [], "head": None, "tail": [], "legs": [], "wings": [],
                            "chain": []}

    def bone(self, name, head: Vector, tail: Vector, parent: str | None = None):
        if (tail - head).length < 1e-4:
            tail = head + Vector((0, 0, max(self.fr.H, 0.01) * 0.02))
        b = self.eb.new(name)
        b.head, b.tail = head, tail
        if parent:
            b.parent = self.eb[parent]
            b.use_connect = (self.eb[parent].tail - head).length < 1e-5
        return name

    def chain(self, names: list[str], pts: list[Vector], parent: str | None) -> list[str]:
        out = []
        for i, name in enumerate(names):
            self.bone(name, pts[i], pts[i + 1], parent)
            parent = name
            out.append(name)
        return out

    def finish(self):
        bpy.ops.object.mode_set(mode="OBJECT")
        self.arm["crono_u"] = list(self.fr.u)
        return self.arm, self.roles


def _spine_pts(fr: Frame, ts: list[float], zmin: float | None) -> list[Vector]:
    out = []
    for t in ts:
        w, z = fr.center(t, zmin)
        out.append(fr.P(t, w, z))
    return out


def build_legged(fr: Frame, feet: list[dict], species: str):
    """Cuadrúpedo, dragón y ave: columna, cuello, cabeza, cola, patas y (si hay) alas."""
    B = Builder(fr)
    want = 2 if species == "bird" else 4
    feet = sorted(feet[:want], key=lambda f: f["t"])
    while len(feet) < want:  # pies que no se vieron: posición típica
        k = len(feet)
        feet.append({"t": fr.t0 + fr.L * (0.25 + 0.5 * (k // 2)), "w": (fr.W / 4) * (1 if k % 2 else -1)})
    belly = belly_z(fr, feet)
    zmin = belly + 0.02 * fr.H
    if species == "bird":
        hip_t = sum(f["t"] for f in feet) / 2
        sh_t = hip_t + 0.25 * (fr.t1 - hip_t)
    else:
        back, front = feet[:2], feet[2:]
        hip_t = sum(f["t"] for f in back) / 2
        sh_t = sum(f["t"] for f in front) / 2
    # Columna de la cadera a los hombros.
    ts = [hip_t + (sh_t - hip_t) * k / 4 for k in range(5)]
    sp = _spine_pts(fr, ts, zmin)
    B.roles["spine"] = B.chain(["pelvis", "spine_01", "spine_02", "spine_03"], sp, None)
    # Cuello y cabeza hacia el extremo delantero.
    head_len = fr.t1 - sh_t
    nts = [sh_t, sh_t + 0.35 * head_len, sh_t + 0.65 * head_len, fr.t1 - 0.02 * fr.L]
    npts = [sp[-1]] + _spine_pts(fr, nts[1:], None)
    B.roles["neck"] = B.chain(["neck_01", "neck_02"], npts[:3], "spine_03")
    B.roles["head"] = B.bone("head", npts[2], npts[3], "neck_02")
    # Cola hacia atrás, si hay.
    tail_len = hip_t - fr.t0
    if tail_len > 0.08 * fr.L:
        n = 4 if tail_len > 0.25 * fr.L else 2
        tts = [hip_t - tail_len * k / n for k in range(1, n + 1)]
        tpts = [sp[0]] + _spine_pts(fr, tts, None)
        tpts[-1] = fr.P(fr.t0 + 0.01 * fr.L, *fr.center(fr.t0 + 0.01 * fr.L))
        B.roles["tail"] = B.chain([f"tail_{i + 1:02d}" for i in range(n)], tpts, "pelvis")
    # Patas.
    for idx, f in enumerate(feet):
        side = 1 if f["w"] >= np.median(fr.w) else -1
        sfx = "l" if side > 0 else "r"
        front = species != "bird" and idx >= 2
        top_t = sh_t if front else hip_t
        _, topz = fr.center(top_t, zmin)
        top = fr.P(top_t + 0.3 * (f["t"] - top_t), f["w"] * 0.6, topz)
        foot_z = fr.z0 + 0.06 * fr.H
        k_off = (-0.04 if front else 0.05) * fr.L  # codo hacia atrás, rodilla hacia delante
        if species == "bird":
            k_off = -0.06 * fr.L
        mid_z = (top.z + foot_z) / 2
        knee = fr.P(f["t"] + k_off, f["w"] * 0.9, mid_z)
        ankle = fr.P(f["t"], f["w"], foot_z)
        toe = fr.P(f["t"] + 0.05 * fr.L, f["w"], fr.z0)
        names = ([f"upperarm_{sfx}", f"lowerarm_{sfx}", f"hand_{sfx}"] if front
                 else [f"thigh_{sfx}", f"calf_{sfx}", f"foot_{sfx}"])
        parent = "spine_03" if front else "pelvis"
        B.chain(names, [top, knee, ankle, toe], parent)
        B.roles["legs"].append({"bones": names, "side": side, "front": front,
                                "phase_key": ("f" if front else "b") + sfx})
    # Alas: ave siempre; dragón cuando se detectan.
    if species in ("bird", "dragon"):
        _add_wings(B, fr, belly, sh_t)
    return B.finish()


def _add_wings(B: Builder, fr: Frame, belly: float, sh_t: float):
    up = fr.z > belly
    mid_w = float(np.median(fr.w[up])) if up.any() else 0.0
    for side in (1, -1):
        sfx = "l" if side > 0 else "r"
        sel = up & ((fr.w - mid_w) * side > 0)
        if sel.sum() < 5:
            continue
        ww = (fr.w[sel] - mid_w) * side
        far = sel.copy()
        far[sel] = ww > np.percentile(ww, 97)
        tip_t, tip_w, tip_z = fr.t[far].mean(), fr.w[far].mean(), fr.z[far].mean()
        base_w = mid_w + side * np.percentile(ww, 60)
        _, bz = fr.center(sh_t, belly)
        root = fr.P(sh_t, base_w, bz + 0.1 * fr.H)
        tip = fr.P(tip_t, tip_w, tip_z)
        if (tip - root).length < 0.15 * fr.L:  # alas plegadas: hacia atrás, pegadas al cuerpo
            tip = fr.P(sh_t - 0.45 * fr.L, base_w + side * 0.05 * fr.L, bz + 0.12 * fr.H)
        pts = [root.lerp(tip, k) for k in (0.0, 0.4, 0.75, 1.0)]
        names = [f"wing_{sfx}_01", f"wing_{sfx}_02", f"wing_{sfx}_03"]
        B.chain(names, pts, "spine_03")
        B.roles["wings"].append({"bones": names, "side": side})


def build_chain(fr: Frame, species: str):
    """Serpiente, pez o cadena genérica: huesos seguidos de la cola a la cabeza."""
    B = Builder(fr)
    n = {"snake": 20, "fish": 7}.get(species, 8)
    ts = [fr.t0 + fr.L * (0.01 + 0.98 * k / n) for k in range(n + 1)]
    pts = _spine_pts(fr, ts, None)
    names = [f"spine_{i + 1:02d}" for i in range(n - 1)] + ["head"]
    B.roles["chain"] = B.chain(names, pts, None)
    B.roles["head"] = "head"
    return B.finish()


def build_arthropod(fr: Frame, feet: list[dict], species: str):
    """Araña (8 patas) o insecto (6): abdomen, tórax, cabeza y patas radiales de dos segmentos."""
    B = Builder(fr)
    per_side = 4 if species == "spider" else 3
    _, zc = fr.center((fr.t0 + fr.t1) / 2, fr.z0 + 0.25 * fr.H)
    mid_w = float(np.median(fr.w))
    ts = [fr.t0 + 0.02 * fr.L, fr.t0 + 0.45 * fr.L, fr.t0 + 0.8 * fr.L, fr.t1 - 0.01 * fr.L]
    pts = _spine_pts(fr, ts, fr.z0 + 0.25 * fr.H)
    B.roles["spine"] = B.chain(["abdomen", "thorax"], pts[:3], None)
    B.roles["head"] = B.bone("head", pts[2], pts[3], "thorax")
    th_t0, th_t1 = ts[1], ts[2]
    for side in (1, -1):
        sfx = "l" if side > 0 else "r"
        mine = sorted([f for f in feet if (f["w"] - mid_w) * side > 0], key=lambda f: f["t"])
        if len(mine) != per_side:  # repartir de forma regular si la detección no cuadra
            span_w = (fr.w.max() - mid_w) if side > 0 else (mid_w - fr.w.min())
            mine = [{"t": fr.t0 + fr.L * (0.25 + 0.6 * k / max(1, per_side - 1)),
                     "w": mid_w + side * span_w * 0.9} for k in range(per_side)]
        body_half = 0.12 * fr.W
        for i, f in enumerate(mine):
            ct = th_t0 + (th_t1 - th_t0) * (i + 0.5) / per_side
            coxa = fr.P(ct, mid_w + side * body_half, zc)
            foot = fr.P(f["t"], f["w"], fr.z0 + 0.01 * fr.H)
            knee = coxa.lerp(foot, 0.4)
            knee.z = max(zc, fr.z0 + 0.6 * fr.H) + 0.05 * fr.H
            names = [f"leg_{sfx}_{i + 1}_femur", f"leg_{sfx}_{i + 1}_tibia"]
            B.chain(names, [coxa, knee, foot], "thorax")
            d = np.array(foot - coxa)
            d[2] = 0
            d /= np.linalg.norm(d) + 1e-9
            B.roles["legs"].append({"bones": names, "side": side, "index": i, "dir": d})
    return B.finish()


def build(mesh, species: str = "auto", flip: bool = False):
    """Detecta (si species='auto'), ajusta el esqueleto y devuelve (armadura, roles, especie)."""
    pts = surface_points(mesh)
    det, fr, feet = detect(pts)
    sp = det if species == "auto" else species
    if sp == "humanoid":
        import humanoid_lib

        return humanoid_lib.build(mesh), None, "humanoid"
    if sp == "bird" and len(feet) >= 2 and abs(feet[0]["t"] - feet[1]["t"]) > abs(feet[0]["w"] - feet[1]["w"]):
        fr = Frame(pts, np.cross(Z, fr.u))  # el eje mayor eran las alas: girar 90°
    elif sp in ("quadruped", "dragon") and len(feet) >= 4:
        top = feet[:4]
        if np.ptp([f["w"] for f in top]) > 1.1 * np.ptp([f["t"] for f in top]):
            fr = Frame(pts, np.cross(Z, fr.u))  # alas o cuello largo dominaban el eje: girar 90°
    elif sp in ("spider", "insect") and len(feet) >= 4:
        def gap(vals):
            v = np.sort(vals)
            return float(np.max(np.diff(v))) if len(v) > 1 else 0.0
        if gap([f["t"] for f in feet]) > gap([f["w"] for f in feet]):
            fr = Frame(pts, np.cross(Z, fr.u))  # las dos filas de patas deben quedar a los lados
    fr = choose_head(fr, sp)
    if flip:
        fr = fr.flip()
    # Los pies se recalculan en el marco final (t y w cambian de signo al invertir).
    need = {"quadruped": 4, "dragon": 4, "bird": 2, "spider": 8, "insect": 6}.get(sp, 0)
    feet = blobs(fr)
    if len(feet) < need:
        feet = max((blobs(fr, f) for f in (0.15, 0.2, 0.06)), key=len)
    if sp in ("quadruped", "dragon", "bird"):
        arm, roles = build_legged(fr, feet, sp)
    elif sp in ("spider", "insect"):
        arm, roles = build_arthropod(fr, feet, sp)
    else:
        arm, roles = build_chain(fr, sp)
    roles["frame"] = (np.array(fr.u), np.array(fr.s))
    return arm, roles, sp


# ================================================================ pesos
def fix_weights(mesh, arm) -> int:
    """Vértices sin peso (malla rota o con islas): se reparten entre los 2 huesos más cercanos."""
    vg_ok = np.zeros(len(mesh.data.vertices), dtype=bool)
    for v in mesh.data.vertices:
        if any(g.weight > 1e-4 for g in v.groups):
            vg_ok[v.index] = True
    missing = np.nonzero(~vg_ok)[0]
    if len(missing) == 0:
        return 0
    pts = mesh_points(mesh)[missing]
    bones = [b for b in arm.data.bones if b.use_deform]
    mw = arm.matrix_world
    A = np.array([list(mw @ b.head_local) for b in bones])
    Bv = np.array([list(mw @ b.tail_local) for b in bones])
    d = np.empty((len(pts), len(bones)))
    for j in range(len(bones)):
        ab = Bv[j] - A[j]
        k = np.clip(((pts - A[j]) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        d[:, j] = np.linalg.norm(pts - (A[j] + k[:, None] * ab), axis=1)
    order = np.argsort(d, axis=1)[:, :2]
    for col, b in enumerate(bones):
        if b.name not in mesh.vertex_groups:
            mesh.vertex_groups.new(name=b.name)
    for r, vi in enumerate(missing):
        j0, j1 = order[r]
        d0, d1 = d[r, j0] + 1e-6, d[r, j1] + 1e-6
        w0 = d1 / (d0 + d1)
        mesh.vertex_groups[bones[j0].name].add([int(vi)], float(w0), "REPLACE")
        mesh.vertex_groups[bones[j1].name].add([int(vi)], float(1 - w0), "REPLACE")
    if not any(m.type == "ARMATURE" for m in mesh.modifiers):
        mod = mesh.modifiers.new("Armature", "ARMATURE")
        mod.object = arm
    return int(len(missing))


def bind(mesh, arm) -> int:
    """Pesos automáticos (bone heat) y, donde fallen, por cercanía. Devuelve vértices corregidos."""
    bpy.ops.object.select_all(action="DESELECT")
    mesh.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    except RuntimeError:
        bpy.ops.object.parent_set(type="ARMATURE_NAME")
    return fix_weights(mesh, arm)


# ================================================================ animaciones
def _q(axis, deg) -> Quaternion:
    a = Vector((float(axis[0]), float(axis[1]), float(axis[2])))
    return Quaternion(a.normalized(), radians(deg))


def clip_functions(roles: dict, species: str) -> dict:
    """{clave: (fn(t) -> (pose, root_off), segundos)} para el tipo de criatura."""
    u, s = roles["frame"]
    zax = np.array([0.0, 0.0, 1.0])

    def pitch(deg):  # + = la punta del hueso hacia delante (patas) / hacia abajo (columna)
        return _q(s, -deg)

    def spine_pitch(deg):  # + = la columna/cabeza baja
        return _q(s, deg)

    def yaw(deg):  # + = gira hacia la izquierda del animal
        return _q(zax, deg)

    def roll(deg):  # + = ala izquierda arriba / derecha abajo
        return _q(u, deg)

    legs = roles["legs"]
    out: dict = {}

    def leg_pose(pose, leg, c, amp, lift, base=0.0):
        """c = fase 0..1 del ciclo de la pata."""
        a = amp * cos(2 * pi * c) + base
        up = max(0.0, -sin(2 * pi * c))  # levanta mientras avanza
        b = leg["bones"]
        pose[b[0]] = pitch(a)
        pose[b[1]] = pitch(a - lift * up)
        pose[b[2]] = pitch(a - lift * up * 0.5)

    def body(pose, t, sway=0.0, bob=0.0, head=0.0):
        for i, n in enumerate(roles["spine"]):
            pose[n] = yaw(sway * sin(2 * pi * t + i * 0.3)) @ spine_pitch(bob * sin(4 * pi * t))
        for i, n in enumerate(roles["neck"] + ([roles["head"]] if roles["head"] else [])):
            pose[n] = yaw(-sway * 0.5 * sin(2 * pi * t)) @ spine_pitch(head)
        for i, n in enumerate(roles["tail"]):
            pose[n] = yaw(sway * 2.5 * sin(2 * pi * t - (i + 1) * 0.6))

    def wings(pose, ang, fold=0.0):
        for wg in roles["wings"]:
            sd = wg["side"]
            for i, n in enumerate(wg["bones"]):
                pose[n] = roll(sd * ang * (1 + 0.3 * i)) @ yaw(-sd * fold * (i + 1) * 0.5)

    if species in ("quadruped", "dragon", "bird"):
        if species == "bird":
            phases = {"bl": 0.0, "br": 0.5}
        else:
            phases = {"bl": 0.0, "fl": 0.25, "br": 0.5, "fr": 0.75}
        gallop = {"bl": 0.0, "br": 0.1, "fl": 0.5, "fr": 0.6}

        def idle(t):
            p = {}
            body(p, t, sway=1.5, head=-3 + 3 * sin(2 * pi * t))
            for n in roles["spine"]:
                p[n] = spine_pitch(0.8 * sin(2 * pi * t))
            for i, n in enumerate(roles["tail"]):
                p[n] = yaw(10 * sin(2 * pi * t - i * 0.7))
            wings(p, 5 * sin(2 * pi * t), fold=0)
            return p, (0, 0, 0.004 * sin(2 * pi * t))

        def walk(t, amp=24, lift=40, pattern=phases, sway=4.0, bob=0.012):
            p = {}
            body(p, t, sway=sway, head=-4 * cos(4 * pi * t))
            for leg in legs:
                leg_pose(p, leg, t + pattern.get(leg["phase_key"], 0.0), amp, lift)
            wings(p, 4 * sin(4 * pi * t))
            return p, (0, 0, bob * cos(4 * pi * t))

        def run(t):
            p, _ = walk(t, amp=40, lift=70, pattern=gallop if species != "bird" else phases, sway=2.0)
            for i, n in enumerate(roles["spine"]):  # la columna se dobla y se estira al galopar
                p[n] = spine_pitch(9 * sin(2 * pi * t + i * 0.4))
            return p, (0, 0, 0.05 * abs(sin(2 * pi * t)))

        def jump(t):
            crouch = max(0.0, sin(pi * min(t / 0.3, 1.0))) if t < 0.3 else 0.0
            air = sin(pi * (t - 0.3) / 0.5) if 0.3 <= t <= 0.8 else 0.0
            land = max(0.0, sin(pi * (t - 0.8) / 0.2)) if t > 0.8 else 0.0
            p = {}
            body(p, 0, head=-10 * air)
            for n in roles["spine"]:
                p[n] = spine_pitch(-12 * air + 6 * crouch)
            for leg in legs:
                b = leg["bones"]
                if leg["front"]:
                    a = 35 * air - 10 * (crouch + land)
                    p[b[0]], p[b[1]], p[b[2]] = pitch(a), pitch(a - 80 * air), pitch(a - 40 * air)
                else:
                    a = -35 * air + 15 * (crouch + land)
                    p[b[0]], p[b[1]], p[b[2]] = pitch(a), pitch(a - 40 * (crouch + land)), pitch(a)
            wings(p, 40 * air)
            return p, (0, 0, -0.08 * (crouch + land) + 0.35 * air)

        def fly(t):
            p = {}
            body(p, t, sway=1.0, head=-8)
            for leg in legs:  # patas recogidas hacia atrás
                b = leg["bones"]
                tuck = 25 if leg["front"] else -45
                p[b[0]], p[b[1]], p[b[2]] = pitch(tuck), pitch(tuck - 70), pitch(tuck - 70)
            wings(p, 38 * sin(2 * pi * t) + 5)
            return p, (0, 0, 0.25 + 0.04 * sin(2 * pi * t + pi))

        out.update({"idle": (idle, 2.4), "walk": (walk, 1.2), "run": (run, 0.6), "jump": (jump, 1.4)})
        if roles["wings"]:
            out["fly"] = (fly, 0.9)

    elif species in ("snake", "fish", "generic"):
        chain = roles["chain"]
        n = len(chain)

        def wave(t, amp, waves, taper_head, speed=1.0, lift_head=0.0):
            p = {}
            for i, name in enumerate(chain):
                k = i / max(1, n - 1)  # 0 cola .. 1 cabeza
                a = amp * (1 - taper_head * k ** 2) if species != "fish" else amp * (1 - k) ** 1.6 + 2
                q = yaw(a * sin(2 * pi * (speed * t + waves * (1 - k))))
                if lift_head and k > 0.75:
                    q = spine_pitch(-lift_head * (k - 0.75) / 0.25) @ q
                p[name] = q
            return p, (0, 0, 0)

        out["idle"] = (lambda t: wave(t, 6, 0.5, 0.5, lift_head=25 if species == "snake" else 0), 3.0)
        if species != "fish":
            out["crawl"] = (lambda t: wave(t, 28, 1.3, 0.6), 1.6)
        out["swim"] = (lambda t: wave(t, 30 if species == "fish" else 34, 0.9 if species == "fish" else 1.6, 0.7,
                                      speed=1.0), 0.9 if species == "fish" else 1.2)

    elif species in ("spider", "insect"):
        def gait(i, side):
            if species == "insect":  # trípode alterno: L1 R2 L3 | R1 L2 R3
                return 0.0 if (i % 2 == 0) == (side > 0) else 0.5
            return 0.0 if (i % 2 == 0) == (side > 0) else 0.5  # tetrápodo alterno

        def walk(t, amp=18, lift=22):
            p = {}
            for n in roles["spine"]:
                p[n] = yaw(2 * sin(4 * pi * t))
            for leg in legs:
                c = t + gait(leg["index"], leg["side"])
                a = amp * cos(2 * pi * c)
                up = max(0.0, -sin(2 * pi * c))
                d = leg["dir"]
                perp = np.cross(zax, d)
                q = yaw(-leg["side"] * a)
                b = leg["bones"]
                p[b[0]] = _q(perp, -lift * up) @ q
                p[b[1]] = q
            return p, (0, 0, 0.008 * cos(4 * pi * t))

        def idle(t):
            p, _ = walk(t, amp=3, lift=4)
            return p, (0, 0, 0.004 * sin(2 * pi * t))

        out.update({"idle": (idle, 2.5), "walk": (walk, 1.0), "run": (lambda t: walk(t, 24, 30), 0.45)})
    return out


def add_clips(arm, roles: dict, species: str, wanted) -> list:
    import anim_lib

    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    fns = clip_functions(roles, species)
    made = []
    for key in wanted:
        if key == "flex":
            made.append(anim_lib.flex(arm).name)
        elif key in fns:
            fn, secs = fns[key]
            made.append(anim_lib._bake_clip(arm, key, fn, secs).name)
    for pb in arm.pose.bones:
        pb.rotation_quaternion = Quaternion()
        pb.location = (0, 0, 0)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.scene.render.fps = anim_lib.FPS
    return made
