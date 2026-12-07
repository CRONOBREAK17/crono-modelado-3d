"""Animaciones de prueba procedurales (sin datos de mocap, sin licencias de terceros).

Sirven para revisar el rig y los pesos antes de llevar el personaje a Unreal o Blender:
idle, caminar, correr, saltar, trepar y nadar, en el sitio (sin desplazamiento), en bucle.
Funcionan con el esqueleto humanoide de CRONO (nombres del maniquí de UE5).
Para esqueletos de UniRig (cualquier forma) existe "flex": cada hueso oscila para ver
cómo deforma la malla.

Convención (espacio de la armadura, como Blender): Z arriba, el personaje mira a -Y,
su izquierda es +X. Cada pose da la rotación ABSOLUTA de cada hueso respecto a su
reposo; un hueso sin rotación propia hereda la de su padre (se mueve rígido con él).
"""
from math import cos, pi, radians, sin

import bpy  # type: ignore
from mathutils import Matrix, Quaternion, Vector  # type: ignore

HUMANOID = ["pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "head",
            "clavicle_l", "upperarm_l", "lowerarm_l", "hand_l",
            "clavicle_r", "upperarm_r", "lowerarm_r", "hand_r",
            "thigh_l", "calf_l", "foot_l", "thigh_r", "calf_r", "foot_r"]

FPS = 30
AX = {"X": Vector((1, 0, 0)), "Y": Vector((0, 1, 0)), "Z": Vector((0, 0, 1))}
LABELS = {"idle": "Idle", "walk": "Caminar", "run": "Correr", "jump": "Saltar",
          "climb": "Trepar", "swim": "Nadar", "fly": "Volar", "crawl": "Reptar",
          "flex": "Prueba de pesos"}


def Q(*rots):
    """Rotación compuesta: se aplican en orden (la primera, primero)."""
    q = Quaternion()
    for ax, deg in rots:
        q = Quaternion(AX[ax], radians(deg)) @ q
    return q


def pos(x):
    return max(0.0, x)


def lerp(a, b, k):
    return a + (b - a) * k


# ----------------------------------------------------------------- brazos
def arms(sw_l=0.0, sw_r=0.0, down_l=74.0, down_r=74.0, elbow_l=10.0, elbow_r=10.0):
    """Brazos colgando (down) con balanceo adelante/atrás (sw) y codo doblado hacia delante."""
    return {
        "upperarm_l": Q(("Y", down_l), ("X", sw_l)),
        "lowerarm_l": Q(("Y", down_l), ("X", sw_l - elbow_l)),
        "upperarm_r": Q(("Y", -down_r), ("X", sw_r)),
        "lowerarm_r": Q(("Y", -down_r), ("X", sw_r - elbow_r)),
    }


def legs(th_l=0.0, th_r=0.0, kn_l=0.0, kn_r=0.0, base=None):
    """Muslo hacia delante = ángulo negativo en X; rodilla doblada = positivo."""
    b = base or Quaternion()
    return {
        "thigh_l": Q(("X", th_l)) @ b, "calf_l": Q(("X", th_l + kn_l)) @ b, "foot_l": b,
        "thigh_r": Q(("X", th_r)) @ b, "calf_r": Q(("X", th_r + kn_r)) @ b, "foot_r": b,
    }


# ----------------------------------------------------------------- clips
def idle(t):
    b = sin(2 * pi * t)
    pose = {"pelvis": Q(("X", 0.6 * b)), "spine_02": Q(("X", 1.2 * b)), "neck_01": Q(("X", -1.0 + 1.2 * b)),
            "head": Q(("Z", 2.5 * sin(2 * pi * t + 1)), ("X", -1.0 + b))}
    pose.update(arms(sw_l=-3, sw_r=-3, down_l=72 - 2 * b, down_r=72 - 2 * b, elbow_l=8, elbow_r=8))
    pose.update(legs())
    return pose, (0, 0, 0.003 * b)


def walk(t):
    s, c = sin(2 * pi * t), cos(2 * pi * t)
    pose = {"pelvis": Q(("Z", 5 * s), ("X", 2)), "spine_02": Q(("Z", -4 * s), ("X", 4)),
            "head": Q(("X", 2))}
    pose.update(legs(th_l=-25 * s, th_r=25 * s, kn_l=6 + 42 * pos(c) ** 1.5, kn_r=6 + 42 * pos(-c) ** 1.5))
    pose.update(arms(sw_l=18 * s, sw_r=-18 * s, elbow_l=12 + 10 * pos(-s), elbow_r=12 + 10 * pos(s)))
    return pose, (0, 0, 0.012 * cos(4 * pi * t))


def run(t):
    s, c = sin(2 * pi * t), cos(2 * pi * t)
    pose = {"pelvis": Q(("Z", 8 * s), ("X", 8)), "spine_02": Q(("Z", -7 * s), ("X", 12)),
            "head": Q(("X", 4))}
    pose.update(legs(th_l=-45 * s, th_r=45 * s, kn_l=20 + 85 * pos(c) ** 1.2, kn_r=20 + 85 * pos(-c) ** 1.2))
    pose.update(arms(sw_l=35 * s, sw_r=-35 * s, down_l=78, down_r=78, elbow_l=80, elbow_r=80))
    return pose, (0, 0, 0.025 * cos(4 * pi * t))


# (t, agachado 0..1, altura del salto, brazos arriba 0..1, piernas recogidas 0..1)
JUMP_KEYS = [(0.0, 0, 0, 0, 0), (0.22, 1, 0, 0, 0), (0.34, 0.2, 0.1, 0.8, 0.1), (0.5, 0, 0.2, 1, 0.6),
             (0.66, 0.1, 0.08, 0.6, 0.2), (0.78, 0.9, 0, 0.1, 0), (1.0, 0, 0, 0, 0)]


def jump(t):
    for (t0, *a), (t1, *b) in zip(JUMP_KEYS, JUMP_KEYS[1:]):
        if t0 <= t <= t1:
            k = (t - t0) / (t1 - t0)
            k = k * k * (3 - 2 * k)
            crouch, hgt, up, tuck = (lerp(x, y, k) for x, y in zip(a, b))
            break
    th = -50 * crouch - 35 * tuck
    pose = {"pelvis": Q(("X", 18 * crouch)), "spine_02": Q(("X", 10 * crouch))}
    pose.update(legs(th_l=th, th_r=th, kn_l=100 * crouch + 70 * tuck, kn_r=100 * crouch + 70 * tuck))
    down = lerp(74, -70, up)
    pose.update(arms(sw_l=25 * crouch - 20 * up, sw_r=25 * crouch - 20 * up, down_l=down, down_r=down,
                     elbow_l=20, elbow_r=20))
    return pose, (0, 0, -0.12 * crouch + hgt)


def climb(t):
    c = cos(2 * pi * t)
    up_l, up_r = 0.5 + 0.5 * c, 0.5 - 0.5 * c  # 1 = mano arriba
    pose = {"pelvis": Q(("X", 6)), "spine_02": Q(("X", 4)), "head": Q(("X", -12))}
    # Brazos por delante (plano sagital): de la altura del pecho a por encima de la cabeza.
    pose.update(arms(sw_l=lerp(-75, -160, up_l), sw_r=lerp(-75, -160, up_r), down_l=82, down_r=82,
                     elbow_l=lerp(70, 10, up_l), elbow_r=lerp(70, 10, up_r)))
    # Sube la pierna contraria a la mano que está arriba.
    pose.update(legs(th_l=-60 * up_r, th_r=-60 * up_l, kn_l=95 * up_r + 5, kn_r=95 * up_l + 5))
    return pose, (0, 0.03, 0.03 * sin(4 * pi * t))


def swim(t):
    body = Q(("X", 80))  # tumbado boca abajo
    kick = 14 * sin(4 * pi * t)
    pose = {"pelvis": body, "spine_02": Q(("Z", 10 * sin(2 * pi * t))) @ body,
            "neck_01": Q(("X", 55)), "head": Q(("Z", 15 * pos(sin(2 * pi * t)) ** 2), ("X", 50))}
    pose.update(legs(th_l=kick, th_r=-kick, kn_l=12 + 8 * pos(-kick / 14), kn_r=12 + 8 * pos(kick / 14),
                     base=body))
    a_l = -360 * t + 80
    a_r = a_l + 180
    pose.update({
        "upperarm_l": Q(("Y", 90), ("X", a_l)), "lowerarm_l": Q(("Y", 90), ("X", a_l - 15)),
        "upperarm_r": Q(("Y", -90), ("X", a_r)), "lowerarm_r": Q(("Y", -90), ("X", a_r - 15)),
    })
    return pose, (0, 0, 0.0)


CLIPS = {"idle": (idle, 2.0), "walk": (walk, 1.0), "run": (run, 0.66), "jump": (jump, 1.2),
         "climb": (climb, 1.6), "swim": (swim, 1.4)}


# ---------------------------------------------------------------- motor
def is_humanoid(arm) -> bool:
    names = set(arm.data.bones.keys())
    return all(n in names for n in HUMANOID)


def _order(arm):
    out = []

    def visit(b):
        out.append(b.name)
        for ch in b.children:
            visit(ch)
    for b in arm.data.bones:
        if b.parent is None:
            visit(b)
    return out


def _apply(arm, order, pose, root_off, height, prev):
    absq = {}
    for name in order:
        pb = arm.pose.bones[name]
        parent = pb.bone.parent.name if pb.bone.parent else None
        q = pose.get(name) or (absq.get(parent) if parent else None) or Quaternion()
        absq[name] = q
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion()
        pb.location = (0, 0, 0)
        bpy.context.view_layer.update()
        head = pb.matrix.translation.copy()
        if parent is None:
            head += Vector(root_off) * height
        rest = pb.bone.matrix_local.to_quaternion()
        pb.matrix = Matrix.Translation(head) @ (q @ rest).to_matrix().to_4x4()
        bpy.context.view_layer.update()
        rq = pb.rotation_quaternion
        if name in prev and prev[name].dot(rq) < 0:  # mismo hemisferio: sin giros raros al interpolar
            pb.rotation_quaternion = -rq
        prev[name] = pb.rotation_quaternion.copy()


def _bake_clip(arm, name, fn, seconds, keys_per_sec=12):
    order = _order(arm)
    zs = [(arm.matrix_world @ b.head_local).z for b in arm.data.bones]
    height = (max(zs) - min(zs)) or 1.0
    act = bpy.data.actions.new(LABELS.get(name, name))
    act.use_fake_user = True
    arm.animation_data_create()
    arm.animation_data.action = act
    frames = max(2, round(seconds * FPS))
    n = max(4, round(seconds * keys_per_sec))
    prev = {}
    for i in range(n + 1):
        t = i / n
        pose, root_off = fn(t % 1.0 if i < n else 0.0)
        _apply(arm, order, pose, root_off, height, prev)
        f = 1 + round(t * frames)
        for bn in order:
            pb = arm.pose.bones[bn]
            pb.keyframe_insert("rotation_quaternion", frame=f, group=bn)
            if pb.bone.parent is None:
                pb.keyframe_insert("location", frame=f, group=bn)
    track = arm.animation_data.nla_tracks.new()
    track.name = act.name
    track.strips.new(act.name, 1, act)
    track.mute = True
    arm.animation_data.action = None
    return act


def flex(arm, seconds=2.0):
    """Cada hueso oscila sobre su eje: sirve para cualquier esqueleto (UniRig)."""
    act = bpy.data.actions.new(LABELS["flex"])
    act.use_fake_user = True
    arm.animation_data_create()
    arm.animation_data.action = act
    frames = round(seconds * FPS)
    for i, pb in enumerate(arm.pose.bones):
        pb.rotation_mode = "QUATERNION"
        amp = 6 if pb.bone.parent is None else 22
        for k in range(9):
            t = k / 8
            pb.rotation_quaternion = Quaternion((1, 0, 0), radians(amp * sin(2 * pi * t + i * 0.7)))
            pb.keyframe_insert("rotation_quaternion", frame=1 + round(t * frames), group=pb.name)
    track = arm.animation_data.nla_tracks.new()
    track.name = act.name
    track.strips.new(act.name, 1, act)
    track.mute = True
    arm.animation_data.action = None
    return act


def add_clips(arm, clips) -> list:
    """Añade los clips pedidos; devuelve los nombres creados."""
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    made = []
    human = is_humanoid(arm)
    for name in clips:
        if name == "flex":
            made.append(flex(arm).name)
        elif name in CLIPS and human:
            fn, secs = CLIPS[name]
            made.append(_bake_clip(arm, name, fn, secs).name)
    for pb in arm.pose.bones:  # dejar la pose de reposo
        pb.rotation_quaternion = Quaternion()
        pb.location = (0, 0, 0)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.scene.render.fps = FPS
    return made
