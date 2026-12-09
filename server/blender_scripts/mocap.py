"""Pasa el movimiento de un video (puntos 3D de MediaPipe, ver server/pipelines/mocap.py) al
esqueleto humanoide de CRONO y lo guarda como un clip más.

Cada cuadro: la pelvis y el pecho se orientan con la línea de caderas y hombros; brazos, piernas,
manos y pies giran lo mínimo desde la orientación de su padre para apuntar a la siguiente
articulación (así el giro del cuerpo arrastra a los brazos). Convención de anim_lib: rotación
ABSOLUTA de cada hueso respecto a su reposo, en el espacio de la armadura.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import bpy  # type: ignore  # noqa: E402
from mathutils import Matrix, Quaternion, Vector  # type: ignore  # noqa: E402

import _common as c  # noqa: E402
import anim_lib as A  # noqa: E402

LIMBS = [  # hueso, padre (para la orientación de partida), articulación inicio, fin
    ("upperarm_l", "spine_03", "shoulder_l", "elbow_l"), ("lowerarm_l", "upperarm_l", "elbow_l", "wrist_l"),
    ("hand_l", "lowerarm_l", "wrist_l", "index_l"),
    ("upperarm_r", "spine_03", "shoulder_r", "elbow_r"), ("lowerarm_r", "upperarm_r", "elbow_r", "wrist_r"),
    ("hand_r", "lowerarm_r", "wrist_r", "index_r"),
    ("thigh_l", "pelvis", "hip_l", "knee_l"), ("calf_l", "thigh_l", "knee_l", "ankle_l"),
    ("foot_l", "calf_l", "ankle_l", "toe_l"),
    ("thigh_r", "pelvis", "hip_r", "knee_r"), ("calf_r", "thigh_r", "knee_r", "ankle_r"),
    ("foot_r", "calf_r", "ankle_r", "toe_r"),
]


def basis(xdir: Vector, up: Vector) -> Quaternion:
    """Rotación cuyos ejes son: X = xdir (izquierda), Z = up (arriba) ortogonalizado."""
    x = xdir.normalized()
    z = (up - x * up.dot(x)).normalized()
    y = z.cross(x)
    return Matrix((x, y, z)).transposed().to_quaternion()


def rest_frames(arm) -> dict:
    """Orientación de pelvis, pecho y cabeza en reposo, medida en el propio esqueleto: así da igual
    hacia dónde mire el personaje en el archivo."""
    B = arm.data.bones
    hip_l, hip_r = B["thigh_l"].head_local, B["thigh_r"].head_local
    sh_l, sh_r = B["upperarm_l"].head_local, B["upperarm_r"].head_local
    up = (sh_l + sh_r) / 2 - (hip_l + hip_r) / 2
    head_up = B["head"].tail_local - B["head"].head_local
    return {"pelvis": basis(hip_l - hip_r, up), "chest": basis(sh_l - sh_r, up),
            "head": basis(sh_l - sh_r, head_up if head_up.length > 1e-6 else up)}


def pose_for(J: dict, rest_dir: dict, R: dict) -> dict:
    mid_hip = (J["hip_l"] + J["hip_r"]) / 2
    mid_sh = (J["shoulder_l"] + J["shoulder_r"]) / 2
    mid_ear = (J["ear_l"] + J["ear_r"]) / 2
    up = mid_sh - mid_hip
    hips = (J["hip_l"] - J["hip_r"]).normalized()
    shoulders = (J["shoulder_l"] - J["shoulder_r"]).normalized()
    # La profundidad de MediaPipe es ruidosa: cada línea se mezcla con la otra para no girar de más.
    pelvis = basis(hips * 0.6 + shoulders * 0.4, up) @ R["pelvis"].inverted()
    chest = basis(shoulders * 0.7 + hips * 0.3, up) @ R["chest"].inverted()
    head = basis(J["ear_l"] - J["ear_r"], mid_ear - mid_sh) @ R["head"].inverted()
    head = chest.slerp(head, 0.55)  # las orejas se ven mal muchas veces: la cabeza sigue sólo a medias
    q = {"pelvis": pelvis, "spine_01": pelvis.slerp(chest, 0.33), "spine_02": pelvis.slerp(chest, 0.66),
         "spine_03": chest, "neck_01": chest.slerp(head, 0.5), "head": head}
    for bone, parent, a, b in LIMBS:
        par = q[parent]
        d0 = par @ rest_dir[bone]
        d1 = J[b] - J[a]
        if d1.length < 1e-6:
            q[bone] = par
            continue
        q[bone] = d0.rotation_difference(d1.normalized()) @ par
    return q


def faces_plus_y(arm, meshes) -> bool:
    """¿El personaje mira a +Y (al revés de lo que supone la plantilla)? Los dedos del pie van
    delante del tobillo: se mira hacia dónde quedan los vértices pesados al hueso del pie."""
    head = arm.data.bones["foot_l"].head_local
    inv = arm.matrix_world.inverted()
    ys = []
    for m in meshes:
        g = m.vertex_groups.get("foot_l")
        if g is None:
            continue
        for v in m.data.vertices:
            for e in v.groups:
                if e.group == g.index and e.weight > 0.5:
                    ys.append((inv @ (m.matrix_world @ v.co)).y)
    if len(ys) < 10:
        return False
    ys.sort()
    return ys[len(ys) // 2] > head.y


def turn_around(f: dict) -> dict:
    """Gira la persona 180° y cambia izquierda/derecha de nombre: así sigue moviendo el lado
    anatómico correcto de un personaje que mira a +Y."""
    out = {}
    for k, v in f.items():
        k2 = k[:-1] + ("r" if k.endswith("_l") else "l") if k[-2:] in ("_l", "_r") else k
        out[k2] = [-v[0], -v[1], v[2]]
    return out


try:
    a = c.args()
    c.clean_scene()
    objs = c.import_any(a["input"])
    arms = [o for o in objs if o.type == "ARMATURE"]
    if not arms:
        raise ValueError("El modelo no tiene esqueleto: ríggealo primero (pestaña Rig, tipo Personaje)")
    arm = max(arms, key=lambda o: len(o.data.bones))
    if not A.is_humanoid(arm):
        raise ValueError("La animación desde video necesita el esqueleto humanoide de CRONO "
                         "(pestaña Rig, tipo Automático o Humanoide), no uno de UniRig o de animal.")
    data = json.load(open(a["frames"], encoding="utf-8"))
    flipped = faces_plus_y(arm, [o for o in objs if o.type == "MESH"])
    if flipped:
        data["frames"] = [turn_around(f) for f in data["frames"]]
        data["root"] = [[-r[0], -r[1], r[2]] for r in data["root"]]
    rest_dir = {b.name: (b.tail_local - b.head_local).normalized() for b in arm.data.bones}
    R = rest_frames(arm)
    # Los puntos del video vienen con la persona mirando a la cámara (izquierda +X, frente -Y).
    # Se giran al marco del personaje en reposo para que la primera pose coincida con su frente.
    to_char = R["pelvis"]
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    order = A._order(arm)
    zs = [(arm.matrix_world @ b.head_local).z for b in arm.data.bones]
    height = (max(zs) - min(zs)) or 1.0
    name = a.get("clip") or "Video"
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    arm.animation_data_create()
    arm.animation_data.action = act
    fps = A.FPS
    prev = {}
    times = data["times"]
    for i, (f, root) in enumerate(zip(data["frames"], data["root"])):
        J = {k: to_char @ Vector(v) for k, v in f.items()}
        A._apply(arm, order, pose_for(J, rest_dir, R), to_char @ Vector(root), height, prev)
        frame = 1 + round(times[i] * fps)
        for bn in order:
            pb = arm.pose.bones[bn]
            pb.keyframe_insert("rotation_quaternion", frame=frame, group=bn)
            if pb.bone.parent is None:
                pb.keyframe_insert("location", frame=frame, group=bn)
    track = arm.animation_data.nla_tracks.new()
    track.name = act.name
    track.strips.new(act.name, 1, act)
    track.mute = True
    arm.animation_data.action = None
    for pb in arm.pose.bones:
        pb.rotation_quaternion = Quaternion()
        pb.location = (0, 0, 0)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.scene.render.fps = fps
    c.export_glb(a["output"], anims=True)
    if a.get("fbx_output"):
        c.export_fbx(a["fbx_output"], a.get("target", "ue5"), anims=True)
    c.result(output=a["output"], frames=len(data["frames"]), clip=act.name, turned=flipped,
             seconds=round(times[-1] if times else 0, 2))
except BaseException as exc:  # noqa: BLE001
    c.fail(exc)
