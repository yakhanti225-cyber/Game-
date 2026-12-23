"""Game-ready katana from the multi-part hero model, plus a third-person camera
SIMULATION in Blender (not Unreal). Run: python game_katana.py bake|view"""
import json, math, os, sys
import bpy, bmesh
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import hero
import katana_parts as K
import build as B
import game as G

OUT = ROOT + "/Unreal"
G.OUT = OUT
NAME = "FF_Hero_Katana"
# triangle budget per high-poly object name (prefix); hidden inner parts are dropped
BUDGET = {"blade": 3200, "habaki": 700, "seppa": 300, "tsuba_inlay": 500, "tsuba": 1600, "fuchi": 800,
          "kashira": 800, "samegawa": 1600, "ito_end": 300, "ito_": 2600, "menuki": 500, "mekugi": 80,
          "saya": 1800, "koiguchi": 500, "kojiri": 500, "kurikata": 400, "sageo": 1400}
HIDDEN = ("nakago", "tsuka_core")


def low_of(hi, target):
    lo = hi.copy(); lo.data = hi.data.copy(); lo.name = hi.name + "_lo"
    bpy.context.scene.collection.objects.link(lo)
    tris = B.tri_count(lo)
    if tris > target:
        m = lo.modifiers.new("d", "DECIMATE"); m.ratio = target/tris
        B.select([lo], lo)
        bpy.ops.object.modifier_apply(modifier="d")
    lo.data.uv_layers.remove(lo.data.uv_layers[0])
    return lo


def bake():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"
    sc.world = bpy.data.worlds.new("w")
    root = bpy.data.objects.new("root", None); sc.collection.objects.link(root)
    K.build(root)
    bpy.context.view_layer.update()
    saya_ids = [p for p in K.PARTS if p[:2] in ("13", "14", "15", "16", "17")]
    report = {}
    groups = {NAME: [p for p in K.PARTS if p != "_root" and p not in saya_ids], NAME + "_Saya": saya_ids}
    for o in bpy.data.objects:
        if o.type == "MESH":
            mw = o.matrix_world.copy(); o.parent = None; o.matrix_world = mw
    everything = {label: [] for label in groups}
    for o in [o for o in bpy.data.objects if o.type == "MESH"]:
        if o.name.split(".")[0] in HIDDEN:
            bpy.data.objects.remove(o)
            continue
        saya = o.name.split(".")[0] in ("saya", "koiguchi", "kojiri", "kurikata", "sageo")
        everything[NAME + "_Saya" if saya else NAME].append(o)
    for label, highs in everything.items():
        offset = K.SAYA_AT + Vector((K.bend(K.S0), 0, K.S0)) if label.endswith("Saya") else Vector()
        for o in highs:
            o.data.transform(Matrix.Translation(-offset))
        lows = []
        for o in highs:
            key = next((k for k in BUDGET if o.name.startswith(k)), None)
            lows.append(low_of(o, BUDGET.get(key, 600)))
        for o in bpy.data.objects:
            if o.type == "MESH":
                o.hide_render = o not in highs and o not in lows
        high_tris = sum(B.tri_count(o) for o in highs)
        atlas, cover, miss = G.bake(highs, lows, 2048, False)
        d = G.save_maps(atlas, cover, label, False)
        del atlas
        B.select(lows, lows[0]); bpy.ops.object.join()
        sm = lows[0]; sm.name = "SM_" + label; sm.data.name = sm.name
        sm.data.materials.clear(); sm.data.materials.append(G.material(label, d, False))
        for p in sm.data.polygons:
            p.material_index = 0
        for o in highs:
            bpy.data.objects.remove(o)
        lod1 = B.decimated(sm, .45, sm.name + "_LOD1")
        lod2 = B.decimated(sm, .15, sm.name + "_LOD2")
        ucx = B.convex_ucx(sm, f"UCX_{sm.name}_00")
        socks = [B.empty("SOCKET_Grip", (0, 0, 0), sm)]
        if not label.endswith("Saya"):
            socks += [B.empty("SOCKET_FX_Base", (0, 0, .16), sm),
                      B.empty("SOCKET_FX_Tip", (K.bend(K.ZT), 0, K.ZT), sm)]
        os.makedirs(OUT + "/FBX", exist_ok=True)
        G.fbx([sm, ucx] + socks, f"{OUT}/FBX/SM_{label}.fbx")
        G.fbx([lod1], f"{OUT}/FBX/SM_{label}_LOD1.fbx")
        G.fbx([lod2], f"{OUT}/FBX/SM_{label}_LOD2.fbx")
        report[label] = {"tris_hero": high_tris,
                         "tris_LOD0_1_2": [B.tri_count(sm), B.tri_count(lod1), B.tri_count(lod2)],
                         "texture_res": 2048, "max_bake_miss": round(miss, 4),
                         "low_poly": "automatic decimation, not hand retopology", "unreal_tested": False}
        print("GAME", label, report[label], flush=True)
        for o in (lod1, lod2, ucx):
            o.hide_render = o.hide_viewport = True
    for o in list(bpy.data.objects):
        if o.type == "MESH" and not o.name.startswith(("SM_", "UCX_")):
            bpy.data.objects.remove(o)
    for o in bpy.data.objects:
        if o.name.startswith("SM_") and "_LOD" not in o.name:
            o.hide_render = False
    bpy.ops.wm.save_as_mainfile(filepath=f"{OUT}/{NAME}_game.blend", compress=True)
    bpy.ops.file.make_paths_relative(); bpy.ops.wm.save_mainfile(compress=True)
    json.dump(report, open(f"{OUT}/{NAME}_report.json", "w"), indent=1)


def plain(name, color, rough=.8):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Roughness"].default_value = rough
    return m


def figure():
    """1.80 m scale reference only - NOT a character asset."""
    joints = {"pelvis": (0, 0, .96, .14), "chest": (0, .01, 1.38, .17), "neck": (0, .01, 1.54, .06),
              "shl": (-.21, 0, 1.45, .075), "ell": (-.31, -.02, 1.15, .052), "hal": (-.34, .03, .88, .038),
              "shr": (.21, 0, 1.45, .075), "elr": (.33, -.03, 1.17, .052), "har": (.37, .12, .95, .040),
              "hipl": (-.11, 0, .90, .095), "knl": (-.15, .02, .50, .062), "fol": (-.17, 0, .06, .048),
              "tol": (-.18, .15, .045, .040),
              "hipr": (.11, 0, .90, .095), "knr": (.16, -.02, .50, .062), "for": (.19, -.06, .06, .048),
              "tor": (.22, .09, .045, .040)}
    bones = [("pelvis", "chest"), ("chest", "neck"), ("chest", "shl"), ("shl", "ell"), ("ell", "hal"),
             ("chest", "shr"), ("shr", "elr"), ("elr", "har"), ("pelvis", "hipl"), ("hipl", "knl"),
             ("knl", "fol"), ("fol", "tol"), ("pelvis", "hipr"), ("hipr", "knr"), ("knr", "for"), ("for", "tor")]
    names = list(joints)
    me = bpy.data.meshes.new("fig")
    me.from_pydata([joints[n][:3] for n in names], [(names.index(a), names.index(b)) for a, b in bones], [])
    o = bpy.data.objects.new("scale_figure", me); bpy.context.scene.collection.objects.link(o)
    o.modifiers.new("skin", "SKIN")
    for i, n in enumerate(names):
        r = joints[n][3]
        me.skin_vertices[0].data[i].radius = (r, r*.75 if n in ("pelvis", "chest") else r)
    me.skin_vertices[0].data[0].use_root = True
    s = o.modifiers.new("sub", "SUBSURF"); s.levels = s.render_levels = 3
    for p in me.polygons:
        p.use_smooth = True
    o.data.materials.append(plain("figure", (.055, .06, .07), .75))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.115, location=(0, .02, 1.68), segments=32, ring_count=20)
    h = bpy.context.object; h.scale = (.95, 1, 1.12); h.data.materials.append(o.data.materials[0])
    bpy.ops.object.shade_smooth()


def view():
    bpy.ops.wm.open_mainfile(filepath=f"{OUT}/{NAME}_game.blend")
    sc = bpy.context.scene
    sword, saya = bpy.data.objects["SM_" + NAME], bpy.data.objects[f"SM_{NAME}_Saya"]
    sword.hide_render = saya.hide_render = False

    def place(o, origin, zdir, face):
        z = Vector(zdir).normalized()
        y = Vector(face) - z*z.dot(Vector(face)); y.normalize()
        x = y.cross(z)
        o.matrix_world = Matrix((x, y, z)).transposed().to_4x4()
        o.matrix_world.translation = Vector(origin)
    # right hand holds the grip just below the guard; blade forward, out and down
    place(sword, (.375, .135, .945), (.86, .34, -.14), (-.05, -.55, .83))
    place(saya, (-.19, .10, 1.00), (-.22, -.84, -.42), (-1, .1, .25))
    figure()

    def ground(name, pts, mid, rep):
        o = hero.obj(name, pts, [(0, 1, 2, 3)], [[(0, 0), (rep[0], 0), (rep[0], rep[1]), (0, rep[1])]],
                     hero.mat(mid, .15, 1.0, key="env_" + mid), sharp=80)
        return o
    ground("floor", [(-12, -8, 0), (12, -8, 0), (12, 16, 0), (-12, 16, 0)], "STN02", (16, 16))
    ground("wall", [(-12, 9, 0), (12, 9, 0), (12, 9, 4.2), (-12, 9, 4.2)], "STN01", (12, 2.1))

    w = bpy.data.worlds.new("sky"); sc.world = w; w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (.35, .45, .62, 1); bg.inputs[1].default_value = .75
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sc.collection.objects.link(sun)
    sun.data.energy = 3.2; sun.data.color = (1.0, .90, .76); sun.data.angle = .02
    sun.rotation_euler = (math.radians(48), math.radians(-32), 0)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
    sc.render.engine = "CYCLES"; sc.cycles.use_denoising = True; sc.cycles.samples = 64
    sc.view_settings.view_transform = "AgX"

    def shot(path, pos, target, fov, res):
        cam.location = pos
        cam.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        cam.data.angle = math.radians(fov)
        sc.render.resolution_x, sc.render.resolution_y = res
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        print("SHOT", os.path.basename(path), flush=True)
    d = f"{OUT}/Preview_simulated"
    os.makedirs(d, exist_ok=True)
    shot(d + "/gameplay_third_person.png", (.45, -4.0, 2.15), (.25, 0, 1.25), 90, (1920, 1080))
    shot(d + "/camera_close.png", (1.20, -1.85, 1.80), (.45, .15, 1.05), 62, (1920, 1080))


if __name__ == "__main__":
    {"bake": bake, "view": view}[sys.argv[1]]()
