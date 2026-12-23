"""Unreal-ready versions of the hero swords: low-poly cage, one atlas per mesh,
bake from the hero geometry, LODs, UCX, sockets, FBX + GLB.
Run: python game.py [katana|sword]"""
import json, math, os, sys
import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import hero
import build as B

OUT = ROOT + "/Unreal"
NAMES = {"katana": ("FF_Hero_Katana", "Saya"), "sword": ("FF_Hero_ArmingSword", "Scabbard")}


def meshes_under(root):
    out, stack = [], [root]
    while stack:
        o = stack.pop(0)
        stack += list(o.children)
        if o.type == "MESH":
            out.append(o)
    return sorted(out, key=lambda o: o["n"])


def make(kind, root):
    before = set(bpy.context.scene.objects)
    {"katana": hero.katana, "sword": hero.sword}[kind](root)
    new = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    order = {o.name: i for i, o in enumerate(bpy.data.objects)}
    return new


def bake(highs, lows, res, has_alpha):
    """Selected-to-active per part into one atlas."""
    sc = bpy.context.scene
    B.atlas_unwrap(lows)
    target = bpy.data.materials.new("bt"); target.use_nodes = True
    node = target.node_tree.nodes.new("ShaderNodeTexImage"); target.node_tree.nodes.active = node
    owner = np.full((res, res), -1, np.int16)
    for i, lo in enumerate(lows):
        lo.data.materials.clear(); lo.data.materials.append(target)
        owner[B.raster(B.uv_tris(lo.data)[0], res) > 0] = i
    passes = ("base", "rough", "metal", "alpha", "normal", "ao")
    atlas = {k: np.zeros((res, res, 3), np.float32) for k in passes}
    atlas["normal"][:] = (.5, .5, 1); atlas["ao"][:] = 1; atlas["alpha"][:] = 1
    miss = 0.0
    for i, (hi, lo) in enumerate(zip(highs, lows)):
        for o in lows:
            o.hide_render = o is not lo
        m = hi.data.materials[0]
        nt = m.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        emit = nt.nodes.get("bake_emit") or nt.nodes.new("ShaderNodeEmission")
        emit.name = "bake_emit"
        mine = owner == i
        for kind in passes:
            sock = {"base": "Base Color", "rough": "Roughness", "metal": "Metallic", "alpha": "Alpha"}.get(kind)
            if kind == "alpha" and not bsdf.inputs["Alpha"].links:
                continue
            for l in list(emit.inputs[0].links):
                nt.links.remove(l)
            if sock:
                nt.links.new(bsdf.inputs[sock].links[0].from_socket, emit.inputs[0])
                nt.links.new(emit.outputs[0], out.inputs[0])
            else:
                nt.links.new(bsdf.outputs[0], out.inputs[0])
            img = bpy.data.images.new("b", res, res, alpha=True, float_buffer=True)
            img.colorspace_settings.name = "Non-Color"
            node.image = img
            B.select([hi, lo], lo)
            sc.cycles.samples = 16 if kind == "ao" else 1
            bpy.ops.object.bake(type={"normal": "NORMAL", "ao": "AO"}.get(kind, "EMIT"),
                                use_selected_to_active=True, cage_extrusion=.003, max_ray_distance=.008,
                                margin=0, use_clear=True)
            buf = np.empty(res*res*4, np.float32); img.pixels.foreach_get(buf)
            buf = buf.reshape(res, res, 4)
            hit = mine & (buf[..., 3] > .5)
            atlas[kind][hit] = buf[..., :3][hit]
            if kind == "normal":
                miss = max(miss, float((mine & ~hit).sum())/max(mine.sum(), 1))
            bpy.data.images.remove(img)
        nt.links.new(bsdf.outputs[0], out.inputs[0])
    for o in lows:
        o.hide_render = False
    return atlas, owner >= 0, miss


def save_maps(atlas, cover, name, has_alpha):
    d = f"{OUT}/Textures/{name}"
    os.makedirs(d, exist_ok=True)
    base = B.dilate(B.srgb(atlas["base"]), cover)
    orm = B.dilate(np.stack([atlas["ao"][..., 0], atlas["rough"][..., 0], atlas["metal"][..., 0]], -1), cover)
    n = B.dilate(atlas["normal"], cover)
    B.save_png(f"{d}/T_{name}_BaseColor.png", base)
    B.save_png(f"{d}/T_{name}_ORM.png", orm)
    B.save_png(f"{d}/T_{name}_Normal_GL.png", n)
    ndx = n.copy(); ndx[..., 1] = 1 - ndx[..., 1]
    B.save_png(f"{d}/T_{name}_Normal_DX.png", ndx)
    if has_alpha:
        B.save_png(f"{d}/T_{name}_Opacity.png", B.dilate(atlas["alpha"], cover))
    return d


def material(name, d, has_alpha):
    m = B.game_material(name, d, [])
    if has_alpha:
        nt = m.node_tree
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = B.image(f"{d}/T_{name}_Opacity.png", True)
        gt = nt.nodes.new("ShaderNodeMath"); gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = .5
        nt.links.new(t.outputs[0], gt.inputs[0])
        nt.links.new(gt.outputs[0], nt.nodes["Principled BSDF"].inputs["Alpha"])
    return m


def fbx(objs, path):
    B.select(objs, objs[0])
    bpy.ops.export_scene.fbx(filepath=path, use_selection=True, object_types={"MESH", "EMPTY"},
                             apply_unit_scale=True, axis_forward="-Y", axis_up="Z",
                             mesh_smooth_type="FACE", use_tspace=True, path_mode="STRIP")


def game_asset(kind):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"
    sc.world = bpy.data.worlds.new("w")
    name, sheath = NAMES[kind]
    sets = {}
    for low in (False, True):
        hero.LOW = low
        root = bpy.data.objects.new("low" if low else "high", None); sc.collection.objects.link(root)
        created = []
        orig = hero.obj

        def tracked(*a, **k):
            o = orig(*a, **k); created.append(o); return o
        hero.obj = tracked
        {"katana": hero.katana, "sword": hero.sword}[kind](root)
        hero.obj = orig
        bpy.context.view_layer.update()
        sets[low] = created
    hero.LOW = False
    # split weapon / scabbard by parent, pair by creation order
    in_sheath = [o.parent.name.split(".")[0] in ("saya_root", "scab_root") for o in sets[False]]
    report = {}
    finals = []
    for label, flag, res in ((name, False, 4096), (f"{name}_{sheath}", True, 2048)):
        highs = [o for o, s in zip(sets[False], in_sheath) if s is flag]
        lows = [o for o, s in zip(sets[True], in_sheath) if s is flag]
        offset = highs[0].parent.matrix_world.translation.copy() if flag else Vector()
        for o in highs + lows:            # freeze transforms, pivot at weapon grip / sheath origin
            mw = o.matrix_world.copy(); o.parent = None
            o.data.transform(mw); o.matrix_world.identity()
            o.data.transform(__import__("mathutils").Matrix.Translation(-offset))
        for o in sets[False] + sets[True]:
            o.hide_render = o not in highs
        has_alpha = any(o.data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Alpha"].links for o in highs)
        high_tris = sum(B.tri_count(o) for o in highs)
        for o in sets[True]:
            o.hide_render = o not in lows
        atlas, cover, miss = bake(highs, lows, res, has_alpha)
        d = save_maps(atlas, cover, label, has_alpha)
        del atlas
        topo = [B.topology(o) for o in lows]
        B.select(lows, lows[0]); bpy.ops.object.join()
        sm = lows[0]; sm.name = "SM_" + label; sm.data.name = sm.name
        sm.data.materials.clear(); sm.data.materials.append(material(label, d, has_alpha))
        for p in sm.data.polygons:
            p.material_index = 0
        lod1 = B.decimated(sm, .45, sm.name + "_LOD1")
        lod2 = B.decimated(sm, .15, sm.name + "_LOD2")
        ucx = B.convex_ucx(sm, f"UCX_{sm.name}_00")
        socks = [B.empty("SOCKET_Grip", (0, 0, 0), sm)]
        if not flag:
            tip = max(v.co.z for v in sm.data.vertices)
            socks += [B.empty("SOCKET_FX_Base", (0, 0, .15), sm), B.empty("SOCKET_FX_Tip", (0, 0, tip), sm)]
        os.makedirs(f"{OUT}/FBX", exist_ok=True); os.makedirs(f"{OUT}/GLB", exist_ok=True)
        fbx([sm, ucx] + socks, f"{OUT}/FBX/SM_{label}.fbx")
        fbx([lod1], f"{OUT}/FBX/SM_{label}_LOD1.fbx")
        fbx([lod2], f"{OUT}/FBX/SM_{label}_LOD2.fbx")
        B.export_glb([sm], f"{OUT}/GLB/SM_{label}.glb")
        report[label] = {"tris_hero": high_tris,
                         "tris_LOD0_1_2": [B.tri_count(sm), B.tri_count(lod1), B.tri_count(lod2)],
                         "texture_res": res, "masked": has_alpha, "max_bake_miss": round(miss, 4),
                         "non_manifold_edges": sum(t["non_manifold_edges"] for t in topo),
                         "unreal_tested": False}
        print("GAME", label, report[label], flush=True)
        finals.append(sm)
        for o in (lod1, lod2, ucx):
            o.hide_render = o.hide_viewport = True
    for o in sets[False]:
        bpy.data.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=f"{OUT}/{name}_game.blend", compress=True)
    bpy.ops.file.make_paths_relative(); bpy.ops.wm.save_mainfile(compress=True)
    json.dump(report, open(f"{OUT}/{name}_report.json", "w"), indent=1)


if __name__ == "__main__":
    for k in sys.argv[1:] or ["katana", "sword"]:
        game_asset(k)
