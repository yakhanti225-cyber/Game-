"""Build -> UV -> bake high to low -> LOD/collision/sockets -> export -> QA.
Run: python build.py [ASSET_ID ...]   (needs bpy 5.3, numpy, pillow)"""
import json, math, os, sys, time
import bpy, bmesh
import numpy as np
from PIL import Image
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(ROOT)
sys.path.insert(0, HERE)
import weapons

RES = 1024
RES_2K = {"ArmingSword", "Katana", "Longsword", "MageStaff", "HunterBow", "ArcaneBow", "HeaterShield"}
TILE = {i["id"]: float(i["tile_mm"])/1000 for i in json.load(open(REPO + "/manifest.json"))["items"] if not i["id"].startswith("PH_")}
RELIEF = {i["id"]: i["relief_mm"]/1000 for i in json.load(open(REPO + "/manifest.json"))["items"] if not i["id"].startswith("PH_")}
# density kg/m3 used for the balance point / mass estimate
DENSITY = {"MET": 7850, "WPN": 7850, "WOD": 670, "LEA": 900, "FAB": 500, "MAG": 2650}
EDGE_TINT = {"MET": (.12, -.12), "WPN": (.08, -.05), "WOD": (.10, .06), "LEA": (.09, .05),
             "FAB": (.05, .03), "MAG": (.05, 0)}


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.world = bpy.data.worlds.new("w")


def image(path, noncolor):
    im = bpy.data.images.load(path, check_existing=True)
    if noncolor:
        im.colorspace_settings.name = "Non-Color"
    return im


def source_material(mid):
    """Library material with several bake outputs (kept as named emission nodes)."""
    m = bpy.data.materials.new("src_" + mid)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    uv = N("ShaderNodeUVMap"); uv.uv_map = "tex"
    mp = N("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1/TILE[mid], 1/TILE[mid], 1)
    L(uv.outputs[0], mp.inputs[0])
    tex = {}
    for kind, nc in (("BaseColor", False), ("ORM", True), ("Height", True)):
        t = N("ShaderNodeTexImage")
        t.image = image(f"{REPO}/textures/{mid}/T_FF_{mid}_{kind}.png", nc)
        L(mp.outputs[0], t.inputs[0])
        tex[kind] = t
    bump = N("ShaderNodeBump")
    bump.inputs["Distance"].default_value = min(RELIEF[mid], .0006)
    bump.inputs["Strength"].default_value = .8
    L(tex["Height"].outputs[0], bump.inputs["Height"])
    bsdf = N("ShaderNodeBsdfPrincipled")
    L(bump.outputs[0], bsdf.inputs["Normal"])
    sep = N("ShaderNodeSeparateColor"); L(tex["ORM"].outputs[0], sep.inputs[0])
    bev = N("ShaderNodeBevel"); bev.samples = 8; bev.inputs["Radius"].default_value = .0018
    geo = N("ShaderNodeNewGeometry")
    dot = N("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"
    L(bev.outputs[0], dot.inputs[0]); L(geo.outputs["True Normal"], dot.inputs[1])
    edge = N("ShaderNodeMapRange")
    edge.inputs["From Min"].default_value = .985; edge.inputs["From Max"].default_value = .80
    L(dot.outputs["Value"], edge.inputs[0])
    outs = {"base": tex["BaseColor"].outputs[0], "rough": sep.outputs[1],
            "metal": sep.outputs[2], "edge": edge.outputs[0]}
    emits = {}
    for k, so in outs.items():
        e = N("ShaderNodeEmission"); L(so, e.inputs[0]); emits[k] = e
    out = N("ShaderNodeOutputMaterial")
    L(bsdf.outputs[0], out.inputs[0])
    return m, emits, out, bsdf


def select(objs, active):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active


def atlas_unwrap(lows):
    for o in lows:
        lay = o.data.uv_layers.new(name="atlas")
        o.data.uv_layers.active = lay
    select(lows, lows[0])
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.0)
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(margin=0.004, rotate=True, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")


def uv_tris(me, layer="atlas"):
    me.calc_loop_triangles()
    uv = me.uv_layers[layer].data
    return [np.array([uv[l].uv[:] for l in t.loops]) for t in me.loop_triangles], me.loop_triangles


def raster(tris, res, inset=0.0):
    """Coverage count per texel (centres strictly inside)."""
    acc = np.zeros((res, res), np.uint16)
    for t in tris:
        p = t*res
        x0, y0 = np.floor(p.min(0)).astype(int); x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, res), min(y1, res)
        if x1 <= x0 or y1 <= y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        d = (p[1, 0]-p[0, 0])*(p[2, 1]-p[0, 1]) - (p[2, 0]-p[0, 0])*(p[1, 1]-p[0, 1])
        if abs(d) < 1e-9:
            continue
        b1 = ((xs-p[0, 0])*(p[2, 1]-p[0, 1]) - (p[2, 0]-p[0, 0])*(ys-p[0, 1]))/d
        b2 = ((p[1, 0]-p[0, 0])*(ys-p[0, 1]) - (xs-p[0, 0])*(p[1, 1]-p[0, 1]))/d
        inside = (b1 >= inset) & (b2 >= inset) & (1-b1-b2 >= inset)
        acc[y0:y1, x0:x1] += inside
    return acc


def dilate(img, mask, n=12):
    img, mask = img.copy(), mask.copy()
    for _ in range(n):
        for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
            m = np.roll(mask, sh, ax) & ~mask
            img[m] = np.roll(img, sh, ax)[m]
            mask |= m
    return img


def bake_all(parts, lows, highs, mats):
    sc = bpy.context.scene
    passes = ("base", "rough", "metal", "edge", "normal", "ao")
    atlas = {k: np.zeros((RES, RES, 3), np.float32) for k in passes}
    atlas["normal"][:] = (.5, .5, 1)
    cover = np.zeros((RES, RES), bool)
    owner = np.full((RES, RES), -1, np.int16)
    target = bpy.data.materials.new("baketarget"); target.use_nodes = True
    node = target.node_tree.nodes.new("ShaderNodeTexImage")
    target.node_tree.nodes.active = node
    for i, (part, lo, hi) in enumerate(zip(parts, lows, highs)):
        lo.data.materials.clear(); lo.data.materials.append(target)
        m = raster(uv_tris(lo.data)[0], RES) > 0
        owner[m] = i
        cover |= m
    mat_names = list(mats)
    for i, (part, lo, hi) in enumerate(zip(parts, lows, highs)):
        for o in lows:
            o.hide_render = o is not lo
        m, emits, out, bsdf = mats[part.mat]
        mine = owner == i
        for kind in passes:
            img = bpy.data.images.new("b", RES, RES, alpha=True, float_buffer=True)
            img.colorspace_settings.name = "Non-Color"
            node.image = img
            src = bsdf if kind in ("normal", "ao") else emits[kind]
            m.node_tree.links.new(src.outputs[0], out.inputs[0])
            select([hi, lo], lo)
            sc.cycles.samples = 24 if kind == "ao" else (8 if kind == "edge" else 1)
            bpy.ops.object.bake(type={"normal": "NORMAL", "ao": "AO"}.get(kind, "EMIT"),
                                use_selected_to_active=True, cage_extrusion=.0035,
                                max_ray_distance=.009, margin=0, use_clear=True)
            buf = np.empty(RES*RES*4, np.float32); img.pixels.foreach_get(buf)
            buf = buf.reshape(RES, RES, 4)
            hit = mine & (buf[..., 3] > .5)
            atlas[kind][hit] = buf[..., :3][hit]
            if kind == "normal":
                miss = float((mine & ~hit).sum())/max(mine.sum(), 1)
                part.miss = miss
            bpy.data.images.remove(img)
    for o in lows:
        o.hide_render = False
    return atlas, cover, owner


def srgb(x):
    return np.where(x <= .0031308, x*12.92, 1.055*np.power(np.clip(x, 0, 1), 1/2.4) - .055)


def save_png(path, a):
    Image.fromarray((np.clip(a[::-1], 0, 1)*255 + .5).astype(np.uint8)).save(path, optimize=True)


def compose(parts, atlas, cover, owner, outdir, name):
    base = atlas["base"].copy()
    ao = atlas["ao"][..., 0]
    edge = np.clip(atlas["edge"][..., 0], 0, 1)
    rough = atlas["rough"][..., 0].copy()
    metal = atlas["metal"][..., 0]
    disp = srgb(base)
    for i, p in enumerate(parts):
        fam = p.mat[:3]
        lift, dr = EDGE_TINT[fam]
        m = owner == i
        if fam == "MET" and m.any():     # ground/dressed steel: calmer mottling than raw forge scale
            k = .40 if p.name.startswith("blade") else .65
            mean = np.median(disp[m], axis=0)
            disp[m] = mean + (disp[m] - mean)*k
            rmean = np.median(rough[m])
            rough[m] = rmean + (rough[m] - rmean)*k
        disp[m] += (edge[m]*lift)[:, None]
        rough[m] += edge[m]*dr
    grime = np.clip((1 - ao)*1.3, 0, 1)
    dirt = np.array((.10, .08, .06))
    disp = disp*(1 - .45*grime[..., None]) + dirt*(.45*grime[..., None])
    rough = np.clip(rough + .18*grime, .08, 1)
    orm = np.stack([np.clip(ao, 0, 1), rough, metal], -1)
    nrm = atlas["normal"]
    out = {"BaseColor": dilate(disp, cover), "ORM": dilate(orm, cover), "Normal_GL": dilate(nrm, cover)}
    ndx = out["Normal_GL"].copy(); ndx[..., 1] = 1 - ndx[..., 1]
    out["Normal_DX"] = ndx
    emis = np.zeros_like(disp)
    for i, p in enumerate(parts):
        if p.mat.startswith("MAG"):
            m = owner == i
            if p.mat == "MAG02":
                k = np.clip((disp[..., 2] - disp[..., 0])*3, 0, 1)
            else:
                k = np.clip(disp[..., 2], 0, 1)**2
            emis[m] = (disp*k[..., None]*.6)[m]
    if emis.any():
        out["Emissive"] = dilate(emis, cover)
    for k, v in out.items():
        save_png(f"{outdir}/T_{name}_{k}.png", v)
    return list(out)


def game_material(name, outdir, maps):
    m = bpy.data.materials.new("MI_" + name)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    bsdf = nt.nodes["Principled BSDF"]

    def t(kind, nc):
        n = N("ShaderNodeTexImage"); n.image = image(f"{outdir}/T_{name}_{kind}.png", nc)
        return n
    L(t("BaseColor", False).outputs[0], bsdf.inputs["Base Color"])
    orm = t("ORM", True)
    sep = N("ShaderNodeSeparateColor"); L(orm.outputs[0], sep.inputs[0])
    L(sep.outputs[1], bsdf.inputs["Roughness"]); L(sep.outputs[2], bsdf.inputs["Metallic"])
    nm = N("ShaderNodeNormalMap"); nm.uv_map = "atlas"
    L(t("Normal_GL", True).outputs[0], nm.inputs["Color"]); L(nm.outputs[0], bsdf.inputs["Normal"])
    g = bpy.data.node_groups.get("glTF Material Output")
    if not g:
        g = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        g.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    gn = N("ShaderNodeGroup"); gn.node_tree = g
    L(sep.outputs[0], gn.inputs["Occlusion"])
    if "Emissive" in maps:
        L(t("Emissive", False).outputs[0], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 1.5
    return m


def tri_count(o):
    o.data.calc_loop_triangles()
    return len(o.data.loop_triangles)


def topology(o):
    bm = bmesh.new(); bm.from_mesh(o.data)
    r = {"non_manifold_edges": sum(not e.is_manifold for e in bm.edges),
         "zero_area_faces": sum(f.calc_area() < 1e-10 for f in bm.faces),
         "loose_vertices": sum(not v.link_faces for v in bm.verts)}
    bm.free()
    return r


def mass_properties(parts, lows):
    """Signed-volume mass and centre of mass per closed part (estimate)."""
    total, moment = 0.0, Vector()
    for p, o in zip(parts, lows):
        o.data.calc_loop_triangles()
        vs = o.data.vertices
        vol, mom = 0.0, Vector()
        for t in o.data.loop_triangles:
            a, b, c = (vs[i].co for i in t.vertices)
            v = a.dot(b.cross(c))/6
            vol += v; mom += (a+b+c)/4*v
        if abs(vol) < 1e-10:
            continue
        mass = abs(vol)*p.fill*DENSITY[{"WPN03": "WOD"}.get(p.mat, p.mat[:3])]
        total += mass; moment += mom/vol*mass
    return total, moment/max(total, 1e-9)


def empty(name, loc, parent):
    e = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(e)
    e.location = loc; e.parent = parent; e.empty_display_size = .03
    return e


def decimated(o, ratio, name):
    d = o.copy(); d.data = o.data.copy(); d.name = name
    bpy.context.scene.collection.objects.link(d)
    mod = d.modifiers.new("d", "DECIMATE"); mod.ratio = ratio
    select([d], d)
    bpy.ops.object.modifier_apply(modifier="d")
    return d


def convex_ucx(o, name):
    bm = bmesh.new(); bm.from_mesh(o.data)
    res = bmesh.ops.convex_hull(bm, input=bm.verts)
    junk = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=junk, context="VERTS")
    keep = set(g for g in res["geom"] if isinstance(g, bmesh.types.BMFace))
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f not in keep], context="FACES")
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    h = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(h)
    if tri_count(h) > 64:
        d = decimated(h, 64/tri_count(h), name + "_d")
        bpy.data.objects.remove(h); d.name = name; h = d
    return h


def export_glb(objs, path, **kw):
    select(objs, objs[0])
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True,
                              export_yup=True, **kw)


def build(aid, key, fn, cls, th_name, budget):
    global RES
    RES = 2048 if key in RES_2K else 1024
    t0 = time.time()
    reset()
    name = f"{aid}_{key}"
    base = f"{ROOT}/{'Armor' if 'SHD' in aid else 'Weapons'}/{name}"
    texdir = base + "/Textures"
    for d in (texdir, f"{ROOT}/Exports/FBX", f"{ROOT}/Exports/GLB", f"{ROOT}/Previews"):
        os.makedirs(d, exist_ok=True)
    parts = fn()
    mats = {}
    for p in parts:
        mats.setdefault(p.mat, source_material(p.mat))
    lows, highs = [], []
    for p in parts:
        lo, hi = p.build(False), p.build(True)
        hi.data.materials.append(mats[p.mat][0])
        lows.append(lo); highs.append(hi)
    part_topo = [topology(o) for o in lows]
    atlas_unwrap(lows)
    atlas, cover, owner = bake_all(parts, lows, highs, mats)
    maps = compose(parts, atlas, cover, owner, texdir, name)

    mass, com = mass_properties(parts, lows)
    hi_tris = sum(tri_count(o) for o in highs)
    all_tris = [t for o in lows for t in uv_tris(o.data)[0]]
    cnt = raster(all_tris, RES, inset=0.02)
    overlap = float((cnt > 1).sum())/max((cnt > 0).sum(), 1)
    # texel density spread (px per cm) over triangles, area weighted
    dens, wts = [], []
    for o in lows:
        tris, lt = uv_tris(o.data)
        for t, l in zip(tris, lt):
            a3 = l.area
            e1, e2 = t[1]-t[0], t[2]-t[0]
            a2 = abs(e1[0]*e2[1] - e1[1]*e2[0])/2
            if a3 > 1e-8:
                dens.append(math.sqrt(a2*RES*RES/a3)/100); wts.append(a3)
    dens, wts = np.array(dens), np.array(wts)
    order = np.argsort(dens); cw = np.cumsum(wts[order])/wts.sum()
    pct = lambda q: float(dens[order][np.searchsorted(cw, q)])

    for o in lows:
        o.data.uv_layers.remove(o.data.uv_layers["tex"])
    select(lows, lows[0])
    bpy.ops.object.join()
    sm = lows[0]; sm.name = "SM_" + name; sm.data.name = sm.name
    gm = game_material(name, texdir, maps)
    sm.data.materials.clear(); sm.data.materials.append(gm)
    for f in sm.data.polygons:
        f.material_index = 0
    lod1 = decimated(sm, .5, sm.name + "_LOD1")
    lod2 = decimated(sm, .2, sm.name + "_LOD2")
    ucx = convex_ucx(sm, f"UCX_{sm.name}_00")

    pts = [v.co for v in sm.data.vertices]
    lo_b = [min(p[i] for p in pts) for i in range(3)]
    hi_b = [max(p[i] for p in pts) for i in range(3)]
    socks = {"Grip": (0, 0, 0), "Balance": tuple(com)}
    if "Bow" in key:
        socks.update({"ArrowRest": (-.012, 0, .075), "StringNock": (sm and max(p.x for p in pts), 0, .06),
                      "FX_TipTop": (0, 0, hi_b[2]), "FX_TipBottom": (0, 0, lo_b[2])})
    elif "Shield" in key:
        socks.update({"Forearm": (-.09, .0, .17), "FX_Impact": (0, .14, .03)})
    elif key == "Knuckle":
        socks.update({"FX_Impact": (0, 0, hi_b[2])})
    else:
        socks.update({"FX_Base": (0, 0, lo_b[2]*.0 + .08), "FX_Tip": (0, 0, hi_b[2])})
    empties = [empty("SOCKET_" + k, v, sm) for k, v in socks.items()]

    tris = [tri_count(sm), tri_count(lod1), tri_count(lod2)]
    # GLB previews (LOD0 + LODs), FBX for Unreal
    export_glb([sm] + empties, f"{ROOT}/Exports/GLB/{name}.glb")
    export_glb([lod1], f"{ROOT}/Exports/GLB/{name}_LOD1.glb", export_materials="NONE")
    export_glb([lod2], f"{ROOT}/Exports/GLB/{name}_LOD2.glb", export_materials="NONE")
    select([sm, lod1, lod2, ucx] + empties, sm)
    bpy.ops.export_scene.fbx(filepath=f"{ROOT}/Exports/FBX/{name}.fbx", use_selection=True,
                             object_types={"MESH", "EMPTY"}, apply_unit_scale=True,
                             apply_scale_options="FBX_SCALE_NONE", axis_forward="-Y", axis_up="Z",
                             mesh_smooth_type="FACE", use_tspace=True, path_mode="STRIP")
    for h in highs:
        h.hide_viewport = h.hide_render = True
    for o in (lod1, lod2, ucx):
        o.hide_viewport = o.hide_render = True
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_as_mainfile(filepath=f"{base}/{name}.blend", compress=True)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_mainfile(compress=True)

    # QA on what was actually written
    reset()
    bpy.ops.import_scene.gltf(filepath=f"{ROOT}/Exports/GLB/{name}.glb")
    re_tris = sum(tri_count(o) for o in bpy.data.objects if o.type == "MESH")
    topo = {k: sum(t[k] for t in part_topo) for k in part_topo[0]}
    checks = {
        "closed_parts_non_manifold_edges": topo["non_manifold_edges"],
        "zero_area_faces": topo["zero_area_faces"],
        "loose_vertices": topo["loose_vertices"],
        "uv_overlap_ratio": round(overlap, 5),
        "uv_coverage": round(float(cover.mean()), 3),
        "texel_density_px_per_cm_p10_p50_p90": [round(pct(.1), 1), round(pct(.5), 1), round(pct(.9), 1)],
        "max_bake_miss_ratio": round(max(p.miss for p in parts), 4),
        "tri_budget": budget, "within_budget": tris[0] <= budget,
        "glb_reimport_triangles_match": re_tris == tris[0],
    }
    fails = [k for k, bad in (("non_manifold", topo["non_manifold_edges"] > 0),
             ("zero_area", topo["zero_area_faces"] > 0), ("uv_overlap", overlap > .002),
             ("bake_miss", checks["max_bake_miss_ratio"] > .03), ("budget", tris[0] > budget),
             ("reimport", re_tris != tris[0])) if bad]
    man = {
        "id": aid, "name": name, "name_th": th_name, "class_th": cls, "rarity": "Common",
        "category": "Shields" if "SHD" in aid else "Weapons",
        "dimensions_m": [round(hi_b[i]-lo_b[i], 3) for i in range(3)],
        "estimated_mass_kg": round(mass, 3),
        "mass_note": "solid volume x material density; blades/shield are solid in the mesh",
        "balance_point_m": [round(x, 3) for x in com],
        "triangles": {"high": hi_tris, "LOD0": tris[0], "LOD1": tris[1], "LOD2": tris[2]},
        "collision": ucx.name if False else f"UCX_SM_{name}_00 (convex)",
        "sockets_m": {k: [round(float(x), 4) for x in v] for k, v in socks.items()},
        "library_materials": sorted(mats), "texture_res": RES, "maps": maps,
        "parts": [p.name for p in parts],
        "checks": checks, "auto_qa": "pass" if not fails else "fail: " + ", ".join(fails),
        "status": {"Blockout": True, "High Poly": True, "Retopology": "procedural low poly, not hand retopology",
                   "UV Complete": True, "Textured": True, "Rigged": False, "Exported": True,
                   "Preview Tested": False, "Unreal Imported": False, "Gameplay Tested": False,
                   "Approved": False},
        "seconds": round(time.time() - t0),
    }
    os.makedirs(ROOT + "/Manifests", exist_ok=True)
    json.dump(man, open(f"{ROOT}/Manifests/{name}.json", "w"), ensure_ascii=False, indent=1)
    print(f"DONE {name} tris={tris} hi={hi_tris} {man['auto_qa']} {man['seconds']}s "
          f"miss={checks['max_bake_miss_ratio']} ovl={checks['uv_overlap_ratio']} "
          f"nm={topo['non_manifold_edges']} td={checks['texel_density_px_per_cm_p10_p50_p90']} "
          f"mass={man['estimated_mass_kg']}", flush=True)


if __name__ == "__main__":
    want = sys.argv[1:]
    for a in weapons.ASSETS:
        if want and a[0] not in want:
            continue
        build(*a)
