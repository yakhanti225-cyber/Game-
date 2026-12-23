"""Review renders from the saved .blend (game mesh), plus a high-poly clay view.
Run: python render.py [ASSET_ID ...]"""
import glob, math, os, sys
import bpy
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def light(name, loc, energy, size, color, target):
    d = bpy.data.lights.new(name, "AREA"); d.energy = energy; d.size = size; d.color = color
    o = bpy.data.objects.new(name, d); bpy.context.scene.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (target - Vector(loc)).to_track_quat("-Z", "Y").to_euler()


def render(path, objs, az, el, focus=None, span=None, w=560, h=900, samples=40):
    sc = bpy.context.scene
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for p in pts) for i in range(3)])
    c = (lo + hi)/2 if focus is None else Vector(focus)
    a, e = math.radians(az), math.radians(el)
    d = Vector((math.sin(a)*math.cos(e), math.cos(a)*math.cos(e), math.sin(e)))
    right = d.orthogonal() if abs(d.z) > .99 else Vector((0, 0, 1)).cross(d).normalized()
    up = d.cross(right).normalized()
    ex = max(abs((p - c).dot(right)) for p in pts)*2
    ez = max(abs((p - c).dot(up)) for p in pts)*2
    scale = span or max(ex*max(1, h/w), ez*max(1, w/h))*1.08
    cam = sc.camera
    cam.data.type = "ORTHO"; cam.data.ortho_scale = scale
    cam.location = c + d*5
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.cycles.samples = samples
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


def setup():
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.use_denoising = True
    sc.view_settings.view_transform = "AgX"
    w = sc.world or bpy.data.worlds.new("w"); sc.world = w
    w.use_nodes = True
    nt = w.node_tree; nt.nodes.clear()
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], ramp.inputs[0])
    ramp.color_ramp.elements[0].color = (.045, .040, .036, 1)
    ramp.color_ramp.elements[1].color = (.55, .60, .68, 1)
    env = nt.nodes.new("ShaderNodeBackground"); nt.links.new(ramp.outputs[0], env.inputs[0])
    flat = nt.nodes.new("ShaderNodeBackground"); flat.inputs[0].default_value = (.022, .025, .030, 1)
    lp = nt.nodes.new("ShaderNodeLightPath"); mix = nt.nodes.new("ShaderNodeMixShader")
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(env.outputs[0], mix.inputs[1]); nt.links.new(flat.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    t = Vector((0, 0, 0))
    light("key", (1.6, 2.0, 1.6), 75, 1.0, (1, .93, .84), t)
    light("rim", (-2.0, -1.2, 1.0), 90, .8, (.70, .82, 1), t)
    light("fill", (-1.6, 1.8, -.4), 22, 2.0, (.9, .92, 1), t)
    light("back", (1.2, -2.0, .2), 45, 1.2, (1, .95, .9), t)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam); sc.camera = cam


def one(blend):
    name = os.path.splitext(os.path.basename(blend))[0]
    bpy.ops.wm.open_mainfile(filepath=blend)
    setup()
    sm = bpy.data.objects["SM_" + name]
    highs = [o for o in bpy.data.objects if o.type == "MESH" and o.name.endswith("_hi")]
    out = f"{ROOT}/Previews/{name}"
    os.makedirs(out, exist_ok=True)
    az0 = 0
    for label, az, el in (("front", az0, 0), ("angle", 38, 14), ("side", 90, 0), ("back", 180, 0)):
        render(f"{out}/{label}.png", [sm], az, el)
    focus = (0, 0, .02)
    span = {"HeaterShield": .34, "Cleaver": .24, "Knuckle": .17}.get(name.split("_")[-1], .32)
    render(f"{out}/closeup.png", [sm], 24, 10, focus=focus, span=span, w=720, h=720, samples=64)
    # high poly clay
    clay = bpy.data.materials.new("clay"); clay.use_nodes = True
    b = clay.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (.35, .33, .31, 1); b.inputs["Roughness"].default_value = .55
    sm.hide_render = True
    for o in highs:
        o.hide_render = False; o.hide_viewport = False
        o.data.materials.clear(); o.data.materials.append(clay)
    render(f"{out}/high_clay.png", highs, 24, 10, focus=focus, span=span, w=720, h=720, samples=32)
    from PIL import Image
    for f in glob.glob(out + "/*.png"):      # keep the repository small
        Image.open(f).convert("RGB").save(f[:-4] + ".jpg", quality=90); os.remove(f)
    print("RENDERED", name, flush=True)


if __name__ == "__main__":
    want = sys.argv[1:]
    for f in sorted(glob.glob(f"{ROOT}/Weapons/*/*.blend") + glob.glob(f"{ROOT}/Armor/*/*.blend")):
        if not want or any(w in f for w in want):
            one(f)
