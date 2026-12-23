"""Viewer data + registry/progress/queue files, all derived from Manifests/.
Run after build.py and render.py."""
import glob, json, os
import bpy
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mans = sorted((json.load(open(f)) for f in glob.glob(ROOT + "/Manifests/*.json")), key=lambda m: m["id"])


def dump(name, obj):
    json.dump(obj, open(f"{ROOT}/{name}", "w"), ensure_ascii=False, indent=1)


view = []
for m in mans:
    name, key = m["name"], m["name"]
    folder = "Armor" if "SHD" in m["id"] else "Weapons"
    out = f"{ROOT}/Viewer/a/{key}"
    os.makedirs(out, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=f"{ROOT}/{folder}/{name}/{name}.blend")
    for i, suffix in enumerate(("", "_LOD1", "_LOD2")):
        o = bpy.data.objects[f"SM_{name}{suffix}"]
        o.hide_viewport = o.hide_render = False
        o.hide_set(False)
        bpy.ops.object.select_all(action="DESELECT"); o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.export_scene.gltf(filepath=f"{out}/lod{i}.glb", export_format="GLB", use_selection=True,
                                  export_materials="NONE", export_yup=True)
    # FBX for Unreal: LOD0 + UCX + SOCKET_ in one file, LOD1/LOD2 as separate files
    def fbx(objs, path):
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.hide_viewport = o.hide_render = False
            o.hide_set(False)
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.export_scene.fbx(filepath=path, use_selection=True, object_types={"MESH", "EMPTY"},
                                 apply_unit_scale=True, axis_forward="-Y", axis_up="Z",
                                 mesh_smooth_type="FACE", use_tspace=True, path_mode="STRIP")
    sm = bpy.data.objects[f"SM_{name}"]
    fbx([sm, bpy.data.objects[f"UCX_SM_{name}_00"]] + [c for c in sm.children if c.name.startswith("SOCKET_")],
        f"{ROOT}/Exports/FBX/{name}.fbx")
    for i in (1, 2):
        fbx([bpy.data.objects[f"SM_{name}_LOD{i}"]], f"{ROOT}/Exports/FBX/{name}_LOD{i}.fbx")
    for short, kind in(("b", "BaseColor"), ("n", "Normal_GL"), ("o", "ORM"), ("e", "Emissive")):
        p = f"{ROOT}/{folder}/{name}/Textures/T_{name}_{kind}.png"
        if os.path.exists(p):
            Image.open(p).convert("RGB").resize((1024, 1024), Image.LANCZOS).save(f"{out}/{short}.jpg", quality=90)
    Image.open(f"{ROOT}/Previews/{name}/high_clay.jpg").convert("RGB").save(f"{out}/high.jpg", quality=85)
    view.append(dict(m, key=key, emissive="Emissive" in m["maps"]))
json.dump(view, open(ROOT + "/Viewer/assets.json", "w"), ensure_ascii=False)

passed = [m for m in mans if m["auto_qa"] == "pass"]
dump("ASSET_REGISTRY.json", {"project": "Frostfall", "duplicate_check": "No 3D models existed in yakhanti225-cyber/Game- before this batch (only Material Library Batch 01).",
     "assets": [{k: m[k] for k in ("id", "name", "name_th", "class_th", "category", "rarity", "auto_qa", "status")} for m in mans]})
dump("QUALITY_REPORT.json", {"auto_pass": len(passed), "total": len(mans), "art_director_approved": 0,
     "not_tested": ["Unreal import", "socket orientation on a character hand", "clipping with body/armour", "animation"],
     "assets": {m["id"]: dict(m["checks"], result=m["auto_qa"]) for m in mans}})
targets = {"Characters & NPC": 120, "Armor & Clothing": 240, "Weapons & Shields": 240, "Monsters & Bosses": 100,
           "Architecture": 150, "Nature & Environment": 200, "Furniture & Props": 200, "Items & Equipment": 150,
           "Mounts & Vehicles": 40, "Magical Objects": 60}
dump("PROGRESS.json", {"updated": "2026-12-23", "checkpoint": "Batch 01 built and auto-checked",
     "target_total": 1500, "built_auto_qa_pass": len(passed), "approved": 0,
     "by_category": {k: {"target": v, "built": len(passed) if k == "Weapons & Shields" else 0} for k, v in targets.items()},
     "materials_library": {"have": 120, "goal": 375, "photo_cc0_pending_choice": 18}, "animations_reported": {"have": 27, "goal": 420, "note": "reported by owner; files not seen"}})
classes = [m["class_th"] for m in mans]
dump("PRODUCTION_QUEUE.json", [
    {"batch": "02", "state": "Planned", "title": "Sheaths, quiver, spellbook, cooking kit for the 12 class weapons", "why": "completes class loadouts with the same hard-surface pipeline"},
    {"batch": "03", "state": "Planned", "title": "World props: barrel, crate, table, stool, lantern, anvil", "why": "no character dependency"},
    {"batch": "04", "state": "Planned", "title": "Modular architecture kit: timber-frame wall, door, stair, floor, roof", "why": "no character dependency"},
    {"batch": "05", "state": "Planned", "title": "Uncommon tier weapons (new construction, not recolours)", "why": "after Art Director feedback on batch 01"},
    {"batch": "C1", "state": "Blocked", "title": "Male and female base bodies, head, rig", "why": "see BLOCKED_TASKS.json"}])
dump("BLOCKED_TASKS.json", [
    {"task": "Base bodies, faces, hair, morph targets (Phase 01)", "reason": "Organic anatomy at the requested bar needs hand sculpting or a licensed base mesh; scripted lofts would give the segmented look the brief forbids.", "unblock": "Owner supplies a base mesh, or approves using a CC0 base mesh (e.g. Blender Studio Human Base Meshes / MakeHuman) and adds it to the repository."},
    {"task": "Class armour sets (Phase 02 clothing)", "reason": "Must be fitted and weight-painted to the base bodies.", "unblock": "Phase 01."},
    {"task": "Unreal import and gameplay test", "reason": "No Unreal Engine in this environment.", "unblock": "Import Exports/FBX on a machine with Unreal."},
    {"task": "Hand socket orientation and retargeting", "reason": "Project skeleton not available.", "unblock": "Owner provides the skeleton."}])
print("data ok", len(view))
