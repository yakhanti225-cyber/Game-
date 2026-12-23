"""Frostfall Batch 06 (environmental interaction, part 2): import the animations onto the Batch 01 skeleton.

Run in the Unreal Editor: Tools > Execute Python Script... > this file (keep it inside the unzipped folder).
Existing assets are never overwritten: anything already at the target path is skipped and reported.
Writes <Project>/Saved/Frostfall/Import_Batch06.json with what was imported, skipped and failed.
"""
import json
import os

import unreal

DEST = "/Game/Frostfall/Animation/Batch06"
RIG = "/Game/Frostfall/Animation/Batch01"  # shared skeleton: reused if Batch 01 is already in the project, created there if not
FOLDER = ""  # fill in the unzipped folder only if the script cannot find its own location
MESH = "SK_Frostfall_Bones"
CVAR = "Interchange.FeatureFlags.Import.FBX"

BASE = FOLDER or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_saved_dir()), "Frostfall")
LIB = unreal.AnimationLibrary
ASSETS = unreal.EditorAssetLibrary


def run(filename, name, folder, options):
    task = unreal.AssetImportTask()
    task.set_editor_property("filename", filename)
    task.set_editor_property("destination_path", folder)
    task.set_editor_property("destination_name", name)
    task.set_editor_property("automated", True)
    task.set_editor_property("replace_existing", False)
    task.set_editor_property("save", False)
    task.set_editor_property("options", options)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])


def base_options(kind):
    ui = unreal.FbxImportUI()
    ui.set_editor_property("automated_import_should_detect_type", False)
    ui.set_editor_property("mesh_type_to_import", kind)
    ui.set_editor_property("import_materials", False)
    ui.set_editor_property("import_textures", False)
    ui.set_editor_property("create_physics_asset", False)
    return ui


def import_mesh():
    path = "%s/%s" % (RIG, MESH)
    if ASSETS.does_asset_exist(path):
        mesh = ASSETS.load_asset(path)
        if not isinstance(mesh, unreal.SkeletalMesh):
            raise RuntimeError("%s exists but is not a skeletal mesh; nothing was changed" % path)
        return mesh, "skipped"
    ui = base_options(unreal.FBXImportType.FBXIT_SKELETAL_MESH)
    ui.set_editor_property("import_mesh", True)
    ui.set_editor_property("import_as_skeletal", True)
    ui.set_editor_property("import_animations", False)
    ui.set_editor_property("skeleton", None)
    run(os.path.join(BASE, "FBX", MESH + ".fbx"), MESH, RIG, ui)
    mesh = ASSETS.load_asset(path)
    if not isinstance(mesh, unreal.SkeletalMesh):
        raise RuntimeError("The rig did not import; see the Message Log")
    return mesh, "imported"


def annotate(seq, clip):
    x, y, z = clip["root_motion_cm"]
    LIB.set_root_motion_enabled(seq, abs(x) > 0.5 or abs(y) > 0.5 or abs(z) > 0.5 or abs(clip["root_yaw_deg"]) > 0.5)
    track = "Feet"
    LIB.add_animation_notify_track(seq, track, unreal.LinearColor(0.4, 0.8, 1.0, 1.0))
    for marker, key in (("L", "foot_plants_l_s"), ("R", "foot_plants_r_s")):
        for t in clip[key]:
            LIB.add_animation_sync_marker(seq, marker, t, track)
    end = clip["seconds"]
    windows = []
    if clip["hit_window_s"]:
        windows.append(("HitWindow", clip["hit_window_s"][0], clip["hit_window_s"][1]))
    if clip["combo_window_s"]:
        windows.append(("ComboWindow", clip["combo_window_s"], end))
    for name, start, stop in windows:
        LIB.add_curve(seq, name, unreal.RawCurveTrackTypes.RCT_FLOAT, False)
        for t, value in ((0.0, 0.0), (max(start - 0.001, 0.0), 0.0), (start, 1.0), (stop, 1.0), (min(stop + 0.001, end), 0.0)):
            LIB.add_float_curve_key(seq, name, t, value)


def main():
    with open(os.path.join(BASE, "Animation_Manifest.json"), encoding="utf-8") as f:
        clips = json.load(f)["clips"]
    os.makedirs(OUT, exist_ok=True)
    result = dict(imported=[], skipped_existing=[], failed=[], length_mismatch=[], notes=[])
    before = unreal.SystemLibrary.get_console_variable_int_value(CVAR)
    unreal.SystemLibrary.execute_console_command(None, CVAR + " 0")  # these options belong to the classic FBX importer
    try:
        mesh, state = import_mesh()
        result["rig"] = state
        skeleton = mesh.get_editor_property("skeleton")
        with unreal.ScopedSlowTask(len(clips), "Importing Frostfall Batch 06") as task:
            task.make_dialog(True)
            for clip in clips:
                if task.should_cancel():
                    result["notes"].append("Cancelled before the end")
                    break
                task.enter_progress_frame(1, clip["name"])
                folder = "%s/%s" % (DEST, clip["theme"].capitalize())
                path = "%s/%s" % (folder, clip["name"])
                if ASSETS.does_asset_exist(path):
                    result["skipped_existing"].append(path)
                    continue
                try:
                    ui = base_options(unreal.FBXImportType.FBXIT_ANIMATION)
                    ui.set_editor_property("import_mesh", False)
                    ui.set_editor_property("import_as_skeletal", True)
                    ui.set_editor_property("import_animations", True)
                    ui.set_editor_property("skeleton", skeleton)
                    data = ui.get_editor_property("anim_sequence_import_data")
                    data.set_editor_property("animation_length", unreal.FBXAnimationLengthImportType.FBXALIT_EXPORTED_TIME)
                    data.set_editor_property("import_bone_tracks", True)
                    data.set_editor_property("remove_redundant_keys", False)
                    data.set_editor_property("use_default_sample_rate", False)
                    data.set_editor_property("custom_sample_rate", 60)
                    run(os.path.join(BASE, *clip["file"].split("/")), clip["name"], folder, ui)
                    seq = ASSETS.load_asset(path)
                    if not isinstance(seq, unreal.AnimSequence):
                        raise RuntimeError("no AnimSequence was created")
                    result["imported"].append(path)
                    length = float(LIB.get_sequence_length(seq))
                    if abs(length - clip["seconds"]) > 0.02:
                        result["length_mismatch"].append(dict(path=path, expected=clip["seconds"], got=round(length, 3)))
                    try:
                        annotate(seq, clip)
                    except Exception as error:
                        result["notes"].append("%s: imported, but root motion/markers were not all set (%s)" % (clip["name"], error))
                except Exception as error:
                    result["failed"].append(dict(clip=clip["name"], error=str(error)))
        ASSETS.save_directory(DEST, only_if_is_dirty=True, recursive=True)
        if state == "imported":
            ASSETS.save_loaded_asset(mesh)
            ASSETS.save_loaded_asset(skeleton)
    finally:
        unreal.SystemLibrary.execute_console_command(None, "%s %d" % (CVAR, before))
        with open(os.path.join(OUT, "Import_Batch06.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1, ensure_ascii=False)
    unreal.log("Frostfall Batch 06: imported %d, skipped %d, failed %d, wrong length %d" % (
        len(result["imported"]), len(result["skipped_existing"]), len(result["failed"]), len(result["length_mismatch"])))


main()
