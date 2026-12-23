"""Frostfall: list every animation, skeleton and character Blueprint already in the project. READ ONLY.

Run in the Unreal Editor: Tools > Execute Python Script... > this file.
Writes <Project>/Saved/Frostfall/Inventory.json and Inventory.csv. No asset is changed.
Clips whose sampled motion is identical are grouped, so renamed copies are not counted twice.
"""
import csv
import hashlib
import json
import os

import unreal

ROOT = "/Game"
OUT = os.path.join(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_saved_dir()), "Frostfall")
LIB = unreal.AnimationLibrary
REG = unreal.AssetRegistryHelpers.get_asset_registry()


def find(name, module="/Script/Engine"):
    found = REG.get_assets_by_class(unreal.TopLevelAssetPath(module, name), False)
    return sorted((a for a in found if str(a.package_name).startswith(ROOT + "/")), key=lambda a: str(a.package_name))


def fingerprint(seq, length):
    """Hash of the local pose of every bone track at five moments, plus the length."""
    names = sorted(str(n) for n in LIB.get_animation_track_names(seq))
    digest = hashlib.sha1(("%.2f|%s" % (length, ",".join(names))).encode())
    for k in range(5):
        for name in names:
            pose = LIB.get_bone_pose_for_time(seq, name, length * k / 4.0, False)
            q, t = pose.rotation, pose.translation
            sign = -1.0 if q.w < 0 else 1.0
            values = (q.x * sign, q.y * sign, q.z * sign, q.w * sign, t.x, t.y, t.z)
            digest.update((";".join("%.2f" % (v + 0.0) for v in values)).encode())
    return digest.hexdigest()[:16]


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, groups, failed = [], {}, []
    assets = find("AnimSequence")
    with unreal.ScopedSlowTask(max(len(assets), 1), "Reading animations") as task:
        task.make_dialog(True)
        for data in assets:
            if task.should_cancel():
                unreal.log_warning("Cancelled: the report covers only part of the project")
                break
            task.enter_progress_frame(1, str(data.asset_name))
            path = str(data.package_name)
            try:
                seq = data.get_asset()
                length = float(LIB.get_sequence_length(seq))
                skeleton = seq.get_editor_property("skeleton")
                key = fingerprint(seq, length)
                rows.append(dict(name=str(data.asset_name), path=path, frames=int(LIB.get_num_frames(seq)),
                                 seconds=round(length, 3), skeleton=skeleton.get_path_name() if skeleton else None,
                                 root_motion=bool(LIB.is_root_motion_enabled(seq)), motion_id=key))
                groups.setdefault(key, []).append(path)
            except Exception as error:  # keep going: one broken asset must not hide the rest
                failed.append(dict(path=path, error=str(error)))
    names = lambda items: [str(a.package_name) for a in items]
    characters = [str(a.package_name) for a in find("Blueprint")
                  if "Character" in str(a.get_tag_value("NativeParentClass") or "") + str(a.get_tag_value("ParentClass") or "")]
    report = dict(
        counts=dict(anim_sequences_found=len(assets), read=len(rows), distinct_motions=len(groups),
                    identical_copies=len(rows) - len(groups), could_not_read=len(failed)),
        montages=names(find("AnimMontage")), blend_spaces=names(find("BlendSpace")),
        anim_blueprints=names(find("AnimBlueprint")), skeletons=names(find("Skeleton")),
        skeletal_meshes=names(find("SkeletalMesh")), character_blueprints=characters,
        ik_rigs=names(find("IKRigDefinition", "/Script/IKRig")), retargeters=names(find("IKRetargeter", "/Script/IKRig")),
        identical_groups=[g for g in groups.values() if len(g) > 1], failed=failed, animations=rows)
    with open(os.path.join(OUT, "Inventory.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    if rows:
        with open(os.path.join(OUT, "Inventory.csv"), "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    unreal.log("Frostfall inventory: %s" % json.dumps(report["counts"]))
    unreal.log("Saved to %s" % OUT)


main()
