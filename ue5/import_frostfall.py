# UNTESTED: written without access to Unreal Engine. Run in the UE5 editor (Python plugin enabled).
# Set SRC to this package's root folder first.
import json, os
import unreal

SRC = r"C:/frostfall-materials"
DEST = "/Game/Frostfall/Materials"
TC = unreal.TextureCompressionSettings
KIND = {  # map: (compression, sRGB)
    "BaseColor": (TC.TC_DEFAULT, True), "Normal": (TC.TC_NORMALMAP, False), "ORM": (TC.TC_MASKS, False),
    "Height": (TC.TC_GRAYSCALE, False), "Mask": (TC.TC_MASKS, False), "Emissive": (TC.TC_DEFAULT, True),
    "Subsurface": (TC.TC_GRAYSCALE, False), "Opacity": (TC.TC_GRAYSCALE, False)}


def run():
    with open(os.path.join(SRC, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    for item in manifest["items"]:
        for name, info in item["maps"].items():
            task = unreal.AssetImportTask()
            task.filename = os.path.join(SRC, info["file"])
            task.destination_path = f"{DEST}/{item['id']}"
            task.automated = task.replace_existing = task.save = True
            tools.import_asset_tasks([task])
            for path in task.imported_object_paths:
                tex = unreal.load_asset(path)
                compression, srgb = KIND[name]
                tex.set_editor_property("compression_settings", compression)
                tex.set_editor_property("srgb", srgb)
                unreal.EditorAssetLibrary.save_loaded_asset(tex)


run()
