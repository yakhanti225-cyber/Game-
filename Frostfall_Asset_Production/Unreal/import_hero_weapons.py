# UNTESTED: written without access to Unreal Engine 5. Expect to adjust for your version.
# 1) Enable "Python Editor Script Plugin"  2) set SRC below  3) Tools > Execute Python Script.
import os
import unreal

SRC = r"C:/game-/Frostfall_Asset_Production/Unreal"   # folder that holds FBX/ and Textures/
DEST = "/Game/Frostfall/HeroWeapons"
NAMES = ["FF_Hero_Katana", "FF_Hero_Katana_Saya", "FF_Hero_ArmingSword", "FF_Hero_ArmingSword_Scabbard"]

tools = unreal.AssetToolsHelpers.get_asset_tools()
mel = unreal.MaterialEditingLibrary
lib = unreal.EditorAssetLibrary
TC = unreal.TextureCompressionSettings


def import_file(path, dest, options=None):
    t = unreal.AssetImportTask()
    t.filename, t.destination_path = path, dest
    t.automated = t.replace_existing = t.save = True
    if options:
        t.options = options
    tools.import_asset_tasks([t])
    return [unreal.load_asset(p) for p in t.imported_object_paths]


def texture(name, kind, compression, srgb):
    path = f"{SRC}/Textures/{name}/T_{name}_{kind}.png"
    if not os.path.exists(path):
        return None
    tex = import_file(path, f"{DEST}/{name}")[0]
    tex.set_editor_property("compression_settings", compression)
    tex.set_editor_property("srgb", srgb)
    lib.save_loaded_asset(tex)
    return tex


def material(name):
    base = texture(name, "BaseColor", TC.TC_DEFAULT, True)
    normal = texture(name, "Normal_DX", TC.TC_NORMALMAP, False)
    orm = texture(name, "ORM", TC.TC_MASKS, False)
    opacity = texture(name, "Opacity", TC.TC_MASKS, False)
    m = tools.create_asset(f"M_{name}", f"{DEST}/{name}", unreal.Material, unreal.MaterialFactoryNew())

    def sample(tex, sampler, y):
        n = mel.create_material_expression(m, unreal.MaterialExpressionTextureSample, -500, y)
        n.texture, n.sampler_type = tex, sampler
        return n
    S = unreal.MaterialSamplerType
    mel.connect_material_property(sample(base, S.SAMPLERTYPE_COLOR, -300), "RGB", unreal.MaterialProperty.MP_BASE_COLOR)
    mel.connect_material_property(sample(normal, S.SAMPLERTYPE_NORMAL, 0), "RGB", unreal.MaterialProperty.MP_NORMAL)
    o = sample(orm, S.SAMPLERTYPE_MASKS, 300)
    for pin, prop in (("R", unreal.MaterialProperty.MP_AMBIENT_OCCLUSION),
                      ("G", unreal.MaterialProperty.MP_ROUGHNESS), ("B", unreal.MaterialProperty.MP_METALLIC)):
        mel.connect_material_property(o, pin, prop)
    if opacity:
        m.set_editor_property("blend_mode", unreal.BlendMode.BLEND_MASKED)
        mel.connect_material_property(sample(opacity, S.SAMPLERTYPE_MASKS, 600), "R", unreal.MaterialProperty.MP_OPACITY_MASK)
    mel.recompile_material(m)
    lib.save_loaded_asset(m)
    return m


for name in NAMES:
    if not os.path.exists(f"{SRC}/FBX/SM_{name}.fbx"):
        unreal.log_warning(f"Skipped {name}: no FBX")
        continue
    ui = unreal.FbxImportUI()
    ui.import_mesh, ui.import_materials, ui.import_textures, ui.import_as_skeletal = True, False, False, False
    ui.static_mesh_import_data.combine_meshes = False
    ui.static_mesh_import_data.auto_generate_collision = False
    mesh = next(a for a in import_file(f"{SRC}/FBX/SM_{name}.fbx", f"{DEST}/{name}", ui)
                if isinstance(a, unreal.StaticMesh))
    mesh.set_material(0, material(name))
    sm_tools = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    for i in (1, 2):
        sm_tools.import_lod(mesh, i, f"{SRC}/FBX/SM_{name}_LOD{i}.fbx")
    lib.save_loaded_asset(mesh)
    unreal.log(f"Imported {name}")
