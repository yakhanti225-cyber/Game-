#!/usr/bin/env python3
"""Photo-scanned CC0 materials from ambientCG, repacked to the Frostfall layout.
Run AFTER build.py (it appends to the manifests).  python3 photo.py [--cache DIR]
Archives are read in memory; only the named JPG members are used."""
import argparse, io, json, os, sys, urllib.request, zipfile
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ffcore import Ctx, F, cavity
import build as B

ROOT = B.ROOT
# (ambientCG id, Thai name, category, procedural material to compare with)
SET = [
 ("Leather037", "หนังจริง ชุดที่ 1", "Leather", "LEA01"), ("Leather038", "หนังจริง ชุดที่ 2", "Leather", "LEA12"),
 ("Leather039", "หนังจริง ชุดที่ 3", "Leather", "LEA02"), ("Fabric087", "ผ้าจริง ชุดที่ 1", "Fabric", "FAB01"),
 ("Fabric086", "ผ้าจริง ชุดที่ 2", "Fabric", "FAB02"), ("Fabric085", "ผ้าจริง ชุดที่ 3", "Fabric", "FAB16"),
 ("Bricks097", "กำแพงอิฐจริง", "Stone and Architecture", "STN05"),
 ("PavingStones150", "พื้นหินปู ชุดที่ 1", "Stone and Architecture", "STN02"),
 ("PavingStones142", "พื้นหินปู ชุดที่ 2", "Stone and Architecture", "STN08"),
 ("Rock064", "กำแพงหินมีตะไคร่จริง", "Stone and Architecture", "STN07"), ("Gravel043", "กรวดจริง", "Ground and Nature", "GRD09"),
 ("Snow015", "หิมะบางบนหญ้าจริง", "Ground and Nature", "GRD03"), ("Ground054", "ทรายจริง", "Ground and Nature", "GRD05"),
 ("ScatteredLeaves009", "ใบไม้ร่วงจริง", "Ground and Nature", "GRD01"), ("Ground037", "หญ้าและดินจริง", "Ground and Nature", "GRD04"),
 ("Ground111", "พื้นดินจริง", "Ground and Nature", "GRD02"), ("Bark016", "เปลือกไม้จริง ชุดที่ 1", "Wood", "WOD06"),
 ("Bark012", "เปลือกไม้จริง ชุดที่ 2", "Wood", "GRD06"),
]


def fetch(asset, cache):
    p = os.path.join(cache, asset + ".zip")
    if not os.path.exists(p):
        req = urllib.request.Request(f"https://ambientcg.com/get?file={asset}_1K-JPG.zip", headers={"User-Agent": "texture-fetch/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(p, "wb") as f:
            f.write(r.read())
    return zipfile.ZipFile(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, ".cache"))
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    manifest = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))
    manifest["items"] = [e for e in manifest["items"] if e["batch"] != "photo"]
    photo = []
    for asset, th, cat, versus in SET:
        z = fetch(asset, a.cache)

        def get(kind, mode, default=None):
            name = f"{asset}_1K-JPG_{kind}.jpg"
            if name not in z.namelist():
                return default
            im = Image.open(io.BytesIO(z.read(name))).convert(mode)
            side = min(im.size)
            return np.asarray(im.crop((0, 0, side, side)).resize((1024, 1024), Image.LANCZOS), np.float32) / 255

        one = np.ones((1024, 1024), F)
        h = get("Displacement", "L", one * .5)
        maps = dict(BaseColor=get("Color", "RGB"), Normal=get("NormalDX", "RGB"), Height=h,
                    ORM=np.stack([get("AmbientOcclusion", "L", one), get("Roughness", "L", one * .7), get("Metalness", "L", one * 0)], -1),
                    Mask=np.stack([one * 0, cavity(Ctx(1024, 1), h.astype(F)), one * 0], -1))
        mid = "PH_" + asset
        d = os.path.join(ROOT, "textures", mid)
        os.makedirs(d, exist_ok=True)
        files = {}
        for name, arr in maps.items():
            p = os.path.join(d, f"T_FF_{mid}_{'Normal_DX' if name == 'Normal' else name}.jpg")
            Image.fromarray(B.u8(arr)).save(p, quality=92, subsampling=0)     # source is JPEG already
            files[name] = dict(file=os.path.relpath(p, ROOT), bytes=os.path.getsize(p), res=1024)
        atlas = Image.new("RGB", (3 * B.PV, 3 * B.PV))
        for k, name in enumerate(B.ATLAS):
            if name in maps:
                atlas.paste(Image.fromarray(B.u8(maps[name])).convert("RGB").resize((B.PV, B.PV), Image.LANCZOS), ((k % 3) * B.PV, (k // 3) * B.PV))
        ap_path = os.path.join(ROOT, "preview", "t", mid + ".jpg")
        atlas.save(ap_path, quality=82, subsampling=0, optimize=True)
        steps = [round(B.seam_score(maps[k], ax), 2) for k in ("BaseColor", "Height") for ax in (0, 1)]
        vram = round(4.5 * 1024 * 1024 * 4 / 3 / 2 ** 20, 2)
        photo.append(dict(
            id=mid, batch="photo", name_th=th, category=cat, classes=[], compare_with=versus,
            generator="ambientCG " + asset, source=f"Photo-based PBR asset from https://ambientcg.com/view?id={asset}",
            source_th=f"ambientCG {asset} (ภาพถ่าย/สแกนจริง) เทียบกับ {versus}",
            license="CC0 1.0 (stated on the ambientCG asset page)", license_th="CC0 1.0 ใช้เชิงพาณิชย์ได้ ไม่ต้องให้เครดิต",
            delivered_res=1024, target_res=1024, tile_mm="ไม่ระบุ", relief_mm=20, tiling="UV", maps=files,
            preview_atlas_bytes=os.path.getsize(ap_path), vram_mib_delivered_est=vram, vram_mib_target_est=vram,
            checks=dict(seam_max_ratio=max(steps), seam_pass=bool(max(steps) <= 1.15),
                        nearest_structure=dict(id="-", similarity="ไม่ได้ตรวจ")),
            art_review="pending", unreal_test="not tested"))
        print(asset, "seam", max(steps))
    manifest["items"] += photo
    manifest["photo_materials"] = len(photo)
    for path, kw in (("manifest.json", dict(indent=1)), (os.path.join("preview", "manifest.json"), dict(separators=(",", ":")))):
        json.dump(manifest, open(os.path.join(ROOT, path), "w", encoding="utf-8"), ensure_ascii=False, **kw)
    items = manifest["items"]
    thumbs = Image.new("RGB", (6 * 192, (len(items) + 5) // 6 * 192))
    for i, e in enumerate(items):
        im = Image.open(os.path.join(ROOT, e["maps"]["BaseColor"]["file"])).convert("RGB")
        thumbs.paste(im.resize((192, 192), Image.LANCZOS), ((i % 6) * 192, (i // 6) * 192))
    thumbs.save(os.path.join(ROOT, "preview", "t", "thumbs.jpg"), quality=80)


if __name__ == "__main__":
    main()
