# Frostfall 3D Asset Production

## Batch 01: อาวุธเริ่มต้น Common ของ 12 คลาส (11 อาวุธ + 1 โล่)

สถานะ: **ผ่าน QA อัตโนมัติ รอ Art Director ตรวจ ยังไม่ผ่าน Unreal และยังไม่มีชิ้นไหน Approved**

### ทำอย่างไร
Blender 5.3 (โมดูล `bpy` แบบไม่มีหน้าจอ) ขับด้วย Python ทั้งหมด: parametric loft → high poly (subdivide + displacement) → game mesh → Smart UV → bake (BaseColor, Normal, AO, Roughness, Metallic, Edge wear) จากวัสดุใน Material Library Batch 01 → LOD / UCX collision / socket → FBX + GLB

ไม่ได้ใช้ AI สร้างภาพ ภาพถ่าย หรือโมเดลสำเร็จรูป โค้ดเขียนโดยผู้ช่วย AI

### ข้อจำกัดที่ต้องรู้
- High poly มาจาก subdivision + noise/ลายพัน **ไม่ใช่การปั้น (sculpt) ด้วยมือ** คุณภาพยังไม่ถึงเกมที่ใช้อ้างอิง
- Low poly และ UV สร้างอัตโนมัติ ไม่ใช่ retopology ด้วยมือ
- ออกแบบจากความรู้ทั่วไปเรื่องโครงสร้างอาวุธ ยังไม่ได้รวบรวมภาพอ้างอิงที่มีสิทธิ์ใช้
- น้ำหนักและจุดสมดุลเป็นค่าประมาณจากปริมาตร × ความหนาแน่น
- ยังไม่มี: rig สายธนู, Niagara, ฝัก, ซองธนู, ตำราเวท, ชุดเครื่องครัว

### สมมติฐานสำหรับ Unreal (ยังไม่ทดสอบ)
- หน่วยในไฟล์ต้นฉบับเป็นเมตร ตัวละครอ้างอิงสูง 1.80 ม.
- Pivot อยู่กลางด้ามจับ, แกนยาวของอาวุธคือ +Z, คมหันไป +X, หน้าโล่หัน +Y
- ใช้ `T_*_Normal_DX.png` ใน Unreal (`Normal_GL` สำหรับ Blender/GLB)
- `ORM`: R=AO, G=Roughness, B=Metallic
- ทิศของ socket ต้องปรับเมื่อได้ skeleton จริง
- LOD1/LOD2 เป็นไฟล์ FBX แยก ให้ Import LOD ใน Static Mesh Editor

### สร้างใหม่
    pip install bpy==5.3.1 numpy pillow     # Python 3.13
    cd Frostfall_Asset_Production/Scripts
    python build.py && python render.py && python publish_data.py

### ไฟล์
`Weapons/` `Armor/` (.blend + Textures) · `Exports/FBX` `Exports/GLB` · `Previews/` · `Viewer/` (พรีวิวมือถือ) · `Manifests/` · `ASSET_REGISTRY.json` `PROGRESS.json` `PRODUCTION_QUEUE.json` `BLOCKED_TASKS.json` `QUALITY_REPORT.json` `NEXT_ACTIONS.md`

## Hero swords (work in progress, not approved)
- `Scripts/hero.py` -> `Hero/katana`, `Hero/sword` (first version; sword has only the full 4K render; katana renders here still have the old bent-at-guard blade)
- `Scripts/katana_parts.py` -> `Hero/katana_parts` (current katana: 18 separate parts, single continuous curve, high poly)
- `Scripts/game_katana.py` -> `Unreal/` (game katana + scabbard: LOD0/1/2, 2K textures, UCX, sockets; low poly is automatic decimation; no automated QA)
- `Unreal/Preview_simulated/` third-person view rendered in **Blender**, not Unreal; the figure is a scale dummy only
- `Unreal/import_hero_weapons.py`: **never run in Unreal**. No game version of the European sword yet
