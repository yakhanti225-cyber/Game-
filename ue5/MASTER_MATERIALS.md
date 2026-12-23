# Master Material (แผนงาน ยังไม่ได้สร้างหรือทดสอบใน Unreal)

| Master | ใช้กับ | Shading Model / Blend | หมายเหตุ |
|---|---|---|---|
| M_FF_Surface | โลหะ หนัง ผ้า ไม้ หิน ดิน | Default Lit / Opaque | BaseColor, Normal, ORM, Mask + FF_DynamicLayers |
| M_FF_Skin | SKN | Subsurface Profile | Subsurface map คุมความบาง + decal layer |
| M_FF_Cutout | HAR, MET03 | Masked, Two Sided | ผมควรใช้ Hair shading model กับ hair card |
| M_FF_Magic | MAG | Default Lit + Emissive | พารามิเตอร์ Magic คูณ Emissive |

- ใช้ Material Instance ทุกวัสดุ พารามิเตอร์: Wet, Mud, Dust, Snow, Burn, Blood, Damage, Age, Magic (0–1)
- สำหรับ MMORPG: ค่าต่อตัวละครส่งผ่าน Custom Primitive Data เพื่อไม่ต้องสร้าง Dynamic Material Instance ต่อคน
- ปิด layer ที่ไม่ใช้ด้วย Static Switch เพื่อลด shader cost ในระดับ LOD ไกล
- Texture Group / LOD Bias: ตัวละครหลัก 4K, อุปกรณ์ทั่วไป 2K, ของชิ้นเล็ก 1K หรือต่ำกว่า; เปิด streaming และ mipmap
- Virtual Texturing: พิจารณาเฉพาะสถาปัตยกรรมและพื้นขนาดใหญ่
- Normal เป็น DirectX (-Y) ใช้กับ UE ได้โดยไม่ต้องกลับ green
- Displacement ใช้ Height 16-bit (Nanite tessellation) เฉพาะหินและพื้น
- World Aligned Texture: ใช้กับ STN/GRD ที่ไม่มี UV เฉพาะ; Vertex Paint สำหรับผสมตะไคร่/โคลน
