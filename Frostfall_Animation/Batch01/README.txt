Frostfall Batch 01: Locomotion + Combat Core (เฉพาะกระดูก)

สถานะ
  ท่าไม่ซ้ำ 27 ท่า + ท่ากลับด้านซ้าย/ขวา 4 ท่า = FBX 31 ไฟล์
  ตรวจแล้วใน Blender: 31 (นำเข้ากลับแล้วตำแหน่งข้อต่อคลาดเคลื่อนไม่เกิน 0.001 ซม.)
  นำเข้า Unreal แล้ว: 0   ทดสอบใน Unreal แล้ว: 0
  สคริปต์ Unreal ทั้งสองตัวผ่านแค่การจำลอง ยังไม่เคยรันในโปรแกรมจริง

ในโฟลเดอร์
  FBX/SK_Frostfall_Bones.fbx     กระดูก + เมชแท่งบาง ๆ (Unreal ต้องมีเมชจึงจะสร้าง Skeleton ได้)
  FBX/Animations/                ท่าทั้ง 31 ไฟล์ 60 เฟรมต่อวินาที
  Blender/Frostfall_Batch01.blend  ไฟล์ต้นฉบับ แก้คีย์ต่อได้
  Unreal/1_inventory.py          นับท่า โครงกระดูก และ Character Blueprint ที่มีอยู่แล้ว (อ่านอย่างเดียว)
  Unreal/2_import_batch01.py     นำเข้าไปที่ /Game/Frostfall/Animation/Batch01 (มีไฟล์อยู่แล้วจะข้าม ไม่เขียนทับ)
  Animation_Manifest.json / .csv รายการท่า ค่าที่วัด และรายการที่ยังขาดจากเป้า 420

วิธีใช้
  1. สำรองโปรเจกต์ก่อน แล้วแตก zip ไว้ที่ไหนก็ได้
  2. เปิดปลั๊กอิน Python Editor Script Plugin
  3. Tools > Execute Python Script... เลือก 1_inventory.py
     ผลอยู่ที่ <โปรเจกต์>/Saved/Frostfall/Inventory.json
  4. ทำแบบเดียวกันกับ 2_import_batch01.py
     ผลอยู่ที่ <โปรเจกต์>/Saved/Frostfall/Import_Batch01.json
  5. ย้ายท่าไปตัวละครจริงด้วย IK Rig + IK Retargeter ชื่อกระดูกเป็นแบบ UE5 Mannequin
     แต่แกนของกระดูกไม่ตรงกับ Mannequin จึงต้อง retarget ห้ามเอาไปใส่ Skeleton เดิมตรง ๆ

ควรรู้
  ท่ากระโดดไม่มีการยก root ขึ้นลง ให้ Character Movement เป็นตัวยก
  ช่วงดาบโดนและช่วงต่อคอมโบเก็บเป็นเส้นโค้งชื่อ HitWindow และ ComboWindow
  ท่าสร้างด้วยการคำนวณ ไม่ใช่ mocap และยังไม่ได้ให้นักแอนิเมตเก็บงาน จึงยังไม่ถือเป็นงานระดับ AAA ที่เสร็จแล้ว
