Frostfall Batch 03: อารมณ์และภาษากาย (เฉพาะกระดูก)

สถานะ
  35 ท่า ไม่ซ้ำกันทั้งหมด FBX 35 ไฟล์ ไม่มีท่ากลับด้าน (เล่นวนได้ 13 ท่า เล่นครั้งเดียว 22 ท่า)
  ตรวจแล้วใน Blender: 35 (นำเข้ากลับแล้วจำนวนเฟรมตรงทุกไฟล์)
  นำเข้า Unreal แล้ว: 0   ทดสอบใน Unreal แล้ว: 0
  สคริปต์ Unreal ผ่านแค่การจำลอง ยังไม่เคยรันในโปรแกรมจริง
  ท่าซ้ำ: ไม่พบ เทียบกับ Batch 01 และ 02 ทั้ง 71 ไฟล์ และเทียบกันเองทุกคู่ รวมแบบกลับด้านซ้ายขวา
          เกณฑ์ที่ถือว่าซ้ำ: ข้อต่อห่างกันเฉลี่ยไม่ถึง 1.5 ซม. และความยาวต่างกันไม่เกิน 5%

ในโฟลเดอร์
  FBX/SK_Frostfall_Bones.fbx       กระดูกชุดเดียวกับ Batch 01 และ 02 (64 ชิ้น)
  FBX/Animations/A_FF_Emo_*.fbx    ท่า 35 ไฟล์
  Blender/Frostfall_Batch03.blend  ไฟล์ต้นฉบับ รวม 35 แอ็กชัน แก้คีย์ต่อได้
  Unreal/1_inventory.py            นับของที่มีในโปรเจกต์ (อ่านอย่างเดียว)
  Unreal/2_import_batch03.py       นำเข้าไปที่ /Game/Frostfall/Animation/Batch03 แยกโฟลเดอร์ตามกลุ่ม
                                   ใช้ Skeleton ของ Batch 01 ถ้ามีแล้ว มีไฟล์อยู่แล้วจะข้าม ไม่เขียนทับ
  Animation_Manifest.json / .csv   รายการท่า บุคลิก คำอธิบาย ค่าที่วัด และผลตรวจท่าซ้ำ
  Frostfall_Batch03_Preview.mp4    วิดีโอครบทั้ง 35 ท่า  (ส่งแยกจาก zip)

วิธีใช้
  1. สำรองโปรเจกต์ก่อน
  2. เปิดปลั๊กอิน Python Editor Script Plugin
  3. Tools > Execute Python Script... เลือก 1_inventory.py แล้วตามด้วย 2_import_batch03.py
     ผลอยู่ที่ <โปรเจกต์>/Saved/Frostfall/Inventory.json และ Import_Batch03.json
  4. ย้ายท่าไปตัวละครจริงด้วย IK Rig + IK Retargeter แกนกระดูกไม่ตรงกับ Mannequin ห้ามใส่ Skeleton เดิมตรง ๆ

ควรรู้
  ท่าเล่นครั้งเดียวเริ่มและจบที่ท่ายืนปกติของ Batch 02 (A_FF_M_Idle_Neutral หรือ A_FF_F_Idle_Neutral ตามต้นแบบ)
  ท่าเล่นวนยังไม่มีท่าเข้าและท่าออก ให้ใช้การเบลนด์ใน Unreal ก่อน
  ท่าที่มือแตะตัว ใบหน้า หรือมืออีกข้าง ต้องตรวจตำแหน่งมือใหม่หลัง retarget เพราะตัวละครจริงมีสัดส่วนไม่เท่ากัน
  ไม่มีสีหน้า น้ำตา ผ้า หรือผม เพราะทำเฉพาะกระดูก

จุดที่ยังควรเก็บงาน
  Emo_Kneel_Respect  ตอนลุก แขนเหยียดเกินระยะประมาณ 3 ซม. ช่วงปล่อยมือ และเท้าเลื่อน 0.2 ซม.
  Emo_Shy, Emo_Salute_Chest, Emo_ChestThump, Emo_ScratchHead  มือจมเข้าตัวหรือศีรษะ 1.1 ถึง 1.4 ซม.
  Emo_Exhausted      ข้อมืองอ 64 องศาตอนยันเข่า ค่อนข้างมาก
  Emo_WipeBrow, Emo_Shy, Emo_Fear, Emo_YawnStretch, Emo_Disgust, Emo_Facepalm  ปลายแขนบิด 82 ถึง 85 องศา ใกล้ขีดจำกัด
  Emo_Cheer, Emo_Taunt, Emo_LookFar, Emo_Kneel_Respect, Emo_Halt, Emo_Point, Emo_Salute_Chest
                     จุดศูนย์ถ่วงออกนอกเท้า 7 ถึง 13 ซม. ช่วงสั้น ๆ ตอนก้าว ถ่ายน้ำหนัก หรือลงพื้น
  ท่าสร้างด้วยการคำนวณ ไม่ใช่ mocap และยังไม่ได้ให้นักแอนิเมตเก็บงาน จึงยังไม่ถือเป็นงานระดับ AAA ที่เสร็จแล้ว
