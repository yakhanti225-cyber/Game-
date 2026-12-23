Frostfall Batch 05: ใช้มือกับสิ่งแวดล้อม ชุดที่ 1 (เฉพาะกระดูก)

สถานะ
  24 ท่า ไม่ซ้ำกันทั้งหมด FBX 24 ไฟล์ ไม่มีท่ากลับด้าน (เล่นวนได้ 11 ท่า เล่นครั้งเดียว 13 ท่า)
  ตรวจแล้วใน Blender: 24 (นำเข้ากลับแล้วจำนวนเฟรมตรงทุกไฟล์ ข้อต่อคลาดไม่เกิน 0.001 ซม.)
  นำเข้า Unreal แล้ว: 0   ทดสอบใน Unreal แล้ว: 0
  สคริปต์ Unreal ผ่านแค่การจำลอง ยังไม่เคยรันในโปรแกรมจริง
  ท่าซ้ำ: ไม่พบ เทียบกับ Batch 01 ถึง 04 ทั้ง 135 ไฟล์ และเทียบกันเองทุกคู่ รวมแบบกลับด้านซ้ายขวา
          เกณฑ์ที่ถือว่าซ้ำ: ข้อต่อห่างกันเฉลี่ยไม่ถึง 1.5 ซม. และความยาวต่างกันไม่เกิน 5%

แก้ไขรุ่นที่ 2
  Env_Wheel_Turn_Loop, Env_Rope_Haul_Loop   รุ่นแรกตัวละครเลื่อนไปข้างหน้าไม่เกิน 1 ซม. ทุกครั้งที่ปล่อยมือขวา แก้แล้ว
  Animation_Manifest.json   รุ่นแรกขาด 2 ช่อง ทำให้สคริปต์นำเข้าแจ้งเตือนทุกท่า แก้แล้ว
  ท่าอื่นอีก 22 ท่าเคลื่อนไหวเหมือนรุ่นแรกทุกเฟรม

ท่าในชุด
  ประตู            Door_Push, Door_Pull, Door_Locked, Door_Kick
  หีบและกลไก       Chest_Open, Lever_Pull, Wall_Press, Wheel_Turn_Loop, Lockpick_Loop
  หยิบและยกของ     PickUp_Ground, Shelf_Reach, Crate_Lift, Crate_Hold_Loop, Crate_Place
  ดัน ลาก ชักเชือก  Push_Loop, Drag_Loop, Rope_Haul_Loop
  เก็บทรัพยากร     Mine_Loop, Chop_Loop, Dig_Loop, Herb_Harvest
  ใช้ของและพัก     Drink_Flask, Read_Map_Loop, Fire_Drill_Loop

ในโฟลเดอร์
  FBX/SK_Frostfall_Bones.fbx       กระดูกชุดเดียวกับ Batch 01 ถึง 04 (64 ชิ้น)
  FBX/Animations/A_FF_Env_*.fbx    ท่า 24 ไฟล์
  Blender/Frostfall_Batch05.blend  ไฟล์ต้นฉบับ รวม 24 แอ็กชัน แก้คีย์ต่อได้
  Unreal/1_inventory.py            นับของที่มีในโปรเจกต์ (อ่านอย่างเดียว)
  Unreal/2_import_batch05.py       นำเข้าไปที่ /Game/Frostfall/Animation/Batch05 แยกโฟลเดอร์ตามกลุ่ม
                                   ใช้ Skeleton ของ Batch 01 ถ้ามีแล้ว มีไฟล์อยู่แล้วจะข้าม ไม่เขียนทับ
  Animation_Manifest.json / .csv   รายการท่า บุคลิก คำอธิบาย ค่าที่วัด และผลตรวจท่าซ้ำ
  Frostfall_Batch05_Preview.mp4    วิดีโอครบทั้ง 24 ท่า  (ส่งแยกจาก zip)

วัตถุในภาพตัวอย่าง
  เส้นสีทอง (ประตู หีบ ลัง คันโยก ฯลฯ) เป็นเส้นนำทางสำหรับตรวจท่าเท่านั้น ไม่มีอยู่ในไฟล์ FBX หรือ Blender
  ต้องวางวัตถุจริงในเกมให้ตรงระยะ หน่วยเป็นซม. วัดจากจุดยืน (x ไปข้างหน้า y ไปทางซ้าย z ขึ้น)
    ประตู       บานห่าง 50 กว้าง 90 สูง 204 มือจับสูงประมาณ 100   ผลัก: บานพับซ้าย   ดึง: บานพับขวา
                Door_Kick บานห่าง 79
    หีบ         หน้าหีบห่าง 55 ฝาสูง 36 ถึง 44    คันโยก  ฐานห่าง 47 เยื้องขวา 12 ยาว 94
    แผ่นกด      ห่าง 56 สูง 138                  พวงมาลัย  ศูนย์กลางห่าง 48 สูง 112 รัศมี 27
    ชั้น         สูง 190 ของอยู่ห่าง 49             ลัง  38 x 41 x 32
    โต๊ะวางลัง   สูง 76 ห่าง 88 จากจุดเริ่ม
  ตำแหน่งเริ่มของวัตถุทุกชิ้นอยู่ในช่อง guide_objects_not_in_fbx ของ manifest
  วัตถุที่มีขนาดต่างจากนี้ต้องใช้ IK มือหรือ Motion Warping ใน Unreal ช่วย

วิธีใช้
  1. สำรองโปรเจกต์ก่อน
  2. เปิดปลั๊กอิน Python Editor Script Plugin
  3. Tools > Execute Python Script... เลือก 1_inventory.py แล้วตามด้วย 2_import_batch05.py
     ผลอยู่ที่ <โปรเจกต์>/Saved/Frostfall/Inventory.json และ Import_Batch05.json
  4. ย้ายท่าไปตัวละครจริงด้วย IK Rig + IK Retargeter แกนกระดูกไม่ตรงกับ Mannequin ห้ามใส่ Skeleton เดิมตรง ๆ

การต่อท่า
  Crate_Lift > Crate_Hold_Loop > Crate_Place   เฟรมต่อกันตรง
  ท่าเล่นครั้งเดียวที่เหลือเริ่มและจบที่ท่ายืนปกติของ Batch 02 ตามต้นแบบชายหรือหญิง
  Push_Loop, Drag_Loop, Door_Push, Door_Pull, Crate_Place และ Door_Kick มีระยะเคลื่อนอยู่ที่กระดูก root ต้องเปิด Root Motion

ควรรู้
  ท่าเล่นวนยังไม่มีท่าเข้าและท่าออกโดยเฉพาะ ให้ใช้การเบลนด์ก่อน
  ยังไม่มีท่าเดินขณะอุ้มลัง
  ทำบนพื้นเรียบเท่านั้น และต้องตรวจตำแหน่งมือใหม่หลัง retarget เพราะตัวละครจริงมีสัดส่วนไม่เท่ากัน
  ไม่มีเครื่องมือ ของ สีหน้า ผ้า ผม หรือเอฟเฟกต์

จุดที่ยังควรเก็บงาน
  Env_Chop_Loop, Env_Shelf_Reach, Env_Wheel_Turn_Loop, Env_Rope_Haul_Loop
                     มือเอียงจากแนวที่จับ 27 ถึง 38 องศาช่วงสั้น ๆ เพราะปลายแขนบิดสุดระยะ (85 องศา)
  Env_Wall_Press, Env_Mine_Loop, Env_Door_Locked, Env_Chest_Open   มือเอียงจากแนวที่จับหรือกด 20 ถึง 22 องศาช่วงสั้น ๆ
  Env_Fire_Drill_Loop, Env_Chop_Loop, Env_Wall_Press, Env_Shelf_Reach   มือห่างจากจุดจับ 1.4 ถึง 1.9 ซม. บางเฟรม
  Env_Door_Push, Env_Door_Pull, Env_Door_Locked   ปลายนิ้วทะลุบานประตูสั้น ๆ ตอนเอื้อมจับ
  Env_Chest_Open     ปลายนิ้วจมหน้าหีบไม่เกิน 5 ซม. ตอนสอดมือใต้ฝา
  Env_Crate_Lift     ต้นขาเบียดเข้าขอบลัง 4.8 ซม. ตอนย่อ
  Env_Shelf_Reach    ปลายแขนจมขอบชั้น 2.4 ซม. และจุดศูนย์ถ่วงเลยเท้าสูงสุด 16.5 ซม. ช่วงสั้น ๆ
  Env_Push_Loop      จุดศูนย์ถ่วงเลยเท้า 23 ซม. ตั้งใจให้พิงของหนัก ถ้าไม่มีของให้ดันจะดูล้ม
  Env_Wall_Press, Env_Fire_Drill_Loop, Env_Push_Loop   ข้อมืองอ 60 ถึง 64 องศา
  Env_Drink_Flask, Env_Chop_Loop, Env_PickUp_Ground   นิ้วหมุนเร็ว 18 ถึง 20 องศาในเฟรมเดียว
  ท่าสร้างด้วยการคำนวณ ไม่ใช่ mocap และยังไม่ได้ให้นักแอนิเมตเก็บงาน จึงยังไม่ถือเป็นงานระดับ AAA ที่เสร็จแล้ว
