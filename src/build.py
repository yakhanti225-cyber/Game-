#!/usr/bin/env python3
"""Build the Frostfall library.   python3 build.py [--res 1024] [--only ID,ID] [--out DIR] [--force]
Needs numpy, scipy, Pillow. Deterministic: same code + seed = same textures."""
import argparse, hashlib, inspect, json, os, pickle, sys, zlib, struct
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from ffcore import Ctx, F, normal_map, ambient_occlusion, cavity
import mat_organic as O
import mat_hard as H
import mat_b2 as B
import mat_b3 as D
import mat_b4 as E
import mat_b5 as G5
import mat_b6 as G6
import mat_b7 as G7
import mat_b8 as G8
import mat_b9 as G9
import mat_b10 as G10
import mat_b11 as G11
import mat_b12 as G12
import mat_b13 as G13

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# classes: fist sword spellblade katana knight rogue mage healer chef archer marcher tank
# (id, function, Thai name, category, classes, target_res, tile_mm, relief_mm, tiling, dielectric?)
M = [
 ("SKN01", O.skin_youth_cheek, "ผิวแก้มวัยหนุ่มสาว รูขุมขนละเอียด", "Character Skin", [], 4096, 40, .25, "UV"),
 ("SKN02", O.skin_aged_brow, "ผิวหน้าผากสูงวัย ริ้วรอยและกระแดด", "Character Skin", [], 4096, 60, .9, "UV"),
 ("SKN03", O.skin_fighter_knuckle, "หลังมือนักสู้ ข้อนิ้วด้านและแผลเป็น", "Character Skin", ["fist"], 4096, 90, 1.6, "UV"),
 ("HAR01", O.hair_card_strands, "Atlas เส้นผม 4 แบบ (Hair Cards)", "Hair and Fur", [], 4096, 300, 1, "atlas"),
 ("HAR02", O.fur_wolf_pelt, "ขนหมาป่า ขนชั้นในและขนยาว", "Hair and Fur", ["archer", "tank"], 2048, 220, 8, "UV"),
 ("FAB01", O.fabric_linen_plain, "ผ้าลินินทอมือ ลายขัด", "Fabric", ["chef", "healer", "rogue"], 2048, 90, .9, "UV"),
 ("FAB02", O.fabric_wool_herringbone, "ผ้าขนสัตว์ลายก้างปลา", "Fabric", ["rogue", "mage"], 2048, 130, 1.6, "UV"),
 ("FAB03", O.fabric_silk_damask, "ผ้าไหมดามาสก์ ดิ้นทอง", "Fabric", ["mage", "healer", "katana"], 4096, 160, .5, "UV"),
 ("FAB04", O.fabric_handwrap_gauze, "ผ้าพันมือ คราบเหงื่อและเลือด", "Fabric", ["fist"], 2048, 120, 2.2, "UV"),
 ("LEA01", O.leather_vegtan_grain, "หนังฟอกฝาดใช้งานจริง", "Leather", ["sword", "archer", "chef", "fist"], 2048, 140, 1.2, "UV"),
 ("LEA02", O.leather_suede_rogue, "หนังกลับด้าน สีหม่น", "Leather", ["rogue"], 2048, 220, 3, "UV"),
 ("LEA03", O.leather_tooled_trim, "Trim Sheet หนังตอกลายและเย็บมือ", "Leather", ["sword", "archer", "rogue"], 2048, 256, 3.5, "U"),
 ("MET01", H.metal_forged_iron, "เหล็กตีขึ้นรูป รอยค้อน", "Metal and Armor", ["sword", "chef", "tank"], 2048, 200, 3, "UV"),
 ("MET02", H.metal_polished_plate, "เกราะเหล็กขัด รอยคมดาบ", "Metal and Armor", ["knight"], 4096, 300, 3, "UV"),
 ("MET03", H.metal_riveted_mail, "เกราะโซ่ย้ำหมุด", "Metal and Armor", ["knight", "sword", "tank"], 2048, 100, 3, "UV"),
 ("MET04", H.metal_tank_blackened, "เกราะหนารมดำ รอยกระแทกและแผ่นปะ", "Metal and Armor", ["tank"], 4096, 400, 7, "UV"),
 ("WPN01", H.weapon_pattern_welded, "เหล็กลายพับ Pattern-welded (Ladder)", "Weapons", ["sword", "spellblade"], 4096, 120, .15, "UV"),
 ("WPN02", H.weapon_katana_hamon, "ใบคาตานะ ฮามอนและฮาดะ", "Weapons", ["katana"], 4096, 120, 2, "U"),
 ("WPN03", H.weapon_tsuka_ito, "ด้ามพันไหมบนหนังกระเบน", "Weapons", ["katana"], 4096, 120, 4, "UV"),
 ("WOD01", H.wood_endgrain_chopping, "เขียงไม้หัวตัด รอยมีดและคราบอาหาร", "Wood", ["chef"], 2048, 450, 2.5, "UV"),
 ("WOD02", H.wood_yew_bowstave, "ไม้ยิวคันธนู กระพี้และแก่น", "Wood", ["archer", "marcher"], 4096, 250, 1.2, "U"),
 ("STN01", H.stone_ashlar_wall, "กำแพงหินสกัด ปูนสอและตะไคร่", "Stone and Architecture", [], 2048, 2000, 60, "UV"),
 ("STN02", H.stone_cobble, "ถนนหินกรวดมน", "Stone and Architecture", [], 2048, 1500, 70, "UV"),
 ("STN03", H.stone_slate_roof, "หลังคาหินชนวน มีไลเคน", "Stone and Architecture", [], 2048, 1500, 40, "UV"),
 ("GRD01", H.ground_leaf_litter, "พื้นป่าใบไม้ทับถม", "Ground and Nature", [], 2048, 800, 40, "UV"),
 ("GRD02", H.ground_cracked_clay, "ดินเหนียวแตกระแหง", "Ground and Nature", [], 2048, 1200, 35, "UV"),
 ("GRD03", H.ground_snow_gravel, "หิมะบนกรวด มีรอยเท้า", "Ground and Nature", [], 2048, 1500, 80, "UV"),
 ("MAG01", H.magic_mana_crystal, "ผลึกมานา", "Magical Materials", ["mage", "marcher", "healer"], 2048, 200, 20, "UV"),
 ("MAG02", H.magic_rune_alloy, "โลหะผสมสลักอักขระเวท", "Magical Materials", ["spellblade"], 4096, 160, 1.5, "U"),
 ("MAG03", H.magic_ember_obsidian, "ออบซิเดียนเส้นลาวา", "Magical Materials", ["spellblade", "mage", "marcher"], 2048, 400, 25, "UV"),
 # ---- batch 02 (index >= 30)
 ("SKN04", B.skin_dragonkin, "ผิวเกล็ดเผ่ามังกร", "Character Skin", [], 4096, 80, 2.5, "UV"),
 ("SKN05", B.skin_lips, "ผิวริมฝีปาก ร่องและผิวแตก", "Character Skin", [], 4096, 30, 0.6, "UV"),
 ("SKN06", B.skin_nails, "Atlas เล็บ 4 นิ้ว", "Character Skin", ['fist'], 2048, 70, 2, "atlas"),
 ("HAR03", B.hair_braids, "ผมถักเปีย", "Hair and Fur", [], 4096, 120, 5, "UV"),
 ("HAR04", B.fur_spotted_short, "ขนสั้นลายดอก", "Hair and Fur", ['rogue', 'archer'], 2048, 300, 3, "UV"),
 ("FAB05", B.fabric_gambeson, "ผ้าบุนวมเดินตะเข็บ (Gambeson)", "Fabric", ['sword', 'knight', 'tank'], 2048, 300, 9, "UV"),
 ("FAB06", B.fabric_embroidered_band, "Trim Sheet แถบผ้าปัก", "Fabric", ['healer', 'mage'], 4096, 160, 1.2, "U"),
 ("FAB07", B.fabric_velvet_crushed, "กำมะหยี่ยับ", "Fabric", ['mage', 'healer'], 2048, 250, 3, "UV"),
 ("FAB08", B.fabric_waxed_canvas_apron, "ผ้าใบเคลือบไข ผ้ากันเปื้อนเชฟ", "Fabric", ['chef'], 2048, 350, 2.5, "UV"),
 ("LEA04", B.leather_reptile, "หนังสัตว์เลื้อยคลาน", "Leather", ['rogue', 'sword'], 2048, 180, 2, "UV"),
 ("LEA05", B.leather_boiled_lamellar, "หนังต้มแข็ง แผ่นร้อยเชือก", "Leather", ['archer', 'sword', 'katana'], 2048, 300, 6, "UV"),
 ("LEA06", B.leather_patchwork, "หนังปะเย็บซ่อม", "Leather", ['rogue', 'chef'], 2048, 250, 2.5, "UV"),
 ("MET05", B.metal_scale_armor, "เกราะเกล็ดเหล็ก", "Metal and Armor", ['sword', 'tank'], 2048, 200, 4, "UV"),
 ("MET06", B.metal_bronze_verdigris, "สำริดหล่อลายนูน สนิมเขียว", "Metal and Armor", ['knight', 'tank', 'healer'], 2048, 200, 4, "UV"),
 ("MET07", B.metal_gold_filigree, "ลวดทองฉลุลายบนเหล็กรมดำ", "Metal and Armor", ['healer', 'spellblade', 'knight'], 4096, 90, 1.5, "UV"),
 ("MET08", B.metal_copper_cookware, "ทองแดงตีผิว เครื่องครัว", "Metal and Armor", ['chef'], 2048, 300, 2, "U"),
 ("WPN04", B.weapon_cord_grip, "ด้ามคันธนูพันเชือกป่าน", "Weapons", ['archer', 'marcher'], 4096, 90, 2.5, "UV"),
 ("WPN05", B.weapon_urushi_saya, "ฝักดาบลงรักโรยทอง", "Weapons", ['katana'], 4096, 160, 0.6, "UV"),
 ("WPN06", B.weapon_wire_grip, "ด้ามดาบหนังพันลวด", "Weapons", ['knight', 'sword', 'spellblade'], 4096, 110, 4, "UV"),
 ("WOD03", B.wood_banded_shield, "ไม้โล่รัดแถบเหล็ก", "Wood", ['tank', 'knight'], 2048, 700, 12, "UV"),
 ("WOD04", B.wood_carved_rosewood, "ไม้เข้มแกะสลักลายห่วง", "Wood", ['marcher', 'mage'], 4096, 160, 4, "UV"),
 ("STN04", B.stone_veined_marble, "หินอ่อนลายเส้น", "Stone and Architecture", [], 2048, 1200, 3, "UV"),
 ("STN05", B.stone_old_brick, "กำแพงอิฐเก่า", "Stone and Architecture", [], 2048, 1000, 18, "UV"),
 ("STN06", B.stone_ritual_hex, "พื้นวิหารหกเหลี่ยมสลักตรา", "Stone and Architecture", ['healer'], 2048, 1600, 30, "UV"),
 ("GRD04", B.ground_meadow_grass, "ทุ่งหญ้าและดอกไม้", "Ground and Nature", [], 2048, 800, 50, "UV"),
 ("GRD05", B.ground_dune_sand, "ทรายเป็นริ้วคลื่น", "Ground and Nature", [], 2048, 1500, 40, "UV"),
 ("GRD06", B.ground_mossy_roots, "รากไม้และมอส", "Ground and Nature", [], 2048, 1500, 90, "UV"),
 ("MAG04", B.magic_frost_rime, "น้ำแข็งเกล็ดเวท", "Magical Materials", ['mage', 'marcher'], 2048, 300, 6, "UV"),
 ("MAG05", B.magic_heartwood_veins, "เปลือกไม้มีชีวิต เส้นยางเรืองแสง", "Magical Materials", ['marcher', 'healer'], 2048, 400, 20, "UV"),
 ("MAG06", B.magic_astral_cloth, "ผ้าดาราจักร ปักกลุ่มดาว", "Magical Materials", ['mage', 'healer'], 4096, 300, 1, "UV"),
 # ---- batch 03 (index >= 60)
 ("SKN07", D.skin_elder_palm, "ฝ่ามือสูงวัย ลายมือและหนังด้าน", "Character Skin", [], 4096, 100, 1.2, "UV"),
 ("SKN08", D.skin_frost_elf, "ผิวเผ่าเอลฟ์น้ำแข็ง", "Character Skin", [], 4096, 45, 0.3, "UV"),
 ("HAR05", D.hair_coils, "ผมหยิกขอดแน่น", "Hair and Fur", [], 4096, 120, 6, "UV"),
 ("HAR06", D.hair_feathers, "ขนนกซ้อนชั้น", "Hair and Fur", ['archer', 'marcher'], 2048, 250, 4, "UV"),
 ("FAB09", D.fabric_ikat, "ผ้ามัดหมี่ลายข้าวหลามตัด", "Fabric", ['healer', 'rogue'], 2048, 200, 0.8, "UV"),
 ("FAB10", D.fabric_knit, "ผ้าถักไหมพรม", "Fabric", [], 2048, 160, 4, "UV"),
 ("FAB11", D.fabric_lace_veil, "ผ้าลูกไม้คลุมพิธีกรรม", "Fabric", ['healer'], 4096, 200, 0.6, "UV"),
 ("FAB12", D.fabric_plaid, "ผ้าลายสก็อตประจำกลุ่ม", "Fabric", ['sword', 'archer'], 2048, 180, 0.9, "UV"),
 ("FAB13", D.fabric_felt_applique, "สักหลาดปะลายเย็บมือ", "Fabric", ['mage', 'chef'], 2048, 200, 2, "UV"),
 ("LEA07", D.leather_quill, "หนังตุ่มขนนกใหญ่", "Leather", ['rogue', 'katana'], 2048, 150, 2, "UV"),
 ("LEA08", D.leather_brogue, "หนังฉลุลายเย็บคู่", "Leather", ['knight', 'chef'], 2048, 200, 2.5, "UV"),
 ("LEA09", D.leather_rawhide_parchment, "หนังดิบขูดบาง", "Leather", ['archer', 'mage'], 2048, 300, 1.5, "UV"),
 ("MET09", D.metal_brigandine, "เกราะ Brigandine ผ้าย้ำหมุดทองเหลือง", "Metal and Armor", ['sword', 'knight', 'tank'], 4096, 300, 5, "UV"),
 ("MET10", D.metal_fluted_plate, "เกราะแผ่นรีดร่อง", "Metal and Armor", ['knight'], 4096, 300, 6, "UV"),
 ("MET11", D.metal_deep_rust, "เหล็กสนิมกินลึก", "Metal and Armor", [], 2048, 250, 3, "UV"),
 ("MET12", D.metal_silver_repousse, "เงินดุนลาย", "Metal and Armor", ['healer', 'knight'], 4096, 140, 4, "UV"),
 ("WPN07", D.weapon_arrow_shaft, "ก้านลูกธนูพันไหมทาสี", "Weapons", ['archer', 'marcher'], 2048, 80, 1, "UV"),
 ("WPN08", D.weapon_knapped_glass, "ใบมีดหินแก้วกะเทาะ", "Weapons", ['rogue', 'spellblade'], 4096, 120, 6, "U"),
 ("WPN09", D.weapon_bamboo_lacquer, "ด้ามหอกไม้ไผ่ประกบลงรัก", "Weapons", ['sword', 'fist'], 2048, 200, 6, "UV"),
 ("WPN10", D.weapon_openwork_guard, "กระบังดาบฉลุ", "Weapons", ['katana', 'spellblade'], 4096, 80, 4, "atlas"),
 ("WOD05", D.wood_bamboo_mat, "แผงตอกไม้ไผ่สาน", "Wood", ['chef', 'archer'], 2048, 300, 5, "UV"),
 ("WOD06", D.wood_birch_bark, "เปลือกไม้เบิร์ช", "Wood", ['archer'], 2048, 350, 5, "UV"),
 ("STN07", D.stone_granite, "หินแกรนิตผ่าหยาบ", "Stone and Architecture", [], 2048, 800, 20, "UV"),
 ("STN08", D.stone_mosaic, "พื้นโมเสกโค้งวง", "Stone and Architecture", [], 2048, 1200, 8, "UV"),
 ("STN09", D.stone_basalt_columns, "หินบะซอลต์เสาเหลี่ยม", "Stone and Architecture", [], 2048, 2500, 200, "UV"),
 ("GRD07", D.ground_cart_track, "ทางเกวียนโคลนมีน้ำขัง", "Ground and Nature", [], 2048, 2500, 120, "U"),
 ("GRD08", D.ground_pine_needles, "พื้นใบสนและลูกสน", "Ground and Nature", [], 2048, 700, 40, "UV"),
 ("GRD09", D.ground_volcanic_cinder, "เถ้าและกรวดภูเขาไฟ", "Ground and Nature", [], 2048, 900, 45, "UV"),
 ("MAG07", D.magic_seal_circle, "วงเวทบนแผ่นหิน", "Magical Materials", ['mage', 'healer', 'spellblade'], 4096, 1500, 15, "atlas"),
 ("MAG08", D.magic_soul_glass, "แก้วกักควันวิญญาณ", "Magical Materials", ['mage', 'marcher'], 2048, 200, 1, "UV"),
 # ---- batch 04 (index >= 90)
 ("SKN09", E.skin_heel, "ผิวส้นเท้าแตกด้าน", "Character Skin", [], 2048, 60, 1.5, "UV"),
 ("SKN10", E.skin_burn_scar, "ผิวแผลเป็นไฟไหม้", "Character Skin", ['tank', 'fist'], 4096, 70, 1.4, "UV"),
 ("HAR07", E.hair_locs, "ผมเดรดล็อก", "Hair and Fur", [], 4096, 150, 7, "UV"),
 ("FAB14", E.fabric_corduroy, "ผ้าลูกฟูก", "Fabric", ['chef'], 2048, 150, 2, "UV"),
 ("FAB15", E.fabric_pleated, "ผ้าลินินจับจีบ", "Fabric", ['katana', 'healer'], 2048, 250, 8, "UV"),
 ("FAB16", E.fabric_sackcloth, "ผ้ากระสอบปุปะ", "Fabric", ['rogue', 'chef'], 2048, 220, 2.5, "UV"),
 ("FAB17", E.fabric_paisley_brocade, "ผ้ายกดอกลายหยดน้ำ", "Fabric", ['mage', 'healer'], 4096, 180, 0.7, "UV"),
 ("FAB18", E.fabric_tablet_band, "Trim Sheet สายคาดทอแผ่น", "Fabric", ['archer', 'sword', 'healer'], 4096, 160, 1.6, "U"),
 ("LEA10", E.leather_flat_plait, "หนังถักแบน", "Leather", ['sword', 'rogue'], 2048, 120, 3, "UV"),
 ("LEA11", E.leather_laced_eyelets, "หนังเจาะรูร้อยเชือก", "Leather", ['archer', 'rogue', 'fist'], 2048, 200, 4, "UV"),
 ("LEA12", E.leather_old_saddle, "หนังอานเก่าผิวแตกลาย", "Leather", [], 2048, 250, 1.5, "UV"),
 ("MET13", E.metal_studded_door, "เหล็กหุ้มประตูตอกหมุด", "Metal and Armor", ['tank'], 2048, 800, 30, "UV"),
 ("MET14", E.metal_mirror_plates, "เกราะแผ่นหกเหลี่ยมคล้องห่วง", "Metal and Armor", ['katana', 'spellblade'], 4096, 300, 7, "UV"),
 ("MET15", E.metal_heavy_chain, "โซ่ตีหนา", "Metal and Armor", ['tank', 'fist'], 2048, 400, 30, "UV"),
 ("MET16", E.metal_cast_pewter, "ดีบุกหล่อทราย", "Metal and Armor", ['chef'], 2048, 150, 2, "UV"),
 ("WPN11", E.weapon_knurled_grip, "ด้ามเหล็กกัดลายเพชร", "Weapons", ['fist', 'tank'], 4096, 90, 1, "U"),
 ("WPN12", E.weapon_engraved_fuller, "ใบดาบร่องกลางสลักเถาวัลย์", "Weapons", ['knight', 'sword'], 4096, 160, 3, "U"),
 ("WPN13", E.weapon_composite_horn, "คันธนูประกอบเขาสัตว์และเอ็น", "Weapons", ['archer'], 4096, 90, 2, "U"),
 ("WPN14", E.weapon_studded_club, "กระบองไม้ฝังหมุด", "Weapons", ['tank', 'fist'], 2048, 300, 12, "UV"),
 ("WOD07", E.wood_herringbone_parquet, "พื้นไม้ลายก้างปลา", "Wood", [], 2048, 1200, 5, "UV"),
 ("WOD08", E.wood_charred, "ไม้ไหม้เกรียม", "Wood", [], 2048, 400, 10, "UV"),
 ("WOD09", E.wood_barrel_staves, "ถังไม้รัดห่วงหวาย", "Wood", ['chef'], 2048, 700, 18, "UV"),
 ("STN10", E.stone_sandstone_strata, "ผาหินทรายเป็นชั้น", "Stone and Architecture", [], 2048, 2000, 80, "UV"),
 ("STN11", E.stone_terracotta_tiles, "กระเบื้องหลังคาดินเผาโค้ง", "Stone and Architecture", [], 2048, 1500, 90, "UV"),
 ("STN12", E.stone_peeling_plaster, "ปูนฉาบกะเทาะ", "Stone and Architecture", [], 2048, 2000, 40, "UV"),
 ("GRD10", E.ground_lily_pond, "บ่อบัว", "Ground and Nature", [], 2048, 3000, 60, "UV"),
 ("GRD11", E.ground_wheat_stubble, "ทุ่งตอซังข้าวสาลี", "Ground and Nature", [], 2048, 1200, 70, "UV"),
 ("GRD12", E.ground_lake_ice, "ทะเลสาบน้ำแข็ง", "Ground and Nature", [], 2048, 3000, 30, "UV"),
 ("MAG09", E.magic_hex_ward, "ม่านเวทป้องกันหกเหลี่ยม", "Magical Materials", ['mage', 'healer', 'tank'], 2048, 600, 4, "UV"),
 ("MAG10", E.magic_star_iron, "เหล็กอุกกาบาต", "Magical Materials", ['spellblade', 'katana'], 4096, 100, 0.6, "UV"),
 # ---- batch 05 (index >= 120)
 ("SKN11", G5.skin_orc_hide, "ผิวออร์คตะปุ่มตะป่ำ", "Character Skin", ['tank', 'fist'], 4096, 120, 3, "UV"),
 ("SKN12", G5.skin_shaved_scalp, "หนังศีรษะโกน", "Character Skin", ['fist'], 4096, 80, 1, "UV"),
 ("HAR08", G5.hair_fleece, "ขนแกะหยิก", "Hair and Fur", ['healer', 'chef'], 2048, 200, 8, "UV"),
 ("FAB19", G5.fabric_quilted_satin, "ผ้าแพรเย็บนวม", "Fabric", ['mage', 'healer'], 2048, 300, 8, "UV"),
 ("FAB20", G5.fabric_sashiko, "ผ้าครามเดินด้ายซาชิโกะ", "Fabric", ['katana', 'chef'], 2048, 240, 1.2, "UV"),
 ("FAB21", G5.fabric_war_banner, "ธงรบขาดวิ่น", "Fabric", ['knight', 'sword'], 2048, 600, 6, "UV"),
 ("FAB22", G5.fabric_fish_net, "ตาข่ายเชือกผูกปม", "Fabric", ['rogue', 'chef'], 2048, 350, 6, "UV"),
 ("FAB23", G5.fabric_knotted_carpet, "พรมทอมือผูกปม", "Fabric", ['mage'], 4096, 800, 6, "UV"),
 ("FAB24", G5.fabric_smocked, "ผ้าสม็อกจีบรังผึ้ง", "Fabric", ['healer', 'mage'], 2048, 250, 6, "UV"),
 ("LEA13", G5.leather_shagreen, "หนังปลากระเบน", "Leather", ['katana', 'sword'], 4096, 100, 1.5, "UV"),
 ("LEA14", G5.leather_basket_stamp, "หนังตอกลายตะกร้า", "Leather", ['archer', 'sword'], 2048, 200, 2.5, "UV"),
 ("LEA15", G5.leather_pteruges, "แถบหนังห้อยชายเกราะ", "Leather", ['sword', 'tank'], 2048, 500, 10, "UV"),
 ("MET17", G5.metal_odoshi_lamellar, "เกราะแผ่นเคลือบร้อยไหม", "Metal and Armor", ['katana'], 4096, 450, 10, "UV"),
 ("MET18", G5.metal_visor_breaths, "หน้าหมวกเหล็กเจาะช่องหายใจ", "Metal and Armor", ['knight', 'tank'], 4096, 200, 5, "UV"),
 ("MET19", G5.metal_coin_hoard, "กองเหรียญทอง", "Metal and Armor", ['rogue'], 2048, 300, 20, "UV"),
 ("MET20", G5.metal_portcullis, "ลูกกรงประตูป้อมเหล็กดัด", "Metal and Armor", ['tank'], 2048, 1600, 60, "UV"),
 ("WPN15", G5.weapon_wootz, "ใบดาบเหล็กลายน้ำวูตซ์", "Weapons", ['sword', 'spellblade'], 4096, 160, 0.6, "U"),
 ("WPN16", G5.weapon_braided_whip, "ด้ามแส้หนังถักกลม", "Weapons", ['rogue', 'fist'], 4096, 80, 2, "U"),
 ("WPN17", G5.weapon_bone_inlay_stock, "พานท้ายหน้าไม้ฝังกระดูก", "Weapons", ['archer', 'marcher'], 4096, 200, 1.5, "U"),
 ("WPN18", G5.weapon_vine_staff, "ไม้เท้าเถาวัลย์พัน", "Weapons", ['mage', 'healer'], 2048, 160, 12, "UV"),
 ("WOD10", G5.wood_wattle, "ผนังไม้สานพอกดิน", "Wood", [], 2048, 1500, 60, "UV"),
 ("WOD11", G5.wood_shingles, "หลังคาแผ่นไม้เกล็ด", "Wood", [], 2048, 1500, 40, "UV"),
 ("WOD12", G5.wood_burl, "ไม้ปุ่มลายตา", "Wood", ['mage'], 2048, 350, 0.6, "UV"),
 ("STN13", G5.stone_fossil_limestone, "หินปูนมีฟอสซิล", "Stone and Architecture", [], 2048, 800, 12, "UV"),
 ("STN14", G5.stone_knot_relief, "หินสลักลายห่วงคล้อง", "Stone and Architecture", [], 2048, 1000, 35, "UV"),
 ("STN15", G5.stone_flowstone, "หินย้อยในถ้ำ", "Stone and Architecture", [], 2048, 2000, 120, "UV"),
 ("STN16", G5.stone_dry_stack, "กำแพงหินเรียงแห้ง", "Stone and Architecture", [], 2048, 2000, 120, "UV"),
 ("GRD13", G5.ground_tracks_mud, "โคลนมีรอยเกือกม้า", "Ground and Nature", [], 2048, 2000, 60, "UV"),
 ("GRD14", G5.ground_fungi_floor, "พื้นป่าเห็ดและมอส", "Ground and Nature", [], 2048, 1000, 60, "UV"),
 ("GRD15", G5.ground_pahoehoe, "ลาวาเย็นตัวเป็นเกลียวเชือก", "Ground and Nature", [], 2048, 3000, 200, "UV"),
 # ---- batch 06 (index >= 150)
 ("SKN13", G6.skin_scarification, "ผิวลายแผลนูนประดับ", "Character Skin", ['tank', 'rogue'], 4096, 120, 2, "UV"),
 ("SKN14", G6.skin_cold_wet, "ผิวขนลุกเปียกหยดน้ำ", "Character Skin", [], 4096, 70, 1.5, "UV"),
 ("HAR09", G6.hair_horse_mane, "แผงคอม้า", "Hair and Fur", ['knight', 'marcher'], 4096, 300, 5, "UV"),
 ("HAR10", G6.hair_boar_bristle, "ขนหมูป่าแข็ง", "Hair and Fur", ['tank'], 2048, 200, 8, "UV"),
 ("FAB25", G6.fabric_ruffles, "ผ้าชีฟองระบายซ้อนชั้น", "Fabric", ['healer', 'mage'], 2048, 300, 12, "UV"),
 ("FAB26", G6.fabric_crewel, "ผ้าปักดอกด้วยไหมพรม", "Fabric", ['healer', 'chef'], 4096, 300, 3, "UV"),
 ("FAB27", G6.fabric_wrap_bandage, "ผ้าพันแผลพันไขว้", "Fabric", ['fist', 'rogue'], 2048, 160, 5, "UV"),
 ("FAB28", G6.fabric_sequin, "ผ้าเกล็ดเลื่อม", "Fabric", ['mage'], 4096, 150, 3, "UV"),
 ("FAB29", G6.fabric_frogging, "เสื้อเครื่องแบบกระดุมเชือกถัก", "Fabric", ['knight', 'marcher'], 4096, 450, 8, "UV"),
 ("LEA16", G6.leather_painted_shield, "หนังหุ้มโล่เขียนสี", "Leather", ['knight', 'sword'], 2048, 600, 3, "UV"),
 ("LEA17", G6.leather_cutwork, "หนังฉลุลายรองผ้า", "Leather", ['spellblade', 'archer'], 2048, 250, 4, "UV"),
 ("MET21", G6.metal_sabaton_lames, "แผ่นเกราะซ้อนข้อต่อ", "Metal and Armor", ['knight', 'tank'], 4096, 250, 12, "UV"),
 ("MET22", G6.metal_plated_mail, "เกราะห่วงเสริมแผ่น", "Metal and Armor", ['sword', 'spellblade'], 4096, 250, 6, "UV"),
 ("MET23", G6.metal_clockwork, "กลไกเฟือง", "Metal and Armor", ['marcher', 'mage'], 2048, 300, 20, "UV"),
 ("MET24", G6.metal_inscribed_bronze, "สำริดหล่อจารึก", "Metal and Armor", ['healer'], 2048, 400, 5, "UV"),
 ("WPN19", G6.weapon_tsuchime_cleaver, "ใบมีดครัวตีรอยค้อน", "Weapons", ['chef'], 4096, 200, 2, "U"),
 ("WPN20", G6.weapon_flame_blade, "ใบดาบคมคลื่น", "Weapons", ['spellblade', 'sword'], 4096, 400, 8, "U"),
 ("WPN21", G6.weapon_bow_serving, "สายธนูพันเชือกเคลือบขี้ผึ้ง", "Weapons", ['archer', 'marcher'], 2048, 60, 1.5, "U"),
 ("WPN22", G6.weapon_flanged_mace, "หัวตะบองครีบเหล็ก", "Weapons", ['tank', 'knight'], 2048, 300, 30, "U"),
 ("WOD13", G6.wood_deck_nailed, "พื้นกระดานตอกตะปู", "Wood", [], 2048, 1200, 12, "UV"),
 ("WOD14", G6.wood_worm_rot, "ไม้ผุมอดกิน", "Wood", [], 2048, 400, 10, "UV"),
 ("STN17", G6.stone_stained_glass, "กระจกสีเข้ากรอบตะกั่ว", "Stone and Architecture", [], 4096, 1200, 8, "UV"),
 ("STN18", G6.stone_checker_floor, "พื้นหินอ่อนลายตาหมากรุก", "Stone and Architecture", [], 2048, 2400, 8, "UV"),
 ("STN19", G6.stone_thatch_roof, "หลังคามุงฟาง", "Stone and Architecture", [], 2048, 2000, 80, "UV"),
 ("GRD16", G6.ground_river_bed, "ท้องน้ำกรวดกลมใต้น้ำ", "Ground and Nature", [], 2048, 1500, 60, "UV"),
 ("GRD17", G6.ground_ash_bones, "กองเถ้าและกระดูก", "Ground and Nature", [], 2048, 1500, 60, "UV"),
 ("GRD18", G6.ground_swamp_reeds, "บึงน้ำมีกอกก", "Ground and Nature", [], 2048, 2000, 150, "UV"),
 ("GRD19", G6.ground_fern_carpet, "พื้นป่าเฟิร์น", "Ground and Nature", [], 2048, 2000, 200, "UV"),
 ("MAG11", G6.magic_vortex, "วังวนประตูมิติ", "Magical Materials", ['mage', 'spellblade'], 2048, 1500, 100, "atlas"),
 ("MAG12", G6.magic_geode, "โพรงผลึกอเมทิสต์", "Magical Materials", ['mage'], 2048, 400, 40, "UV"),
 # ---- batch 07 (index >= 180): weapons
 ("WPN23", G7.wpn_grimoire, "ปกคัมภีร์เวทประดับอัญมณี", "Weapons", ['mage', 'spellblade'], 4096, 300, 12, "UV"),
 ("WPN24", G7.wpn_nebula_orb, "ลูกแก้วเวทเนบิวลา", "Weapons", ['mage'], 2048, 150, 1, "UV"),
 ("WPN25", G7.wpn_rune_staff, "ไม้เท้าสลักรูนเรืองแสง", "Weapons", ['mage'], 4096, 160, 5, "UV"),
 ("WPN26", G7.wpn_gem_setting, "หัวคทาฝังอัญมณีเรือนทอง", "Weapons", ['mage', 'healer'], 4096, 120, 6, "UV"),
 ("WPN27", G7.wpn_talisman, "แผ่นยันต์คาถา", "Weapons", ['mage', 'healer', 'spellblade'], 2048, 300, 3, "UV"),
 ("WPN28", G7.wpn_prayer_bell, "ระฆังมนตร์ตอกลายบัว", "Weapons", ['healer'], 2048, 200, 6, "UV"),
 ("WPN29", G7.wpn_nacre_mosaic, "คทาประดับมุก", "Weapons", ['healer', 'mage'], 4096, 140, 2, "UV"),
 ("WPN30", G7.wpn_censer, "กระถางกำยานฉลุ", "Weapons", ['healer'], 2048, 160, 6, "UV"),
 ("WPN31", G7.wpn_blossom_staff, "ไม้เท้าพฤกษาออกดอก", "Weapons", ['healer', 'mage'], 4096, 200, 10, "UV"),
 ("WPN32", G7.wpn_cast_iron, "กระทะเหล็กหล่อคร่ำน้ำมัน", "Weapons", ['chef'], 2048, 600, 20, "UV"),
 ("WPN33", G7.wpn_tenderizer, "หัวค้อนทุบเนื้อฟันพีระมิด", "Weapons", ['chef', 'tank'], 2048, 100, 8, "UV"),
 ("WPN34", G7.wpn_enamelware, "กระบวยเคลือบอีนาเมลกะเทาะ", "Weapons", ['chef'], 2048, 200, 2, "UV"),
 ("WPN35", G7.wpn_stabilised_handle, "ด้ามมีดไม้อัดเรซินฝังหมุด", "Weapons", ['chef', 'rogue'], 4096, 100, 0.5, "UV"),
 ("WPN36", G7.wpn_etched_scales, "ใบกริชกัดลายเกล็ดงู", "Weapons", ['rogue'], 4096, 100, 0.8, "UV"),
 ("WPN37", G7.wpn_shuriken, "ชุดดาวกระจาย", "Weapons", ['rogue'], 2048, 400, 8, "UV"),
 ("WPN38", G7.wpn_bandolier, "สายคาดมีดซัด", "Weapons", ['rogue', 'archer'], 4096, 400, 10, "UV"),
 ("WPN39", G7.wpn_fire_pot, "หม้อดินระเบิดเพลิงหุ้มตาข่าย", "Weapons", ['rogue', 'chef'], 2048, 300, 12, "UV"),
 ("WPN40", G7.wpn_glass_toothed, "กระบองฟันหินแก้ว", "Weapons", ['rogue', 'fist', 'sword'], 2048, 300, 14, "UV"),
 ("WPN41", G7.wpn_knuckle_plates, "สนับมือทองเหลืองติดปุ่ม", "Weapons", ['fist'], 4096, 200, 12, "UV"),
 ("WPN42", G7.wpn_lance_paint, "ด้ามทวนม้าเขียนลายเกลียว", "Weapons", ['knight'], 2048, 400, 3, "UV"),
 ("WPN43", G7.wpn_wave_inlay, "กระบังดาบเหล็กฝังลายคลื่น", "Weapons", ['katana'], 4096, 100, 1.2, "UV"),
 ("WPN44", G7.wpn_shield_boss, "โล่ครอบเหล็กกลาง", "Weapons", ['tank', 'knight', 'sword'], 2048, 900, 60, "UV"),
 ("WPN45", G7.wpn_quiver_nocks, "กระบอกลูกธนูมองจากปาก", "Weapons", ['archer', 'marcher'], 2048, 200, 25, "UV"),
 # ---- batch 08 (index >= 203): cloth and armour
 ("FAB30", G8.fab_cable_knit, "ผ้าไหมพรมถักลายเปีย", "Fabric", ['healer', 'chef'], 2048, 250, 7, "UV"),
 ("FAB31", G8.fab_houndstooth, "ผ้าลายฟันหมา", "Fabric", ['marcher', 'rogue'], 2048, 160, 0.8, "UV"),
 ("FAB32", G8.fab_boucle, "ผ้าบูเคล่ห่วงฟู", "Fabric", ['healer'], 2048, 150, 4, "UV"),
 ("FAB33", G8.fab_seersucker, "ผ้าย่นลายริ้ว", "Fabric", ['chef'], 2048, 150, 1.2, "UV"),
 ("FAB34", G8.fab_waffle, "ผ้าทอลายรังผึ้ง", "Fabric", ['chef', 'fist'], 2048, 130, 2.5, "UV"),
 ("FAB35", G8.fab_bullion, "ผ้าปักดิ้นทองขดลาย", "Fabric", ['mage', 'knight'], 4096, 200, 2.5, "UV"),
 ("FAB36", G8.fab_shibori, "ผ้ามัดย้อมชิโบริ", "Fabric", ['katana', 'fist'], 2048, 350, 4, "UV"),
 ("FAB37", G8.fab_batik, "ผ้าบาติกเขียนเทียน", "Fabric", ['healer', 'archer'], 2048, 350, 0.5, "UV"),
 ("FAB38", G8.fab_block_print, "ผ้าพิมพ์แม่พิมพ์ไม้", "Fabric", ['chef', 'archer'], 2048, 350, 0.6, "UV"),
 ("FAB39", G8.fab_moire, "ผ้าไหมลายน้ำ", "Fabric", ['mage'], 2048, 300, 0.3, "UV"),
 ("FAB40", G8.fab_candlewick, "ผ้าปักปุยเทียน", "Fabric", ['healer'], 2048, 220, 4, "UV"),
 ("FAB41", G8.fab_macrame, "เชือกถักมาคราเม่", "Fabric", ['archer', 'healer'], 2048, 300, 8, "UV"),
 ("FAB42", G8.fab_granny_square, "ผ้าโครเชต์สี่เหลี่ยม", "Fabric", ['chef', 'healer'], 2048, 300, 5, "UV"),
 ("FAB43", G8.fab_ribbon_weave, "ผ้าริบบิ้นสานขัด", "Fabric", ['spellblade', 'mage'], 2048, 160, 2, "UV"),
 ("FAB44", G8.fab_devore, "กำมะหยี่ฉลุลายใบไม้", "Fabric", ['mage', 'spellblade'], 4096, 300, 1.5, "UV"),
 ("FAB45", G8.fab_beadwork, "ผ้าทอลูกปัด", "Fabric", ['archer', 'marcher'], 4096, 130, 2, "UV"),
 ("MET25", G8.met_etched_gilt, "เกราะรมน้ำเงินกัดลายปิดทอง", "Metal and Armor", ['knight', 'spellblade'], 4096, 300, 0.8, "UV"),
 ("MET26", G8.met_star_inlay, "เหล็กฝังลวดเงินลายดาวแปดแฉก", "Metal and Armor", ['sword', 'spellblade'], 4096, 200, 0.6, "UV"),
 ("MET27", G8.met_battle_scarred, "เกราะผ่านศึก บุบ ฟัน เจาะ", "Metal and Armor", ['tank', 'knight', 'sword'], 4096, 400, 10, "UV"),
 ("MET28", G8.met_temper_colours, "เหล็กอบคืนไฟสีรุ้ง", "Metal and Armor", ['spellblade', 'katana'], 2048, 300, 0.4, "UV"),
 ("MET29", G8.met_wire_rosettes, "ลวดเงินขดลายดอก", "Metal and Armor", ['mage', 'healer'], 4096, 120, 3, "UV"),
 ("MET30", G8.met_drake_scales, "เกราะเกล็ดมังกรโลหะ", "Metal and Armor", ['tank', 'spellblade'], 4096, 300, 9, "UV"),
 ("MET31", G8.met_cloisonne, "โลหะลงยาคั่นลวด", "Metal and Armor", ['mage', 'healer'], 4096, 180, 0.8, "UV"),
 ("MET32", G8.met_perlage, "เหล็กขัดลายวงซ้อน", "Metal and Armor", ['marcher'], 2048, 120, 0.2, "UV"),
 ("MET33", G8.met_wire_gauze, "ตะแกรงลวดทอ", "Metal and Armor", ['chef', 'rogue'], 2048, 120, 2, "UV"),
 ("MET34", G8.met_patched_hull, "เกราะปะซ่อมตอกหมุด", "Metal and Armor", ['tank'], 2048, 700, 14, "UV"),
 ("MET35", G8.met_diamond_facets, "เกราะสลักเหลี่ยมเพชร", "Metal and Armor", ['knight', 'tank'], 4096, 300, 10, "UV"),
 ("MET36", G8.met_gold_leaf, "แผ่นทองเปลวหลุดร่อน", "Metal and Armor", ['healer', 'mage'], 2048, 250, 0.4, "UV"),
 ("MET37", G8.met_lead_sheet, "แผ่นตะกั่วตีพับตะเข็บ", "Metal and Armor", [], 2048, 900, 12, "UV"),
 ("MET38", G8.met_forge_scale, "เหล็กติดคราบเตาตีเหล็ก", "Metal and Armor", ['fist', 'sword'], 2048, 200, 1.5, "UV"),
 # ---- batch 09 (index >= 233): cloth and armour, categories complete
 ("FAB46", G9.fab_drawn_thread, "ผ้าขาวชักด้ายถักใยแมงมุม", "Fabric", ['healer'], 4096, 250, 1, "UV"),
 ("FAB47", G9.fab_log_cabin_quilt, "ผ้านวมต่อชิ้นลายกระท่อมซุง", "Fabric", ['chef', 'healer'], 2048, 500, 8, "UV"),
 ("FAB48", G9.fab_slashed_doublet, "เสื้อกรีดช่องโผล่ผ้าไหม", "Fabric", ['sword', 'rogue'], 4096, 250, 8, "UV"),
 ("FAB49", G9.fab_tent_canvas, "ผ้าใบกระโจมตอกตาไก่", "Fabric", ['archer'], 2048, 900, 5, "UV"),
 ("FAB50", G9.fab_moth_eaten, "ผ้าคลุมขนสัตว์เก่ามอดกิน", "Fabric", ['rogue'], 2048, 250, 2, "UV"),
 ("FAB51", G9.fab_kilim, "พรมทอคิลิมลายขั้นบันได", "Fabric", ['archer', 'mage'], 2048, 600, 4, "UV"),
 ("FAB52", G9.fab_boro, "ผ้าปะโบโระเดินเส้นด้าย", "Fabric", ['katana', 'rogue'], 4096, 400, 3, "UV"),
 ("FAB53", G9.fab_leno_mesh, "ผ้าโปร่งทอไขว้", "Fabric", ['healer', 'mage'], 2048, 60, 0.6, "UV"),
 ("FAB54", G9.fab_burnt, "ผ้าไหม้ทะลุขอบแดง", "Fabric", ['mage'], 2048, 300, 2, "UV"),
 ("FAB55", G9.fab_frozen, "ผ้าแข็งเกาะน้ำแข็ง", "Fabric", ['mage', 'spellblade'], 2048, 250, 4, "UV"),
 ("FAB56", G9.fab_straw_cape, "เสื้อคลุมฟางกันฝน", "Fabric", ['archer', 'katana'], 2048, 600, 20, "UV"),
 ("FAB57", G9.fab_tassels, "พู่ไหมประดับชาย", "Fabric", ['mage', 'knight'], 2048, 250, 10, "UV"),
 ("FAB58", G9.fab_oilskin, "ผ้าอาบน้ำมันยับ", "Fabric", ['archer', 'rogue'], 2048, 350, 5, "UV"),
 ("FAB59", G9.fab_star_organza, "ผ้าแก้วโปร่งลายกลุ่มดาว", "Fabric", ['mage', 'marcher'], 4096, 300, 0.8, "UV"),
 ("FAB60", G9.fab_trapunto, "ผ้านวมเดินเส้นนูน", "Fabric", ['knight', 'healer'], 2048, 200, 4, "UV"),
 ("MET39", G9.met_sunburst, "แผ่นอกดุนลายตะวัน", "Metal and Armor", ['healer', 'knight'], 4096, 500, 12, "UV"),
 ("MET40", G9.met_gothic_tracery, "โลหะฉลุซุ้มโกธิครองกำมะหยี่", "Metal and Armor", ['knight', 'healer'], 4096, 300, 6, "UV"),
 ("MET41", G9.met_buckled_straps, "สายรัดเกราะและหัวเข็มขัด", "Metal and Armor", ['sword', 'tank', 'fist'], 4096, 250, 8, "UV"),
 ("MET42", G9.met_roped_borders, "เกราะขอบม้วนลายเชือก", "Metal and Armor", ['knight', 'tank'], 4096, 300, 9, "UV"),
 ("MET43", G9.met_leafmail, "เกราะใบไม้โลหะซ้อน", "Metal and Armor", ['archer', 'marcher', 'spellblade'], 4096, 250, 5, "UV"),
 ("MET44", G9.met_spiked_plate, "เกราะติดหนามแหลม", "Metal and Armor", ['tank', 'fist'], 2048, 350, 40, "UV"),
 ("MET45", G9.met_frosted_steel, "เหล็กเกาะเกล็ดน้ำแข็ง", "Metal and Armor", ['spellblade', 'mage'], 2048, 200, 1, "UV"),
 ("MET46", G9.met_blackened_silver, "เงินหมองดำเหลือบสี", "Metal and Armor", ['rogue', 'mage'], 2048, 150, 0.2, "UV"),
 ("MET47", G9.met_twisted_torque, "แท่งโลหะบิดเกลียวสานขัด", "Metal and Armor", ['sword'], 4096, 120, 8, "UV"),
 ("MET48", G9.met_tortoise_plates, "เกราะแผ่นหกเหลี่ยมเย็บผ้า", "Metal and Armor", ['katana'], 4096, 200, 4, "UV"),
 ("MET49", G9.met_punched_tin, "สังกะสีตอกรูลายดาว", "Metal and Armor", ['chef'], 2048, 350, 3, "UV"),
 ("MET50", G9.met_crucible_crust, "โลหะหลอมจับผิว", "Metal and Armor", [], 2048, 250, 6, "UV"),
 # ---- batch 10 (index >= 260)
 ("SKN15", G10.skin_drowned, "ผิวศพจมน้ำเปื่อยย่น", "Character Skin", [], 4096, 60, 0.6, "UV"),
 ("SKN16", G10.skin_vampire_marbled, "ผิวแวมไพร์ซีดลายเส้นเลือด", "Character Skin", [], 4096, 60, 0.2, "UV"),
 ("SKN17", G10.skin_troll_stone, "ผิวโทรลล์แข็งเป็นหิน", "Character Skin", [], 4096, 250, 6, "UV"),
 ("SKN18", G10.skin_tattoo_knot, "ผิวสักลายเชือกถัก", "Character Skin", ['fist', 'archer'], 4096, 200, 0.2, "UV"),
 ("SKN19", G10.skin_striae, "ผิวแตกลายบนกล้ามเนื้อ", "Character Skin", ['tank', 'fist'], 4096, 120, 0.4, "UV"),
 ("SKN20", G10.skin_toad, "ผิวเผ่าคางคกต่อมนูน", "Character Skin", [], 4096, 150, 4, "UV"),
 ("SKN21", G10.skin_merfolk, "ผิวเผ่าเงือกเกล็ดละเอียด", "Character Skin", [], 4096, 120, 1, "UV"),
 ("SKN22", G10.skin_dryad, "ผิวนางไม้กลายเป็นเปลือก", "Character Skin", [], 4096, 250, 4, "UV"),
 ("SKN23", G10.skin_sunburn_peel, "ผิวไหม้แดดลอกเป็นขุย", "Character Skin", ['archer', 'sword'], 4096, 80, 0.3, "UV"),
 ("SKN24", G10.skin_stubble, "ผิวกรามมีตอเครา", "Character Skin", ['sword', 'tank'], 4096, 60, 0.5, "UV"),
 ("SKN25", G10.skin_frostbite, "ผิวน้ำแข็งกัดและตุ่มน้ำ", "Character Skin", [], 4096, 80, 1.2, "UV"),
 ("SKN26", G10.skin_infernal, "ผิวปีศาจร้าวไฟลาวา", "Character Skin", [], 4096, 200, 4, "UV"),
 ("SKN27", G10.skin_whip_scars, "ผิวหลังแผลเป็นรอยแส้", "Character Skin", ['rogue', 'fist'], 4096, 250, 2, "UV"),
 ("SKN28", G10.skin_flesh_golem, "ผิวโกเลมเนื้อเย็บต่อ", "Character Skin", [], 4096, 250, 2.5, "UV"),
 ("SKN29", G10.skin_mummy, "ผิวมัมมี่แห้งรัดเอ็น", "Character Skin", [], 4096, 150, 2.5, "UV"),
 ("SKN30", G10.skin_mana_blight, "ผิวติดเชื้อผลึกมานา", "Character Skin", ['mage'], 4096, 200, 12, "UV"),
 ("HAR11", G10.hair_bear, "ขนหมีหนาเป็นกระจุก", "Hair and Fur", ['tank'], 4096, 300, 18, "UV"),
 ("HAR12", G10.hair_long_sleek, "ผมยาวตรงหวีเรียบ", "Hair and Fur", [], 4096, 150, 2, "UV"),
 ("HAR13", G10.hair_fishtail, "ผมถักหางปลา", "Hair and Fur", [], 4096, 200, 10, "UV"),
 ("HAR14", G10.hair_wavy, "ผมลอนคลื่น", "Hair and Fur", [], 4096, 200, 6, "UV"),
 ("HAR15", G10.hair_wet, "ผมเปียกแนบผิว", "Hair and Fur", [], 4096, 150, 3, "UV"),
 ("HAR16", G10.hair_tiger, "ขนลายเสือ", "Hair and Fur", ['fist'], 4096, 350, 5, "UV"),
 ("HAR17", G10.hair_peacock, "ขนนกยูงลายตา", "Hair and Fur", ['mage', 'healer'], 4096, 400, 4, "UV"),
 ("HAR18", G10.hair_down, "ขนอ่อนนกฟู", "Hair and Fur", ['healer'], 2048, 200, 8, "UV"),
 ("HAR19", G10.hair_quills, "ขนเม่นหนามปล้อง", "Hair and Fur", ['rogue'], 4096, 250, 10, "UV"),
 ("HAR20", G10.hair_cornrows, "ผมถักติดหนังศีรษะ สวมปลอกทอง", "Hair and Fur", [], 4096, 160, 5, "UV"),
 # ---- batch 11 (index >= 286)
 ("LEA18", G11.leather_studded, "หนังตอกหมุดโดมและพีระมิด", "Leather", ['rogue', 'fist'], 4096, 250, 6, "UV"),
 ("LEA19", G11.leather_crocodile, "หนังจระเข้ท้องเกล็ดเหลี่ยม", "Leather", ['knight', 'fist'], 4096, 300, 3, "UV"),
 ("LEA20", G11.leather_python, "หนังงูหลามเกล็ดข้าวหลามตัด", "Leather", ['rogue'], 4096, 300, 1.2, "UV"),
 ("LEA21", G11.leather_elephant, "หนังสัตว์ศึกย่นหนา", "Leather", ['tank'], 4096, 400, 6, "UV"),
 ("LEA22", G11.leather_shearling, "หนังกลับบุขนแกะ", "Leather", ['archer'], 4096, 500, 12, "UV"),
 ("LEA23", G11.leather_branded, "หนังประทับตราเหล็กร้อน", "Leather", ['tank'], 4096, 500, 1.2, "UV"),
 ("LEA24", G11.leather_quilted, "หนังบุนวมลายเพชร", "Leather", ['sword', 'rogue'], 4096, 250, 7, "UV"),
 ("LEA25", G11.leather_waxed_pullup, "หนังเคลือบขี้ผึ้งรอยพับซีด", "Leather", ['archer', 'rogue'], 4096, 300, 1, "UV"),
 ("LEA26", G11.leather_molded_leaves, "หนังขึ้นรูปลายใบโอ๊ก", "Leather", ['archer'], 4096, 300, 4, "UV"),
 ("LEA27", G11.leather_point_scales, "เกราะเกล็ดหนังปลายแหลม", "Leather", ['archer', 'rogue'], 4096, 300, 6, "UV"),
 ("LEA28", G11.leather_ring_sewn, "หนังเย็บห่วงเหล็ก", "Leather", ['sword'], 4096, 250, 5, "UV"),
 ("LEA29", G11.leather_salmon, "หนังปลาแซลมอน", "Leather", [], 2048, 150, 0.8, "UV"),
 ("LEA30", G11.leather_clawed, "หนังโดนกรงเล็บฉีกและเย็บซ่อม", "Leather", ['archer', 'tank'], 4096, 350, 3, "UV"),
 ("LEA31", G11.leather_wing, "พังผืดปีกมังกร", "Leather", ['marcher'], 4096, 500, 4, "UV"),
 ("LEA32", G11.leather_banded, "เกราะแถบหนังซ้อนตอกหมุด", "Leather", ['sword', 'fist'], 4096, 350, 10, "UV"),
 ("LEA33", G11.leather_moldy, "หนังเก่าขึ้นราในสุสาน", "Leather", [], 2048, 300, 2, "UV"),
 ("LEA34", G11.leather_cowhide, "หนังวัวติดขนลายด่าง", "Leather", ['tank'], 2048, 500, 4, "UV"),
 ("LEA35", G11.leather_gathered, "หนังนิ่มรูดจีบร้อยเชือก", "Leather", ['mage', 'healer'], 2048, 250, 6, "UV"),
 ("MAG13", G11.magic_holy_script, "หินศักดิ์สิทธิ์จารึกทองเรืองแสง", "Magical Materials", ['healer'], 4096, 600, 2, "UV"),
 ("MAG14", G11.magic_lightning_glass, "แก้วสายฟ้าฟาด", "Magical Materials", ['mage', 'spellblade'], 4096, 300, 2, "UV"),
 ("MAG15", G11.magic_blood_sigil, "ตราพิธีโลหิต", "Magical Materials", ['mage'], 4096, 800, 5, "UV"),
 ("MAG16", G11.magic_alchemic_ooze, "เมือกพิษเล่นแร่แปรธาตุ", "Magical Materials", ['chef', 'rogue'], 4096, 300, 12, "UV"),
 ("MAG17", G11.magic_opal, "โอปอลเล่นไฟ", "Magical Materials", ['mage', 'spellblade'], 4096, 80, 0.6, "UV"),
 ("MAG18", G11.magic_phoenix, "ขนฟีนิกซ์คุกรุ่น", "Magical Materials", ['marcher', 'mage'], 4096, 350, 5, "UV"),
 ("MAG19", G11.magic_void_eyes, "ผิวอสูรหลายตา", "Magical Materials", [], 4096, 400, 12, "UV"),
 ("MAG20", G11.magic_clockwork, "กลไกเฟืองเวท", "Magical Materials", ['spellblade'], 4096, 300, 14, "UV"),
 ("MAG21", G11.magic_spirit_water, "น้ำพุจันทราวงแหวนรูน", "Magical Materials", ['healer'], 4096, 1200, 6, "UV"),
 ("MAG22", G11.magic_glow_gills, "ครีบเห็ดเรืองแสง", "Magical Materials", [], 4096, 400, 15, "UV"),
 ("MAG23", G11.magic_fate_web, "ใยชะตาหยดน้ำค้าง", "Magical Materials", ['mage', 'rogue'], 4096, 400, 3, "UV"),
 ("MAG24", G11.magic_ley_maze, "หินโกเลมร่องเส้นพลัง", "Magical Materials", ['tank'], 4096, 800, 12, "UV"),
 ("MAG25", G11.magic_shadow_flame, "เปลวไฟเงาดำม่วง", "Magical Materials", ['rogue', 'spellblade'], 4096, 500, 6, "UV"),
 # ---- batch 12 (index >= 317)
 ("WOD15", G12.wood_oak_bark, "เปลือกต้นโอ๊กร่องลึก", "Wood", [], 2048, 800, 40, "UV"),
 ("WOD16", G12.wood_pine_bark, "เปลือกสนเป็นแผ่นซ้อน มียาง", "Wood", [], 2048, 600, 30, "UV"),
 ("WOD17", G12.wood_wicker, "เครื่องสานหวาย", "Wood", ['chef'], 2048, 250, 10, "UV"),
 ("WOD18", G12.wood_marquetry, "ไม้ฝังลายดาวแปดแฉก", "Wood", [], 4096, 500, 0.4, "UV"),
 ("WOD19", G12.wood_log_wall, "ผนังซุงกลม", "Wood", [], 2048, 1500, 120, "UV"),
 ("WOD20", G12.wood_log_stack, "กองฟืนหน้าตัด", "Wood", [], 2048, 1200, 150, "UV"),
 ("WOD21", G12.wood_driftwood, "ไม้ลอยทะเลเกาะเพรียง", "Wood", [], 2048, 600, 14, "UV"),
 ("WOD22", G12.wood_peeling_paint, "ไม้ทาสีลอก", "Wood", [], 2048, 800, 4, "UV"),
 ("WOD23", G12.wood_linenfold, "แผงไม้สลักลายผ้าพับ", "Wood", [], 4096, 1000, 18, "UV"),
 ("WOD24", G12.wood_coffer_ceiling, "ฝ้าไม้หลุมดอกทอง", "Wood", [], 4096, 2400, 180, "UV"),
 ("WOD25", G12.wood_half_timber, "ผนังโครงไม้ปูนขาว", "Wood", [], 2048, 3000, 60, "UV"),
 ("WOD26", G12.wood_kumiko, "ฉากไม้คุมิโกะ", "Wood", ['katana'], 4096, 500, 12, "UV"),
 ("WOD27", G12.wood_chip_carved, "ไม้แกะลายดอกหกกลีบ", "Wood", ['chef'], 4096, 300, 5, "UV"),
 ("WOD28", G12.wood_palm_trunk, "ลำต้นปาล์มโคนก้านใบ", "Wood", [], 2048, 900, 50, "UV"),
 ("WOD29", G12.wood_living_weave, "ผนังต้นไม้สานเอลฟ์", "Wood", [], 4096, 1500, 120, "UV"),
 ("WOD30", G12.wood_raden, "ไม้ลงรักฝังมุก", "Wood", ['katana'], 4096, 250, 0.3, "UV"),
 ("STN20", G12.stone_cosmati, "พื้นโมเสกคอสมาติ", "Stone and Architecture", [], 4096, 1800, 3, "UV"),
 ("STN21", G12.stone_travertine, "หินทราเวอร์ทีนมีโพรง", "Stone and Architecture", [], 2048, 1500, 6, "UV"),
 ("STN22", G12.stone_flint_flushwork, "ผนังหินเหล็กไฟฝังลาย", "Stone and Architecture", [], 2048, 1200, 15, "UV"),
 ("STN23", G12.stone_herringbone_brick, "พื้นอิฐก้างปลา", "Stone and Architecture", [], 2048, 1300, 10, "UV"),
 ("STN24", G12.stone_vermiculated, "หินสลักลายหนอนไช", "Stone and Architecture", [], 4096, 1800, 40, "UV"),
 ("STN25", G12.stone_blind_tracery, "หินสลักหน้าต่างกุหลาบ", "Stone and Architecture", [], 4096, 2400, 60, "UV"),
 ("STN26", G12.stone_encaustic, "กระเบื้องยุคกลางฝังลาย", "Stone and Architecture", [], 4096, 900, 5, "UV"),
 ("STN27", G12.stone_cyclopean, "กำแพงหินใหญ่หลายเหลี่ยม", "Stone and Architecture", [], 2048, 4000, 150, "UV"),
 ("STN28", G12.stone_reticulatum, "กำแพงโรมันลายตาข่าย", "Stone and Architecture", [], 2048, 1500, 20, "UV"),
 ("STN29", G12.stone_egg_dart, "คิ้วหินลายไข่และลูกศร", "Stone and Architecture", [], 4096, 1200, 50, "UV"),
 ("STN30", G12.stone_scale_roof, "หลังคากระเบื้องหางบีเวอร์", "Stone and Architecture", [], 2048, 1600, 40, "UV"),
 ("STN31", G12.stone_zellige, "กระเบื้องเซลลิจดาวแปดแฉก", "Stone and Architecture", [], 4096, 500, 4, "UV"),
 ("STN32", G12.stone_ossuary, "กำแพงกะโหลกและกระดูก", "Stone and Architecture", [], 4096, 1400, 120, "UV"),
 ("STN33", G12.stone_glyph_wall, "กำแพงอักษรภาพสลัก", "Stone and Architecture", [], 4096, 1500, 12, "UV"),
 ("STN34", G12.stone_banded_agate, "หินโมราลายชั้น", "Stone and Architecture", ['mage'], 4096, 200, 1, "UV"),
 ("STN35", G12.stone_puddingstone, "หินกรวดมนเชื่อม", "Stone and Architecture", [], 2048, 800, 25, "UV"),
 ("STN36", G12.stone_jade_clouds, "หยกสลักลายเมฆ", "Stone and Architecture", ['katana'], 4096, 600, 15, "UV"),
 ("STN37", G12.stone_flagstone_grass, "ลานหินแตกหญ้าแทรก", "Stone and Architecture", [], 2048, 2500, 50, "UV"),
 ("STN38", G12.stone_coral_block, "กำแพงหินปะการัง", "Stone and Architecture", [], 2048, 1800, 18, "UV"),
 ("STN39", G12.stone_boasted_ashlar, "หินปราสาทรอยสิ่วและตราช่าง", "Stone and Architecture", [], 2048, 2400, 18, "UV"),
 ("STN40", G12.stone_muqarnas, "เพดานมุกัรนัสรังผึ้ง", "Stone and Architecture", [], 4096, 2000, 180, "UV"),
 # ---- batch 13 (index >= 354)
 ("GRD20", G13.ground_heather, "ทุ่งเฮเทอร์ม่วง", "Ground and Nature", [], 4096, 1200, 40, "UV"),
 ("GRD21", G13.ground_salt_flat, "ลานเกลือแผ่นเหลี่ยม", "Ground and Nature", [], 2048, 3000, 40, "UV"),
 ("GRD22", G13.ground_furrows, "แปลงไถปลูกกล้า", "Ground and Nature", [], 4096, 2500, 120, "UV"),
 ("GRD23", G13.ground_shell_beach, "หาดเปลือกหอยและสาหร่าย", "Ground and Nature", [], 4096, 800, 20, "UV"),
 ("GRD24", G13.ground_scree, "ลานหินแตกบนภูเขา", "Ground and Nature", [], 4096, 2500, 120, "UV"),
 ("GRD25", G13.ground_petal_path, "ทางเดินกลีบดอกไม้ร่วง", "Ground and Nature", ['healer'], 4096, 1000, 12, "UV"),
 ("GRD26", G13.ground_zen_gravel, "ลานกรวดคราดแบบเซน", "Ground and Nature", ['katana'], 4096, 4000, 90, "UV"),
 ("GRD27", G13.ground_brambles, "พงหนามและลูกแบล็กเบอร์รี่", "Ground and Nature", [], 4096, 1500, 90, "UV"),
 ("GRD28", G13.ground_peat_bog, "พรุมอสและหยาดน้ำค้าง", "Ground and Nature", [], 4096, 1200, 50, "UV"),
 ("GRD29", G13.ground_rimstone, "บ่อน้ำพุร้อนขั้นบันได", "Ground and Nature", [], 4096, 4000, 150, "UV"),
 ("GRD30", G13.ground_sulphur_vents, "ลานปล่องกำมะถันและโคลนเดือด", "Ground and Nature", [], 2048, 3500, 120, "UV"),
 ("GRD31", G13.ground_reef, "สวนปะการังใต้น้ำ", "Ground and Nature", [], 4096, 2000, 150, "UV"),
 ("GRD32", G13.ground_battlefield, "สมรภูมิโคลน โล่และลูกธนู", "Ground and Nature", [], 4096, 3500, 90, "UV"),
 ("GRD33", G13.ground_hoard, "กองสมบัติเหรียญและอัญมณี", "Ground and Nature", [], 4096, 600, 20, "UV"),
 ("GRD34", G13.ground_rubble, "ซากอิฐและไม้ระแนง", "Ground and Nature", [], 4096, 1800, 90, "UV"),
 ("GRD35", G13.ground_stable_straw, "พื้นคอกปูฟาง", "Ground and Nature", [], 2048, 1200, 30, "UV"),
 ("GRD36", G13.ground_desert_pavement, "ทะเลทรายกรวดเคลือบและกระดูก", "Ground and Nature", [], 4096, 1500, 35, "UV"),
 ("GRD37", G13.ground_glacier, "ธารน้ำแข็งรอยแยก", "Ground and Nature", [], 4096, 8000, 500, "UV"),
 ("GRD38", G13.ground_surf, "ฟองคลื่นซัดทราย", "Ground and Nature", [], 4096, 4000, 40, "UV"),
 ("GRD39", G13.ground_ivy, "พรมไม้เลื้อยไอวี่", "Ground and Nature", [], 4096, 1200, 50, "UV"),
 ("GRD40", G13.ground_blight, "ดินเน่าต้องคำสาป", "Ground and Nature", ['mage'], 4096, 2000, 90, "UV"),
]


def batch_of(idx):
    if idx < 180:
        return idx // 30 + 1
    starts = {7: 180, 8: 203, 9: 233, 10: 260, 11: 286, 12: 317, 13: 354}            # later batches vary in size
    return max(b for b, s in starts.items() if idx >= s)


def u8(a):
    return (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)


def save_png16(path, a):
    Image.fromarray((np.clip(a, 0, 1) * 65535 + .5).astype(np.uint16)).save(path, compress_level=6)


def compute(idx, res):
    mid, fn = M[idx][0], M[idx][1]
    tile, relief = M[idx][6], M[idx][7]
    c = Ctx(res, 4100 + idx)
    d = fn(c)
    h = np.clip(d["height"], 0, 1).astype(F)
    out = dict(
        BaseColor=np.clip(d["base"], 0, 1), Height=h,
        Normal=normal_map(h, tile, relief, directx=True),
    )
    metal = d.get("metal", np.zeros_like(h))
    out["ORM"] = np.stack([ambient_occlusion(c, h, tile, relief), np.clip(d["rough"], .04, 1),
                           np.clip(metal, 0, 1)], -1)
    ids = np.clip(np.asarray(d["ids"], F), 0, 1)
    out["Mask"] = np.stack([ids, cavity(c, h), np.zeros_like(h)], -1)   # R = material id, G = cavity
    for k, name in (("opacity", "Opacity"), ("emissive", "Emissive"), ("sss", "Subsurface")):
        if k in d:
            out[name] = np.clip(d[k], 0, 1)
    return out


def seam_score(a, axis):
    """Wrap-edge step relative to the 99th percentile of interior steps (<=1.15 passes)."""
    a = a.astype(np.float32)
    step = np.abs(a - np.roll(a, 1, axis)).mean(tuple(i for i in range(a.ndim) if i != axis))
    return float(step[0] / (np.percentile(step[1:], 99) + 1e-6))


PV = 640
ATLAS = ["BaseColor", "Normal", "ORM", "Mask", "Emissive", "Subsurface", "Opacity", "Height"]


def cache_key(idx, res):
    """Hash of everything that determines a material: its code, every helper it can reach, and its row."""
    seen, todo, parts = set(), [M[idx][1], compute, one], [repr((res, idx, M[idx][0], M[idx][2:], PV, ATLAS, batch_of(idx)))]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        parts.append(os.path.basename(inspect.getsourcefile(f)) + inspect.getsource(f))
        if inspect.isclass(f):
            names = {n for k in vars(f).values() if inspect.isfunction(k) for n in k.__code__.co_names}
            space = vars(sys.modules[f.__module__])
        else:
            codes, names = [f.__code__], set()
            while codes:                                 # include nested functions and lambdas
                k = codes.pop()
                names |= set(k.co_names)
                codes += [x for x in k.co_consts if inspect.iscode(x)]
            space = f.__globals__
        for n in names - {"batch_of", "__name__", "__file__"}:                       # its result is hashed below, not its code
            g = space.get(n)
            if (inspect.isfunction(g) or inspect.isclass(g)) and str(getattr(sys.modules.get(g.__module__), "__file__", "")).startswith(os.path.dirname(os.path.abspath(__file__))):
                todo.append(g)
            elif isinstance(g, (int, float, str, tuple, list)) and n != "M":
                parts.append(n + repr(g))
    return hashlib.sha256("\n".join(sorted(parts)).encode()).hexdigest()


def one_cached(args):
    idx, res, out_root, preview, force = args
    p, key = os.path.join(ROOT, ".cache", M[idx][0] + ".pkl"), cache_key(idx, res)
    if preview and not force and os.path.exists(p):
        with open(p, "rb") as f:
            old, entry, sig = pickle.load(f)              # written by this script only
        files = [v["file"] for v in entry["maps"].values()] + [f"preview/t/{M[idx][0]}.jpg"]
        sizes = [v["bytes"] for v in entry["maps"].values()] + [entry["preview_atlas_bytes"]]
        if old == key and all(os.path.exists(os.path.join(ROOT, x)) and os.path.getsize(os.path.join(ROOT, x)) == n for x, n in zip(files, sizes)):
            return entry, sig, True
    entry, sig = one((idx, res, out_root, preview))
    if preview:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump((key, entry, sig), f)
    return entry, sig, False


def one(args):
    idx, res, out_root, preview = args
    mid, fn, th, cat, classes, target, tile, relief, tiling = M[idx]
    maps = compute(idx, res)
    d = os.path.join(out_root, mid)
    os.makedirs(d, exist_ok=True)
    files = {}
    for name, a in maps.items():
        suffix = "Normal_DX" if name == "Normal" else name
        p = os.path.join(d, f"T_FF_{mid}_{suffix}.png")
        if name == "Height":
            save_png16(p, a)
        else:
            Image.fromarray(u8(a)).save(p, compress_level=7)
        files[name] = dict(file=os.path.relpath(p, ROOT), bytes=os.path.getsize(p), res=res)
    pv = 0
    if preview:                      # one 3x3 atlas per material: fewer requests on a phone
        atlas = Image.new("RGB", (3 * PV, 3 * PV))
        for k, name in enumerate(ATLAS):
            if name in maps:
                atlas.paste(Image.fromarray(u8(maps[name])).convert("RGB").resize((PV, PV), Image.LANCZOS),
                            ((k % 3) * PV, (k // 3) * PV))
        p = os.path.join(ROOT, "preview", "t", f"{mid}.jpg")
        atlas.save(p, quality=82, subsampling=0, optimize=True)
        pv = os.path.getsize(p)
    checks = {}
    axes = [a for a, ok in ((1, tiling in ("UV", "U")), (0, tiling == "UV")) if ok]
    s = [seam_score(maps[k], ax) for k in ("BaseColor", "Height") for ax in axes]
    checks["seam_max_ratio"] = round(max(s), 2) if s else None
    checks["seam_pass"] = bool(max(s) <= 1.15) if s else None
    lum = (maps["BaseColor"] * np.array([.2126, .7152, .0722], F)).sum(-1) * 255
    metal = maps["ORM"][..., 2]
    for label, m, lo, hi in (("dielectric", metal < .1, 25, 243), ("metal", metal > .9, 110, 255)):
        if m.mean() > .02:
            p2, p50, p98 = np.percentile(lum[m], (2, 50, 98))
            checks[f"albedo_{label}_p2_p50_p98"] = [int(p2), int(p50), int(p98)]
            checks[f"albedo_{label}_in_range"] = bool(lo <= p50 <= hi)
    # structure thumbnail for duplicate check (hue/brightness invariant)
    def thumb(a):
        t = np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize((128, 128), Image.BOX))
        return (t - t.mean()) / (t.std() + 1e-6)
    sig = (thumb(lum), thumb(maps["Height"]))
    bpp = dict(BaseColor=1, Normal=1, ORM=1, Height=.5, Mask=1, Opacity=.5, Emissive=1, Subsurface=.5)
    vram = lambda r: round(sum(bpp[n] for n in maps) * r * r * 4 / 3 / 2 ** 20, 2)
    entry = dict(
        id=mid, batch=batch_of(idx), name_th=th, category=cat, classes=classes, generator=f"{fn.__module__}.{fn.__name__}",
        seed=4100 + idx, source="Original procedural code (NumPy). No photos, scans, third-party textures or "
        "image-generation model. Code written with an AI assistant.",
        license="No third-party material included; project owner to decide licence terms.",
        delivered_res=res, target_res=target, tile_mm=tile, relief_mm=relief, tiling=tiling,
        maps=files, preview_atlas_bytes=pv, vram_mib_delivered_est=vram(res), vram_mib_target_est=vram(target),
        checks=checks, art_review="pending", unreal_test="not tested")
    return entry, sig


def spectrum(sig):
    return [np.fft.rfft2(t) for t in sig]


def similarity(a, b):
    """Peak circular cross-correlation: 1.0 = same structure (even if shifted or recoloured)."""
    return max(float(np.fft.irfft2(x * np.conj(y), s=(128, 128)).max() / 16384) for x, y in zip(a, b))


def shared_textures():
    """FX mask (R dirt clumps, G splats, B scratches, A broad) and four detail normals."""
    n = 1024
    c = Ctx(n, 999)
    r = c.fbm(9, oct=6, gain=.6, k=1) * .9 + .5
    a1, _, aid, _, _ = c.worley(11, k=2, u=c.u + .03 * c.fbm(20, k=3), v=c.v + .03 * c.fbm(20, k=4))
    g = np.clip((1 - a1 / (.15 + .35 * aid)) * 3, 0, 1) * (aid > .55)
    a2, _, bid, _, _ = c.worley(44, k=5)
    g = np.maximum(g, np.clip((1 - a2 / .2) * 3, 0, 1) * (bid > .82))
    b = c.scatter_scratches(240, .1, .0009, k=6)
    a = c.fbm(3, oct=5, k=7) * .9 + .5
    fx = u8(np.stack([r, g, b, a], -1))
    paths = [os.path.join(ROOT, "textures", "_shared", "T_FF_FXMask.png")]
    os.makedirs(os.path.dirname(paths[0]), exist_ok=True)
    Image.fromarray(fx, "RGBA").save(paths[0])
    Image.fromarray(fx, "RGBA").resize((512, 512)).save(os.path.join(ROOT, "preview", "t", "fx.png"))
    c = Ctx(512, 77)
    p, _, _, _, _ = c.worley(40, k=1)
    weave = np.where((np.floor(c.u * 48) + np.floor(c.v * 48)) % 2 == 0,
                     np.abs(np.sin(c.u * 48 * np.pi)), np.abs(np.sin(c.v * 48 * np.pi)))
    detail = dict(SkinPore=np.clip(p * 1.6, 0, 1), Weave=weave,
                  MetalMicro=c.scatter_scratches(1800, .05, .0008, k=2) * -.5 + .6,
                  StoneGrit=c.fbm(40, oct=4, gain=.7, k=3) * .5 + .5)
    for name, h in detail.items():
        Image.fromarray(u8(normal_map(h.astype(F), 20, .12))).save(
            os.path.join(ROOT, "textures", "_shared", f"T_FF_Detail_{name}_Normal_DX.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "textures"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="rebuild everything, ignore .cache")
    a = ap.parse_args()
    ids = [i for i, m in enumerate(M) if not a.only or m[0] in a.only.split(",")]
    os.makedirs(os.path.join(ROOT, "preview", "t"), exist_ok=True)
    full = not a.only and os.path.abspath(a.out) == os.path.join(ROOT, "textures")
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(one_cached, [(i, a.res, os.path.abspath(a.out), full, a.force) for i in ids]))
    print("rebuilt", [r[0]["id"] for r in res if not r[2]])
    if not full:
        print(json.dumps([r[0]["checks"] for r in res], indent=1))
        return
    shared_textures()
    entries = [r[0] for r in res]
    spec = [spectrum(r[1]) for r in res]
    pairs = sorted(((similarity(spec[i], spec[j]), entries[i]["id"], entries[j]["id"])
                    for i in range(len(res)) for j in range(i + 1, len(res))), reverse=True)
    for e in entries:
        s, x, y = next(p for p in pairs if e["id"] in p[1:])
        e["checks"]["nearest_structure"] = dict(id=y if x == e["id"] else x, similarity=round(s, 3))
    # positive control: a recoloured + shifted copy must be caught
    control = similarity(spec[0], spectrum(np.roll(t * .7, (17, 41), (0, 1)) / .7 for t in res[0][1]))
    manifest = dict(
        project="Frostfall", batch="01-13", materials=len(entries), goal=375,
        tools="Python + NumPy + SciPy + Pillow. Blender, Photoshop and Unreal Engine were NOT used.",
        packing="ORM: R=AO G=Roughness B=Metallic. Mask: R=MaterialID G=Cavity. Normal: DirectX (-Y). "
                "Height: 16-bit, also use for displacement.",
        duplicate_check=dict(method="peak circular cross-correlation of luminance and height, 128px",
                             threshold=.6, max_pair=[round(pairs[0][0], 3), pairs[0][1], pairs[0][2]],
                             pairs_over_threshold=[p[1:] for p in pairs if p[0] > .6],
                             positive_control_recolour_shift=round(control, 3)),
        items=entries)
    with open(os.path.join(ROOT, "manifest.json"), "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    with open(os.path.join(ROOT, "preview", "manifest.json"), "w") as f:
        json.dump(manifest, f, ensure_ascii=False, separators=(",", ":"))
    sheet = Image.new("RGB", (6 * 320, (len(entries) + 5) // 6 * 320))
    thumbs = Image.new("RGB", (6 * 192, (len(entries) + 5) // 6 * 192))
    for i, e in enumerate(entries):
        base = Image.open(os.path.join(ROOT, e["maps"]["BaseColor"]["file"]))
        sheet.paste(base.resize((320, 320), Image.LANCZOS), ((i % 6) * 320, (i // 6) * 320))
        thumbs.paste(base.resize((192, 192), Image.LANCZOS), ((i % 6) * 192, (i // 6) * 192))
    sheet.save(os.path.join(ROOT, "docs", "contact_sheet_basecolor.jpg"), quality=88)
    thumbs.save(os.path.join(ROOT, "preview", "t", "thumbs.jpg"), quality=82)
    bad = [e["id"] for e in entries if e["checks"]["seam_pass"] is False
           or any(v is False for k, v in e["checks"].items() if k.endswith("in_range"))]
    print("materials", len(entries), "check failures", bad)
    print("duplicate", manifest["duplicate_check"])


if __name__ == "__main__":
    main()
