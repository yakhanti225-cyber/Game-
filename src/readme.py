#!/usr/bin/env python3
"""Refresh the generated part of README.md from manifest.json."""
import json, os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
m = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))
CATS = [("Character Skin", 30), ("Hair and Fur", 20), ("Fabric", 60), ("Leather", 35), ("Metal and Armor", 50),
        ("Weapons", 45), ("Wood", 30), ("Stone and Architecture", 40), ("Ground and Nature", 40), ("Magical Materials", 25)]
items, d = [e for e in m["items"] if e["batch"] != "photo"], m["duplicate_check"]
batches = max(e["batch"] for e in items)
out = [f"## ความคืบหน้าสู่ 375\n\nทำแล้ว {len(items)} วัสดุ ({batches} batch) ทุกชิ้นยังรอ Art Director ตรวจ\n\n| หมวด | ทำแล้ว | เป้า |\n|---|---|---|"]
out += [f"| {c} | {sum(e['category'] == c for e in items)} | {t} |" for c, t in CATS]
out.append("\n## การตรวจความซ้ำ\n\nเทียบโครงสร้าง luminance และ height ทุกคู่ แบบไม่สนสีและการเลื่อนตำแหน่ง เกณฑ์ติดธง > 0.6 "
           f"(ตัวอย่างควบคุมได้ {d['positive_control_recolour_shift']})\n")
names = {e["id"]: e["name_th"] for e in items}
out += [f"- {a} ({names[a]}) กับ {b} ({names[b]})" for a, b in d["pairs_over_threshold"]] or ["- ไม่มีคู่ติดธง"]
out.append("\n## รายการวัสดุ\n\n| ID | Batch | วัสดุ | เป้าความละเอียด | คลาส |\n|---|---|---|---|---|")
out += [f"| {e['id']} | {e['batch']:02d} | {e['name_th']} | {e['target_res']} | {', '.join(e['classes']) or '-'} |" for e in items]
p = os.path.join(ROOT, "README.md")
s = open(p, encoding="utf-8").read()
mark = "<!-- generated -->\n"
head = s.split(mark)[0]
open(p, "w", encoding="utf-8").write(head + mark + "\n".join(out) + "\n")
