"""Reproducible assistant visual triage; does not change images or model masks."""
import csv
import json
import argparse
from collections import Counter
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/work/structure_negative_labels_assistant_v1'
DETAIL = [1, 24, 56, 62, 74, 84, 100, 129, 130, 152, 154, 157]
ACCEPTED = [24, 62, 74, 84, 100, 129, 152, 154]
# N: likely normal structure; U: uncertain; D: possible photo damage/mixed;
# X: out of scope. These decisions were made by visually reviewing all 10 sheets.
DECISIONS = '''
001 U roof_edges_but_fine_print_speckles_also_selected
002 U dark_clothing_and_border
003 D right_photo_edge_marks
004 D photo_edge_and_scene_mixed
005 N stone_carving_and_ground
006 N water_and_shoreline
007 U fine_scene_texture_not_resolved
008 N metal_object_and_surface
009 N water_ripples
010 U dark_right_edge_not_resolved
011 U aged_print_and_furniture_mixed
012 D photo_edge_marks
013 U scene_and_border_mixed
014 N foliage_and_architecture
015 U stone_surface_or_photo_marks
016 N ground_and_object_texture
017 U isolated_sky_marks
018 D upper_corner_and_scene_mixed
019 U wall_mark_not_resolved
020 D right_photo_edge
021 N ground_and_architecture
022 N stone_carving
023 D central_vertical_fold_or_join
024 N terrain_and_stonework
025 N ground_texture
026 N ground_and_fence
027 N stone_statue_surface
028 N vegetation_and_terrain
029 N stone_statue_surface
030 N water_and_shore
031 U scene_and_bottom_edge_mixed
032 N foliage_and_architecture
033 N architecture_and_ground
034 N sculpture_and_rocks
035 U scene_and_dark_wall_marks
036 N faces_and_architecture
037 U sky_marks_and_scene_mixed
038 N rock_surface
039 N ground_and_caption_text
040 N vegetation_and_wall
041 N ground_and_people
042 N building_and_ground
043 N distant_people
044 D upper_edge_line_and_scene_mixed
045 N vegetation
046 N clothing_and_faces
047 N ground_and_objects
048 N people_and_architecture
049 N field_and_ground
050 N metal_object_and_table
051 N wall_and_ground
052 N terrain_and_architecture
053 U face_and_edges_not_resolved
054 D photo_edge_and_foliage_mixed
055 N masonry_and_ground
056 U wheel_surface_wear_but_isolated_white_print_spot_also_selected
057 N crops_and_field_boundaries
058 N text_and_masonry
059 U photo_edge_and_reflections
060 N boats_and_water
061 N arch_stone_and_shadows
062 N shop_sign_text
063 N architecture_and_ground
064 N sea_and_rocks
065 N roofs_and_stonework
066 N rock_surface
067 N vegetation_and_buildings
068 N textile_and_interior
069 N ground_and_carts
070 U water_and_left_edge_marks
071 N animal_and_ground
072 N building_edges
073 N rough_ground
074 N rivets_and_metal_surface
075 N ground_and_masonry
076 N vegetation_and_buildings
077 N patterned_cloth
078 U sky_and_ground_mixed
079 N bridge_and_terrain
080 N stone_carving
081 N masonry_and_ground
082 N cloud_scene_and_foreground
083 N boat_rigging
084 N foliage
085 N trees_and_street_objects
086 N workshop_objects_and_table
087 U foliage_and_photo_edges
088 N shop_objects
089 N ground_and_boats
090 N terrain_and_vegetation
091 N feathers_and_objects
092 N masonry_and_ground
093 N architecture_and_ground
094 N dirt_and_rocks
095 U diagonal_mark_needs_close_review
096 N terrain
097 N ground_and_wall
098 N masonry_and_ground
099 N carved_stone_surface
100 N foliage_and_architecture
101 N boats_and_buildings
102 N tree_and_ground
103 N roof_ornament
104 N vegetation_and_water
105 N foliage_and_caption_text
106 N foliage_and_caption_text
107 N tree_trunks
108 N scene_objects_and_ground
109 N rocky_terrain
110 N field_and_horizon
111 D upper_photo_marks_and_scene_mixed
112 N foliage_and_shoe
113 N workshop_objects
114 N rocky_terrain
115 U print_marks_or_scene
116 D edge_marks_and_scene_mixed
117 N roof_and_building
118 N paving_stones
119 U dark_cloth_details
120 N metal_object_and_table
121 N wall_and_ground
122 N foliage_and_architecture
123 N boats_and_buildings
124 N carved_text_and_stone
125 N vegetation_and_reflections
126 N pebbles_and_rocks
127 N ground_and_architecture
128 N tree_trunks_and_people
129 N eyes_and_uniform_buttons
130 U eyes_buttons_but_cheek_marks_ambiguous_on_original
131 U portrait_and_print_border_text
132 D worn_photo_border_and_clothing
133 N caption_text_and_ground
134 X illustration_not_photograph
135 D background_blemish_and_hair
136 U faces_and_clothing_details
137 N tree_branches_and_ground
138 U clothing_and_bright_background
139 N chair_decoration_and_clothing
140 N tablecloth_and_clothing
141 N vegetation
142 N clothing_and_street_structure
143 D background_blotches_and_hair
144 U face_marks_not_resolved
145 N clothing_and_interior_pattern
146 D background_marks_and_clothing
147 N vegetation
148 N suit_texture
149 N embroidery_and_clothing
150 U background_and_dress_mixed
151 U interior_texture_or_photo_damage
152 N hedge_foliage
153 N clothing_trim_and_hair
154 N facial_features
155 N face_hair_and_lace
156 U clothing_and_print_spots
157 U eyes_but_chin_mark_ambiguous_on_original
158 U backdrop_and_clothing_mixed
159 U hair_and_colored_print_marks
160 N clothing_pattern
'''

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prepare', action='store_true')
    args = ap.parse_args()
    with (OUT/'candidate_index.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if args.prepare:
        for start in range(0, len(DETAIL), 3):
            canvas = Image.new('RGB', (1040, 1620), 'white')
            draw = ImageDraw.Draw(canvas)
            for offset, idx in enumerate(DETAIL[start:start+3]):
                r=rows[idx-1]
                with Image.open(ROOT/r['clean_path']) as im:
                    clean=im.convert('RGB').resize((512,512))
                with Image.open(ROOT/r['mask_path']) as im:
                    mask=im.convert('L').resize((512,512),Image.Resampling.NEAREST)
                overlay=Image.composite(Image.new('RGB',clean.size,'red'),clean,mask.point(lambda x: 110 if x else 0))
                y=offset*540
                draw.text((4,y+4),f'{idx:03d} {r["source_id"]} | original / model candidate overlay',fill='black')
                canvas.paste(clean,(4,y+24))
                canvas.paste(overlay,(524,y+24))
            canvas.save(OUT/f'detail_review_{start//3+1:02d}.jpg',quality=95)
        print('Prepared 4 detail sheets')
        return
    parsed={}
    for line in DECISIONS.strip().splitlines():
        idx,status,note=line.split(maxsplit=2)
        assert int(idx) not in parsed
        parsed[int(idx)]=(status,note)
    assert set(parsed)==set(range(1,161)) and len(rows)==160
    split_by_path={}
    with (ROOT/'data/work/combined_damage_v1/paired_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            split_by_path.setdefault(r['clean_path'],set()).add(r['split'])
    names={'N':'normal_structure_candidate','U':'uncertain','D':'possible_photo_damage_or_mixed','X':'out_of_scope'}
    for idx,r in enumerate(rows,1):
        status,note=parsed[idx]
        r.update(assistant_label=names[status],review_note=note,reviewer='assistant_visual',
                 annotation_version='structure_assistant_v1',
                 review_stage='original_plus_overlay' if idx in DETAIL else 'contact_sheet_triage',
                 confidence='high' if idx in ACCEPTED else 'medium' if status=='N' else 'low',
                 negative_training_eligible=str(idx in ACCEPTED).lower(),
                 source_split='|'.join(sorted(split_by_path.get(r['clean_path'],set()))))
        if idx in ACCEPTED:
            assert status=='N' and r['source_split']=='train', (idx,r['source_split'])
    for filename,records in [('candidate_labels.csv',rows),('reviewed_training_negatives.csv',[r for r in rows if r['negative_training_eligible']=='true'])]:
        with (OUT/filename).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(records)
    audit=dict(reviewed_candidates=len(rows),assistant_label_counts=dict(Counter(r['assistant_label'] for r in rows)),
               detail_reviewed=len(DETAIL),training_eligible=len(ACCEPTED),training_only=True,not_human_gold=True,
               masks_are_original_algorithm_candidates_not_manually_drawn=True)
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    (OUT/'DATASET_CARD.md').write_text('''# 正常结构候选：助手标注 v1

全部 160 张候选做了拼图目视初审，12 张另看原图与半透明叠加图。标注仅针对原算法候选掩码区域，不代表整幅照片无破损。

`candidate_labels.csv` 保留全部逐项判断与理由。`reviewed_training_negatives.csv` 仅收录通过原图复查、来源属于 train 的 8 张候选。另 4 张复查发现细小印相斑点或面部细节难以判断，降为不确定。其余正常结构候选仍需更细致复核；不确定、疑似照片破损和插画不进入本次负样本清单。

照片中实物表面的石刻侵蚀、金属磨损属于场景内容，应予保留；照片介质上的折痕、污点属于待修复破损。

这是助手视觉判断形成的探索性标签，不是人工专家金标准。复用的二值掩码来自上一轮算法，未人工逐像素描边或修正，边界不能作为像素级金标准。本轮只生成标注文件，没有训练或替换模型，也没有修改照片及现有掩码。标签没有改变原有训练/验证/测试划分。
''',encoding='utf-8')
    print(json.dumps(audit,indent=2))

if __name__=='__main__':
    main()
