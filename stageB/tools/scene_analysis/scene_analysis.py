import json
import os
import random
import shutil

def get_filenames_by_category(json_path, location, light):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    result = []
    for fname, info in data.items():
        categories = info.get('categories', {})
        if categories.get('location') == location and categories.get('light') == light:
            result.append(fname)
    return result, data

def copy_random_images_and_json(json_path, raw_dir, srgb_dir, out_dir, location, light, group_name, srgb_ext='.png'):
    filenames, all_data = get_filenames_by_category(json_path, location, light)
    if len(filenames) < 30:
        print(f"{group_name} グループの画像が3枚未満です。")
        return
    selected = random.sample(filenames, 30)
    os.makedirs(out_dir, exist_ok=True)
    for fname in selected:
        # rawファイル
        raw_src = os.path.join(raw_dir, fname + '.dng')
        raw_dst = os.path.join(out_dir, fname + '.dng')
        if os.path.exists(raw_src):
            shutil.copy(raw_src, raw_dst)
        else:
            print(f"rawファイルが見つかりません: {raw_src}")
        # sRGBファイル（拡張子を.pngに変更）
        srgb_src = os.path.join(srgb_dir, fname + srgb_ext)
        srgb_dst = os.path.join(out_dir, fname + srgb_ext)
        if os.path.exists(srgb_src):
            shutil.copy(srgb_src, srgb_dst)
        else:
            print(f"sRGBファイルが見つかりません: {srgb_src}")
        # json情報を個別に保存
        json_dst = os.path.join(out_dir, fname + '.json')
        with open(json_dst, 'w', encoding='utf-8') as jf:
            json.dump(all_data[fname], jf, ensure_ascii=False, indent=2)

# 各種パス
canon_json = '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/Canon_EOS_5D.json'
nikon_json = '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/Nikon_D700.json'

canon_raw = '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/raw'
canon_srgb = '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/sRGB'
nikon_raw = '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/raw'
nikon_srgb = '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/sRGB'

canon_outdoor_dir = '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/outdoor_sunsky'
canon_indoor_dir = '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/indoor_artificial'
nikon_outdoor_dir = '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/outdoor_sunsky'
nikon_indoor_dir = '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/indoor_artificial'

# Canon
copy_random_images_and_json(canon_json, canon_raw, canon_srgb, canon_outdoor_dir, 'outdoor', 'sun_sky', 'Canon outdoor/sun_sky', srgb_ext='.png')
copy_random_images_and_json(canon_json, canon_raw, canon_srgb, canon_indoor_dir, 'indoor', 'artificial', 'Canon indoor/artificial', srgb_ext='.png')

# Nikon
copy_random_images_and_json(nikon_json, nikon_raw, nikon_srgb, nikon_outdoor_dir, 'outdoor', 'sun_sky', 'Nikon outdoor/sun_sky', srgb_ext='.png')
copy_random_images_and_json(nikon_json, nikon_raw, nikon_srgb, nikon_indoor_dir, 'indoor', 'artificial', 'Nikon indoor/artificial', srgb_ext='.png')