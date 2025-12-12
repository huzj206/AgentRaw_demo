import rawpy
import numpy as np
import imageio.v2 as imageio
import subprocess
import os
import glob

def analyze_exiftool(raw_path):
    cmd = [
        'exiftool',
        '-BayerPattern',
        '-BlackLevel',
        '-WhiteLevel',
        raw_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    print(f'\n{os.path.basename(raw_path)} のexiftool情報:')
    print(result.stdout)

def simple_demosaic_and_save(raw_path):
    with rawpy.imread(raw_path) as raw:
        bayer = raw.raw_image_visible
        H, W = bayer.shape

        print(f'\n{os.path.basename(raw_path)} Bayer RAW 左上5x5画素値:')
        print(bayer[:5, :5])

        pattern = raw.raw_pattern
        print(f'Bayer pattern: {pattern}')

        # 2x2ブロックごとに各色抽出
        R = bayer[0::2, 0::2]
        G1 = bayer[0::2, 1::2]
        G2 = bayer[1::2, 0::2]
        B = bayer[1::2, 1::2]
        G = ((G1.astype(np.float32) + G2.astype(np.float32)) / 2).astype(bayer.dtype)
        rgb = np.stack([R, G, B], axis=-1)  # (H/2, W/2, 3)

        print('RGB RAW 左上2x2画素値:')
        for i in range(2):
            for j in range(2):
                print(f'({i},{j}): R={R[i,j]}, G={G[i,j]}, B={B[i,j]}')

        # 0-1正規化して可視化用png作成
        rgb_vis = rgb.astype(np.float32)
        rgb_vis -= rgb_vis.min()
        rgb_vis /= (rgb_vis.max() + 1e-8)
        rgb_vis = (rgb_vis * 255).clip(0, 255).astype(np.uint8)

        # 保存パス
        base = os.path.splitext(raw_path)[0]
        png_path = base + '_demosaic.png'
        npy_path = base + '_demosaic.npy'

        imageio.imwrite(png_path, rgb_vis)
        np.save(npy_path, rgb)

        print(f'保存: {png_path}, {npy_path}')

# 対象ディレクトリ
target_dirs = [
    '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/indoor_artificial',
    '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/outdoor_sunsky',
    '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/indoor_artificial',
    '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/outdoor_sunsky'
]

for d in target_dirs:
    dng_files = glob.glob(os.path.join(d, '*.dng'))
    for raw_path in dng_files:
        analyze_exiftool(raw_path)
        simple_demosaic_and_save(raw_path)