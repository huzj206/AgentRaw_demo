import numpy as np
import matplotlib.pyplot as plt
import glob
import os
import subprocess
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# サンプリング点数をここで一括管理
N_GRID = 10  # 必要に応じて変更

def get_white_level(dng_path):
    cmd = ['exiftool', '-WhiteLevel', '-n', dng_path]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for line in result.stdout.split('\n'):
        if 'White Level' in line:
            return float(line.split(':')[-1].strip())
    return 16383.0  # デフォルト値

def grid_sample_points(rgb, n_grid=N_GRID):
    H, W, _ = rgb.shape
    xs = np.linspace(0, W-1, n_grid).astype(int)
    ys = np.linspace(0, H-1, n_grid).astype(int)
    points = []
    for y in ys:
        for x in xs:
            points.append(rgb[y, x])
    return np.array(points)

def collect_points(npy_list, n_grid=N_GRID):
    all_points = []
    for npy_path in npy_list:
        dng_path = npy_path.replace('_demosaic.npy', '.dng')
        wl = get_white_level(dng_path)
        rgb = np.load(npy_path)
        rgb_norm = np.clip(rgb.astype(np.float32) / wl, 0, 1)
        points_sample = grid_sample_points(rgb_norm, n_grid=n_grid)
        all_points.append(points_sample)
    if all_points:
        return np.concatenate(all_points, axis=0)
    else:
        return np.zeros((0,3))

def plot_all_rgb_points(ax, npy_list, color, label, n_grid=N_GRID):
    for npy_path in npy_list:
        dng_path = npy_path.replace('_demosaic.npy', '.dng')
        wl = get_white_level(dng_path)
        rgb = np.load(npy_path)
        rgb_norm = np.clip(rgb.astype(np.float32) / wl, 0, 1)
        points_sample = grid_sample_points(rgb_norm, n_grid=n_grid)
        ax.scatter(points_sample[:,0], points_sample[:,1], points_sample[:,2], c=color, s=20, alpha=0.7, label=None)
    ax.scatter([], [], [], c=color, s=20, alpha=0.7, label=label)

def plot_and_save_3d(npy_list1, npy_list2, color1, color2, label1, label2, title, output_path):
    points1 = collect_points(npy_list1, n_grid=N_GRID)
    points2 = collect_points(npy_list2, n_grid=N_GRID)
    X = np.vstack([points1, points2])
    y = np.array([0]*len(points1) + [1]*len(points2))
    if len(points1) > 1 and len(points2) > 1:
        sil_score = silhouette_score(X, y)
    else:
        sil_score = np.nan
    print(f'[{title}] Silhouette Score (3D): {sil_score:.4f}')
    fig = plt.figure(figsize=(8,8))
    ax = fig.add_subplot(111, projection='3d')
    plot_all_rgb_points(ax, npy_list1, color=color1, label=label1, n_grid=N_GRID)
    plot_all_rgb_points(ax, npy_list2, color=color2, label=label2, n_grid=N_GRID)
    ax.set_xlabel('R')
    ax.set_ylabel('G')
    ax.set_zlabel('B')
    ax.set_title(f'{title}\nSilhouette Score (3D): {sil_score:.4f}')
    ax.legend()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f'保存しました: {output_path}')

def plot_and_save_2d(npy_list1, npy_list2, color1, color2, label1, label2, title, output_path):
    points1 = collect_points(npy_list1, n_grid=N_GRID)
    points2 = collect_points(npy_list2, n_grid=N_GRID)
    X = np.vstack([points1, points2])
    y = np.array([0]*len(points1) + [1]*len(points2))
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X)
    if len(points1) > 1 and len(points2) > 1:
        sil_score = silhouette_score(X_2d, y)
    else:
        sil_score = np.nan
    print(f'[{title}] Silhouette Score (2D): {sil_score:.4f}')
    plt.figure(figsize=(8,8))
    plt.scatter(X_2d[:len(points1),0], X_2d[:len(points1),1], c=color1, s=20, alpha=0.7, label=label1)
    plt.scatter(X_2d[len(points1):,0], X_2d[len(points1):,1], c=color2, s=20, alpha=0.7, label=label2)
    plt.xlabel('PCA1')
    plt.ylabel('PCA2')
    plt.title(f'{title}\nSilhouette Score (2D): {sil_score:.4f}')
    plt.legend()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f'保存しました: {output_path}')

# ディレクトリパス
canon_indoor = '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/indoor_artificial'
canon_outdoor = '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Canon/outdoor_sunsky'
nikon_indoor = '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/indoor_artificial'
nikon_outdoor = '/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/outdoor_sunsky'

canon_indoor_npy = glob.glob(os.path.join(canon_indoor, '*_demosaic.npy'))
canon_outdoor_npy = glob.glob(os.path.join(canon_outdoor, '*_demosaic.npy'))
nikon_indoor_npy = glob.glob(os.path.join(nikon_indoor, '*_demosaic.npy'))
nikon_outdoor_npy = glob.glob(os.path.join(nikon_outdoor, '*_demosaic.npy'))

# 1. 不同相机 相同场景（indoor/artificial）
plot_and_save_3d(
    canon_indoor_npy, nikon_indoor_npy,
    color1='blue', color2='red',
    label1='Canon indoor/artificial', label2='Nikon indoor/artificial',
    title='RGB 3D: Canon vs Nikon (indoor/artificial)',
    output_path='./rgb_scatter3d_canon_vs_nikon_indoor.png'
)
plot_and_save_2d(
    canon_indoor_npy, nikon_indoor_npy,
    color1='blue', color2='red',
    label1='Canon indoor/artificial', label2='Nikon indoor/artificial',
    title='RGB 2D: Canon vs Nikon (indoor/artificial)',
    output_path='./rgb_scatter2d_canon_vs_nikon_indoor.png'
)

# 2. 不同相机 相同场景（outdoor/sunsky）
plot_and_save_3d(
    canon_outdoor_npy, nikon_outdoor_npy,
    color1='blue', color2='red',
    label1='Canon outdoor/sunsky', label2='Nikon outdoor/sunsky',
    title='RGB 3D: Canon vs Nikon (outdoor/sunsky)',
    output_path='./rgb_scatter3d_canon_vs_nikon_outdoor.png'
)
plot_and_save_2d(
    canon_outdoor_npy, nikon_outdoor_npy,
    color1='blue', color2='red',
    label1='Canon outdoor/sunsky', label2='Nikon outdoor/sunsky',
    title='RGB 2D: Canon vs Nikon (outdoor/sunsky)',
    output_path='./rgb_scatter2d_canon_vs_nikon_outdoor.png'
)

# 3. 相同相机 不同场景（Canon）
plot_and_save_3d(
    canon_indoor_npy, canon_outdoor_npy,
    color1='blue', color2='green',
    label1='Canon indoor/artificial', label2='Canon outdoor/sunsky',
    title='RGB 3D: Canon (indoor/artificial vs outdoor/sunsky)',
    output_path='./rgb_scatter3d_canon_indoor_vs_outdoor.png'
)
plot_and_save_2d(
    canon_indoor_npy, canon_outdoor_npy,
    color1='blue', color2='green',
    label1='Canon indoor/artificial', label2='Canon outdoor/sunsky',
    title='RGB 2D: Canon (indoor/artificial vs outdoor/sunsky)',
    output_path='./rgb_scatter2d_canon_indoor_vs_outdoor.png'
)

# 4. 相同相机 不同场景（Nikon）
plot_and_save_3d(
    nikon_indoor_npy, nikon_outdoor_npy,
    color1='red', color2='orange',
    label1='Nikon indoor/artificial', label2='Nikon outdoor/sunsky',
    title='RGB 3D: Nikon (indoor/artificial vs outdoor/sunsky)',
    output_path='./rgb_scatter3d_nikon_indoor_vs_outdoor.png'
)
plot_and_save_2d(
    nikon_indoor_npy, nikon_outdoor_npy,
    color1='red', color2='orange',
    label1='Nikon indoor/artificial', label2='Nikon outdoor/sunsky',
    title='RGB 2D: Nikon (indoor/artificial vs outdoor/sunsky)',
    output_path='./rgb_scatter2d_nikon_indoor_vs_outdoor.png'
)