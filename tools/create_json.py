import os
import json
import glob
import re

def create_grouped_json_files(dng_directory, master_json_directory, output_directory):
    """
    DNGファイルに対応する情報をカメラの機種ごとにグループ化し、
    'make_model.json' という形式で集約されたJSONファイルを生成する。

    :param dng_directory: DNGファイルが格納されているディレクトリのパス
    :param master_json_directory: 複数のマスターJSONファイルが格納されているディレクトリのパス
    :param output_directory: 生成されるJSONファイルを保存するディレクトリのパス
    """
    # 1. マスターJSONファイルを読み込み、統合する
    master_data = {}
    print("マスターJSONファイルの読み込みを開始します...")
    json_files = glob.glob(os.path.join(master_json_directory, '*.json'))
    if not json_files:
        print(f"エラー: 指定されたディレクトリにJSONファイルが見つかりません: {master_json_directory}")
        return
    for json_path in json_files:
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                master_data.update(data)
        except json.JSONDecodeError:
            print(f"  - 警告: JSONの形式が正しくありません: {os.path.basename(json_path)}")
            continue
    print(f"合計 {len(json_files)} 個のマスターJSONファイルを統合しました。")

    # 2. 出力ディレクトリの確認と作成
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)
        print(f"出力ディレクトリを作成しました: {output_directory}")

    # 3. カメラ機種ごとに情報を格納するための辞書を準備
    grouped_by_camera = {}
    
    print("\nDNGファイルの処理と情報のグループ化を開始します...")
    if not os.path.isdir(dng_directory):
        print(f"エラー: DNGディレクトリが見つかりません: {dng_directory}")
        return

    processed_dng_count = 0
    for filename in os.listdir(dng_directory):
        if filename.lower().endswith('.dng'):
            base_filename_key = os.path.splitext(filename)[0]
            
            if base_filename_key in master_data:
                processed_dng_count += 1
                dng_specific_data = master_data[base_filename_key]
                
                # 4. camera情報からグループ化キーを作成
                camera_info = dng_specific_data.get("camera", {})
                make = camera_info.get("make", "UnknownMake")
                model = camera_info.get("model", "UnknownModel")
                
                # ファイル名として安全な文字列に変換
                safe_make = re.sub(r'[\\/*?:"<>|]', "", make).replace(" ", "_")
                safe_model = re.sub(r'[\\/*?:"<>|]', "", model).replace(" ", "_")
                
                group_key = f"{safe_make}_{safe_model}"
                
                # 5. グループに情報を追加
                if group_key not in grouped_by_camera:
                    grouped_by_camera[group_key] = {}
                
                grouped_by_camera[group_key][base_filename_key] = dng_specific_data
            else:
                print(f"  -> 警告: マスターデータ内にキー '{base_filename_key}' の情報が見つかりませんでした。")

    print(f"\n{processed_dng_count} 個のDNGファイルに対応する情報が見つかりました。")
    print("グループ化されたJSONファイルの書き出しを開始します...")

    # 6. グループ化されたデータをファイルに書き出す
    created_files_count = 0
    for group_key, data_to_write in grouped_by_camera.items():
        output_filename = f"{group_key}.json"
        output_path = os.path.join(output_directory, output_filename)
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data_to_write, f, ensure_ascii=False, indent=4)
            print(f"  - 作成成功: {output_filename} ({len(data_to_write)}件の画像情報)")
            created_files_count += 1
        except IOError as e:
            print(f"  - エラー: ファイルの書き込みに失敗しました: {output_path}. 詳細: {e}")

    print("\n--- 処理完了 ---")
    print(f"作成した集約JSONファイルの数 (カメラ機種の数): {created_files_count}")
    print(f"JSONファイルは次の場所に出力されました: {output_directory}")


if __name__ == '__main__':
    # --- ユーザーから指定されたパス情報 ---
    dng_folder_path = "/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/raw"
    master_json_folder_path = "/data/utsubo0/users/z-hu/MITAboveFiveK"
    output_folder_path = "/data/umihebi0/users/z-hu/AgentRAW/FiveK_Nikon/"
    
    # 関数を実行
    create_grouped_json_files(dng_folder_path, master_json_folder_path, output_folder_path)