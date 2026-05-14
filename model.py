from roboflow import Roboflow
import os
import shutil
import glob

# ===============================
# 1. Define paths
# ===============================
BASE_DIR = r"D:\crop\iit-r\pre_model"
MERGED_DIR = os.path.join(BASE_DIR, "merged_dataset")

for split in ["train", "valid", "test"]:
    os.makedirs(os.path.join(MERGED_DIR, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(MERGED_DIR, split, "labels"), exist_ok=True)

# ===============================
# 2. Roboflow API
# ===============================
API_KEY = "pqQ73orNxJSVXLQCywYS"
rf = Roboflow(api_key=API_KEY)

datasets = [
    ("sanghyun-ryu", "weed-and-crop", 1),
    ("agribot-ukthu", "weed-detection-0icvc", 1),
    ("project-5nvic", "weed-detection-0tfsj", 1),
    ("asik-bje2z", "weed-detection-ccm89", 1),
    ("nancy-singh-gwwkw", "weed-detection-q14gi", 1),
    ("weed-detection-5p39l", "weed-detection-tgwmk", 1),
    ("raya", "weed-detection-qo6ys", 1),
    ("cropweed-ip5ij", "crop-vi7cm", 1),
    ("agriculture-zrlcz", "weed-detection-wpfsw", 1),
    ("weed-detection-mdyo4", "maize-and-weed-detection", 1),
    ("classification-weed-maize-and-soyabean", "soyabean-and-weed", 1),
    ("project-2annr", "peanut-and-weed", 1),
]

download_paths = []

for ws, project, ver in datasets:
    folder_name = os.path.join(BASE_DIR, f"{project}-{ver}")
    if os.path.exists(folder_name):
        print(f"✅ Skipping download, already exists: {project}")
        download_paths.append(folder_name)
        continue

    try:
        print(f"Downloading dataset: {project}...")
        proj = rf.workspace(ws).project(project)
        dataset = proj.version(ver).download("yolov8")
        download_paths.append(dataset.location)
    except Exception as e:
        print(f"⚠️ Skipping {project}: {e}")

# ===============================
# 3. Merge datasets into one
# ===============================
for path in download_paths:
    for split in ["train", "valid", "test"]:
        img_src = glob.glob(os.path.join(path, split, "images", "*"))
        lbl_src = glob.glob(os.path.join(path, split, "labels", "*"))
        for f in img_src:
            shutil.copy(f, os.path.join(MERGED_DIR, split, "images"))
        for f in lbl_src:
            shutil.copy(f, os.path.join(MERGED_DIR, split, "labels"))

# ===============================
# 4. Create data.yaml
# ===============================
yaml_path = os.path.join(MERGED_DIR, "data.yaml")
with open(yaml_path, "w") as f:
    f.write(
f"""
train: {MERGED_DIR}/train/images
val: {MERGED_DIR}/valid/images
test: {MERGED_DIR}/test/images

nc: 2
names: ['crop', 'weed']
"""
)
print("✅ YAML created at:", yaml_path)

# ===============================
# 5. Train YOLOv8 model (terminal command)
# ===============================
print("\nRun this in your terminal to start training:")
print(f'python -m ultralytics yolo detect train model=yolov8s.pt data="{yaml_path}" epochs=200 imgsz=640 batch=16 project="{BASE_DIR}" name="weed_detection"')
print("\nAfter training, best model will be at:")
print(os.path.join(BASE_DIR, "weed_detection", "weights", "best.pt"))
