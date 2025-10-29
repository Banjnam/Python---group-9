import os
import shutil
import random

# --- Cấu hình của bạn ---
# 1. Đường dẫn đến thư mục gốc chứa 12 classes
source_dir = "garbage_classification"  # <-- Sửa tên này thành tên thư mục của bạn

# 2. Tên thư mục bạn muốn tạo để chứa dữ liệu đã chia
base_dir = "garbage"

# 3. Tỉ lệ chia (0.8 nghĩa là 80% cho train, 20% cho test)
split_ratio = 0.8
# -------------------------

# Tạo các thư mục (nếu chưa có)
train_dir = os.path.join(base_dir, "train")
validation_dir = os.path.join(base_dir, "validation")

if os.path.exists(base_dir):
    shutil.rmtree(base_dir)  # Xóa thư mục cũ nếu đã tồn tại để làm lại

os.makedirs(train_dir, exist_ok=True)
os.makedirs(validation_dir, exist_ok=True)

print(f"Đã tạo thư mục đích: {base_dir}")

# Lấy danh sách 12 classes (tên các thư mục con)
try:
    classes = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
    print(f"Tìm thấy {len(classes)} classes: {classes}")
except FileNotFoundError:
    print(f"LỖI: Không tìm thấy thư mục nguồn '{source_dir}'. Vui lòng kiểm tra lại đường dẫn.")
    exit()

# Bắt đầu quá trình chia
for cls in classes:
    # Tạo thư mục class tương ứng trong train và test
    os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
    os.makedirs(os.path.join(validation_dir, cls), exist_ok=True)

    # Lấy đường dẫn của class nguồn
    src_class_dir = os.path.join(source_dir, cls)

    # Lấy danh sách tất cả các tệp ảnh trong class
    all_files = [f for f in os.listdir(src_class_dir) if os.path.isfile(os.path.join(src_class_dir, f))]

    # Xáo trộn danh sách tệp (quan trọng!)
    random.shuffle(all_files)

    # Tính toán điểm chia
    split_point = int(len(all_files) * split_ratio)

    # Chia danh sách tệp
    train_files = all_files[:split_point]
    validation_files = all_files[split_point:]

    # --- Sao chép tệp vào thư mục train ---
    for f in train_files:
        src_path = os.path.join(src_class_dir, f)
        dest_path = os.path.join(train_dir, cls, f)
        shutil.copyfile(src_path, dest_path)

    # --- Sao chép tệp vào thư mục test ---
    for f in validation_files:
        src_path = os.path.join(src_class_dir, f)
        dest_path = os.path.join(validation_dir, cls, f)
        shutil.copyfile(src_path, dest_path)

    print(f"Đã xử lý class '{cls}': {len(train_files)} ảnh train, {len(validation_files)} ảnh validation.")

print("\nHoàn tất! ✨")