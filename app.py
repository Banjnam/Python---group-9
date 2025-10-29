from flask import Flask, request, render_template, url_for
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import base64
from io import BytesIO
import os 

app = Flask(__name__)

# === CẤU HÌNH ĐỒNG NHẤT VỚI NHÓM AI ===

# 1. Tải mô hình (.h5)
try:
    model = load_model('garbage_classification_model.h5')
    print("Tải model 'garbage_classification_model.h5' thành công!")
except Exception as e:
    print(f"LỖI: Không thể tải model. Đảm bảo tệp .h5 nằm cùng thư mục. Lỗi: {e}")
    model = None

# 2. Danh sách 12 lớp (từ Tệp 4 - train_model.py)
CLASS_NAMES = ['battery', 'biological', 'brown-glass', 'cardboard', 'clothes', 
               'green-glass', 'metal', 'paper', 'plastic', 'shoes', 'trash', 'white-glass']

# 3. Kích thước ảnh (từ Tệp 4 - train_model.py)
IMG_SIZE = 224

# === HẾT CẤU HÌNH ===


def prepare_image(img):
    """Tiền xử lý ảnh thô (PIL) về đúng định dạng cho model"""
    # 1. Resize về (224, 224)
    img = img.resize((IMG_SIZE, IMG_SIZE))
    # 2. Chuyển thành mảng NumPy
    img_array = np.array(img)
    # 3. Chuẩn hóa (Giống hệt Tệp 4, rescale=1./255)
    img_array = img_array / 255.0
    # 4. Thêm chiều batch (1, 224, 224, 3)
    img_array = np.expand_dims(img_array, 0)
    return img_array

# === ROUTE 1: Trang chính ===
@app.route('/', methods=['GET', 'POST'])
def home():
    label = None
    confidence = None
    img_data = None 

    if request.method == 'POST':
        file = request.files.get('file')
        
        if file and model: 
            try:
                img = Image.open(file.stream).convert('RGB')
                img_array = prepare_image(img)
                predictions = model.predict(img_array)
                
                pred_index = np.argmax(predictions)
                label = CLASS_NAMES[pred_index]
                confidence = f"{predictions[0][pred_index] * 100:.2f}" 

                buffered = BytesIO()
                img.save(buffered, format="JPEG")
                img_data = "data:image/jpeg;base64," + base64.b64encode(buffered.getvalue()).decode()

            except Exception as e:
                print(f"Lỗi khi dự đoán: {e}")
                label = "Lỗi xử lý ảnh"

    return render_template('index.html', label=label, confidence=confidence, img_data=img_data)

# === ROUTE 2: About Model (ĐÃ SỬA TIẾNG VIỆT) ===
@app.route('/about_model')
def about_model():
    plot_filename = 'training_plot.png' 
    plot_path_check = os.path.join(app.static_folder, plot_filename)
    plot_url = url_for('static', filename=plot_filename) if os.path.exists(plot_path_check) else None

    # --- ĐÃ SỬA TIẾNG VIỆT ---
    model_info = {
        "dataset_size": "Bộ dữ liệu Kaggle (mostafaabla/garbage-classification)",
        "classes": CLASS_NAMES, 
        "architecture": "Mạng CNN tùy chỉnh (Theo Tệp 4 - train_model.py)"
    }
    # -------------------------

    return render_template(
        'about_model.html',
        model_info=model_info,
        plot_url=plot_url
    )

# === ROUTE 3: About Us (Giữ nguyên theo file của bạn) ===
@app.route('/about_us')
def about_us():
    members = [
        {"name": "Trần Hoàng Nam", "id": "B23DCCN591", "image": "hoangnam.png"},
        {"name": "Nguyễn Tiến Giang", "id": "B23DCCN256", "image": "giang.png"},
        {"name": "Nguyễn Văn Khiêm", "id": "B23DCCN435", "image": "khiem.png"},
        {"name": "Đào Trung Hiếu", "id": "B23DCCN298", "image": "hieu.png"},
        {"name": "Khuất Văn Nam", "id": "B23DCCN577", "image": "khuatnam.png"},
    ]

    return render_template('about_us.html', members=members)

# === CHẠY ỨNG DỤNG ===
if __name__ == "__main__":
    app.run(debug=True)