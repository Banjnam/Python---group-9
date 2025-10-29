import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Nếu bạn muốn dùng PIL (Pillow) thay vì keras.preprocessing,
# bạn cần import: from PIL import Image

# =================================================================
# !!! CẤU HÌNH BẮT BUỘC !!!
# Bạn PHẢI thay đổi các giá trị này cho đúng với mô hình của bạn
# =================================================================

# 1. Kích thước ảnh mà mô hình của bạn yêu cầu lúc training
# Ví dụ: (224, 224), (150, 150), (64, 64)...
IMG_HEIGHT = 224
IMG_WIDTH = 224

# 2. Danh sách tên các lớp (categories) của bạn
# THỨ TỰ PHẢI KHỚP VỚI THỨ TỰ LÚC BẠN TRAIN MODEL
# Ví dụ: Nếu 'cardboard' là 0, 'glass' là 1, ...
# CLASS_NAMES = ['metal', 'white-glass', 'biological', 'paper', 'brown-glass', 'battery', 'trash', 'cardboard', 'shoes', 'clothes', 'plastic', 'green-glass']
CLASS_NAMES = ['battery', 'biological', 'brown-glass', 'cardboard', 'clothes', 'green-glass', 'metal', 'paper', 'plastic', 'shoes', 'trash', 'white-glass']

# (Đây là ví dụ cho mô hình phân loại rác, bạn hãy thay bằng tên lớp của mình)

# 3. Tải mô hình của bạn
# Tốt nhất nên tải mô hình một lần bên ngoài hàm
try:
    model = tf.keras.models.load_model('garbage_classification_model.h5')
    print("Tải mô hình 'garbage_classification_model.h5' thành công!")
except Exception as e:
    print(f"Lỗi khi tải mô hình: {e}")
    print("Vui lòng đảm bảo tệp .h5 tồn tại và bạn đã cài đặt h5py (pip install h5py)")
    model = None


# =================================================================

def predict_image(image_path, model, img_height, img_width, class_names):
    """
    Hàm dự đoán một ảnh sử dụng mô hình Keras đã tải.

    Args:
        image_path (str): Đường dẫn đến tệp ảnh.
        model (tf.keras.Model): Mô hình Keras đã được tải.
        img_height (int): Chiều cao ảnh mong đợi của mô hình.
        img_width (int): Chiều rộng ảnh mong đợi của mô hình.
        class_names (list): Danh sách tên các lớp.

    Returns:
        tuple: (predicted_class, confidence)
               hoặc (None, None) nếu có lỗi.
    """
    if model is None:
        print("Mô hình chưa được tải. Không thể dự đoán.")
        return None, None

    try:
        # --- 1. Tải và xử lý ảnh đầu vào ---

        # Tải ảnh từ đường dẫn và resize về kích thước mô hình yêu cầu
        img = image.load_img(image_path, target_size=(img_height, img_width))

        # Chuyển ảnh (PIL) thành một mảng NumPy (shape: [height, width, 3])
        img_array = image.img_to_array(img)

        # --- 2. Chuẩn hóa (Normalization) ---
        # BƯỚC NÀY CỰC KỲ QUAN TRỌNG
        # Bạn phải chuẩn hóa ảnh giống hệt như lúc bạn train mô hình.
        # Ví dụ phổ biến nhất là chia cho 255.0 (nếu bạn dùng rescale=1./255)
        img_array = img_array / 255.0

        # --- 3. Thêm chiều Batch ---
        # Mô hình mong đợi một "lô" (batch) ảnh, không phải 1 ảnh đơn lẻ.
        # Chúng ta cần mở rộng mảng từ [height, width, 3] -> [1, height, width, 3]
        img_batch = np.expand_dims(img_array, axis=0)

        # --- 4. Thực hiện dự đoán ---
        predictions = model.predict(img_batch)

        # predictions sẽ là một mảng 2D, ví dụ: [[0.1, 0.05, 0.8, 0.05]]

        # --- 5. Giải mã kết quả ---

        # Lấy chỉ số (index) của lớp có xác suất cao nhất
        predicted_index = np.argmax(predictions[0])

        # Lấy tên lớp tương ứng từ chỉ số đó
        predicted_class = class_names[predicted_index]

        # Lấy độ tin cậy (xác suất) của lớp đó
        confidence = np.max(predictions[0]) * 100

        return predicted_class, confidence

    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy tệp ảnh tại '{image_path}'")
        return None, None
    except Exception as e:
        print(f"Lỗi trong quá trình dự đoán: {e}")
        return None, None


# =================================================================
# --- CÁCH SỬ DỤNG HÀM ---
# =================================================================

if model:
    while True:
        path_to_your_image = input("Enter image's path (enter '0' to exit): ")
        if path_to_your_image == '0':
            break

        predicted_label, confidence_score = predict_image(
            path_to_your_image,
            model,
            IMG_HEIGHT,
            IMG_WIDTH,
            CLASS_NAMES
        )

        if predicted_label:
            print(f"========================================")
            print(f"Ảnh: {path_to_your_image}")
            print(f"==> Dự đoán: {predicted_label}")
            print(f"==> Độ tin cậy: {confidence_score:.2f} %")
            print(f"========================================")