import joblib
import numpy as np
import os

# --- CẤU HÌNH ĐƯỜNG DẪN ---
# Đảm bảo đường dẫn trỏ đúng vào thư mục chứa 3 file .pkl
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models') # Giả sử bạn để file trong thư mục models

# Tên file (phải khớp với tên bạn đã lưu lúc train)
MODEL_PATH = os.path.join(MODEL_DIR, 'career_model_rf.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')
ENCODER_PATH = os.path.join(MODEL_DIR, 'label_encoder.pkl')

class CareerPredictor:
    def __init__(self):
        """Khởi tạo: Tải 'bộ não' lên bộ nhớ"""
        print("⏳ Đang tải hệ thống gợi ý...")
        
        # Kiểm tra file tồn tại
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"❌ Không tìm thấy model tại {MODEL_PATH}. Hãy chạy train_model.py trước!")
            
        # 1. Tải Model, Scaler, Encoder
        self.model = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        self.encoder = joblib.load(ENCODER_PATH)
        print("✅ Hệ thống đã sẵn sàng dự đoán!")

    def predict(self, scores_raw, top_k=5, threshold=15):
        """
        Dự đoán nghề nghiệp từ điểm thô.
        :param scores_raw: List 8 chỉ số MI (thang 1-20)
        :param top_k: Số lượng gợi ý muốn lấy
        :param threshold: Ngưỡng lọc độ tin cậy (mặc định 15%)
        """
        # --- BƯỚC 1: TIỀN XỬ LÝ ---
        # Chuyển list thành array 2D
        input_data = np.array([scores_raw])
        
        # Chuẩn hóa (Scale) điểm thô sang thang đo model hiểu (-3 đến +3)
        input_scaled = self.scaler.transform(input_data)

        # --- BƯỚC 2: DỰ ĐOÁN (AI CHẠY) ---
        # Lấy xác suất (%) cho tất cả các nghề
        probabilities = self.model.predict_proba(input_scaled)[0]

        # --- BƯỚC 3: HẬU XỬ LÝ (LỌC KẾT QUẢ) ---
        # Lấy chỉ số (index) của top_k nghề cao nhất
        top_indices = np.argsort(probabilities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            confidence = probabilities[idx] * 100
            
            # Chỉ lấy kết quả nếu độ tin cậy > ngưỡng
            if confidence >= threshold:
                # Dịch số thành tên nghề (Dùng Encoder)
                career_name = self.encoder.inverse_transform([idx])[0]
                results.append({
                    "career": career_name,
                    "confidence": round(confidence, 2)
                })
        
        return results

# =========================================================
# PHẦN CHẠY THỬ (DEMO)
# =========================================================
if __name__ == "__main__":
    # 1. Khởi tạo bộ dự đoán
    try:
        predictor = CareerPredictor()
    except Exception as e:
        print(e)
        exit()

    # 2. Giả lập một người dùng nhập điểm (Thang 1-20)
    # Ví dụ: Giỏi Logic (19) và Hình ảnh (18), dốt Nhạc (3)
    user_scores = [15, 3, 7, 19, 18, 4, 12, 2]

    print(f"\n👤 Đầu vào (Điểm thô): {user_scores}")
    
    # 3. Gọi hàm dự đoán
    suggestions = predictor.predict(user_scores, threshold=10)

    # 4. Hiển thị kết quả
    print("\n--- 🏆 KẾT QUẢ GỢI Ý ---")
    if not suggestions:
        print("⚠️ Không tìm thấy ngành phù hợp (Độ tin cậy quá thấp).")
    else:
        for i, item in enumerate(suggestions):
            print(f"{i+1}. {item['career']} (Độ phù hợp: {item['confidence']}%)")