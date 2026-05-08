import cv2
import os
import time
import requests
from ultralytics import YOLO
from deepface import DeepFace
from dotenv import load_dotenv

load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

def send_telegram_photo(photo_path, caption):
    """Telegram API kullanarak fotoğraflı bildirim gönderir."""

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    
    try:
        with open(photo_path, 'rb') as photo:
            payload = {'chat_id': TELEGRAM_CHAT_ID, 'caption': caption}
            files = {'photo': photo}
            response = requests.post(url, data=payload, files=files)
            
            if response.status_code == 200:
                print("📲 TELEGRAM BİLDİRİMİ GÖNDERİLDİ!")
            else:
                print(f"⚠️ Telegram İletim Hatası: {response.text}")
    except Exception as e:
        print(f"⚠️ Telegram İstek Hatası: {e}")

# Veritabanında (known_faces) hiç etiketlenmiş fotoğraf olup olmadığını kontrol eden fonksiyon
def has_known_faces(db_path):
    for root, dirs, files in os.walk(db_path):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                return True
    return False

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

def main():
    unlabeled_dir = "unlabeled_faces"
    db_path = "known_faces"
    
    os.makedirs(unlabeled_dir, exist_ok=True)
    os.makedirs(db_path, exist_ok=True)

    pkl_path = os.path.join(db_path, "representations_vgg_face.pkl")
    if os.path.exists(pkl_path):
        os.remove(pkl_path)
        print("Eski yüz önbelleği temizlendi, veritabanı güncelleniyor...")

    RTSP_URL = os.getenv("RTSP_URL")

    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(RTSP_URL) 
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)  # Daha düşük gecikme için buffer boyutunu küçült

    if not cap.isOpened():
        print("Kamera açılamadı!")
        return

    print("Sistem başlatıldı. Çıkmak için 'q' tuşuna basın.")
    
    last_process_time = 0 
    cooldown_seconds = 3 # Yüz işleme bekleme süresi
    
    last_telegram_time = 0
    telegram_cooldown = 30 # Aynı yabancı için 30 saniyede bir bildirim atar

    retry_count = 0
    max_retries = 30

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Kare alınamadı, kamera bağlantısını kontrol edin.")
            retry_count += 1
            time.sleep(0.1)
            
            if retry_count > max_retries:
                print("Kamera bağlantısı koptu. Yeniden deneniyor")
                cap.release()
                cap = cv2.VideoCapture(RTSP_URL)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
                retry_count = 0
                time.sleep(1)
            continue

        retry_count = 0

        results = model(frame, device="mps", classes=[0], conf=0.7, verbose=False)
        annotated_frame = results[0].plot()

        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                current_time = time.time()
                
                if current_time - last_process_time > cooldown_seconds:
                    cropped_person = frame[y1:y2, x1:x2]
                    db_has_faces = has_known_faces(db_path)
                    
                    if db_has_faces:
                        try:
                            dfs = DeepFace.find(img_path=cropped_person, db_path=db_path, enforce_detection=False, silent=True)
                            
                            if len(dfs) > 0 and not dfs[0].empty:
                                identity = dfs[0].iloc[0]["identity"]
                                name = os.path.basename(os.path.dirname(identity))
                                print(f"[+] TANINDI: {name} - Sistem güvende.")
                            else:
                                filename = f"{unlabeled_dir}/yabanci_{int(current_time)}.jpg"
                                cv2.imwrite(filename, cropped_person)
                                print(f"[!] YABANCI TESPİT EDİLDİ! Kaydedildi: {filename}")
                                
                                # Yabancıysa ve telegram bekleme süresi dolmuşsa mesaj at
                                if current_time - last_telegram_time > telegram_cooldown:
                                    send_telegram_photo(filename, "🚨 DİKKAT: Kamerada tanınmayan biri tespit edildi!")
                                    last_telegram_time = current_time

                        except Exception as e:
                            print(f"Yüz tanıma hatası (Görüntü net olmayabilir): {e}")
                    else:
                        filename = f"{unlabeled_dir}/yabanci_{int(current_time)}.jpg"
                        cv2.imwrite(filename, cropped_person)
                        print(f"[*] Veritabanı boş. Yüz kaydedildi: {filename}")
                        
                        # Veritabanı boşken herkes yabancıdır, mesaj at
                        if current_time - last_telegram_time > telegram_cooldown:
                            send_telegram_photo(filename, "🚨 DİKKAT: Kamerada biri var! (Veritabanı boş olduğu için yabancı kabul edildi)")
                            last_telegram_time = current_time

                    last_process_time = current_time

        cv2.imshow("M1 AI Guvenlik Kamerasi", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()