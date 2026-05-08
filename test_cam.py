import cv2
import os

# OpenCV'nin RTSP'yi TCP üzerinden çekmesini zorluyoruz (Daha stabil bağlantı için)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# İstediğin kameranın kanal numarasına göre son kısmı değiştir (Örn: D11 için 1101)
RTSP_URL = "rtsp://admin:obimikel12@192.168.1.2:554/Streaming/Channels/1101"

print(f"Bağlantı deneniyor: {RTSP_URL}")
cap = cv2.VideoCapture(RTSP_URL)

if not cap.isOpened():
    print("❌ HATA: Kameraya bağlanılamadı.")
else:
    print("✅ BAŞARILI: Kameraya bağlantı kuruldu!")
    
    ret, frame = cap.read()
    if ret:
        print("✅ BAŞARILI: Görüntü kareleri başarıyla okunabiliyor.")
        # Görüntüyü bir saniyeliğine ekranda test edelim
        cv2.imshow("Test Gorus", frame)
        cv2.waitKey(5000) # 3 saniye ekranda tutup kapatır
    else:
        print("⚠️ UYARI: Bağlantı kuruldu ama görüntü okunamadı.")

cap.release()
cv2.destroyAllWindows()