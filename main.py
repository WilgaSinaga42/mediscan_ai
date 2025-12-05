import cv2
import math
from ultralytics import YOLO

# --- 1. KONFIGURASI MODEL & DATABASE ---

# Load model hasil training Anda.
# PENTING: File 'best.pt' harus ada di folder yang sama dengan main.py
print("Memuat model... Mohon tunggu.")
try:
    # Kita paksa menggunakan GPU (cuda) agar FPS tinggi & tidak lag
    model = YOLO("best.pt").to("cuda")
    print("Model berhasil dimuat ke GPU (RTX 2050)!")
except Exception as e:
    print(f"Gagal memuat ke GPU, beralih ke CPU. Error: {e}")
    model = YOLO("best.pt")

# Database Informasi Obat (Mapping Nama -> Fungsi)
# Kunci (Key) harus SAMA PERSIS dengan nama class saat training
info_obat = {
    "Antangin": "Masuk Angin & Mual (Herbal)",
    "Bodrex": "Sakit Kepala & Demam",
    "Decolgen": "Flu & Batuk",
    "Diatabs": "Mengatasi Diare",
    "Enervon-C": "Vitamin C & Daya Tahan Tubuh",
    "Mixagrip": "Meredakan Gejala Flu",
    "Oskadon": "Sakit Kepala & Nyeri Otot",
    "Paramex": "Sakit Kepala & Sakit Gigi",
    "Pilkita": "Pegal Linu & Capek (Herbal)",
    "Tolak Angin": "Masuk Angin, Kembung & Meriang"
}

# --- 2. SETUP WEBCAM ---
cap = cv2.VideoCapture(0) # 0 = Webcam default laptop
cap.set(3, 1280) # Lebar Resolusi (Turunkan ke 640 jika terasa berat)
cap.set(4, 720)  # Tinggi Resolusi

# Warna Tampilan (B, G, R)
COLOR_BOX = (0, 255, 0)      # Hijau (Kotak Deteksi)
COLOR_TEXT_BG = (0, 0, 0)    # Hitam (Background Teks)
COLOR_TEXT = (255, 255, 255) # Putih (Tulisan)

print("Aplikasi Mulai! Arahkan obat ke kamera. Tekan 'q' untuk keluar.")

# --- 3. LOOP UTAMA (REALTIME) ---
while True:
    success, img = cap.read()
    if not success:
        print("Gagal membaca kamera/Webcam tertutup.")
        break

    # Proses Deteksi (Stream=True agar lebih cepat)
    results = model(img, stream=True, verbose=False)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            # A. Koordinat Kotak
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # B. Confidence (Tingkat Keyakinan)
            conf = math.ceil((box.conf[0] * 100)) / 100

            # C. Class Name
            cls_id = int(box.cls[0])
            
            # Cek agar tidak error jika index class aneh
            if cls_id < len(model.names):
                nama_obat = model.names[cls_id]
            else:
                nama_obat = "Unknown"

            # --- LOGIKA KELAYAKAN ---
            # Filter: Hanya tampilkan jika yakin di atas 50% (0.5)
            if conf > 0.5:
                # Ambil kegunaan dari dictionary
                fungsi = info_obat.get(nama_obat, "Informasi tidak tersedia")

                # 1. Gambar Kotak di sekitar obat
                cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_BOX, 2)

                # 2. Siapkan Teks Label
                label_atas = f"{nama_obat} ({conf})"
                label_bawah = f"Fungsi: {fungsi}"

                # 3. Styling Label Atas (Nama Obat)
                (w1, h1), _ = cv2.getTextSize(label_atas, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(img, (x1, y1 - 25), (x1 + w1, y1), COLOR_BOX, -1)
                cv2.putText(img, label_atas, (x1, y1 - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                # 4. Styling Label Bawah (Fungsi Obat)
                # Tampilkan di bagian bawah kotak deteksi
                (w2, h2), _ = cv2.getTextSize(label_bawah, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                # Background hitam semi-transparan untuk teks fungsi
                cv2.rectangle(img, (x1, y2), (x1 + w2 + 10, y2 + 30), COLOR_TEXT_BG, -1)
                cv2.putText(img, label_bawah, (x1 + 5, y2 + 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 1)

    # Tampilkan ke layar
    cv2.imshow("Mediscan Real-time Detection", img)

    # Tekan 'q' pada keyboard untuk stop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()