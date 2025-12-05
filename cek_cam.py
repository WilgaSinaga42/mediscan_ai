import cv2

print("Mencari kamera yang aktif...")

# Cek 5 index pertama
for i in range(5):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"✅ KAMERA DITEMUKAN DI INDEX: {i}")
            # Tampilkan sebentar buat mastiin itu kamera yang benar
            cv2.imshow(f'Kamera Index {i}', frame)
            cv2.waitKey(2000) # Tampil selama 2 detik
            cv2.destroyAllWindows()
        else:
            print(f"❌ Index {i} bisa dibuka tapi tidak menghasilkan gambar.")
    else:
        print(f"❌ Tidak ada kamera di Index {i}")
    cap.release()