import cv2

print("🔍 MENCARI SEMUA KAMERA YANG TERHUBUNG...")

# Kita cek 5 slot kamera (0 sampai 4)
for i in range(5):
    print(f"--> Mengecek Index Camera {i}...")
    
    # Gunakan CAP_DSHOW agar Windows lebih cepat mendeteksi
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"   ✅ BERHASIL! Ada kamera di Index {i}")
            print(f"   (Lihat layar pop-up. Jika wajahmu muncul, ingat angka {i} ini!)")
            
            while True:
                cv2.imshow(f'KAMERA INDEX {i} (Tekan Q untuk lanjut)', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                ret, frame = cap.read()
            
            cv2.destroyAllWindows()
        else:
            print(f"   ⚠️ Index {i} terbuka, tapi layarnya hitam/blank.")
    else:
        print(f"   ❌ Tidak ada kamera di Index {i}")
    
    cap.release()

print("\n🏁 PENGECEKAN SELESAI.")