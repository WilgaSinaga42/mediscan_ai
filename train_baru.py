from ultralytics import YOLO

# 1. Load model dasar (Nano) 
# Kita reset ke yolov8n.pt karena jumlah kelas berubah jadi 26
model = YOLO('yolov8n.pt') 

if __name__ == '__main__':
    print("🚀 MEMULAI TRAINING 26 JENIS OBAT (DATASET: obat_kemasan)...")
    
    model.train(
        # ⚠️ PASTIKAN PATH INI BENAR: Mengarah ke folder 'obat_kemasan'
        data='C:/mediscan2/obat_kemasan/data.yaml', 
        
        epochs=50,      # 50 putaran
        imgsz=640,      # Ukuran gambar standar
        device=0,       # Wajib pakai GPU RTX 2050
        batch=8,        # Batch 8 agar VRAM aman
        workers=2,      # Agar CPU tidak overheat
        name='latih_obat_26kelas_final' # Nama folder hasil nanti
    )
    
    print("✅ TRAINING SELESAI!")