from flask import Flask, render_template, Response, jsonify
import cv2
import math
from ultralytics import YOLO
import os
import numpy as np 
from gtts import gTTS
import edge_tts
import asyncio
import pygame            
import threading     
import time
import easyocr       
import re
from datetime import datetime
import csv           

app = Flask(__name__)

# ==========================================
# 0. KONFIGURASI SUARA (DYNAMIC)
# ==========================================
# Status default: Edge TTS (Cewek)
STATUS_SUARA = {
    "engine": "edge",       # Pilihan: 'edge' atau 'google'
    "voice": "id-ID-GadisNeural" # Default suara cewek
}

# Mapping kode suara Edge TTS
VOICE_MAP = {
    "cewek": "id-ID-GadisNeural",
    "cowok": "id-ID-ArdiNeural"
}

# ==========================================
# 1. KONFIGURASI AI & WARNA
# ==========================================
# Ganti path ini sesuai lokasi model YOLO kamu
model_path = "C:/mediscan2/runs/detect/latih_obat_26kelas_final/weights/best.pt"

# Definisi Warna (BGR)
WARNA_AMAN    = (0, 255, 0)     # Hijau
WARNA_WASPADA = (0, 255, 255)   # Kuning
WARNA_BAHAYA  = (0, 0, 255)     # Merah
FONT          = cv2.FONT_HERSHEY_SIMPLEX

# A. YOLO LOAD
print(f"🔄 Memuat sistem AI dari: {model_path}")
try:
    if os.path.exists(model_path):
        model = YOLO(model_path)
        print("✅ YOLO: Model Custom Berhasil Dimuat!")
    else:
        print("⚠️ Model Custom tidak ditemukan, menggunakan yolo11n.pt.")
        model = YOLO("yolo11n.pt")
except Exception as e:
    print(f"❌ ERROR MEMUAT MODEL: {e}")
    model = None

# B. OCR LOAD
print("⏳ Memuat OCR Engine...")
reader = easyocr.Reader(['en'], gpu=False) # Set gpu=True jika pakai NVIDIA
print("✅ OCR: READY")

ocr_data = { "text": "Menunggu Scan...", "color": (200, 200, 200), "is_busy": False }

# ==========================================
# 2. DATABASE OBAT (LENGKAP)
# ==========================================
info_obat = {
    "Antangin": { "fungsi": "Herbal Masuk Angin.", "dosis": "1 Sachet/minum.", "warning": "KOCOK DAHULU.", "color": WARNA_AMAN },
    "Bejo": { "fungsi": "Masuk Angin (Jahe).", "dosis": "1 Sachet.", "warning": "Hati-hati Diabetes.", "color": WARNA_AMAN },
    "Biogesic": { "fungsi": "Paracetamol (Demam).", "dosis": "1-2 Tablet.", "warning": "Aman utk lambung.", "color": WARNA_AMAN },
    "Bodrex": { "fungsi": "Sakit Kepala/Gigi.", "dosis": "1 Tablet.", "warning": "AWAS: KAFEIN (Jantung).", "color": WARNA_BAHAYA },
    "Decolgen": { "fungsi": "Flu & Batuk.", "dosis": "1 Tablet, 3x sehari.", "warning": "MENYEBABKAN KANTUK.", "color": WARNA_WASPADA },
    "Diatabs": { "fungsi": "Menyerap Racun Diare.", "dosis": "2 Tab diawal.", "warning": "JANGAN utk anak <6th.", "color": WARNA_WASPADA },
    "Enervon-C": { "fungsi": "Vit C 500mg.", "dosis": "1 Tablet/hari.", "warning": "Asam bagi Maag.", "color": WARNA_WASPADA },
    "Entrostop": { "fungsi": "Stop Diare.", "dosis": "2 Tab tiap BAB.", "warning": "Max 12 tab/hari.", "color": WARNA_WASPADA },
    "Insto": { "fungsi": "Mata Merah.", "dosis": "2-3 Tetes.", "warning": "Lepas lensa kontak.", "color": WARNA_AMAN },
    "Komix": { "fungsi": "Batuk Hitam.", "dosis": "1 Sachet.", "warning": "Bikin Mengantuk.", "color": WARNA_WASPADA },
    "Mixagrip": { "fungsi": "Flu & Demam.", "dosis": "1 Tablet.", "warning": "Istirahat cukup.", "color": WARNA_WASPADA },
    "Mylanta": { "fungsi": "Sakit Maag.", "dosis": "1-2 Tab KUNYAH.", "warning": "1 Jam sblm makan.", "color": WARNA_WASPADA },
    "Oskadon": { "fungsi": "Nyeri Otot/Kepala.", "dosis": "1 Tablet.", "warning": "Hati-hati Liver.", "color": WARNA_BAHAYA },
    "Panadol": { "fungsi": "Demam (Biru).", "dosis": "1-2 Kaplet.", "warning": "Maks 8/hari.", "color": WARNA_AMAN },
    "Paracetamol": { "fungsi": "Pereda Nyeri/Demam.", "dosis": "500mg.", "warning": "Generik Standar.", "color": WARNA_AMAN },
    "Paramex": { "fungsi": "Sakit Kepala.", "dosis": "1 Tablet.", "warning": "Kontraindikasi Maag.", "color": WARNA_BAHAYA },
    "Pilkita": { "fungsi": "Pegal Linu.", "dosis": "1 Tablet.", "warning": "TIDAK UTK IBU HAMIL.", "color": WARNA_AMAN },
    "Procold": { "fungsi": "Flu Hidung Sumbat.", "dosis": "1 Tablet.", "warning": "Dilarang menyetir.", "color": WARNA_WASPADA },
    "Promag": { "fungsi": "Sakit Maag.", "dosis": "1-2 Tab KUNYAH.", "warning": "Segera saat gejala.", "color": WARNA_WASPADA },
    "Salonpas": { "fungsi": "Koyo Nyeri Otot.", "dosis": "Tempel max 8 jam.", "warning": "Jangan pd luka.", "color": WARNA_AMAN },
    "Sanaflu": { "fungsi": "Flu & Bersin.", "dosis": "1 Tablet.", "warning": "Bikin Mengantuk.", "color": WARNA_WASPADA },
    "Sumagesic": { "fungsi": "Demam Tinggi.", "dosis": "1 Tablet (600mg).", "warning": "DOSIS TINGGI.", "color": WARNA_BAHAYA },
    "Tolak Angin": { "fungsi": "Herbal Masuk Angin.", "dosis": "1 Sachet.", "warning": "Tdk utk Ginjal.", "color": WARNA_AMAN },
    "Ultraflu": { "fungsi": "Gejala Flu.", "dosis": "1 Tablet.", "warning": "Bikin Mengantuk.", "color": WARNA_WASPADA },
    "Vicee 500": { "fungsi": "Vit C Hisap.", "dosis": "1-2 Tablet.", "warning": "Pemanis Buatan.", "color": WARNA_WASPADA },
    "medicine-package": { "fungsi": "Obat Umum.", "dosis": "Cek Fisik.", "warning": "Cek Segel.", "color": (200, 200, 200) }
}

# ==========================================
# 3. WORKER FUNCTIONS (LOGIC UTAMA)
# ==========================================
last_speak = 0     
last_med = ""
last_log_time = 0

# --- A. LOGIKA SUARA (EDGE & GOOGLE) ---
async def generate_edge_audio(text, output_file):
    communicate = edge_tts.Communicate(text, STATUS_SUARA["voice"])
    await communicate.save(output_file)

def speak_worker(text):
    temp_file = "temp_suara.mp3"
    try:
        if os.path.exists(temp_file):
            try: os.remove(temp_file)
            except: pass

        engine_now = STATUS_SUARA["engine"]
        print(f"🗣️ Bicara [{engine_now}]: '{text}'")

        if engine_now == "edge":
            asyncio.run(generate_edge_audio(text, temp_file))
        else:
            tts = gTTS(text=text, lang="id", slow=False)
            tts.save(temp_file)

        if os.path.exists(temp_file):
            if not pygame.mixer.get_init(): pygame.mixer.init()
            pygame.mixer.music.load(temp_file)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
            pygame.mixer.music.unload()
    except Exception as e:
        print(f"⚠️ Gagal Bicara: {e}")

def trigger_voice(nama, fungsi):
    global last_speak, last_med
    now = time.time()
    # Jeda 8 detik antar suara agar tidak berisik
    if (nama != last_med) or (now - last_speak > 8):
        fungsi_pendek = fungsi.split('.')[0] 
        txt = f"Ini {nama}. Fungsinya untuk {fungsi_pendek}"
        threading.Thread(target=speak_worker, args=(txt,)).start()
        last_speak = now
        last_med = nama

# --- B. LOGGING CSV ---
def catat_log(nama_obat, status_scan):
    global last_log_time
    now = time.time()
    if now - last_log_time > 5:
        waktu_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        nama_file = "riwayat_scan.csv"
        try:
            with open(nama_file, mode='a', newline='') as file:
                writer = csv.writer(file)
                if not os.path.isfile(nama_file):
                    writer.writerow(["Waktu Scan", "Nama Obat", "Status Deteksi"])
                writer.writerow([waktu_str, nama_obat, status_scan])
                last_log_time = now
        except: pass

# --- C. OCR (EXPIRED DATE) ---
def ocr_worker(image_roi):
    global ocr_data
    try:
        # Image Processing untuk memperjelas teks
        gray = cv2.cvtColor(image_roi, cv2.COLOR_BGR2GRAY)
        sharpened = cv2.filter2D(cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray), -1, np.array([[0,-1,0],[-1,5,-1],[0,-1,0]]))
        
        result = reader.readtext(sharpened, detail=0, allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/-. ')
        
        full_text = " ".join(result).upper()
        clean = re.sub(r'[/\.\-:]', ' ', full_text)
        status, col = "Tidak Terbaca", (200,200,200)
        
        # Logika Pencarian Tanggal
        nums = re.findall(r'\d+', clean)
        best_date = None
        if len(nums) >= 2:
            for i in range(len(nums)-1):
                v1, v2 = int(nums[i]), int(nums[i+1])
                # Cek format MM YY atau YY MM
                ry = 2000+v2 if 20<=v2<=40 else (v2 if 2020<=v2<=2040 else 0)
                if ry>0 and 1<=v1<=12: 
                    best_date = datetime(ry, v1, 28)
                    break
        
        if best_date:
            ds = best_date.strftime("%b-%Y")
            if best_date < datetime.now(): status, col = f"EXP: {ds}", WARNA_BAHAYA
            else: status, col = f"AMAN: {ds}", WARNA_AMAN
        
        ocr_data["text"], ocr_data["color"] = status, col
    except: pass
    finally: ocr_data["is_busy"] = False

# ==========================================
# 4. GENERATE VIDEO FRAMES
# ==========================================
camera = cv2.VideoCapture(0)
camera.set(3, 1280)
camera.set(4, 720)
frame_counter = 0

def generate_frames():
    global frame_counter
    while True:
        success, frame = camera.read()
        if not success: continue
        frame_counter += 1
        h, w, _ = frame.shape

        # --- A. OCR TRIGGER (Tiap 30 Frame) ---
        if frame_counter % 30 == 0 and not ocr_data["is_busy"]:
            roi_ocr = frame[int(h/3):int(h*2/3), int(w/4):int(w*3/4)].copy()
            threading.Thread(target=ocr_worker, args=(roi_ocr,)).start()

        # Visualisasi Area OCR
        cv2.rectangle(frame, (int(w/4), int(h/3)), (int(w*3/4), int(h*2/3)), (255,255,255), 1)
        cv2.putText(frame, "Scan Tanggal EXP Disini", (int(w/4), int(h/3)-10), FONT, 0.5, (255,255,255), 1)
        
        # --- B. DETEKSI OBAT (YOLO) ---
        if model:
            results = model(frame, stream=True, verbose=False, conf=0.4)
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    
                    # Cek Nama Obat
                    if cls < len(model.names):
                        name = model.names[cls]
                    else:
                        name = "Unknown"
                    
                    if conf > 0.5:
                        # 1. Ambil Data Obat
                        data = info_obat.get(name, {
                            "fungsi": "Tidak Diketahui", 
                            "dosis": "-", 
                            "warning": "Hati-hati.", 
                            "color": (100,100,100)
                        })
                        
                        # 2. Suara & Log
                        trigger_voice(name, data['fungsi'])
                        catat_log(name, "Terdeteksi")
                        
                        # 3. Gambar Kotak & Label
                        warna = data['color']
                        cv2.rectangle(frame, (x1, y1), (x2, y2), warna, 2)
                        
                        label = f"{name} {int(conf*100)}%"
                        (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
                        cv2.rectangle(frame, (x1, y1-25), (x1+tw, y1), warna, -1)
                        
                        # Warna teks label (Hitam kalau background terang, Putih kalau gelap)
                        txt_col = (0,0,0) if warna in [WARNA_WASPADA, WARNA_AMAN] else (255,255,255)
                        cv2.putText(frame, label, (x1, y1-5), FONT, 0.6, txt_col, 2)

                        # 4. GAMBAR PANEL INFORMASI (Overlay Transparan)
                        panel_w = 400
                        panel_h = 100
                        
                        # Penyesuaian Posisi Panel (agar tidak keluar layar)
                        if x1 + panel_w > w: panel_w = w - x1 - 5 
                        y_panel = y2 if y2 + panel_h < h else y1 - panel_h

                        sub_img = frame[y_panel:y_panel+panel_h, x1:x1+panel_w]
                        if sub_img.shape[0] > 0 and sub_img.shape[1] > 0:
                            # Buat efek transparan gelap
                            rect = np.zeros(sub_img.shape, dtype=np.uint8)
                            frame[y_panel:y_panel+panel_h, x1:x1+panel_w] = cv2.addWeighted(sub_img, 0.3, rect, 0.7, 1.0)
                            
                            # Border Panel
                            cv2.rectangle(frame, (x1, y_panel), (x1+panel_w, y_panel+panel_h), warna, 2)
                            
                            # Isi Teks Panel
                            cv2.putText(frame, f"Fungsi: {data['fungsi']}", (x1+10, y_panel+25), FONT, 0.5, (255,255,255), 1)
                            cv2.putText(frame, f"Dosis: {data['dosis']}", (x1+10, y_panel+50), FONT, 0.5, WARNA_WASPADA, 1)
                            cv2.putText(frame, f"Info: {data['warning']}", (x1+10, y_panel+75), FONT, 0.5, warna, 1)

        # --- C. HASIL OCR DISPLAY ---
        cv2.rectangle(frame, (w-350, 0), (w, 80), (0,0,0), -1)
        cv2.putText(frame, "STATUS KADALUARSA:", (w-330, 25), FONT, 0.5, (200,200,200), 1)
        cv2.putText(frame, ocr_data["text"], (w-330, 60), FONT, 0.7, ocr_data["color"], 2)

        # Encode Frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ==========================================
# 5. FLASK ROUTES
# ==========================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/team')
def team():
    return render_template('team.html')

@app.route('/set_mode/<mode>')
def set_mode(mode):
    global STATUS_SUARA
    if mode == "google":
        STATUS_SUARA["engine"] = "google"
        print("🔊 Mode: Google TTS")
    elif mode == "cewek":
        STATUS_SUARA["engine"] = "edge"
        STATUS_SUARA["voice"] = VOICE_MAP["cewek"]
        print("🔊 Mode: Edge Cewek")
    elif mode == "cowok":
        STATUS_SUARA["engine"] = "edge"
        STATUS_SUARA["voice"] = VOICE_MAP["cowok"]
        print("🔊 Mode: Edge Cowok")
    
    return jsonify({"status": "ok", "mode": mode})

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    print("🚀 MEDISCAN AI SYSTEM READY")
    print("🌐 Buka Browser: http://127.0.0.1:5000")
    app.run(debug=True, port=5000)