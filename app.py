import os
import shutil
import time
import threading
import json
import glob
import subprocess 
import sys
import socket 
from flask import Flask, jsonify, request, send_from_directory, render_template
from flask_cors import CORS
import numpy as np
import cv2

try:
    import dobot_drawing_logic as ddl 
    from dobot_drawing_logic import (
        DOBOT_SPEED, DOBOT_ACCELERATION, 
        PEN_DOWN_Z, PEN_UP_Z, TEST_PARAMS
    )
except ImportError:
    print("❌ ไม่พบไฟล์ dobot_drawing_logic.py")
    exit()

app = Flask(__name__) 
CORS(app) 

UPLOAD_FOLDER = 'static/mobile_uploads'
OUTPUT_FOLDER = 'static/processed' 
RAW_UPLOAD_FOLDER = 'static/mobile_uploads' 

ddl.OUTPUT_DIR_BASE = OUTPUT_FOLDER 

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(RAW_UPLOAD_FOLDER, exist_ok=True) 

bot = None
drawing_thread = None
drawing_state = {
    "status": "idle", 
    "message": "Disconnected",
    "progress": 0,
    "progress_image_url": "",
    "stop_flag": False
}

processed_data = {
    "current_run_dir": None,
    "all_steps_dir": None,
    "base_bgr_image": None,
    "bw_image_path": None, 
    "img_gray_resized": None,
    "filtered_contours": None,
    "processed_paths": None,
    "contour_lengths": None,
    "total_contours": 0,
    "original_image_name": None,
    "current_param_settings": None, # ⭐️ เก็บค่า Parameter ที่ใช้ล่าสุด
    "current_choice_index": 0        # ⭐️ เก็บ index Preset ที่เลือก
}

DFCALL_SCRIPT_PATH = '/Users/student/Desktop/DobotDrawRESEARCH/dfcall/512_use/dfcall.py'
DFCALL_OUTPUT_IMAGE_PATH = '/Users/student/Desktop/DobotDrawRESEARCH/dfcall/512_use/stitched_cartoon_512x512.jpg'
DFCALL_DIR = os.path.dirname(DFCALL_SCRIPT_PATH)

def get_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 80))
        IP = s.getsockname()[0]
    except Exception:
        IP = '127.0.0.1'
    finally:
        s.close()
    return IP

MY_IP = get_ip()
PORT = 5002

@app.route('/')
def index():
    return render_template('index.html', server_ip=MY_IP, server_port=PORT)

@app.route('/quick_upload', methods=['POST'])
def quick_upload():
    if 'images' not in request.files:
        return jsonify({"status": "error", "message": "No images part"}), 400
    
    files = request.files.getlist('images') 
    if not files or files[0].filename == '':
        return jsonify({"status": "error", "message": "No selected file"}), 400
    
    saved_files = []
    try:
        timestamp = int(time.time())
        for i, file in enumerate(files):
            if file:
                safe_filename = f"mobile_{timestamp}_{i}_{file.filename}"
                save_path = os.path.join(RAW_UPLOAD_FOLDER, safe_filename)
                file.save(save_path)
                saved_files.append(safe_filename)
        
        return jsonify({
            "status": "success", 
            "message": f"Saved {len(saved_files)} images!",
            "filenames": saved_files
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/connect', methods=['POST'])
def connect_dobot():
    global bot
    if bot: return jsonify({"status": "success", "message": "Already connected", "port": bot.port, "model": "Dobot Magician"}), 200
    port = ddl.find_dobot_port()
    if not port:
        drawing_state["message"] = "Dobot not found"
        return jsonify({"status": "error", "message": "Dobot not found. Check connection."}), 404
    try:
        bot = ddl.Dobot(port=port, verbose=False)
        bot.speed(DOBOT_SPEED, DOBOT_ACCELERATION)
        drawing_state["status"] = "idle"
        drawing_state["message"] = "Connected"
        print(f"✅ Dobot connected at {port}")
        return jsonify({"status": "success", "message": "Connected", "port": port, "model": "Dobot Magician"}), 200
    except Exception as e:
        drawing_state["message"] = f"Connection failed: {e}"
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/disconnect', methods=['POST'])
def disconnect_dobot():
    global bot
    if bot:
        try: bot.close()
        except Exception as e: print(f"⚠️ Error closing dobot: {e}")
        bot = None
    drawing_state["status"] = "idle"
    drawing_state["message"] = "Disconnected"
    return jsonify({"status": "success", "message": "Disconnected"})

@app.route('/get_position', methods=['GET'])
def get_position():
    if not bot: return jsonify({"status": "error", "message": "Dobot not connected"}), 400
    try:
        pose = bot.pose()
        return jsonify({"status": "success", "x": round(pose[0], 2), "y": round(pose[1], 2)})
    except Exception as e: return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/set_paper_corners', methods=['POST'])
def set_paper_corners():
    data = request.json
    corners_dict = data.get('corners')
    if not corners_dict: return jsonify({"status": "error", "message": "No corners data provided"}), 400
    try:
        corners_list = [corners_dict['tl'], corners_dict['tr'], corners_dict['br'], corners_dict['bl']] 
        with open(ddl.CALIBRATION_FILE, 'w') as f: json.dump(corners_list, f, indent=4)
        ddl.PAPER_CORNERS = np.float32(corners_list)
        return jsonify({"status": "success", "message": "Corners set and saved"})
    except Exception as e: return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/process_image', methods=['POST'])
def process_image():
    global processed_data
    if 'image' not in request.files:
        return jsonify({"status": "error", "message": "No image file provided"}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({"status": "error", "message": "No selected file"}), 400

    drawing_state["status"] = "processing"
    drawing_state["message"] = "Starting DFCall..."

    try:
        if os.path.exists(DFCALL_OUTPUT_IMAGE_PATH):
            os.remove(DFCALL_OUTPUT_IMAGE_PATH)
            
        run_dir = ddl.get_next_experiment_dir() 
        processed_data["current_run_dir"] = run_dir
        processed_data["all_steps_dir"] = os.path.join(run_dir, 'all_steps')
        os.makedirs(processed_data["all_steps_dir"], exist_ok=True)
        
        original_image_name = f"original_{file.filename}"
        original_image_path = os.path.join(UPLOAD_FOLDER, original_image_name)
        file.save(original_image_path)
        
        processed_data["original_image_name"] = original_image_name 

        python_executable = sys.executable 
        input_image_full_path = os.path.abspath(original_image_path)
        command = [python_executable, DFCALL_SCRIPT_PATH, input_image_full_path]
        
        subprocess.Popen(
            command,
            cwd=DFCALL_DIR,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True 
        )
        
        drawing_state["message"] = "Processing DFCall... (Polling)"
        return jsonify({
            "status": "processing_started",
            "message": "DFCall started. Polling for result..."
        })

    except Exception as e:
        drawing_state["status"] = "idle"
        drawing_state["message"] = f"Error: {e}"
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/check_processing', methods=['GET'])
def check_processing():
    global processed_data
    
    try:
        if not os.path.exists(DFCALL_OUTPUT_IMAGE_PATH):
            return jsonify({"status": "processing", "message": "DFCall is running..."})

        drawing_state["message"] = "DFCall complete. Processing comparison..."
        
        run_dir = processed_data["current_run_dir"]
        run_dir_basename = os.path.basename(run_dir)
        original_image_name = processed_data["original_image_name"]

        bw_image_path = os.path.join(run_dir, "processed_bw_image.jpg")
        shutil.copy(DFCALL_OUTPUT_IMAGE_PATH, bw_image_path)
        os.remove(DFCALL_OUTPUT_IMAGE_PATH) 
        
        img_color = cv2.imread(bw_image_path)
        if img_color is None:
            raise Exception(f"Could not read B&W image at {bw_image_path}")
            
        original_h, original_w = img_color.shape[:2]
        scale_factor = ddl.IMAGE_MAX_SIZE / max(original_h, original_w)
        target_w = int(original_w * scale_factor)
        target_h = int(original_h * scale_factor)
        img_color_resized = cv2.resize(img_color, (target_w, target_h), interpolation=cv2.INTER_AREA)
        img_gray_resized = cv2.cvtColor(img_color_resized, cv2.COLOR_BGR2GRAY)
        processed_data["img_gray_resized"] = img_gray_resized.copy()
        processed_data["base_bgr_image"] = cv2.cvtColor(img_gray_resized, cv2.COLOR_GRAY2BGR)

        drawing_state["message"] = "Generating parameter comparison..."
        
        # ⭐️ เรียกใช้ visualize_parameters แบบใหม่ที่คืนค่า generated_files มาด้วย
        comparison_image_path, generated_files = ddl.visualize_parameters(
            img_color_resized, 
            img_gray_resized.copy(), 
            ddl.TEST_PARAMS, 
            run_dir 
        )
        
        # ⭐️ สร้าง URL List
        preview_urls = []
        for f in generated_files:
            url = f"{OUTPUT_FOLDER}/{run_dir_basename}/{f}".replace(os.path.sep, '/')
            preview_urls.append(url)

        drawing_state["status"] = "idle"
        drawing_state["message"] = "Ready for parameter selection"
        
        return jsonify({
            "status": "success",
            "message": "Processing complete. Please select parameters.",
            "original_url": f"{UPLOAD_FOLDER}/{original_image_name}".replace(os.path.sep, '/'),
            "bw_image_url": f"{OUTPUT_FOLDER}/{run_dir_basename}/processed_bw_image.jpg".replace(os.path.sep, '/'), 
            "comparison_url": f"{OUTPUT_FOLDER}/{run_dir_basename}/parameter_comparison.jpg".replace(os.path.sep, '/'),
            "preview_urls": preview_urls, # ⭐️ ส่ง list ไฟล์เดี่ยวกลับไป
            "param_names": [f"{i+1}. {p[0]}" for i, p in enumerate(ddl.TEST_PARAMS)] # ส่งชื่อ preset กลับไปด้วย
        })

    except Exception as e:
        drawing_state["status"] = "idle"
        drawing_state["message"] = f"Error: {e}"
        return jsonify({"status": "error", "message": str(e)}), 500

# --- ⭐️ ใหม่: Endpoint สำหรับปรับจูนพารามิเตอร์ (Edit Mode) ⭐️ ---
@app.route('/update_params', methods=['POST'])
def update_params():
    global processed_data
    data = request.json
    
    # 1. รับค่าจาก Client
    choice_index = data.get('choice_index') # Preset index (0-4)
    override_min_area = data.get('min_area') 
    override_epsilon = data.get('epsilon')   
    
    if processed_data["img_gray_resized"] is None:
        return jsonify({"status": "error", "message": "No image data found"}), 400
        
    if choice_index is None and processed_data["current_param_settings"] is None:
         return jsonify({"status": "error", "message": "No preset selected and no current settings found"}), 400

    try:
        # 2. ดึงค่าตั้งต้น (ถ้ามี index ใหม่ หรือเป็นครั้งแรก)
        if choice_index is not None:
            if 0 <= choice_index < len(ddl.TEST_PARAMS):
                preset_params = list(ddl.TEST_PARAMS[choice_index]) # Tuple -> List
                processed_data["current_choice_index"] = choice_index
            else:
                return jsonify({"status": "error", "message": "Invalid preset index"}), 400
        else:
             # ใช้ค่าเดิมที่ปรับจูนไว้แล้ว
            preset_params = processed_data["current_param_settings"]
            
        # 3. แทนที่ค่าถ้ามีการปรับจูนจาก Slider
        # Note: Index 4 คือ epsilon_factor, Index 5 คือ min_contour_area
        if override_min_area is not None:
            preset_params[5] = float(override_min_area)
        if override_epsilon is not None:
            preset_params[4] = float(override_epsilon)

        # 4. เก็บ Setting ล่าสุดไว้
        processed_data["current_param_settings"] = preset_params

        # 5. Run Process ใหม่
        preview_img_bgr, filtered_contours, _ = ddl.process_and_draw_contours(
            processed_data["img_gray_resized"].copy(),
            blur_ksize=preset_params[1], 
            thresh_blocksize=preset_params[2], 
            thresh_c=preset_params[3], 
            epsilon_factor=preset_params[4], 
            min_contour_area=preset_params[5]
        )

        # 6. Save Preview ชั่วคราว
        run_dir_basename = os.path.basename(processed_data["current_run_dir"])
        preview_filename = "tuned_preview.jpg"
        preview_path = os.path.join(processed_data["current_run_dir"], preview_filename)
        cv2.imwrite(preview_path, preview_img_bgr)
        
        # 7. Update Global contours (เตรียมวาด) และคำนวณ Path
        processed_data["filtered_contours"] = filtered_contours
        
        # คำนวณ path จริง
        img_h, img_w = processed_data["img_gray_resized"].shape 
        img_corners = np.float32([[0, 0], [img_w-1, 0], [img_w-1, img_h-1], [0, img_h-1]])
        current_paper_corners = ddl.load_calibration() 
        M = cv2.getPerspectiveTransform(img_corners, current_paper_corners) 
        
        processed_paths = []
        contour_lengths = []
        for cnt in filtered_contours:
            pts = np.array(cnt, dtype=np.float32).reshape(-1, 1, 2)
            pts_transformed = cv2.perspectiveTransform(pts, M) 
            processed_paths.append(pts_transformed)
            length = np.sum(np.sqrt(np.sum(np.diff(pts_transformed.reshape(-1, 2), axis=0)**2, axis=1)))
            contour_lengths.append(length)
            
        processed_data["processed_paths"] = processed_paths
        processed_data["contour_lengths"] = contour_lengths
        processed_data["total_contours"] = len(filtered_contours)

        return jsonify({
            "status": "success",
            "message": f"Updated: {len(filtered_contours)} contours",
            "image_url": f"{OUTPUT_FOLDER}/{run_dir_basename}/{preview_filename}".replace(os.path.sep, '/') + f"?t={time.time()}",
            "total_contours": len(filtered_contours),
            "current_params": {
                "min_area": preset_params[5],
                "epsilon_factor": preset_params[4]
            }
        })

    except Exception as e:
        print(f"Update Param Error: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

# ⭐️ เปลี่ยนชื่อจาก select_parameters เป็น finalize_paths
@app.route('/finalize_paths', methods=['POST'])
def finalize_paths():
    global processed_data
    
    if processed_data["filtered_contours"] is None:
        return jsonify({"status": "error", "message": "No contours generated yet"}), 400
        
    try:
        # สร้าง All Steps Images (ใช้เวลานิดหน่อย)
        base_bgr = processed_data["base_bgr_image"]
        all_steps_dir = processed_data["all_steps_dir"]
        current_run_dir = processed_data["current_run_dir"]
        filtered_contours = processed_data["filtered_contours"]
        
        # Save Final Lineart หลัก (ใช้ภาพที่ปรับจูนล่าสุด)
        lineart_path = os.path.join(current_run_dir, "final_lineart.jpg")
        preview_path = os.path.join(current_run_dir, "tuned_preview.jpg")
        shutil.copy(preview_path, lineart_path)
        
        # สร้างภาพ Progress Steps
        limit = min(len(filtered_contours), 100) # Limit ไว้หน่อยกันช้า
        for ci in range(1, limit + 1):
            ddl.create_progress_image(
                base_bgr, filtered_contours, ci, is_final=False,
                output_all_steps_path=all_steps_dir,
                output_current_run_path=current_run_dir
            )
        # สร้างภาพสุดท้าย (Full Path)
        ddl.create_progress_image(
            base_bgr, filtered_contours, len(filtered_contours) + 1, is_final=True,
            output_all_steps_path=all_steps_dir,
            output_current_run_path=current_run_dir
        )

        run_dir_basename = os.path.basename(current_run_dir)
        lineart_url = f"{OUTPUT_FOLDER}/{run_dir_basename}/final_lineart.jpg" 
        
        return jsonify({
            "status": "success",
            "message": "Paths finalized. Ready to draw.",
            "lineart_url": lineart_url.replace(os.path.sep, '/'),
            "total_contours": len(filtered_contours)
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

def drawing_thread_task(start_contour_index, pen_down_z, pen_up_z, home_x, home_y):
    global drawing_state, processed_data
    try:
        drawing_state["status"] = "drawing"
        drawing_state["message"] = "Initializing..."
        drawing_state["progress"] = 0
        drawing_state["stop_flag"] = False
        base_bgr = processed_data["base_bgr_image"]
        current_run_dir = processed_data["current_run_dir"]
        run_dir_basename = os.path.basename(current_run_dir)
        
        contours_to_draw = list(processed_data["filtered_contours"])
        paths_to_draw = list(processed_data["processed_paths"])
        lengths_to_draw = list(processed_data["contour_lengths"])
        total_contours = len(paths_to_draw)
        total_length_to_draw = sum(lengths_to_draw)
        start_index = start_contour_index - 1
        
        if start_index != 0:
            contours_to_draw = contours_to_draw[start_index:] + contours_to_draw[:start_index]
            paths_to_draw = paths_to_draw[start_index:] + paths_to_draw[:start_index]
            lengths_to_draw = lengths_to_draw[start_index:] + lengths_to_draw[:start_index]
            original_indices = list(range(start_index, total_contours)) + list(range(0, start_index))
        else:
            original_indices = list(range(total_contours))
            
        ddl.safe_move(bot, home_x, home_y, pen_up_z, wait=True)
        start_time = time.time()
        current_length_drawn = 0
        
        progress_img_path = os.path.join(current_run_dir, "current_progress_drawing.jpg")
        progress_img_url_base = f"{OUTPUT_FOLDER}/{run_dir_basename}/current_progress_drawing.jpg".replace(os.path.sep, '/')

        for i in range(total_contours):
            if drawing_state["stop_flag"]:
                drawing_state["message"] = "Drawing stopped"
                break
            while drawing_state["status"] == "paused":
                if drawing_state["stop_flag"]: break
                time.sleep(0.2) 
            if drawing_state["stop_flag"]: break
            
            pts_transformed = paths_to_draw[i]
            if pts_transformed is None or len(pts_transformed) < 2: continue
            
            ci_original = original_indices[i] + 1
            ci_loop = i + 1
            
            ddl.update_current_progress_image(
                base_bgr, contours_to_draw, ci_loop, is_final=False,
                output_filename=progress_img_path
            )
            drawing_state["progress_image_url"] = f"{progress_img_url_base}?t={time.time()}"
            current_length_drawn += lengths_to_draw[i]
            percent_done = (current_length_drawn / total_length_to_draw) * 100 if total_length_to_draw > 0 else 0
            drawing_state["progress"] = round(percent_done, 1)
            eta_display = ddl.get_eta_display(start_time, current_length_drawn, total_length_to_draw)
            drawing_state["message"] = f"Drawing {ci_loop}/{total_contours} | {eta_display}"
            
            sx, sy = pts_transformed[0][0]
            ddl.safe_move(bot, sx, sy, pen_up_z, wait=False)
            ddl.safe_move(bot, sx, sy, pen_down_z, wait=True) 
            x_last, y_last = sx, sy 
            for p in pts_transformed[1:]:
                x_last, y_last = p[0] 
                ddl.safe_move(bot, x_last, y_last, pen_down_z, wait=False) 
            ddl.safe_move(bot, x_last, y_last, pen_down_z, wait=True)
            ddl.safe_move(bot, x_last, y_last, pen_up_z, wait=False) 
        
        if drawing_state["stop_flag"]:
            bot.stop_queue()
            bot.clear_queue()
            time.sleep(0.5)
            pose = bot.pose()
            ddl.safe_move(bot, pose[0], pose[1], pose[2] + 20, wait=True)
            drawing_state["message"] = "Drawing stopped"
        else:
            drawing_state["message"] = "Drawing complete!"
            drawing_state["progress"] = 100
            ddl.update_current_progress_image(
                base_bgr, contours_to_draw, total_contours + 1, is_final=True,
                output_filename=progress_img_path
            )
            drawing_state["progress_image_url"] = f"{progress_img_url_base}?t={time.time()}"
        ddl.safe_move(bot, home_x, home_y, pen_up_z, wait=True) 
    except Exception as e:
        print(f"❌ ERROR in drawing thread: {e}")
        drawing_state["status"] = "error"
        drawing_state["message"] = f"Error: {e}"
    finally:
        if drawing_state["status"] != "error":
            drawing_state["status"] = "idle"
        drawing_state["stop_flag"] = False

@app.route('/start_drawing', methods=['POST'])
def start_drawing():
    global drawing_thread
    if not bot: return jsonify({"status": "error", "message": "Dobot not connected"}), 400
    if drawing_thread and drawing_thread.is_alive(): return jsonify({"status": "error", "message": "Already drawing"}), 400
    if not processed_data.get("processed_paths"):
        return jsonify({"status": "error", "message": "No paths. Process image first."}), 400
    data = request.json
    try:
        start_contour = int(data.get('start_contour', 1))
        speed_percent = float(data.get('speed', 50))
        pen_offset = float(data.get('pen_offset', 0))
        safety_height = float(data.get('safety_height', 10))
        
        dobot_speed_val = (speed_percent / 100.0) * DOBOT_SPEED
        dobot_accel_val = (speed_percent / 100.0) * DOBOT_ACCELERATION
        bot.speed(max(100, dobot_speed_val), max(100, dobot_accel_val))
        
        pen_down_z = ddl.PEN_DOWN_Z + pen_offset 
        pen_up_z = safety_height 
        current_paper_corners = ddl.load_calibration()
        home_x, home_y = current_paper_corners[0] 

        drawing_thread = threading.Thread(
            target=drawing_thread_task, 
            args=(start_contour, pen_down_z, pen_up_z, home_x, home_y)
        )
        drawing_thread.start()
        return jsonify({"status": "success", "message": "Drawing started..."})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route('/progress', methods=['GET'])
def get_progress():
    return jsonify(drawing_state)

@app.route('/pause', methods=['POST'])
def pause_drawing():
    if drawing_thread and drawing_thread.is_alive() and drawing_state["status"] == "drawing":
        drawing_state["status"] = "paused"
        drawing_state["message"] = "Paused"
    return jsonify({"status": "success", "message": "Paused"})

@app.route('/resume', methods=['POST'])
def resume_drawing():
    if drawing_thread and drawing_thread.is_alive() and drawing_state["status"] == "paused":
        drawing_state["status"] = "drawing"
        drawing_state["message"] = "Resuming..."
    return jsonify({"status": "success", "message": "Resumed"})

@app.route('/stop', methods=['POST'])
def stop_drawing():
    drawing_state["stop_flag"] = True 
    if drawing_state["status"] == "paused": drawing_state["status"] = "drawing" 
    return jsonify({"status": "success", "message": "Stop signal sent"})

if __name__ == '__main__':
    print("======================================================")
    print(" 🤖 Dobot Drawing Web Server 🤖")
    print(f" 🌍 Local: http://127.0.0.1:{PORT}") 
    print(f" 📲 Mobile: http://{MY_IP}:{PORT}") 
    print("======================================================")
    app.run(host='0.0.0.0', port=PORT, debug=False)