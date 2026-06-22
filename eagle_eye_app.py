import sys
import cv2
from typing import Optional
import numpy
import datetime
import sqlite3
import os
from vmbpy import *
import time
import threading
import logging
from logging.handlers import RotatingFileHandler
from queue import Queue, Empty
import multiprocessing
from collections import deque
from ultralytics import YOLO
import math
import requests
import concurrent.futures
import csv
import torch
from pycomm3 import LogixDriver
import shutil
from flask import Flask, render_template, request, redirect, url_for, Response, jsonify, send_from_directory
from flask_socketio import SocketIO, emit
from werkzeug.utils import secure_filename
import base64
import socket
import paramiko

#setup the webserver
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 1024  # 1 GB, YOLO models can be large
socketio = SocketIO(app, async_mode='threading')
live_feed_active = True
log_buffer = deque(maxlen=200)
ssh_sessions = {}

#Camera Constants
FRAME_HEIGHT = 200
FRAME_WIDTH = 2064
#OFFSETY= 600
OFFSETY= 750
FRAME_QUEUE_SIZE = 10
#Engineer mode
ENG_PASSWORD = 'engineer123'

#Paths to resources
PATH = os.path.dirname(os.path.abspath(__file__))
R_PATH = os.path.join(PATH, "Resources")
DONALDSON_ICON = os.path.join(R_PATH, "donaldson.ico")
DATABASE = os.path.join(R_PATH, "laser_leak_parameter1.db")
LEAKPIC = os.path.join(R_PATH, "leak_temp.png")
IMGPROPIC = os.path.join(R_PATH, "process_temp.png")
LOG_FILE = os.path.join(PATH, "Leak_Inspection_AI.log")
AI_TRAIN_DIR = os.path.join(PATH, "AI_Training")
PIC_DIR = os.path.join(PATH, "Pictures")
GALLERY_DIR = os.path.join(PATH, "temp_picture")
GALLERY_MAX = 50

class SocketIOLogHandler(logging.Handler):
    def emit(self, record):
        msg = self.format(record)
        log_buffer.append(msg)
        try:
            socketio.emit('log_message', {'message': msg})
        except Exception:
            pass

class DBHandler():
    def __init__(self, database=DATABASE):
        self.r_name=''
        self.brightness=255
        self.contrast=150
        self.gain=24
        self.gamma=0
        self.boxhor=0
        self.boxvert=0
        self.part_end_offset=10
        self.conveyor_spd=90
        self.width=250
        self.length=200
        self.exposure=1000
        self.gain=24
        self.cpxlmm=.5
        self.defcon=30
        self.boxthickness=10

    def check_website_status(self, url):
            try:
                response = requests.get(url, timeout=10)
                status_code = response.status_code
                logging.info(f"URL: {url}, Status Code: {status_code}")
                if response.ok:
                    logging.info("Request successful!")
                    return True
                else:
                    logging.warning("Request failed or returned a non-success status code.")
                    return False
            except requests.exceptions.RequestException as e:
                logging.error(f"Error checking {url}: {e}")
                return False

    def db_get_initial_settings(self):
        logging.info('getting initial settings from database')
        con = sqlite3.connect(DATABASE)
        cur = con.cursor()
        cur.execute("SELECT exposure, camera_pxlmm, gain, boxthickness, boxhor, boxvert, width, length, convey_spd, defcon FROM Initial_Settings WHERE rowid = ?",(0,))
        record = cur.fetchone()
        self.exposure=record[0]
        self.cam_pxlmm=record[1]
        self.gain=record[2]
        self.boxthickness=record[3]
        self.boxhor=record[4]
        self.boxvert=record[5]
        self.width=record[6]
        self.length=record[7]
        self.conveyor_spd=record[8]
        self.defectconfidence=record[9]
        con.close()

    def db_update_initial_settings(self):
        logging.info('Updating initial settings in database')
        con = sqlite3.connect(DATABASE)
        cur = con.cursor()
        update_statement = 'UPDATE Initial_Settings SET exposure=?, camera_pxlmm=?, gain=?, boxthickness=?, boxhor=?, boxvert=?, width=?, length=?, convey_spd=?, defcon=? WHERE rowid = ?'
        cur.execute(update_statement, (self.exposure, self.cam_pxlmm, self.gain, self.boxthickness, self.boxhor, self.boxvert, self.width, self.length, self.conveyor_spd, self.defectconfidence,0,))
        con.commit()
        con.close()

    def db_get_plc_settings(self):
        logging.info('Getting part recipe from database')
        con = sqlite3.connect(DATABASE)
        cur = con.cursor()
        cur.execute("SELECT plc_ip, aoi_name FROM Resources WHERE rowid = 0",)
        record = cur.fetchone()
        PLC_IP_ADDRESS=record[0]
        AOI_NAME=record[1]
        con.close()
        return PLC_IP_ADDRESS, AOI_NAME

    def db_update_plc_settings(self, ip_address, aoi_name):
        logging.info('Updating ip address values into database')
        con = sqlite3.connect(DATABASE)
        update_statement = "UPDATE Resources SET plc_ip=?, aoi_name=? WHERE rowid = 0"
        cur = con.cursor()
        cur.execute(update_statement, (ip_address,aoi_name,))
        con.commit()
        con.close()

    def db_update_aimodel(self, model_name):
        logging.info('Updating ai model name values into database')
        con = sqlite3.connect(DATABASE)
        update_statement = "UPDATE Resources SET model=? WHERE rowid = 0"
        cur = con.cursor()
        cur.execute(update_statement, (model_name,))
        con.commit()
        con.close()

    def db_get_aimodel(self):
        logging.info('Getting part recipe from database')
        con = sqlite3.connect(DATABASE)
        cur = con.cursor()
        cur.execute("SELECT model FROM Resources WHERE rowid = 0",)
        record = cur.fetchone()
        MODELNAME=record[0]
        con.close()
        return MODELNAME

class AIimageProcess():
    def __init__(self):
        self.FONT = cv2.FONT_HERSHEY_SIMPLEX
        self.ai_server_running=True
        self.defectconfidence=30
        device = 'cuda-GPU' if torch.cuda.is_available() else 'cpu'
        logging.info(f'Using device: {device}')

    def get_ai_display(self, file_path):
        logging.info('Retrieving AI display image')
        results = MODEL.predict(file_path, imgsz=800, conf=self.defectconfidence/100)
        defect_count=0
        total_confidence = 0
        #annotated_image = results[0].plot(conf=True, labels=False)
        img = cv2.imread(file_path) 
        for result in results:
            for box in result.boxes:
                img=leakmapobj.draw_detect_rec(img, box)
                confidence = box.conf
                class_id = int(box.cls)
                class_name = MODEL.names[class_id]
                if class_name == 'leaker':
                    defect_count += 1
                total_confidence += confidence

        if defect_count > 0:
            avg_conf_tensor = (total_confidence / defect_count)*100
            avg_conf = round(avg_conf_tensor.item(),2)
            ret_leak = 'Leak Found'
        else:
            avg_conf = 0
            ret_leak = 'No Leak Found'
        return img,ret_leak, defect_count, avg_conf
    
    def draw_detect_rec(self, img, box):
        font_size = 1
        rec_thickness=2
        det_color = (255, 0, 0)
        det_font_color = (255, 255, 255)

        rec= box.xyxy.cpu().numpy()
        x1, y1, x2, y2 = map(int, rec[0][:4])
        roi = img[y1:y2, x1:x2]   
        conf=(box.conf[0])*100
        heatmap_image = cv2.applyColorMap(roi, cv2.COLORMAP_JET)
        blur = cv2.GaussianBlur(heatmap_image,(13,13), 11)
        heatmap_img = cv2.applyColorMap(blur, cv2.COLORMAP_JET)
        super_imposed_img = cv2.addWeighted(heatmap_img, 0.2, roi, 0.8, 0)
        img[y1:y2, x1:x2] = super_imposed_img
        cv2.rectangle(img, (x1, y1), (x2, y2), det_color, rec_thickness)
        (text_width, text_height), baseline = cv2.getTextSize(f'{conf:.2f}', self.FONT, font_size, 1)
        padding_x = 1
        padding_y = 1
        cv2.rectangle(img, (x1-1, y1 - text_height - baseline - padding_y), (x1 + text_width + padding_x, y1), det_color, -1)
        cv2.putText(img, f'{conf:.2f}', (x1, y1-5), self.FONT, font_size, det_font_color, 1)
        return img

class Leakmap(DBHandler, AIimageProcess):
    def __init__(self):
        DBHandler.__init__(self)
        AIimageProcess.__init__(self)
        self.red=(0,0,255)
        self.green=(0,255,0)
        self.fontScale = 1

    def draw_boarder(self,img, bool_leak):
        height, width = img.shape[:2]
        if (bool_leak):
            logging.info('Leak Found')
            part_img=cv2.rectangle(img, (2, 2), (width-2,height-2), self.red, 4)
            part_img=cv2.putText(img, 'Leak Found', (int(width/2)-100, height-25), self.FONT, self.fontScale, self.red , 2, cv2.LINE_AA)
        else:
            logging.info('No Leak Found')
            part_img=cv2.rectangle(img, (2, 2), (width-2,height-2), self.green, 4)
            part_img=cv2.putText(img, '', (int(width/2)-100, height-25), self.FONT, self.fontScale, self.green , 2, cv2.LINE_AA)
        return part_img
    
    def save_img(self, img, loc):
        logging.info(f'Saving image to {loc}')
        frame = self.resize_with_aspect_ratio(img, awidth=800)
        cv2.imwrite(loc, frame)

    def create_linescan(self):
        logging.info('Creating canvas to linescan onto')
        self.canvas_margin=50
        canvas_width=int((self.width)*(self.cam_pxlmm)+ (2*self.canvas_margin))
        self.canvas_height=int((self.length+self.width)*(self.cam_pxlmm)+ (2*self.canvas_margin))
        canvas_img=numpy.zeros([self.canvas_height,canvas_width],dtype=numpy.uint8)
        canvas_img.fill(255)
        return canvas_img

    def linescan_part(self, img, inc_mm, roi, last_delta_mm):
        interval=inc_mm-last_delta_mm
        pxl_height=(interval*self.cam_pxlmm)+2
        resize_height = math.ceil(pxl_height)
        dim = (roi.shape[1], resize_height)
        resized_roi = cv2.resize(roi, dim, interpolation = cv2.INTER_AREA)
        roi_width = resized_roi.shape[1]
        roi_height = resized_roi.shape[0]
        #roi_mid=int(roi_height/2)
        img_width = img.shape[1]
        self.mapoff=self.canvas_height-self.canvas_margin
        x=img_width//2-(roi_width//2)
        y=int(self.mapoff-(inc_mm*self.cam_pxlmm))
        try:
            img[y:y+roi_height-2, x:x+roi_width-2]= resized_roi[1:roi_height-1, 1:roi_width-1]
        except Exception as e:
            logging.error(f"Exception in linescan process: {e}")
            IO_obj.camera_event.clear()
        return img

    def resize_with_aspect_ratio(self, image, awidth=None, aheight=None):
        h, w = image.shape[:2]
        aspect_ratio = w / h
        if awidth is None:
            new_height = int(aheight / aspect_ratio)
            resized_image = cv2.resize(image, (aheight, new_height), interpolation=cv2.INTER_AREA)
        else:
            new_width = int(awidth * aspect_ratio)
            resized_image = cv2.resize(image, (new_width, awidth), interpolation=cv2.INTER_AREA)
        return resized_image

class VimbaCamHandler(threading.Thread):
    def __init__(self):
        super().__init__()
        self.display_queue = Queue(10)
        self.opencv_display_format = PixelFormat.Bgr8
        self.current_exposure=1000
        self.current_gamma=0.5
        self.current_gain=0
        self.current_blacklevel=0
        self.Vimba_res_width=FRAME_WIDTH
        self.Vimba_res_height=FRAME_HEIGHT
        self.scale_percent=.5
        self.set_starthorz=10
        self.set_startvert=100
        self.red=(0,0,255)
        self.green=(0,255,0)
        self.set_texthor=600
        self.set_textver=15
        self.FONT = cv2.FONT_HERSHEY_SIMPLEX
        self.fontScale = 1
        self.alive = True
        self.leak_detect_st=False
        self.camera_started=False
        self.camera_ready=False
        self.pic_num=0
        self.camera_stopped=False
        self.live_view=self.create_dummy_frame()
        self.live_view_lock = threading.Lock()
        self.camera_state='Not Started'

    def __call__(self, cam: Camera, stream: Stream, frame: Frame):
        if frame.get_status() == FrameStatus.Complete:
            #logging.info('{} acquired {}'.format(cam, frame))

            # Convert frame if it is not already the correct format
            if frame.get_pixel_format() == self.opencv_display_format:
                display = frame
            else:
                # This creates a copy of the frame. The original `frame` object can be requeued
                # safely while `display` is used
                display = frame.convert_pixel_format(self.opencv_display_format)
            if self.display_queue.full():
                try:
                    self.display_queue.get_nowait()
                except Exception:
                    pass
            self.display_queue.put_nowait(display.as_opencv_image())

        cam.queue_frame(frame)

    def abort(self, reason: str, return_code: int = 1, usage: bool = False):
        logging.warning(f"Aborting: {reason}\n")
        self.stop()

    def parse_args(self) -> Optional[str]:
        args = sys.argv[1:]
        argc = len(args)

        for arg in args:
            if arg in ('/h', '-h'):
                sys.exit(0)

        if argc > 1:
            self.abort(reason="Invalid number of arguments. Abort.", return_code=2, usage=True)

        return None if argc == 0 else args[0]

    def get_camera(self, camera_id: Optional[str]) -> Camera:
        with VmbSystem.get_instance() as vmb:
            if camera_id:
                try:
                    return vmb.get_camera_by_id(camera_id)

                except VmbCameraError:
                    self.abort('Failed to access Camera \'{}\'. Abort.'.format(camera_id))

            else:
                cams = vmb.get_all_cameras()
                if not cams:
                    self.abort('No Cameras accessible. Abort.')

                return cams[0]

    def set_nearest_value(self,cam: Camera, feat_name: str, feat_value: int):
    # Helper function that tries to set a given value. If setting of the initial value failed
    # it calculates the nearest valid value and sets the result. This function is intended to
    # be used with Height and Width Features because not all Cameras allow the same values
    # for height and width.
        feat = cam.get_feature_by_name(feat_name)

        try:
            feat.set(feat_value)

        except VmbFeatureError:
            min_, max_ = feat.get_range()
            inc = feat.get_increment()

            if feat_value <= min_:
                val = min_

            elif feat_value >= max_:
                val = max_

            else:
                val = (((feat_value - min_) // inc) * inc) + min_

            feat.set(val)

            msg = ('Camera {}: Failed to set value of Feature \'{}\' to \'{}\': '
                'Using nearest valid value \'{}\'. Note that, this causes resizing '
                'during processing, reducing the frame rate.')
            Log.get_instance().info(msg.format(cam.get_id(), feat_name, feat_value, val))

    def setup_camera(self, cam: Camera):
        with cam:
            self.set_nearest_value(cam, 'Height', FRAME_HEIGHT)
            self.set_nearest_value(cam, 'Width', FRAME_WIDTH)
            self.set_nearest_value(cam, 'OffsetY', OFFSETY)
            
            try:
                cam.ExposureAuto.set('Off')

            except (AttributeError, VmbFeatureError):
                pass
            try:
                cam.BalanceWhiteAuto.set('Off')
            except (AttributeError, VmbFeatureError):
                pass
            try:
                stream = cam.get_streams()[0]
                stream.GVSPAdjustPacketSize.run()
                while not stream.GVSPAdjustPacketSize.is_done():
                    pass

            except (AttributeError, VmbFeatureError):
                pass

    def setup_pixel_format(self, cam: Camera):
        # Query available pixel formats. Prefer color formats over monochrome formats
        cam_formats = cam.get_pixel_formats()
        cam_color_formats = intersect_pixel_formats(cam_formats, COLOR_PIXEL_FORMATS)
        convertible_color_formats = tuple(f for f in cam_color_formats
                                        if self.opencv_display_format in f.get_convertible_formats())

        cam_mono_formats = intersect_pixel_formats(cam_formats, MONO_PIXEL_FORMATS)
        convertible_mono_formats = tuple(f for f in cam_mono_formats
                                        if self.opencv_display_format in f.get_convertible_formats())

        # if OpenCV compatible color format is supported directly, use that
        if self.opencv_display_format in cam_formats:
            cam.set_pixel_format(self.opencv_display_format)

        # else if existing color format can be converted to OpenCV format do that
        elif convertible_color_formats:
            cam.set_pixel_format(convertible_color_formats[0])

        # fall back to a mono format that can be converted
        elif convertible_mono_formats:
            cam.set_pixel_format(convertible_mono_formats[0])

        else:
            self. abort('Camera does not support an OpenCV compatible format. Abort.')

    def get_image(self):
        img = self.display_queue.get(timeout=2.0)
        if img is None:
            return None  # stop sentinel — caller must check for None and break
        display = self.controller(img, leakmapobj.brightness, leakmapobj.contrast)
        return display

    def box_calculations(self):
        margin=0
        self.box_width=int((leakmapobj.width+(2*margin))*(leakmapobj.cam_pxlmm))
        if self.box_width>self.Vimba_res_width:
            self.box_width=self.Vimba_res_width
        self.margin_box_width=int(leakmapobj.width*(leakmapobj.cam_pxlmm))
        self.startbox_hor=int((self.Vimba_res_width/2)-(self.box_width/2)+leakmapobj.boxhor)
        if self.startbox_hor<0:
            self.startbox_hor=0
        self.startbox_hor_margin=int((self.Vimba_res_width/2)-(self.margin_box_width/2)+leakmapobj.boxhor)
        self.thickness=int(leakmapobj.boxthickness)
        self.startbox_ver=int((self.Vimba_res_height/2)-(self.thickness/2)+leakmapobj.boxvert)

    def masking(self, mask, offset):
        resp_roi = mask[self.startbox_ver+offset:self.startbox_ver+self.thickness+offset,self.startbox_hor:self.startbox_hor+self.box_width]
        grey_resp_roi=cv2.cvtColor(resp_roi, cv2.COLOR_BGR2GRAY)
        return grey_resp_roi

    def controller(self, img, brightness=255,contrast=127):
        brightness = int((brightness - 0) * (255 - (-255)) / (510 - 0) + (-255))
        contrast = int((contrast - 0) * (127 - (-127)) / (254 - 0) + (-127))
        if brightness != 0:
            if brightness > 0:
                shadow = brightness
                max = 255
            else:
                shadow = 0
                max = 255 + brightness
            al_pha = (max - shadow) / 255
            ga_mma = shadow
            cal = cv2.addWeighted(img, al_pha, img, 0, ga_mma)
        else:
            cal = img
        if contrast != 0:
            Alpha = float(131 * (contrast + 127)) / (127 * (131 - contrast))
            Gamma = 127 * (1 - Alpha)
            cal = cv2.addWeighted(cal, Alpha, cal, 0, Gamma)
        return cal   

    def create_dummy_frame(self) -> numpy.ndarray:
            cv_frame = numpy.zeros((50, 640, 1), numpy.uint8)
            cv_frame[:] = 0
            cv2.putText(cv_frame, 'No Stream available. Please connect a Camera.', org=(30, 30),
                        fontScale=1, color=255, thickness=1, fontFace=cv2.FONT_HERSHEY_COMPLEX_SMALL)
            resized_frame = self.resize_for_display(cv_frame, 1.7)
            return resized_frame

    def nowait_image(self):
        try:
            self.display_queue.get_nowait()
            self.camera_started=True
        except Exception as e:
            logging.error(f"Exception in Grabbing Frame: {e}")
            self.camera_started=False
            logging.info('No Image from Camera. Try Again.')
            self.cam.stop_streaming()
            time.sleep(1)

    def linescan_process(self, display):
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            part_delta_mm=0
            last_delta_mm=0
            part_start_time = datetime.datetime.now()
            map_img_future = executor.submit(leakmapobj.create_linescan)
            capture_length=(leakmapobj.length+(leakmapobj.width)+leakmapobj.part_end_offset)
            spd = leakmapobj.conveyor_spd
            if spd > 0:
                max_scan_sec = capture_length / spd + 30
            else:
                logging.warning(f'conveyor_spd is {spd} — using 120 s scan timeout')
                max_scan_sec = 120
            scan_deadline = part_start_time + datetime.timedelta(seconds=max_scan_sec)
            while part_delta_mm<capture_length and self.alive and datetime.datetime.now()<scan_deadline:
                try:
                    display = self.get_image()
                except Empty:
                    continue
                if display is None:
                    break
                resp_roi=self.masking(display,0)
                part_current_time = datetime.datetime.now()
                part_delta_sec=(part_current_time-part_start_time).total_seconds()
                part_delta_mm= part_delta_sec*(leakmapobj.conveyor_spd)
                map_img=map_img_future.result()
                map_img_future= executor.submit(leakmapobj.linescan_part, map_img, part_delta_mm, resp_roi, last_delta_mm)
                last_delta_mm=part_delta_mm
                self.live_feed_display(display)
            logging.info('linescan captured')
            map_img=map_img_future.result()
            leakmapobj.save_img(map_img, LEAKPIC)
            img, ret_leak, _, _ = leakmapobj.get_ai_display(LEAKPIC)
            IO_obj.leak.value = (ret_leak == 'Leak Found')
            border = leakmapobj.draw_boarder(img, ret_leak == 'Leak Found')
            leakmapobj.save_img(border, IMGPROPIC)
            save_gallery_image(ret_leak == 'Leak Found')
            display_img_frames()

    def resize_for_display(self, display, scale_percent):
        resize_width = int(display.shape[1] * scale_percent)
        resize_height = int(display.shape[0] * scale_percent)
        dim = (resize_width, resize_height)
        resized_display = cv2.resize(display, dim, interpolation = cv2.INTER_AREA)
        return resized_display

    def live_feed_display(self, display):
        resized_display = self.resize_for_display(display, self.scale_percent)
        cv2.rectangle(resized_display, (int(self.startbox_hor* self.scale_percent), int(self.startbox_ver* self.scale_percent)), (int((self.startbox_hor+self.box_width)* self.scale_percent), int((self.startbox_ver+self.thickness)* self.scale_percent)), (255,0,0), 2)
        cv2.rectangle(resized_display, (int(self.startbox_hor_margin* self.scale_percent), int(self.startbox_ver* self.scale_percent)), (int((self.startbox_hor_margin+self.margin_box_width)* self.scale_percent), int((self.startbox_ver+self.thickness)* self.scale_percent)), (255,0,0), 1)
        with self.live_view_lock:
            self.live_view=resized_display

    def run(self):
        cam_id = self.parse_args()
        self.camera_state = 'Connecting'
        try:
            with VmbSystem.get_instance():
                try:
                    with self.get_camera(cam_id) as self.cam:
                        self.setup_camera(self.cam)
                        self.set_nearest_value(self.cam, 'Gamma', leakmapobj.gamma)
                        self.set_nearest_value(self.cam, 'Gain', leakmapobj.gain)
                        self.set_nearest_value(self.cam, 'ExposureTime', leakmapobj.exposure)
                        self.setup_pixel_format(self.cam)
                        self.cam.start_streaming(handler=self, buffer_count=10)
                        self.camera_ready = True
                        IO_obj.camera_ready.value = True
                        self.camera_state = 'Running'
                        logging.info('Camera started')
                        while self.alive:
                            IO_obj.camera_ready.value = True
                            try:
                                display = self.get_image()
                            except Empty:
                                continue  # idle — camera still connected
                            if display is None:
                                break
                            if IO_obj.camera_event.is_set() or self.leak_detect_st:
                                was_plc_trigger = IO_obj.camera_event.is_set()
                                self.leak_detect_st = False
                                self.camera_state = 'Scanning'
                                socketio.emit('scanning_status', {'scanning': True})
                                try:
                                    self.linescan_process(display)
                                finally:
                                    self.camera_state = 'Running'
                                    socketio.emit('scanning_status', {'scanning': False})
                                    IO_obj.camera_event.clear()
                                    if was_plc_trigger:
                                        IO_obj.plc_event.set()
                            sync_leakmap_from_plc()
                            self.box_calculations()
                            self.live_feed_display(display)
                        self.cam.stop_streaming()
                        logging.info('Camera stopped cleanly')
                except VmbCameraError as e:
                    logging.error(f'Camera connection failed: {e}')
        except Exception as e:
            logging.error(f'Camera error: {e}')
        finally:
            self.camera_ready = False
            IO_obj.camera_ready.value = False
            self._set_disconnected()

    def _set_disconnected(self):
        self.camera_ready = False
        self.camera_state = 'Disconnected'
        with self.live_view_lock:
            self.live_view = self.create_dummy_frame()

    def stop(self):
        self.alive = False

class _QueueHandler(logging.Handler):
    def __init__(self, q):
        super().__init__()
        self.q = q
    def emit(self, record):
        self.q.put_nowait(self.format(record))

class PLC(multiprocessing.Process):
    def __init__(self, PLC_address='', AOI_name=''):
        super().__init__()
        self.log_queue = multiprocessing.Queue()
        self.camera_event = multiprocessing.Event()
        self.plc_event = multiprocessing.Event()
        self.stopping_io_conn = multiprocessing.Value('b', True)
        self.connect_ready = multiprocessing.Value('b', False)
        self.camera_ready = multiprocessing.Value('b', False)
        self.leak = multiprocessing.Value('b', False)
        # Shared parameters — PLC process writes, main process reads via sync_leakmap_from_plc()
        self.p_conveyor_spd = multiprocessing.Value('d', 90.0)
        self.p_width = multiprocessing.Value('d', 250.0)
        self.p_length = multiprocessing.Value('d', 200.0)
        self.p_exposure= multiprocessing.Value('d', 1000.0)
        self.p_gain= multiprocessing.Value('d', 24.0)
        self.p_cam_pxlmm= multiprocessing.Value('d', 0.5)
        self.p_defcon= multiprocessing.Value('d', 30.0)
        self.p_boxthickness = multiprocessing.Value('i', 10)
        self.p_boxhor= multiprocessing.Value('i', 0)
        self.p_boxvert= multiprocessing.Value('i', 0)
        self.PLC_address=PLC_address
        self.AOI_name=AOI_name

    def _read_plc(self, plc, tag):
        try:
            result = plc.read(f'{self.AOI_name}.{tag}')
            if result is not None and result.value is not None:
                return result.value
        except Exception as e:
            logging.warning(f'PLC read failed for {tag}: {e}')
        return None
    
    def _write_plc(self, plc, tag, val):
        try:
            plc.write(f'{self.AOI_name}.{tag}', val)
        except Exception as e:
            logging.warning(f'PLC write failed for {tag}: {e}')

    def parameter_updates(self, plc):
        val = self._read_plc(plc, 'inp_convey_spd')
        if val is not None: self.p_conveyor_spd.value = val
        val = self._read_plc(plc, 'inp_part_width')
        if val is not None: self.p_width.value = val
        val = self._read_plc(plc, 'inp_part_length')
        if val is not None: self.p_length.value = val
        val = self._read_plc(plc, 'inp_cam_exposure')
        if val is not None: self.p_exposure.value = val
        val = self._read_plc(plc, 'inp_cam_gain')
        if val is not None: self.p_gain.value = val
        val = self._read_plc(plc, 'inp_cam_pxlmm')
        if val is not None: self.p_cam_pxlmm.value = val
        val = self._read_plc(plc, 'inp_cam_defcon')
        if val is not None: self.p_defcon.value = val
        val = self._read_plc(plc, 'inp_box_thickness')
        if val is not None: self.p_boxthickness.value = val
        val = self._read_plc(plc, 'inp_box_x')
        if val is not None: self.p_boxhor.value = val
        val = self._read_plc(plc, 'inp_box_y')
        if val is not None: self.p_boxvert.value = val

    def run(self):
        q_handler = _QueueHandler(self.log_queue)
        q_handler.setFormatter(logging.Formatter('%(asctime)s - [PLC] %(levelname)s - %(message)s'))
        root = logging.getLogger()
        root.handlers.clear()
        root.setLevel(logging.INFO)
        root.addHandler(q_handler)
        logging.info(f'IO Process Started  ip={self.PLC_address!r}  aoi={self.AOI_name!r}')
        try:
            with LogixDriver(self.PLC_address, init_tags=False) as plc:
                logging.info(f'LogixDriver connected: {plc.connected}  info: {plc.info}')
                try:
                    plc.get_tag_list()
                    logging.info('get_tag_list() succeeded')
                except Exception as tl_err:
                    logging.warning(f'get_tag_list() failed (template too large — this is OK): {tl_err}')
                while self.stopping_io_conn.value:
                    self.connect_ready.value = True
                    heartbeat=self._read_plc(plc, 'com_out_connecting')
                    if heartbeat==0:
                        self._write_plc(plc, 'com_out_connecting', 1)
                    if self.camera_ready.value==True:
                        self._write_plc(plc, 'com_out_camera_ready', 1)
                        self.parameter_updates(plc)
                        camera_trigger=self._read_plc(plc, 'inp_camera_trigger')
                        if camera_trigger==1 and not self.camera_event.is_set():
                            self._write_plc(plc, 'com_out_scanning', 1)
                            self._write_plc(plc, 'com_out_good_part', 0)
                            self._write_plc(plc, 'com_out_bad_part', 0)
                            self.camera_event.set()
                            self.plc_event.wait()
                            self._write_plc(plc, 'com_out_scanning', 0)
                            if self.leak.value==True:
                                self._write_plc(plc, 'com_out_good_part', 0)
                                self._write_plc(plc, 'com_out_bad_part', 1)
                            else:
                                self._write_plc(plc, 'com_out_good_part', 1)
                                self._write_plc(plc, 'com_out_bad_part', 0)
                            self.plc_event.clear()
                    else:
                        self._write_plc(plc, 'com_out_camera_ready', 0)
                        camera_trigger=self._read_plc(plc, 'inp_camera_trigger')
                        if camera_trigger==1:
                            logging.warning(f'Camera is not connected')

        except Exception as e:
            logging.error(f'IO Process exception: {e}')   
            self.connect_ready.value = False    
    
    def stop(self):
        self.run_flag=False
        self.connect_ready.value = False
        self.camera_event.clear()

def sync_leakmap_from_plc():
    if not IO_obj.is_alive() or not bool(IO_obj.connect_ready.value):
        return
    leakmapobj.conveyor_spd= IO_obj.p_conveyor_spd.value
    leakmapobj.width= IO_obj.p_width.value
    leakmapobj.length= IO_obj.p_length.value
    leakmapobj.cam_pxlmm= IO_obj.p_cam_pxlmm.value
    leakmapobj.defectconfidence = IO_obj.p_defcon.value
    leakmapobj.boxthickness= int(IO_obj.p_boxthickness.value)
    leakmapobj.boxhor= int(IO_obj.p_boxhor.value)
    leakmapobj.boxvert= int(IO_obj.p_boxvert.value)
    leakmapobj.exposure= IO_obj.p_exposure.value
    leakmapobj.gain= IO_obj.p_gain.value
    if cameraobj.is_alive():
        cameraobj.set_nearest_value(cameraobj.cam, 'Gain', leakmapobj.gain)
        cameraobj.set_nearest_value(cameraobj.cam, 'ExposureTime', leakmapobj.exposure)

def _drain_plc_log_queue():
        while True:
            try:
                msg = IO_obj.log_queue.get(timeout=1)
                log_buffer.append(msg)
                socketio.emit('log_message', {'message': msg})
            except Exception:
                pass

def save_gallery_image(leak_found):
    os.makedirs(GALLERY_DIR, exist_ok=True)
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    suffix = 'BAD' if leak_found else 'GOOD'
    filename = f"{timestamp}_{suffix}.jpg"
    shutil.copy2(IMGPROPIC, os.path.join(GALLERY_DIR, filename))
    files = sorted(f for f in os.listdir(GALLERY_DIR) if f.endswith('.jpg'))
    while len(files) > GALLERY_MAX:
        os.remove(os.path.join(GALLERY_DIR, files.pop(0)))
    socketio.emit('new_gallery_image', {'filename': filename, 'leak_found': leak_found})

def display_img_frames():
    ImgProcframe = cv2.imread(IMGPROPIC, cv2.IMREAD_COLOR)
    if ImgProcframe is None:
        return
    ret, buffer = cv2.imencode('.jpg', ImgProcframe)
    if not ret:
        return
    bin_photo = base64.b64encode(buffer)
    socketio.emit('img_display', 'data:image/jpg;base64,' + bin_photo.decode('utf-8'))

@app.route('/')
def index_page():
    return render_template('index.html')

@app.route('/plc_status')
def plc_status():
    connected = IO_obj.is_alive() and bool(IO_obj.connect_ready.value)
    params = {}
    if IO_obj.is_alive():
        params = {
            'conveyor_spd': round(IO_obj.p_conveyor_spd.value, 2),
            'width':        round(IO_obj.p_width.value, 2),
            'length':       round(IO_obj.p_length.value, 2),
            'exposure':     round(IO_obj.p_exposure.value, 2),
            'gain':         round(IO_obj.p_gain.value, 2),
            'cam_pxlmm':    round(IO_obj.p_cam_pxlmm.value, 4),
            'defcon':       round(IO_obj.p_defcon.value, 2),
            'boxthickness': IO_obj.p_boxthickness.value,
            'boxhor':       IO_obj.p_boxhor.value,
            'boxvert':      IO_obj.p_boxvert.value,
        }
    return jsonify({
        'connected': connected,
        'ip':        IO_obj.PLC_address,
        'aoi':       IO_obj.AOI_name,
        'params':    params,
    })

@app.route('/plc_connect', methods=['POST'])
def plc_connect():
    global IO_obj
    if IO_obj.is_alive():
        IO_obj.stopping_io_conn.value = False
        IO_obj.join(timeout=5)
        if IO_obj.is_alive():
            IO_obj.terminate()
            IO_obj.join(timeout=3)
    IO_obj = PLC(PLC_IP, AOI)
    IO_obj.start()
    return jsonify({'success': True})

@app.route('/plc_reconnect', methods=['POST'])
def plc_reconnect():
    return plc_connect()

@app.route('/plc_disconnect', methods=['POST'])
def plc_disconnect():
    global IO_obj
    IO_obj.stopping_io_conn.value = False
    IO_obj.join(timeout=5)
    if IO_obj.is_alive():
        IO_obj.terminate()
        IO_obj.join(timeout=3)
    return jsonify({'success': True})

@app.route('/plc_settings')
def plc_settings():
    return render_template('plc.html')

@app.route('/camera_trigger', methods=['POST'])
def camera_trigger():
    if cameraobj.is_alive():
        cameraobj.leak_detect_st = True
    return jsonify({'success': True})

@app.route('/camera_status')
def camera_status():
    connected = cameraobj.is_alive() and cameraobj.camera_ready
    cam_id = sys.argv[1] if len(sys.argv) > 1 else 'Auto-detect'
    return jsonify({'connected': connected, 'state': cameraobj.camera_state, 'cam_id': cam_id})

@app.route('/camera_connect', methods=['POST'])
def camera_connect():
    global cameraobj
    # Stop any existing thread and wait for VmbSystem to release the device
    if cameraobj.is_alive():
        cameraobj.stop()
        cameraobj.join(timeout=10)
        if cameraobj.is_alive():
            logging.warning('Previous camera thread still alive — GigE session may still be active')
        time.sleep(5)  # wait for GigE heartbeat to expire on the camera side
    cameraobj = VimbaCamHandler()
    cameraobj.start()
    return jsonify({'success': True})

@app.route('/camera_reconnect', methods=['POST'])
def camera_reconnect():
    return camera_connect()

@app.route('/camera_disconnect', methods=['POST'])
def camera_disconnect():
    global cameraobj
    cameraobj.stop()
    cameraobj.join(timeout=10)
    if cameraobj.is_alive():
        logging.warning('Camera thread did not stop cleanly')
    return jsonify({'success': True})

@app.route('/camera_settings')
def camera_settings():
    return render_template('camera.html')

#live feed socketio event
@socketio.on('res_live_feed')
def on_live_feed(_):
    while True:
        if not live_feed_active:
            socketio.sleep(0.1)
            continue
        with cameraobj.live_view_lock:
            frame = cameraobj.live_view.copy()
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            buffer = numpy.zeros((480, 640, 1), numpy.uint8)
        bin_photo = base64.b64encode(buffer)
        socketio.emit('live_feed', 'data:image/jpg;base64,' + bin_photo.decode('utf-8'))
        socketio.sleep(1/30)

@socketio.on('pause_live_feed')
def on_pause_live_feed(_):
    global live_feed_active
    live_feed_active = False

@socketio.on('resume_live_feed')
def on_resume_live_feed(_):
    global live_feed_active
    live_feed_active = True

@app.route('/live')
def live():
    return render_template('live.html')

#leakmap display
@app.route('/leakmap')
def leakmap():
    leakmapobj.display_pic=True
    return render_template('leakmap.html')

@socketio.on('res_img_feed')
def on_img_feed(_):
    display_img_frames()

@app.route('/software_parameter')
def software_parameter():
    plc_ip, aoi_name = leakmapobj.db_get_plc_settings()
    model_name = leakmapobj.db_get_aimodel()
    return render_template('software_parameter.html', plc_ip=plc_ip, aoi_name=aoi_name, model_name=model_name)

@socketio.on('search_models')
def on_search_models(_):
    models = sorted([f for f in os.listdir(R_PATH) if f.endswith('.pt')], reverse=True)
    emit('models_list', {'models': models})

@app.route('/upload_model', methods=['POST'])
def upload_model():
    if 'model_file' not in request.files:
        return jsonify({'success': False, 'message': 'No file provided'}), 400
    file = request.files['model_file']
    if file.filename == '':
        return jsonify({'success': False, 'message': 'No file selected'}), 400
    filename = secure_filename(file.filename)
    if not filename.lower().endswith('.pt'):
        return jsonify({'success': False, 'message': 'Only .pt model files are allowed'}), 400
    dest = os.path.join(R_PATH, filename)
    if os.path.exists(dest):
        return jsonify({'success': False, 'message': f'"{filename}" already exists'}), 409
    try:
        file.save(dest)
    except Exception as e:
        logging.error(f'Model upload failed: {e}')
        return jsonify({'success': False, 'message': str(e)}), 500
    logging.info(f'Uploaded new AI model: {filename}')
    return jsonify({'success': True, 'message': f'Uploaded "{filename}"', 'filename': filename})

@socketio.on('search_aois')
def on_search_aois(data):
    ip_address = data.get('ip_address', '')
    try:
        with LogixDriver(ip_address, init_tags=False) as plc:
            tag_list = plc.get_tag_list()
            aois = []
            for tag in tag_list:
                try:
                    if tag['data_type']['name'] == 'AOI_RO_Comm':
                        aois.append(tag['tag_name'])
                except Exception:
                    pass
            emit('aois_list', {'aois': aois, 'status': f'Connected to {ip_address}', 'connected': True})
    except Exception as e:
        logging.error(f'AOI search failed: {e}')
        emit('aois_list', {'aois': [], 'status': f'Failed to connect: {e}', 'connected': False})

@socketio.on('select_aoi')
def on_select_aoi(data):
    ip_address = data.get('ip_address', '')
    aoi_name = data.get('aoi_name', '')
    try:
        with LogixDriver(ip_address, init_tags=False) as plc:
            version = plc.read(f'{aoi_name}.out_version').value
            emit('aoi_version', {'version': version})
    except Exception as e:
        logging.error(f'AOI version read failed: {e}')
        emit('aoi_version', {'version': None, 'error': str(e)})

@socketio.on('save_plc_settings')
def on_save_plc_settings(data):
    ip_address = data.get('ip_address', '')
    aoi_name = data.get('aoi_name', '')
    try:
        leakmapobj.db_update_plc_settings(ip_address, aoi_name)
        emit('save_result', {'success': True, 'message': 'PLC settings saved successfully.'})
    except Exception as e:
        emit('save_result', {'success': False, 'message': str(e)})

@socketio.on('save_model_setting')
def on_save_model(data):
    model_name = data.get('model_name', '')
    try:
        leakmapobj.db_update_aimodel(model_name)
        emit('save_result', {'success': True, 'message': f'Model "{model_name}" saved successfully.'})
    except Exception as e:
        emit('save_result', {'success': False, 'message': str(e)})

@app.route('/gallery')
def gallery():
    return render_template('gallery.html')

@app.route('/gallery_images')
def gallery_images():
    if not os.path.exists(GALLERY_DIR):
        return jsonify([])
    filt = request.args.get('filter', 'all')
    files = sorted(
        (f for f in os.listdir(GALLERY_DIR) if f.endswith('.jpg')),
        reverse=True
    )
    if filt == 'good':
        files = [f for f in files if '_GOOD' in f]
    elif filt == 'bad':
        files = [f for f in files if '_BAD' in f]
    return jsonify(files)

@app.route('/gallery_image/<filename>')
def gallery_image(filename):
    return send_from_directory(GALLERY_DIR, filename)

@app.route('/log_viewer')
def log_viewer():
    return render_template('log_viewer.html')

@socketio.on('request_log_history')
def on_request_log_history(_):
    emit('log_history', {'messages': list(log_buffer)})

@app.route('/ssh_terminal')
def ssh_terminal():
    return render_template('terminal.html')

def _close_ssh_session(sid):
    session = ssh_sessions.pop(sid, None)
    if session:
        try:
            session['channel'].close()
        except Exception:
            pass
        try:
            session['client'].close()
        except Exception:
            pass

def _ssh_reader(sid, channel):
    while ssh_sessions.get(sid, {}).get('channel') is channel:
        try:
            data = channel.recv(4096)
        except socket.timeout:
            continue
        except Exception:
            break
        if not data:
            break
        socketio.emit('ssh_output', data.decode('utf-8', errors='replace'), room=sid)
    if ssh_sessions.get(sid, {}).get('channel') is channel:
        socketio.emit('ssh_status', {'connected': False, 'message': 'Connection closed'}, room=sid)
        ssh_sessions.pop(sid, None)

@socketio.on('ssh_connect')
def on_ssh_connect(data):
    sid = request.sid
    _close_ssh_session(sid)

    host = (data.get('host') or '').strip()
    username = (data.get('username') or '').strip()
    password = data.get('password') or ''
    try:
        port = int(data.get('port') or 22)
    except ValueError:
        port = 22

    if not host or not username:
        emit('ssh_status', {'connected': False, 'message': 'Host and username are required'})
        return

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(host, port=port, username=username, password=password, timeout=8)
    except Exception as e:
        emit('ssh_status', {'connected': False, 'message': str(e)})
        return

    channel = client.invoke_shell(term='xterm-256color')
    channel.settimeout(1.0)
    ssh_sessions[sid] = {'client': client, 'channel': channel}
    emit('ssh_status', {'connected': True, 'message': f'Connected to {username}@{host}'})
    socketio.start_background_task(_ssh_reader, sid, channel)

@socketio.on('ssh_input')
def on_ssh_input(data):
    session = ssh_sessions.get(request.sid)
    if session:
        try:
            session['channel'].send(data)
        except Exception:
            pass

@socketio.on('ssh_resize')
def on_ssh_resize(data):
    session = ssh_sessions.get(request.sid)
    if session:
        try:
            session['channel'].resize_pty(width=int(data.get('cols', 80)), height=int(data.get('rows', 24)))
        except Exception:
            pass

@socketio.on('ssh_disconnect_session')
def on_ssh_disconnect_session(_):
    _close_ssh_session(request.sid)
    emit('ssh_status', {'connected': False, 'message': 'Disconnected'})

@socketio.on('disconnect')
def on_socketio_disconnect():
    _close_ssh_session(request.sid)

if __name__ == '__main__':
    multiprocessing.freeze_support()
    _log_handler = RotatingFileHandler(LOG_FILE, maxBytes=5*1024*1024, backupCount=3)
    _log_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logging.getLogger().setLevel(logging.INFO)
    logging.getLogger().addHandler(_log_handler)
    socketio_handler = SocketIOLogHandler()
    socketio_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logging.getLogger().addHandler(socketio_handler)
    logging.info('Leak Inspection AI started')
    leakmapobj=Leakmap()
    leakmapobj.db_get_initial_settings()
    PLC_IP, AOI=leakmapobj.db_get_plc_settings()
    model_name=leakmapobj.db_get_aimodel()
    MODEL = YOLO(os.path.join(R_PATH, model_name))
    IO_obj=PLC(PLC_IP, AOI)
    plc_log_thread = threading.Thread(target=_drain_plc_log_queue, daemon=True)
    plc_log_thread.start()
    cameraobj=VimbaCamHandler()
    socketio.run(app, debug=True, port=8000, host='0.0.0.0')