import cv2
import numpy as np
import time
import json
import sys
import os
from collections import defaultdict, deque
import threading
import queue
import math

# Handle potential import issues
try:
    from ultralytics import YOLO
except ImportError as e:
    print(f"Error importing ultralytics: {e}")
    print("Please restart your Python environment or reinstall ultralytics")
    sys.exit(1)

class VideoBlindSpotDetection:
    def __init__(self, model_path="yolov8n.pt", video_path=None, output_path=None, use_tracking=True):
        """
        Initialize the Video Blind Spot Detection System
        
        Args:
            model_path: Path to YOLOv8 model
            video_path: Path to input video file
            output_path: Path to save output video (optional)
            use_tracking: Whether to use object tracking
        """
        if not video_path or not os.path.exists(video_path):
            raise ValueError(f"Video file not found: {video_path}")
        
        try:
            self.model = YOLO(model_path)
            print(f"✅ Model loaded successfully: {model_path}")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
        
        self.video_path = video_path
        self.output_path = output_path
        self.use_tracking = use_tracking
        
        # Test if tracking is available
        if use_tracking:
            try:
                import lap
                print("✅ Tracking enabled (lap module available)")
            except ImportError:
                print("⚠️ Tracking disabled (lap module not available)")
                self.use_tracking = False
        
        # Initialize video capture
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        # Get video properties
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 30
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.total_frames / self.fps
        
        print(f"📹 Video Properties:")
        print(f"   Resolution: {self.frame_width}x{self.frame_height}")
        print(f"   FPS: {self.fps}")
        print(f"   Duration: {self.duration:.1f}s ({self.total_frames} frames)")
        
        # Initialize video writer if output path is provided
        self.video_writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(output_path, fourcc, self.fps, 
                                              (self.frame_width, self.frame_height))
            print(f"📝 Output will be saved to: {output_path}")
        
        # Initialize tracking variables
        self.track_history = defaultdict(lambda: deque(maxlen=30))
        self.speed_history = defaultdict(lambda: deque(maxlen=10))
        self.distance_history = defaultdict(lambda: deque(maxlen=5))
        
        # Safety thresholds
        self.min_safe_distance = 80
        self.max_safe_speed_diff = 30
        self.blind_spot_zones = self.define_blind_spot_zones()
        
        # Calibration factors
        self.pixel_to_meter_ratio = 0.05
        
        # Colors for visualization
        self.colors = {
            'safe': (0, 255, 0),
            'warning': (0, 255, 255),
            'danger': (0, 0, 255),
            'blind_spot': (255, 0, 255)
        }
        
        # Statistics tracking
        self.stats = {
            'total_detections': 0,
            'danger_alerts': 0,
            'warning_alerts': 0,
            'max_vehicles_detected': 0,
            'processing_times': []
        }
    
    def define_blind_spot_zones(self):
        """Define blind spot zones relative to vehicle position"""
        zones = {
            'left_blind_spot': {
                'x1': 0, 'y1': int(self.frame_height * 0.2),
                'x2': int(self.frame_width * 0.3), 'y2': int(self.frame_height * 0.7)
            },
            'right_blind_spot': {
                'x1': int(self.frame_width * 0.7), 'y1': int(self.frame_height * 0.2),
                'x2': self.frame_width, 'y2': int(self.frame_height * 0.7)
            },
            'rear_zone': {
                'x1': int(self.frame_width * 0.2), 'y1': int(self.frame_height * 0.6),
                'x2': int(self.frame_width * 0.8), 'y2': self.frame_height
            }
        }
        return zones
    
    def euclidean_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def calculate_speed(self, track_id, current_pos, current_time):
        """Calculate speed based on position history"""
        if track_id not in self.track_history:
            return 0
        
        history = self.track_history[track_id]
        if len(history) < 2:
            return 0
        
        prev_index = min(5, len(history) - 1)
        prev_pos, prev_time = history[-prev_index]
        
        distance_pixels = self.euclidean_distance(current_pos, prev_pos)
        time_diff = current_time - prev_time
        
        if time_diff <= 0:
            return 0
        
        distance_meters = distance_pixels * self.pixel_to_meter_ratio
        speed_mps = distance_meters / time_diff
        speed_kmh = speed_mps * 3.6
        
        return speed_kmh
    
    def is_in_blind_spot(self, bbox):
        """Check if object is in any blind spot zone"""
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        for zone_name, zone in self.blind_spot_zones.items():
            if (zone['x1'] <= center_x <= zone['x2'] and 
                zone['y1'] <= center_y <= zone['y2']):
                return zone_name
        return None
    
    def assess_safety_level(self, distance, speed_diff, in_blind_spot):
        """Assess safety level"""
        if in_blind_spot and distance < self.min_safe_distance * 1.5:
            return 'danger'
        elif distance < self.min_safe_distance:
            return 'danger'
        elif speed_diff > self.max_safe_speed_diff:
            return 'warning'
        elif in_blind_spot:
            return 'warning'
        else:
            return 'safe'
    
    def draw_blind_spot_zones(self, frame):
        """Draw blind spot zones on the frame"""
        for zone_name, zone in self.blind_spot_zones.items():
            color = self.colors['blind_spot']
            cv2.rectangle(frame, 
                         (zone['x1'], zone['y1']), 
                         (zone['x2'], zone['y2']), 
                         color, 2)
            cv2.putText(frame, zone_name.replace('_', ' ').title(),
                       (zone['x1'] + 10, zone['y1'] + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    def draw_safety_indicators(self, frame, detections):
        """Draw safety indicators and warnings"""
        danger_count = sum(1 for d in detections if d['safety_level'] == 'danger')
        warning_count = sum(1 for d in detections if d['safety_level'] == 'warning')
        
        if danger_count > 0:
            status_color = self.colors['danger']
            status_text = f"DANGER: {danger_count} vehicle(s)"
        elif warning_count > 0:
            status_color = self.colors['warning']
            status_text = f"WARNING: {warning_count} vehicle(s)"
        else:
            status_color = self.colors['safe']
            status_text = "SAFE TO OVERTAKE"
        
        cv2.rectangle(frame, (10, 10), (400, 60), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (400, 60), status_color, 3)
        cv2.putText(frame, status_text, (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        if danger_count == 0 and warning_count == 0:
            cv2.putText(frame, "✓ CLEAR TO OVERTAKE", (20, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['safe'], 2)
        else:
            cv2.putText(frame, "✗ DO NOT OVERTAKE", (20, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['danger'], 2)
    
    def process_detections(self, frame, results, frame_time):
        """Process YOLO detections and calculate metrics"""
        detections = []
        
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()
            class_ids = results[0].boxes.cls.cpu().numpy()
            
            track_ids = None
            if (self.use_tracking and hasattr(results[0].boxes, 'id') 
                and results[0].boxes.id is not None):
                track_ids = results[0].boxes.id.cpu().numpy()
            
            for i, (box, conf, cls_id) in enumerate(zip(boxes, confidences, class_ids)):
                if int(cls_id) not in [2, 3, 5, 7]:  # Vehicle classes only
                    continue
                    
                if conf < 0.5:
                    continue
                
                x1, y1, x2, y2 = box.astype(int)
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                
                if track_ids is not None:
                    track_id = int(track_ids[i])
                else:
                    track_id = f"obj_{center_x//50}_{center_y//50}"
                
                current_pos = (center_x, center_y)
                speed = self.calculate_speed(track_id, current_pos, frame_time)
                
                self.track_history[track_id].append((current_pos, frame_time))
                self.speed_history[track_id].append(speed)
                
                vehicle_pos = (self.frame_width // 2, int(self.frame_height * 0.9))
                distance = self.euclidean_distance(current_pos, vehicle_pos)
                
                blind_spot_zone = self.is_in_blind_spot(box)
                our_speed = 60
                speed_diff = abs(speed - our_speed) if speed > 5 else 0
                safety_level = self.assess_safety_level(distance, speed_diff, blind_spot_zone)
                
                class_names = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck']
                class_name = class_names[int(cls_id)] if int(cls_id) < len(class_names) else 'vehicle'
                
                detection = {
                    'bbox': (x1, y1, x2, y2),
                    'center': current_pos,
                    'confidence': conf,
                    'class_id': int(cls_id),
                    'class_name': class_name,
                    'track_id': track_id,
                    'speed': speed,
                    'distance': distance,
                    'blind_spot_zone': blind_spot_zone,
                    'safety_level': safety_level,
                    'speed_diff': speed_diff
                }
                detections.append(detection)
        
        return detections
    
    def draw_detections(self, frame, detections):
        """Draw detection boxes and information"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            color = self.colors[det['safety_level']]
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            class_name = det['class_name'].title()
            track_info = f"ID: {det['track_id']}"
            speed_text = f"Speed: {det['speed']:.1f} km/h"
            distance_text = f"Dist: {det['distance']:.0f}px"
            safety_text = det['safety_level'].upper()
            conf_text = f"Conf: {det['confidence']:.2f}"
            
            text_lines = [class_name, track_info, speed_text, distance_text, safety_text, conf_text]
            text_height = 15 * len(text_lines)
            text_width = 220
            
            text_x = min(x1, frame.shape[1] - text_width)
            text_y = max(y1 - text_height - 5, text_height)
            
            cv2.rectangle(frame, (text_x, text_y - text_height), 
                         (text_x + text_width, text_y), (0, 0, 0), -1)
            cv2.rectangle(frame, (text_x, text_y - text_height), 
                         (text_x + text_width, text_y), color, 1)
            
            for i, text in enumerate(text_lines):
                cv2.putText(frame, text, (text_x + 5, text_y - text_height + i * 15 + 12),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            cv2.circle(frame, det['center'], 3, color, -1)
            
            if det['blind_spot_zone']:
                cv2.putText(frame, "⚠ BLIND SPOT", (x1, y2 + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['blind_spot'], 2)
    
    def draw_progress_bar(self, frame, current_frame, total_frames):
        """Draw video progress bar"""
        progress = current_frame / total_frames if total_frames > 0 else 0
        bar_width = 300
        bar_height = 20
        bar_x = frame.shape[1] - bar_width - 20
        bar_y = frame.shape[0] - 40
        
        # Background
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
        # Progress
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_width * progress), bar_y + bar_height), (0, 255, 0), -1)
        # Border
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (255, 255, 255), 2)
        
        # Time info
        current_time = current_frame / self.fps
        cv2.putText(frame, f"{current_time:.1f}s / {self.duration:.1f}s ({progress*100:.1f}%)", 
                   (bar_x, bar_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def process_video(self, show_preview=True, save_stats=True):
        """Process the entire video"""
        print(f"\n🎬 Processing video: {os.path.basename(self.video_path)}")
        print(f"🎯 Tracking: {'ENABLED' if self.use_tracking else 'DISABLED'}")
        print("\n" + "="*60)
        
        if show_preview:
            print("🎮 Controls (Preview Mode):")
            print("  • Press 'q' to quit")
            print("  • Press 's' to save screenshot")
            print("  • Press SPACE to pause/resume")
            print("  • Press 'f' to toggle fast forward")
            print("\n" + "="*60)
        
        frame_count = 0
        processing_start_time = time.time()
        paused = False
        fast_forward = False
        
        try:
            while True:
                if not paused:
                    ret, frame = self.cap.read()
                    if not ret:
                        print("\n✅ Reached end of video")
                        break
                    
                    frame_count += 1
                    frame_time = frame_count / self.fps
                    
                    # Process frame
                    process_start = time.time()
                    
                    if self.use_tracking:
                        try:
                            results = self.model.track(frame, persist=True, verbose=False)
                        except Exception as e:
                            print(f"⚠️ Tracking failed, using detection: {e}")
                            self.use_tracking = False
                            results = self.model(frame, verbose=False)
                    else:
                        results = self.model(frame, verbose=False)
                    
                    detections = self.process_detections(frame, results, frame_time)
                    process_time = time.time() - process_start
                    self.stats['processing_times'].append(process_time)
                    
                    # Update statistics
                    self.stats['total_detections'] += len(detections)
                    self.stats['max_vehicles_detected'] = max(self.stats['max_vehicles_detected'], len(detections))
                    
                    danger_count = sum(1 for d in detections if d['safety_level'] == 'danger')
                    warning_count = sum(1 for d in detections if d['safety_level'] == 'warning')
                    
                    if danger_count > 0:
                        self.stats['danger_alerts'] += 1
                    if warning_count > 0:
                        self.stats['warning_alerts'] += 1
                    
                    # Draw visualizations
                    self.draw_blind_spot_zones(frame)
                    self.draw_detections(frame, detections)
                    self.draw_safety_indicators(frame, detections)
                    self.draw_progress_bar(frame, frame_count, self.total_frames)
                    
                    # Draw system info
                    info_y = frame.shape[0] - 100
                    cv2.putText(frame, f"Frame: {frame_count}/{self.total_frames}", 
                               (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    cv2.putText(frame, f"Time: {frame_time:.1f}s", 
                               (10, info_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    cv2.putText(frame, f"Vehicles: {len(detections)}", 
                               (10, info_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    cv2.putText(frame, f"Process: {process_time*1000:.1f}ms", 
                               (10, info_y + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    # Save frame to output video
                    if self.video_writer:
                        self.video_writer.write(frame)
                    
                    # Show progress
                    if frame_count % 30 == 0:
                        progress = (frame_count / self.total_frames) * 100
                        elapsed = time.time() - processing_start_time
                        fps = frame_count / elapsed if elapsed > 0 else 0
                        eta = (self.total_frames - frame_count) / fps if fps > 0 else 0
                        print(f"📊 Progress: {progress:.1f}% | FPS: {fps:.1f} | ETA: {eta:.1f}s")
                
                # Show preview if enabled
                if show_preview:
                    display_frame = frame.copy() if not paused else frame
                    if paused:
                        cv2.putText(display_frame, "⏸ PAUSED - Press SPACE to resume", 
                                   (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    if fast_forward:
                        cv2.putText(display_frame, "⏩ FAST FORWARD", 
                                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
                    
                    cv2.imshow('🎬 Video Processing Preview', display_frame)
                    
                    # Handle keyboard input
                    wait_time = 1 if fast_forward else 30
                    key = cv2.waitKey(wait_time) & 0xFF
                    
                    if key == ord('q'):
                        print("\n⛔ Processing interrupted by user")
                        break
                    elif key == ord('s'):
                        filename = f'video_screenshot_{frame_count}_{int(time.time())}.jpg'
                        cv2.imwrite(filename, frame)
                        print(f"📸 Screenshot saved: {filename}")
                    elif key == ord(' '):  # Space bar
                        paused = not paused
                        print("⏸ Paused" if paused else "▶ Resumed")
                    elif key == ord('f'):
                        fast_forward = not fast_forward
                        print("⏩ Fast forward ON" if fast_forward else "▶ Normal speed")
        
        except KeyboardInterrupt:
            print("\n⛔ Processing interrupted by user")
        except Exception as e:
            print(f"❌ Error during processing: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            # Cleanup and show statistics
            self.cap.release()
            if self.video_writer:
                self.video_writer.release()
            if show_preview:
                cv2.destroyAllWindows()
            
            total_time = time.time() - processing_start_time
            avg_fps = frame_count / total_time if total_time > 0 else 0
            avg_process_time = np.mean(self.stats['processing_times']) if self.stats['processing_times'] else 0
            
            print(f"\n{'='*60}")
            print(f"📊 PROCESSING COMPLETE - STATISTICS")
            print(f"{'='*60}")
            print(f"📹 Frames processed: {frame_count}/{self.total_frames}")
            print(f"⏱️ Total processing time: {total_time:.1f}s")
            print(f"🚀 Average processing FPS: {avg_fps:.1f}")
            print(f"⚡ Average frame process time: {avg_process_time*1000:.1f}ms")
            print(f"🚗 Total vehicle detections: {self.stats['total_detections']}")
            print(f"📈 Max vehicles in single frame: {self.stats['max_vehicles_detected']}")
            print(f"🚨 Danger alerts: {self.stats['danger_alerts']} frames")
            print(f"⚠️ Warning alerts: {self.stats['warning_alerts']} frames")
            
            if self.output_path and os.path.exists(self.output_path):
                file_size = os.path.getsize(self.output_path) / (1024*1024)  # MB
                print(f"💾 Output saved: {self.output_path} ({file_size:.1f} MB)")
            
            # Save statistics to JSON
            if save_stats:
                stats_file = f"processing_stats_{int(time.time())}.json"
                stats_data = {
                    'video_path': self.video_path,
                    'output_path': self.output_path,
                    'total_frames': self.total_frames,
                    'processed_frames': frame_count,
                    'processing_time': total_time,
                    'avg_fps': avg_fps,
                    'avg_process_time': avg_process_time,
                    'statistics': self.stats
                }
                
                with open(stats_file, 'w') as f:
                    json.dump(stats_data, f, indent=2, default=str)
                print(f"📊 Statistics saved: {stats_file}")

if __name__ == "__main__":
    # Configuration
    VIDEO_PATH = r"C:\Users\tharshananth N\Downloads\21894391-preview.mp4"
    OUTPUT_PATH = "blind_spot_detection_output.mp4"  # Set to None to disable saving
    MODEL_PATH = "yolov8n.pt"
    
    config = {
        'show_preview': True,        # Show real-time preview window
        'save_output': True,         # Save processed video
        'save_stats': True,          # Save processing statistics
        'use_tracking': True,        # Enable object tracking
        'min_safe_distance': 100,    # Adjust based on video scale
        'pixel_to_meter_ratio': 0.03 # Adjust based on video scale
    }
    
    print("🎬 Video Blind Spot Detection System")
    print("=" * 50)
    print(f"📁 Input Video: {os.path.basename(VIDEO_PATH)}")
    print(f"📝 Output Video: {OUTPUT_PATH if config['save_output'] else 'None (preview only)'}")
    print(f"🤖 Model: {MODEL_PATH}")
    print("=" * 50)
    
    try:
        # Check if video file exists
        if not os.path.exists(VIDEO_PATH):
            print(f"❌ Video file not found: {VIDEO_PATH}")
            print("💡 Please check the file path and try again")
            sys.exit(1)
        
        # Initialize processor
        processor = VideoBlindSpotDetection(
            model_path=MODEL_PATH,
            video_path=VIDEO_PATH,
            output_path=OUTPUT_PATH if config['save_output'] else None,
            use_tracking=config['use_tracking']
        )
        
        # Update configuration
        processor.min_safe_distance = config['min_safe_distance']
        processor.pixel_to_meter_ratio = config['pixel_to_meter_ratio']
        
        # Process the video
        processor.process_video(
            show_preview=config['show_preview'],
            save_stats=config['save_stats']
        )
        
    except KeyboardInterrupt:
        print("\n⛔ Program interrupted by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n🏁 Program finished. Thank you for using Video Blind Spot Detection System!")