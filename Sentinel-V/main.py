import cv2
import threading
import time
import queue
import winsound
import numpy as np

# Import our agents (we will refactor them next)
from vision_agent import VisionAgent
from reasoning_agent import ReasoningAgent

def play_alarm():
    """Plays a system beep as an alarm on Windows."""
    # winsound.Beep(frequency, duration_ms)
    winsound.Beep(1000, 500)
    winsound.Beep(1000, 500)

def reasoning_worker(reasoning_queue, result_queue, reasoning_agent):
    """
    Background worker that waits for frames in the queue,
    sends them to the reasoning agent, and puts the result in result_queue.
    """
    while True:
        try:
            # Block until a frame is available
            frame, timestamp = reasoning_queue.get(timeout=1.0)
            if frame is None:
                break # Exit signal
            
            print(f"[{time.strftime('%X')}] 🤖 Thread: Sending frame to AI for analysis...")
            # Downsize the frame to dramatically save on Gemini Input Tokens
            # 320x240 is still plenty of resolution for Gemini to detect safety hazards
            small_frame = cv2.resize(frame, (320, 240))
            
            # Save frame temporarily for Gemini
            temp_path = "temp_hazard.jpg"
            cv2.imwrite(temp_path, small_frame)
            
            # Call Gemini
            decision = reasoning_agent.analyze_image(temp_path)
            print(f"[{time.strftime('%X')}] 🤖 Thread: AI Decision Received: {decision}")
            
            # Put result back for the main thread
            result_queue.put((decision, timestamp))
            reasoning_queue.task_done()
            
        except queue.Empty:
            continue
        except Exception as e:
            print(f"Error in reasoning thread: {e}")
            result_queue.put(("ERROR", time.time()))

def main():
    print("Initializing Sentinel-V System...")
    vision = VisionAgent()
    reasoning = ReasoningAgent()
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    # Queues for communicating with background thread
    reasoning_queue = queue.Queue(maxsize=1) # Keep maxsize small so we only process latest
    result_queue = queue.Queue()
    
    # Start background thread
    ai_thread = threading.Thread(
        target=reasoning_worker, 
        args=(reasoning_queue, result_queue, reasoning),
        daemon=True
    )
    ai_thread.start()

    last_ai_call_time = 0
    cooldown_seconds = 2 # Lowered to 2s since we are no longer rate-limited by Gemini APIs!
    
    # State tracking
    current_status = "STATUS: INITIALIZING"
    status_color = (0, 255, 255) # Yellow
    alarm_triggered = False
    
    print("Sentinel-V Active. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Vision Processing
        processed_frame, is_hazard_detected = vision.process_frame(frame)
        
        # 2. Check for AI Results
        try:
            while True:  # Drain all available results, keeping only newest
                decision, _ = result_queue.get_nowait()
                current_status = decision
                
                if "SHUTDOWN" in current_status.upper():
                    status_color = (0, 0, 255) # Red
                    if not alarm_triggered:
                        # Trigger alarm in background so it doesn't block video
                        threading.Thread(target=play_alarm, daemon=True).start()
                        alarm_triggered = True
                        print("🚨🚨🚨 SHUTDOWN ACTION TRIGGERED 🚨🚨🚨")
                elif "CLEAR" in current_status.upper():
                    status_color = (0, 255, 0) # Green
                    alarm_triggered = False # Reset alarm flag
                else:
                     status_color = (0, 165, 255) # Orange for unknown/error
                     
        except queue.Empty:
            pass

        # 3. Trigger AI if needed
        if is_hazard_detected:
            current_time = time.time()
            if current_time - last_ai_call_time > cooldown_seconds:
                # Need new analysis
                if reasoning_queue.empty(): # Only add if thread is free/queue is empty
                    reasoning_queue.put((frame.copy(), current_time))
                    last_ai_call_time = current_time
                    current_status = "STATUS: ANALYZING..."
                    status_color = (0, 255, 255)

        # 4. Draw overlays
        # Draw status banner at top
        cv2.rectangle(processed_frame, (0, 0), (processed_frame.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(processed_frame, f"System: {current_status}", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        
        # If shutdown, draw red border
        if "SHUTDOWN" in current_status.upper():
            cv2.rectangle(processed_frame, (0, 0), (processed_frame.shape[1], processed_frame.shape[0]), (0, 0, 255), 10)

        # 5. Show frame
        cv2.imshow("Sentinel-V Real-time Monitor", processed_frame)

        # Handle exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Shutting down Sentinel-V.")

if __name__ == "__main__":
    main()
