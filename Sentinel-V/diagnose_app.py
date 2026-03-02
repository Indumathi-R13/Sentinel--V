import cv2
import sys
import os

def diagnose():
    print("--- Sentinel-V Diagnostics ---")
    
    # 1. Check Python and Imports
    print(f"Python Version: {sys.version}")
    try:
        import ultralytics
        print("✅ ultralytics imported")
    except ImportError as e:
        print(f"❌ ultralytics import failed: {e}")

    try:
        import google.generativeai as genai
        print("✅ google-generativeai imported")
    except ImportError as e:
        print(f"❌ google-generativeai import failed: {e}")

    try:
        from PIL import Image
        print("✅ PIL imported")
    except ImportError as e:
        print(f"❌ PIL import failed: {e}")

    # 2. Check Agents Initialization
    try:
        from vision_agent import VisionAgent
        print("Initializing VisionAgent...")
        vision = VisionAgent()
        print("✅ VisionAgent initialized")
    except Exception as e:
        print(f"❌ VisionAgent failed: {e}")

    try:
        from reasoning_agent import ReasoningAgent
        print("Initializing ReasoningAgent...")
        reasoning = ReasoningAgent()
        print("✅ ReasoningAgent initialized")
    except Exception as e:
        print(f"❌ ReasoningAgent failed: {e}")

    # 3. Check Camera
    print("Checking Camera...")
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print("✅ Camera opened and frame captured successfully")
        else:
            print("❌ Camera opened but failed to capture frame")
        cap.release()
    else:
        print("❌ Could not open camera (index 0)")

if __name__ == "__main__":
    diagnose()
