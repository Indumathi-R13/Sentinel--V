import os
import cv2
from reasoning_agent import ReasoningAgent

def test_gemini_integration():
    print("--- Starting Gemini Integration Test ---")
    
    # Initialize Agent
    agent = ReasoningAgent()
    
    if not agent.model:
        print("❌ TEST FAILED: Gemini Model not initialized. Please set GOOGLE_API_KEY in .env")
        return

    # 1. Create a dummy image for testing (or use an existing one)
    # Let's try to use temp_hazard.jpg if it exists, otherwise create a black one
    test_image = "test_frame.jpg"
    if os.path.exists("temp_hazard.jpg"):
        test_image = "temp_hazard.jpg"
    else:
        import numpy as np
        black_img = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.putText(black_img, "TEST FRAME: PERSON NEAR FORKLIFT", (10, 120), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imwrite(test_image, black_img)
    
    print(f"Testing with image: {test_image}")
    
    # 2. Call analyze_image
    result = agent.analyze_image(test_image)
    
    print(f"\nFinal Result: {result}")
    
    if "SHUTDOWN" in result or "CLEAR" in result:
        print("[SUCCESS] TEST PASSED: Gemini returned a valid safety action.")
    else:
        print("[FAILURE] TEST FAILED: Gemini returned an unexpected format.")

if __name__ == "__main__":
    test_gemini_integration()
