import os
from dotenv import load_dotenv

load_dotenv()


class ReasoningAgent:
    def __init__(self):
        """Initialize the Gemini model for image analysis using the new google.genai SDK."""
        self.model = None
        self.client = None
        api_key = os.getenv("GOOGLE_API_KEY")

        if not api_key:
            print("⚠️ ReasoningAgent: No GOOGLE_API_KEY found. AI analysis disabled.")
            return

        try:
            from google import genai
            self.client = genai.Client(api_key=api_key)
            self.model = "gemini-2.0-flash"
            print("✅ ReasoningAgent: Gemini model initialized (google.genai SDK).")
        except Exception as e:
            print(f"❌ ReasoningAgent: Failed to initialize Gemini: {e}")

    def analyze_scene(self, detected_objects):
        """
        LOCAL rule-based analysis. This runs instantly (no API call)
        and is used as the first line of defense for immediate shutdown.
        """
        objs = [o.lower() for o in detected_objects]

        # 1. THE VEHICLE RULE (Zero Tolerance)
        vehicles = ["car", "truck", "bus", "motorcycle", "forklift"]
        for v in vehicles:
            if v in objs:
                return f"ACTION: SHUTDOWN (Vehicle Detected: {v.upper()})"

        # 2. THE CROWD RULE
        if objs.count("person") > 2:
            return "ACTION: SHUTDOWN (Crowd Detected)"

        # 3. THE SINGLE PERSON RULE
        if "person" in objs:
            return "STATUS: CLEAR"

        return "STATUS: NO ENTITY"

    def analyze_image(self, image_path, detected_objects=None):
        """
        AI-powered analysis using Gemini Vision.
        Falls back to local rule-based analysis if Gemini is unavailable.
        """
        # First, run local rules — if a vehicle is detected, return immediately
        if detected_objects:
            local_decision = self.analyze_scene(detected_objects)
            if "SHUTDOWN" in local_decision:
                return local_decision

        # If Gemini is not available, fall back to local rules
        if not self.model or not self.client:
            if detected_objects:
                return self.analyze_scene(detected_objects)
            return "STATUS: CLEAR (API Unavailable)"

        try:
            import PIL.Image
            image = PIL.Image.open(image_path)

            prompt = """You are a safety monitoring AI for an industrial zone.
Analyze this camera frame and determine if there is a safety hazard.

RULES:
- If you see ANY vehicle (car, truck, bus, motorcycle, forklift), respond with: ACTION: SHUTDOWN (Vehicle Detected)
- If you see a crowd of 3 or more people, respond with: ACTION: SHUTDOWN (Crowd Detected)
- If you see a person lying down or in danger, respond with: ACTION: SHUTDOWN (Person in Danger)
- If the scene looks safe with only 1-2 people or is empty, respond with: STATUS: CLEAR

You MUST respond with ONLY one of the above formats. No extra text."""

            response = self.client.models.generate_content(
                model=self.model,
                contents=[prompt, image]
            )
            decision = response.text.strip()

            # Validate the response format
            if "SHUTDOWN" in decision.upper():
                return decision
            elif "CLEAR" in decision.upper():
                return "STATUS: CLEAR"
            else:
                # If Gemini returned something unexpected, fall back to local rules
                if detected_objects:
                    return self.analyze_scene(detected_objects)
                return "STATUS: CLEAR"

        except Exception as e:
            print(f"❌ ReasoningAgent Gemini Error: {e}")
            # Fall back to local rules on any error
            if detected_objects:
                return self.analyze_scene(detected_objects)
            return "STATUS: CLEAR (API Error Fallback)"