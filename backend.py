import os
import time
from flask import Flask, request, jsonify
from flask_cors import CORS
from google import genai
from dotenv import load_dotenv

# Load variables from your local .env file
load_dotenv()

app = Flask(__name__)
# Enables Cross-Origin Resource Sharing so your frontend can communicate with the backend
CORS(app)

# Initialize the Gemini API client using the environment key
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

DEFAULT_MODELS = [
    'gemini-2.5-flash',
    'gemini-2.1',
    'gemini-1.0'
]
MAX_RETRIES = 2
RETRY_DELAY_SECONDS = 1


def query_gemini(prompt):
    # Try to recover from temporary model pressure by using fallback models.
    model_list = os.getenv("GEMINI_MODEL_PRIORITY")
    if model_list:
        models = [m.strip() for m in model_list.split(",") if m.strip()]
    else:
        models = DEFAULT_MODELS

    last_error = None
    for model in models:
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt
                )
                return response.text
            except Exception as e:
                last_error = e
                message = str(e).lower()
                if '503' in message or 'unavailable' in message or 'high demand' in message:
                    if attempt < MAX_RETRIES:
                        time.sleep(RETRY_DELAY_SECONDS)
                        continue
                    break
                raise

    raise RuntimeError(
        "Gemini is temporarily unavailable. Please try again later."
    ) from last_error

# Serve the HTML frontend
@app.route("/")
def index():
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "Error: index.html file not found in the root directory.", 404

# Core AI API Endpoint
@app.route("/api/v1/chat", methods=["POST"])
def chat():
    data = request.json or {}
    prompt = data.get("prompt", "").strip()
    
    if not prompt:
        # Returns standard JSON with a 400 Bad Request status code
        return jsonify({"status": "error", "detail": "Empty prompt"}), 400
        
    try:
        response_text = query_gemini(prompt)
        # Returns standard JSON with a 200 OK status code
        return jsonify({"status": "success", "ai_response": response_text})
    except Exception as e:
        return jsonify({"status": "error", "detail": str(e)}), 500

if __name__ == "__main__":
    # Bound to localhost to match the frontend network requests seamlessly
    app.run(host="localhost", port=8000, debug=True, use_reloader=False)
