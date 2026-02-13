from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import os
from dotenv import load_dotenv
import json
import requests
import re

load_dotenv()

app = FastAPI()

# Serve static folder
app.mount("/static", StaticFiles(directory="static"), name="static")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


class ArgumentRequest(BaseModel):
    text: str


# Home route (serves index.html)
@app.get("/", response_class=HTMLResponse)
def home():
    with open("static/index.html") as f:
        return f.read()


def heuristic_score(text: str):
    penalty = 0
    absolute_words = ["always", "never", "everyone", "no one"]

    for word in absolute_words:
        if word in text.lower():
            penalty += 5

    base_score = 80
    return max(base_score - penalty, 40)


@app.post("/analyze")
def analyze_argument(request: ArgumentRequest):

    argument_text = request.text
    h_score = heuristic_score(argument_text)

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GOOGLE_API_KEY}"

    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": f"""
Analyze the following argument.

Return ONLY valid JSON with:
- fallacies (list)
- biases (list)
- weak_assumptions (list)
- reasoning_score (number 0-100)
- improved_version (string)

Argument:
{argument_text}
"""
                    }
                ]
            }
        ]
    }

    try:
        response = requests.post(url, json=payload)
        data = response.json()


        if "candidates" not in data:
            return {"gemini_error": data}

        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]

        # Extract JSON safely from model output
        json_match = re.search(r"\{.*\}", raw_text, re.DOTALL)

        if not json_match:
            return {
                "error": "Model did not return valid JSON",
                "raw_output": raw_text
            }

        clean_json = json_match.group(0)
        result = json.loads(clean_json)

    except Exception as e:
        return {"error": str(e)}

    reasoning_score = result.get("reasoning_score", 50)
    final_score = (h_score * 0.3) + (reasoning_score * 0.7)

    result["heuristic_score"] = h_score
    result["final_score"] = round(final_score, 2)

    return result
