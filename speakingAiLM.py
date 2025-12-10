import json
import queue
import requests
import sounddevice as sd
import pyttsx3
from vosk import Model, KaldiRecognizer

# ----------------------------
# FAST SETTINGS
# ----------------------------
LM_URL = "http://192.168.21.120:1234/v1/chat/completions"
MODEL = "google/gemma-3-1b"
VOSK_MODEL_PATH = "/home/ank/Desktop/Models/vosk-model-small-en-us-0.15"

engine = pyttsx3.init()
engine.setProperty('rate', 180)

# ----------------------------
# Load STT Model
# ----------------------------
model = Model(VOSK_MODEL_PATH)
recognizer = KaldiRecognizer(model, 16000)

audio_queue = queue.Queue()

def audio_callback(indata, frames, time, status):
    audio_queue.put(bytes(indata))

# ----------------------------
# Record + Recognize Speech
# ----------------------------
def listen():
    with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16',
                           channels=1, callback=audio_callback):
        print("🎤 Speak...")
        while True:
            data = audio_queue.get()
            if recognizer.AcceptWaveform(data):
                text = json.loads(recognizer.Result())["text"]
                if text.strip() != "":
                    return text

# ----------------------------
# Query LM Studio FAST
# ----------------------------
def ask_lmstudio(prompt):
    payload = {
        "model": MODEL,
        "max_tokens": 80,
        "messages": [
            {"role": "user", "content": prompt}
        ]
    }
    res = requests.post(LM_URL, json=payload).json()
    return res["choices"][0]["message"]["content"]

# ----------------------------
# Speak Fast
# ----------------------------
def speak(text):
    engine.say(text)
    engine.runAndWait()

# ----------------------------
# Main Loop
# ----------------------------
print("\n🔥 FAST Voice Assistant Ready!")
while True:
    user_text = listen()
    print("You:", user_text)

    reply = ask_lmstudio(user_text)
    print("AI:", reply)

    speak(reply)
