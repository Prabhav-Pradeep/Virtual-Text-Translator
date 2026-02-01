Here is a professional, portfolio-ready README.md for your project. You can copy-paste this directly into GitHub or a text file.

It highlights not just what the code does, but the engineering decisions you made (the pipeline, the font handling, the error management), which attracts recruiters.
👁️ AI Real-Time Visual Translator

A Computer Vision pipeline that detects text from a live webcam feed, translates it into a target language (including non-Latin scripts like Hindi/Japanese), and overlays the translation in Augmented Reality (AR) style.

Core Concept: Input (Video) → OCR (Tesseract) → NLP (Translation) → Rendering (Pillow)
🚀 Features

    Real-Time Detection: Scans video feed for text using optical character recognition.

    Smart Throttling: Decouples AI inference (1 FPS) from video rendering (30 FPS) to prevent lag.

    Multi-Script Support: Dynamically switches font files (.ttf) to correctly render complex scripts like Hindi (Devanagari), Japanese (Kanji), and Chinese.

    Error Resilience: Handles API timeouts and empty detection results without crashing.

🛠️ Tech Stack

    Language: Python 3.10+

    Computer Vision: OpenCV (cv2)

    OCR Engine: Tesseract 5.0

    Translation: Google Translate API (deep_translator)

    Text Rendering: Pillow (PIL) - Used to solve OpenCV's Unicode rendering limitations.

⚙️ Installation & Setup
1. Install Dependencies

Run the following command to install the required Python libraries:
Bash

pip install opencv-python pytesseract deep-translator numpy pillow

2. Install Tesseract OCR Engine

This is required. The Python library is just a wrapper; you need the actual engine installed on your machine.

    Windows: Download the installer from UB Mannheim.

    Mac: brew install tesseract

    Linux: sudo apt-get install tesseract-ocr

3. Configuration

Open main.py and update the following paths:

A. Point to Tesseract Update the path to where you installed the engine (Windows users specifically):
Python

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

B. Setup Font Map To prevent "square boxes" or ???? when translating to languages like Hindi, map the language codes to fonts installed on your system:
Python

font_map = {
    'hi': r'C:\Windows\Fonts\mangal.ttf',      # Hindi (Mangal or NirmalaB)
    'ja': r'C:\Windows\Fonts\msgothic.ttc',    # Japanese
    'en': r'C:\Windows\Fonts\arial.ttf'        # English
}

🖥️ How to Run

    Connect your webcam.

    Run the script:
    Bash

    python main.py

    Enter the target language code when prompted (e.g., hi for Hindi, es for Spanish).

    Hold text steadily in front of the camera.

    Press q to quit.

🧠 How it Works (The Pipeline)

    Frame Capture: OpenCV grabs a frame from the webcam.

    Preprocessing: The image is converted to RGB (for Tesseract) and PIL format (for drawing).

    Detection & Recognition: Tesseract scans the image for text blocks and returns coordinates (x, y, w, h) and the string.

    Translation Logic:

        The text is sent to the Google Translate API.

        Safety Check: If the API returns None or fails, the system falls back to the original text to prevent crashes.

    Dynamic Rendering:

        The system checks the target language.

        It selects the correct .ttf font file (e.g., NirmalaB.ttf for Hindi) to support specific Unicode characters.

        Pillow draws the text onto the image frame.

    Overlay: The modified frame is converted back to OpenCV format and displayed to the user.

🐛 Troubleshooting

"Tesseract is not recognized..."

    You missed Step 2 in the Installation. You must install the Tesseract .exe and set the path in the code.

"Squares or ???? appearing in text"

    The font selected in font_map does not support that language.

    Fix: Change the font path to a font that supports the language (e.g., msgothic.ttc for Japanese).

"AttributeError: 'NoneType' object..."

    The translation API returned an empty result.

    Fix: Ensure your draw_text function has the if text is None: return safety check.

🔮 Future Improvements

    Offline Translation: Replace Google API with a local model (Hugging Face MarianMT) to remove internet dependency.

    Deep Learning OCR: Replace Tesseract with a custom-trained CRNN (Convolutional Recurrent Neural Network) for better handwriting recognition.

    Object Tracking: Use Kalman Filters to keep the text box steady when the camera moves.
