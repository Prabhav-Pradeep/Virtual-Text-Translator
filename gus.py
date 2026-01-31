import cv2
import pytesseract
from deep_translator import GoogleTranslator
import numpy as np
from PIL import ImageFont, ImageDraw, Image
import os
import mediapipe as mp

# --- CONFIG ---
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# --- MEDIAPIPE SETUP ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# --- FONT DIRECTORY ---
FONT_DIR = r'C:\Windows\Fonts'

# --- FUNCTION TO FIND HINDI FONTS ---
def find_hindi_font():
    possible_hindi_fonts = ['NirmalaUI.ttf', 'Nirmala.ttf', 'nirmala.ttf', 'Mangal.ttf', 'mangal.ttf']
    for font_name in possible_hindi_fonts:
        font_path = os.path.join(FONT_DIR, font_name)
        if os.path.exists(font_path):
            return font_path
    return os.path.join(FONT_DIR, 'arial.ttf')

# --- LANGUAGE CONFIGURATION ---
LANGUAGES = {
    'English': 'en',
    'Spanish': 'es',
    'French': 'fr',
    'German': 'de',
    'Japanese': 'ja',
    'Chinese (Simplified)': 'zh-cn',
    'Korean': 'ko',
    'Hindi': 'hi',
    'Arabic': 'ar',
    'Russian': 'ru',
    'Portuguese': 'pt',
    'Italian': 'it',
    'Dutch': 'nl',
    'Turkish': 'tr',
    'Polish': 'pl',
    'Swedish': 'sv',
    'Norwegian': 'no',
    'Danish': 'da',
    'Finnish': 'fi',
    'Greek': 'el'
}

# --- FONT MAPPING ---
def get_font_for_language(lang_code):
    font_map = {
        'en': 'arial.ttf', 'es': 'arial.ttf', 'fr': 'arial.ttf', 'de': 'arial.ttf',
        'it': 'arial.ttf', 'pt': 'arial.ttf', 'nl': 'arial.ttf', 'tr': 'arial.ttf',
        'pl': 'arial.ttf', 'sv': 'arial.ttf', 'no': 'arial.ttf', 'da': 'arial.ttf',
        'fi': 'arial.ttf', 'el': 'arial.ttf',
        'ja': 'msgothic.ttc', 'zh-cn': 'simhei.ttf', 'zh-tw': 'mingliu.ttc',
        'ko': 'malgun.ttf', 'ar': 'tahoma.ttf', 'fa': 'tahoma.ttf',
        'he': 'arial.ttf', 'ru': 'arial.ttf', 'uk': 'arial.ttf', 'bg': 'arial.ttf'
    }
    
    if lang_code == 'hi':
        return find_hindi_font()
    else:
        font_file = font_map.get(lang_code, 'arial.ttf')
        return os.path.join(FONT_DIR, font_file)

# --- UI STATE ---
current_language = 'English'
current_lang_code = 'en'
dropdown_open = False
dropdown_rect = (10, 10, 280, 50)
scroll_offset = 0
max_visible_items = 6
item_height = 40
language_list = list(LANGUAGES.keys())

# --- GESTURE DETECTION STATE ---
prev_palm_y = None
palm_swipe_active = False
pinch_active = False
pinch_cooldown = 0
scroll_cooldown = 0
gesture_text = ""

# --- GESTURE RECOGNITION FUNCTIONS ---
def calculate_distance(point1, point2):
    """Calculate Euclidean distance between two points"""
    return np.sqrt((point1.x - point2.x)**2 + (point1.y - point2.y)**2)

def is_pinching(landmarks):
    """Detect pinch gesture (thumb + index finger close together)"""
    thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
    index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    distance = calculate_distance(thumb_tip, index_tip)
    return distance < 0.05  # Threshold for pinch

def is_open_palm(landmarks):
    """Detect open palm (all fingers extended)"""
    # Check if all fingertips are above their respective MCPs (extended)
    fingers_extended = []
    
    # Index finger
    index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    index_mcp = landmarks[mp_hands.HandLandmark.INDEX_FINGER_MCP]
    fingers_extended.append(index_tip.y < index_mcp.y)
    
    # Middle finger
    middle_tip = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    middle_mcp = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
    fingers_extended.append(middle_tip.y < middle_mcp.y)
    
    # Ring finger
    ring_tip = landmarks[mp_hands.HandLandmark.RING_FINGER_TIP]
    ring_mcp = landmarks[mp_hands.HandLandmark.RING_FINGER_MCP]
    fingers_extended.append(ring_tip.y < ring_mcp.y)
    
    # Pinky finger
    pinky_tip = landmarks[mp_hands.HandLandmark.PINKY_TIP]
    pinky_mcp = landmarks[mp_hands.HandLandmark.PINKY_MCP]
    fingers_extended.append(pinky_tip.y < pinky_mcp.y)
    
    # Open palm = at least 3 fingers extended
    return sum(fingers_extended) >= 3

def get_palm_center(landmarks, frame_width, frame_height):
    """Get center of palm for tracking swipes"""
    wrist = landmarks[mp_hands.HandLandmark.WRIST]
    middle_mcp = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
    
    # Average position between wrist and middle MCP
    center_x = int((wrist.x + middle_mcp.x) / 2 * frame_width)
    center_y = int((wrist.y + middle_mcp.y) / 2 * frame_height)
    
    return center_x, center_y

def get_index_finger_position(landmarks, frame_width, frame_height):
    """Get screen coordinates of index finger tip"""
    index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    x = int(index_tip.x * frame_width)
    y = int(index_tip.y * frame_height)
    return x, y

def process_gestures(hand_landmarks, frame_width, frame_height):
    """Process hand gestures and update UI state"""
    global dropdown_open, scroll_offset, current_language, current_lang_code
    global detected_boxes, prev_palm_y, palm_swipe_active, pinch_active
    global pinch_cooldown, scroll_cooldown, gesture_text
    
    landmarks = hand_landmarks.landmark
    
    # Get positions
    finger_x, finger_y = get_index_finger_position(landmarks, frame_width, frame_height)
    palm_x, palm_y = get_palm_center(landmarks, frame_width, frame_height)
    
    # Cooldown counters
    if pinch_cooldown > 0:
        pinch_cooldown -= 1
    if scroll_cooldown > 0:
        scroll_cooldown -= 1
    
    # --- GESTURE 1: PINCH to toggle dropdown ---
    if is_pinching(landmarks) and not pinch_active and pinch_cooldown == 0:
        dx, dy, dw, dh = dropdown_rect
        if dx <= finger_x <= dx + dw and dy <= finger_y <= dy + dh:
            dropdown_open = not dropdown_open
            scroll_offset = 0
            pinch_active = True
            pinch_cooldown = 15
            gesture_text = "✋ Pinch: Dropdown Toggled!"
            print(f"✓ Dropdown {'opened' if dropdown_open else 'closed'} via pinch")
    
    # --- GESTURE 2: OPEN PALM SWIPE to scroll ---
    if is_open_palm(landmarks) and dropdown_open:
        dx, dy, dw, dh = dropdown_rect
        dropdown_height = min(max_visible_items, len(language_list)) * item_height
        dropdown_y_start = dy + dh
        
        # Check if palm is over dropdown area
        if dx <= palm_x <= dx + dw and dropdown_y_start <= palm_y <= dropdown_y_start + dropdown_height:
            palm_swipe_active = True
            
            if prev_palm_y is not None and scroll_cooldown == 0:
                delta_y = palm_y - prev_palm_y
                
                # Scroll based on vertical movement (more sensitive)
                if delta_y > 8:  # Moved down - REDUCED THRESHOLD
                    max_scroll = max(0, len(language_list) - max_visible_items)
                    scroll_offset = min(max_scroll, scroll_offset + 1)
                    scroll_cooldown = 3  # Small cooldown to prevent over-scrolling
                    gesture_text = "🖐️ Swipe: Scroll Down"
                elif delta_y < -8:  # Moved up - REDUCED THRESHOLD
                    scroll_offset = max(0, scroll_offset - 1)
                    scroll_cooldown = 3
                    gesture_text = "🖐️ Swipe: Scroll Up"
            
            prev_palm_y = palm_y
        else:
            palm_swipe_active = False
            prev_palm_y = None
    else:
        palm_swipe_active = False
        prev_palm_y = None
    
    # --- GESTURE 3: PINCH on language item to select ---
    if is_pinching(landmarks) and dropdown_open and pinch_cooldown == 0:
        dx, dy, dw, dh = dropdown_rect
        dropdown_height = min(max_visible_items, len(language_list)) * item_height
        dropdown_y_start = dy + dh
        
        # Check if pinching over a language item
        if dx <= finger_x <= dx + dw and dropdown_y_start <= finger_y <= dropdown_y_start + dropdown_height:
            relative_y = finger_y - dropdown_y_start
            clicked_index = (relative_y // item_height) + scroll_offset
            
            if 0 <= clicked_index < len(language_list):
                lang_name = language_list[clicked_index]
                current_language = lang_name
                current_lang_code = LANGUAGES[lang_name]
                dropdown_open = False
                detected_boxes = []
                scroll_offset = 0
                pinch_cooldown = 15
                gesture_text = f"✅ Selected: {lang_name}"
                print(f"✓ Selected {lang_name} via pinch")
    
    # Reset pinch state when not pinching
    if not is_pinching(landmarks):
        pinch_active = False
    
    return finger_x, finger_y, palm_x, palm_y

# --- DRAWING FUNCTIONS ---
def draw_dropdown(frame):
    overlay = frame.copy()
    
    # Draw main dropdown button
    dx, dy, dw, dh = dropdown_rect
    cv2.rectangle(overlay, (dx, dy), (dx + dw, dy + dh), (50, 50, 50), -1)
    cv2.rectangle(overlay, (dx, dy), (dx + dw, dy + dh), (255, 255, 255), 2)
    
    # Draw current language text
    cv2.putText(overlay, f"Lang: {current_language}", (dx + 10, dy + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Draw dropdown arrow
    arrow_x = dx + dw - 30
    arrow_y = dy + 25
    if dropdown_open:
        cv2.polylines(overlay, [np.array([[arrow_x, arrow_y + 5], 
                                          [arrow_x + 10, arrow_y - 5], 
                                          [arrow_x + 20, arrow_y + 5]])], 
                     False, (255, 255, 255), 2)
    else:
        cv2.polylines(overlay, [np.array([[arrow_x, arrow_y - 5], 
                                          [arrow_x + 10, arrow_y + 5], 
                                          [arrow_x + 20, arrow_y - 5]])], 
                     False, (255, 255, 255), 2)
    
    # Draw dropdown items if open
    if dropdown_open:
        dropdown_y_start = dy + dh
        visible_items = min(max_visible_items, len(language_list))
        dropdown_height = visible_items * item_height
        
        # Draw background for dropdown list
        cv2.rectangle(overlay, (dx, dropdown_y_start), 
                     (dx + dw, dropdown_y_start + dropdown_height), 
                     (40, 40, 40), -1)
        cv2.rectangle(overlay, (dx, dropdown_y_start), 
                     (dx + dw, dropdown_y_start + dropdown_height), 
                     (255, 255, 255), 2)
        
        # Draw visible language items
        for i in range(visible_items):
            lang_index = i + scroll_offset
            if lang_index >= len(language_list):
                break
                
            lang_name = language_list[lang_index]
            item_y = dropdown_y_start + i * item_height
            
            # Highlight current selection
            if lang_name == current_language:
                cv2.rectangle(overlay, (dx, item_y), (dx + dw, item_y + item_height), 
                            (100, 150, 100), -1)
            
            # Draw separator line
            if i > 0:
                cv2.line(overlay, (dx, item_y), (dx + dw, item_y), (100, 100, 100), 1)
            
            # Draw language name
            cv2.putText(overlay, lang_name, (dx + 10, item_y + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw scroll indicators if needed
        if len(language_list) > max_visible_items:
            scrollbar_x = dx + dw - 15
            scrollbar_y = dropdown_y_start + 5
            scrollbar_height = dropdown_height - 10
            cv2.rectangle(overlay, (scrollbar_x, scrollbar_y), 
                         (scrollbar_x + 10, scrollbar_y + scrollbar_height), 
                         (80, 80, 80), -1)
            
            thumb_height = max(20, (max_visible_items / len(language_list)) * scrollbar_height)
            thumb_y = scrollbar_y + (scroll_offset / len(language_list)) * scrollbar_height
            cv2.rectangle(overlay, (scrollbar_x, int(thumb_y)), 
                         (scrollbar_x + 10, int(thumb_y + thumb_height)), 
                         (150, 150, 150), -1)
            
            if scroll_offset > 0:
                cv2.putText(overlay, "^", (dx + dw - 25, dropdown_y_start + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 2)
            
            if scroll_offset < len(language_list) - max_visible_items:
                cv2.putText(overlay, "v", (dx + dw - 25, dropdown_y_start + dropdown_height - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 2)
    
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    return frame

def draw_text_with_pil(img, text, position, font_file, font_size=32):
    if text is None or text == "":
        return img
    
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    
    try:
        font = ImageFont.truetype(font_file, font_size)
    except IOError:
        font = ImageFont.load_default()
    
    draw.text(position, text, font=font, fill=(0, 255, 0))
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

def draw_gesture_guide(frame):
    """Draw gesture instructions on screen"""
    guide_y = frame.shape[0] - 120
    cv2.rectangle(frame, (10, guide_y), (320, frame.shape[0] - 10), (40, 40, 40), -1)
    cv2.rectangle(frame, (10, guide_y), (320, frame.shape[0] - 10), (255, 255, 255), 1)
    
    cv2.putText(frame, "GESTURE CONTROLS:", (20, guide_y + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, "Pinch: Open/Select", (20, guide_y + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 255, 100), 1)
    cv2.putText(frame, "Open Palm Swipe: Scroll", (20, guide_y + 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 255, 100), 1)
    
    # Show current gesture
    if gesture_text:
        cv2.putText(frame, gesture_text, (20, guide_y + 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 200, 255), 1)
    
    return frame

# --- MAIN PROGRAM ---
print("=" * 60)
print("AI VISUAL TRANSLATOR WITH GESTURE CONTROL")
print("=" * 60)
print("GESTURES:")
print("PINCH (thumb + index) over dropdown = Open/Close")
print("OPEN PALM SWIPE = Scroll up/down")
print("PINCH on language = Select language")
print("Press 'q' to quit")
print("=" * 60)

cap = cv2.VideoCapture(0)
detected_boxes = []
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # KEEP ORIGINAL FRAME FOR TEXT DETECTION
    original_frame = frame.copy()
    
    # FLIP ONLY FOR DISPLAY AND GESTURE CONTROL
    frame = cv2.flip(frame, 1)
    frame_height, frame_width = frame.shape[:2]
    frame_count += 1
    
    # --- HAND DETECTION (on flipped frame) ---
    rgb_frame_flipped = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame_flipped)
    
    finger_x, finger_y = None, None
    palm_x, palm_y = None, None
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw hand landmarks
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)
            )
            
            # Process gestures
            finger_x, finger_y, palm_x, palm_y = process_gestures(hand_landmarks, frame_width, frame_height)
            
            # Draw finger cursor (for pinch)
            if finger_x and finger_y:
                cv2.circle(frame, (finger_x, finger_y), 10, (0, 255, 255), -1)
                cv2.circle(frame, (finger_x, finger_y), 12, (255, 255, 255), 2)
            
            # Draw palm center (for swipe) - larger and different color
            if palm_x and palm_y and palm_swipe_active:
                cv2.circle(frame, (palm_x, palm_y), 15, (255, 100, 255), -1)
                cv2.circle(frame, (palm_x, palm_y), 18, (255, 255, 255), 2)
    
    # --- AI TEXT DETECTION (on ORIGINAL unflipped frame) ---
    if frame_count % 30 == 0:
        detected_boxes = []
        rgb_frame_original = cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB)
        data = pytesseract.image_to_data(rgb_frame_original, output_type=pytesseract.Output.DICT)
        n_boxes = len(data['text'])
        
        for i in range(n_boxes):
            if int(data['conf'][i]) > 60:
                text = data['text'][i].strip()
                if text:
                    try:
                        translated = GoogleTranslator(source='auto', target=current_lang_code).translate(text)
                        if translated is None or translated == "":
                            translated = text
                    except Exception as e:
                        translated = text
                    
                    x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                    # FLIP X COORDINATE for display on flipped frame
                    x_flipped = frame_width - x - w
                    detected_boxes.append((x_flipped, y, w, h, translated))
    
    # --- DRAW TRANSLATIONS ---
    selected_font = get_font_for_language(current_lang_code)
    for (x, y, w, h, text) in detected_boxes:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 0), -1)
        frame = draw_text_with_pil(frame, text, (x, y + h - 25), selected_font)
    
    # --- DRAW UI ---
    frame = draw_dropdown(frame)
    frame = draw_gesture_guide(frame)
    
    cv2.imshow('AI Translator - Gesture Control', frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()