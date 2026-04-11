import cv2
import easyocr
import os
import re
from ultralytics import YOLO
from dotenv import load_dotenv
import json

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# --- MLX Imports ---
from mlx_vlm import load, generate

# 1. Load Configuration
print("Loading configuration from .env...")
load_dotenv()

RAW_DIR = os.getenv("DATASET_RAW_DIR", "dataset/raw_images")
ANNOTATED_DIR = os.getenv("DATASET_ANNOTATED_DIR", "dataset/annotated_images")
YOLO_MODEL_VER = os.getenv("YOLO_MODEL_VERSION", "yolov8n.pt")
YOLO_CONF_THRESH = float(os.getenv("YOLO_CONFIDENCE_THRESHOLD", "0.4"))
OCR_PROB_THRESH = float(os.getenv("OCR_PROBABILITY_THRESHOLD", "0.3"))

MAX_TOKENS = int(os.getenv("QWEN_MAX_TOKENS", "512"))

os.makedirs(ANNOTATED_DIR, exist_ok=True)

# 2. Initialize Models
print(f"Loading YOLO ({YOLO_MODEL_VER}) and EasyOCR...")
yolo_model = YOLO(YOLO_MODEL_VER) 
ocr_reader = easyocr.Reader(['en'], gpu=False) 

# Load the 4-bit Quantized 7B Model via MLX
QWEN_MLX_MODEL = "mlx-community/Qwen2-VL-7B-Instruct-4bit"
print(f"Loading {QWEN_MLX_MODEL} via Apple MLX...")
model, processor = load(QWEN_MLX_MODEL)



def merge_text_boxes(ocr_results, prob_thresh):
    """Merges OCR bounding boxes using strict paragraph and line-break rules."""
    valid_boxes = [res for res in ocr_results if res[2] > prob_thresh]
    if not valid_boxes:
        return []

    nodes = []
    for bbox, text, prob in valid_boxes:
        (tl, tr, br, bl) = bbox
        x_min, y_min = int(min(tl[0], bl[0])), int(min(tl[1], tr[1]))
        x_max, y_max = int(max(tr[0], br[0])), int(max(bl[1], br[1]))
        nodes.append({
            'rect': [x_min, y_min, x_max, y_max],
            'text_parts': [{'text': text, 'y': y_min, 'x': x_min}]
        })

    changed = True
    while changed:
        changed = False
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                b1 = nodes[i]['rect']
                b2 = nodes[j]['rect']
                
                h1 = b1[3] - b1[1]
                h2 = b2[3] - b2[1]
                avg_h = (h1 + h2) / 2.0
                
                # Calculate Overlaps (Positive = Overlapping, Negative = Gap)
                x_overlap = min(b1[2], b2[2]) - max(b1[0], b2[0])
                y_overlap = min(b1[3], b2[3]) - max(b1[1], b2[1])
                x_gap = -x_overlap
                y_gap = -y_overlap
                
                # RULE 1: Vertical Paragraph Stack
                # They share the same column space (overlap horizontally) AND are stacked tightly
                is_stacked = (x_overlap > -avg_h * 0.2) and (-avg_h * 0.5 < y_gap < avg_h * 1.5)
                
                # RULE 2: Horizontal Line Stitching
                # They share the same row space (overlap vertically) AND have a tiny gap (< 0.8 char width)
                is_same_line = (y_overlap > avg_h * 0.4) and (x_gap < avg_h * 0.8)
                
                if is_stacked or is_same_line:
                    new_rect = [
                        min(b1[0], b2[0]),
                        min(b1[1], b2[1]),
                        max(b1[2], b2[2]),
                        max(b1[3], b2[3])
                    ]
                    nodes[i]['rect'] = new_rect
                    nodes[i]['text_parts'].extend(nodes[j]['text_parts'])
                    del nodes[j]
                    changed = True
                    break
            if changed: break

    # Final formatting and text sorting
    final_merged_results = []
    for node in nodes:
        rect = tuple(node['rect'])
        
        # Sort text fragments top-to-bottom, left-to-right
        # Rounding Y ensures words on the same line are sorted sequentially by X
        node['text_parts'].sort(key=lambda item: (round(item['y'] / 15), item['x']))
        combined_text = " ".join([item['text'] for item in node['text_parts']])
        
        final_merged_results.append((rect, combined_text))
        
    return final_merged_results

def process_meme(image_name):
    """Runs YOLO and EasyOCR, draws bounding boxes, and saves the annotated image."""
    input_path = os.path.join(RAW_DIR, image_name)
    output_path = os.path.join(ANNOTATED_DIR, f"annotated_{image_name}")

    img = cv2.imread(input_path)
    if img is None:
        raise ValueError(f"Could not read image: {input_path}")
    
    results = yolo_model(img, verbose=False)
    
    obj_data = [] # Stores (x1, y1, x2, y2, label, class_name)
    obj_count = 1
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = box.conf[0]
        cls = int(box.cls[0])
        class_name = yolo_model.names[cls]
        
        if conf > YOLO_CONF_THRESH:
            label = f"[OBJ-{obj_count}]"
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, f"{label} {class_name}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            obj_data.append((x1, y1, x2, y2, label, class_name))
            obj_count += 1

    # --- UPDATED CLUSTERING LOGIC ---
    raw_ocr_results = ocr_reader.readtext(input_path)
    merged_text_blocks = merge_text_boxes(raw_ocr_results, OCR_PROB_THRESH)
    
    txt_data = [] # Stores (x1, y1, x2, y2, label, text)
    txt_count = 1
    
    for (bbox, text) in merged_text_blocks:
        x1, y1, x2, y2 = bbox
        label = f"[TXT-{txt_count}]"
        
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        
        txt_data.append((x1, y1, x2, y2, label, text))
        txt_count += 1

    cv2.imwrite(output_path, img)
    return output_path, txt_data, obj_data

def calculate_spatial_mappings(txt_data, obj_data):
    """Calculates which object bounding box contains the center of which text box."""
    mappings = []
    
    for tx1, ty1, tx2, ty2, t_label, t_text in txt_data:
        # Calculate the center point of the text box
        t_cx = (tx1 + tx2) / 2
        t_cy = (ty1 + ty2) / 2

        best_obj = None
        min_area = float('inf')

        for ox1, oy1, ox2, oy2, o_label, o_name in obj_data:
            # Check if the text center is physically inside the object's bounding box
            if ox1 <= t_cx <= ox2 and oy1 <= t_cy <= oy2:
                # If a text box overlaps multiple objects, assign it to the smallest/most specific object
                area = (ox2 - ox1) * (oy2 - oy1)
                if area < min_area:
                    min_area = area
                    best_obj = f"{o_label}"

        if best_obj:
            mappings.append({"text_label": t_label, "text": t_text, "mapped_to_object": best_obj})
            
    return mappings



def analyze_with_llm(annotated_img_path, txt_data, spatial_mappings):
    """Sends the image and pre-calculated spatial mappings to MLX Qwen2-VL."""
    
    text_context = "\n".join([f"{item[4]}: '{item[5]}'" for item in txt_data])
    mapping_context = json.dumps(spatial_mappings, indent=2)
    
    prompt_text = f"""
    You are an AI analyzing the analogical reasoning in an internet meme.
    I have provided an image where physical objects are boxed in RED (e.g., [OBJ-1]) and text labels are boxed in BLUE (e.g., [TXT-1]).
    
    Here is the extracted text:
    {text_context}
    
    The perception system has already mathematically mapped the text to the objects based on physical placement. 
    Here are the established structural mappings:
    {mapping_context}
    
    Task 1: Describe the raw visual scene. What are the people doing? What are their facial expressions? Who is looking at whom? (Ignore the text for this step).
    Task 2: Explain the structural analogy. How does the visual relationship you just described map to the concepts in the text labels?
    Task 3: Explain the humor or irony.
    
    You MUST return ONLY valid JSON matching this exact structure:
    {{
      "visual_scene_description": "Your visual description here.",
      "structural_analogy": "Your explanation here.",
      "humor_mechanism": "Your explanation here."
    }}
    """

    print(f"Sending data to MLX Qwen2-VL (7B)...")
    
    messages = [{"role": "user", "content": prompt_text}]
    formatted_prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    
    output = generate(
        model, processor, prompt=formatted_prompt, image=[annotated_img_path], 
        max_tokens=MAX_TOKENS, temperature=0.0, verbose=False 
    )

    output_text = output.text
    json_match = re.search(r'```json\n(.*?)\n```', output_text, re.DOTALL)
    
    if json_match:
        return json_match.group(1)
    return output_text


# --- Execution ---
if __name__ == "__main__":
    target_image = "Distracted_Boyfriend/Distracted_Boyfriend_000.jpg" 
    full_target_path = os.path.join(RAW_DIR, target_image)
    
    if not os.path.exists(full_target_path):
        print(f"Error: Cannot find {full_target_path}. Please check the path.")
    else:
        print(f"Processing image layers for {target_image}...")
        annotated_path, txt_data, obj_data = process_meme(target_image)
        
        print("Calculating spatial heuristics...")
        spatial_mappings = calculate_spatial_mappings(txt_data, obj_data)
        
        print("\nRunning Qwen Baseline Analysis...")
        result_json = analyze_with_llm(annotated_path, txt_data, spatial_mappings)
        
        print("\n--- Final Output ---")
        print(json.dumps(spatial_mappings, indent=2))
        print(result_json)