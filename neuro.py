import cv2
import easyocr
import os
import re
from ultralytics import YOLO
from dotenv import load_dotenv
import json
import math
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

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
print("Loading COMET (ATOMIC-2020) Commonsense Model...")
comet_model_name = "mismayil/comet-bart-ai2" 
comet_tokenizer = AutoTokenizer.from_pretrained(comet_model_name)
comet_model = AutoModelForSeq2SeqLM.from_pretrained(comet_model_name)

if torch.cuda.is_available():
    comet_model = comet_model.to("cuda")
elif torch.backends.mps.is_available():
    comet_model = comet_model.to("mps")

print(f"Loading YOLO ({YOLO_MODEL_VER}) and EasyOCR...")
yolo_model = YOLO(YOLO_MODEL_VER) 
ocr_reader = easyocr.Reader(['en'], gpu=False) 

# Load the 4-bit Quantized 7B Model via MLX
QWEN_MLX_MODEL = "mlx-community/Qwen2-VL-7B-Instruct-4bit"
print(f"Loading {QWEN_MLX_MODEL} via Apple MLX...")
model, processor = load(QWEN_MLX_MODEL)

# --- 3. Perception Functions ---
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
                
                x_overlap = min(b1[2], b2[2]) - max(b1[0], b2[0])
                y_overlap = min(b1[3], b2[3]) - max(b1[1], b2[1])
                x_gap = -x_overlap
                y_gap = -y_overlap
                
                is_stacked = (x_overlap > -avg_h * 0.2) and (-avg_h * 0.5 < y_gap < avg_h * 1.5)
                is_same_line = (y_overlap > avg_h * 0.4) and (x_gap < avg_h * 0.8)
                
                if is_stacked or is_same_line:
                    new_rect = [
                        min(b1[0], b2[0]), min(b1[1], b2[1]),
                        max(b1[2], b2[2]), max(b1[3], b2[3])
                    ]
                    nodes[i]['rect'] = new_rect
                    nodes[i]['text_parts'].extend(nodes[j]['text_parts'])
                    del nodes[j]
                    changed = True
                    break
            if changed: break

    final_merged_results = []
    for node in nodes:
        rect = tuple(node['rect'])
        node['text_parts'].sort(key=lambda item: (round(item['y'] / 15), item['x']))
        combined_text = " ".join([item['text'] for item in node['text_parts']])
        final_merged_results.append((rect, combined_text))
        
    return final_merged_results

def process_meme(image_path):
    """Runs YOLO and EasyOCR, draws bounding boxes, and saves the annotated image."""
    # FIX 3: Safely extract just the filename so it doesn't crash cv2.imwrite
    base_filename = os.path.basename(image_path)
    output_path = os.path.join(ANNOTATED_DIR, f"annotated_{base_filename}")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    results = yolo_model(img, verbose=False)
    
    obj_data = [] 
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

    raw_ocr_results = ocr_reader.readtext(image_path)
    merged_text_blocks = merge_text_boxes(raw_ocr_results, OCR_PROB_THRESH)
    
    txt_data = [] 
    txt_count = 1
    for (bbox, text) in merged_text_blocks:
        x1, y1, x2, y2 = bbox
        label = f"[TXT-{txt_count}]"
        
        # Clean EasyOCR brackets just in case
        clean_text = text.replace("[", "I").replace("]", "I")
        
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        
        txt_data.append((x1, y1, x2, y2, label, clean_text))
        txt_count += 1

    cv2.imwrite(output_path, img)
    return output_path, txt_data, obj_data

# --- 4. Neurosymbolic & Knowledge Functions ---
def calculate_spatial_mappings(txt_data, obj_data):
    """The Neurosymbolic Layer: Maps text labels to object labels based on spatial proximity."""
    mappings = []
    if not txt_data or not obj_data:
        return mappings

    for txt in txt_data:
        t_x1, t_y1, t_x2, t_y2, t_label, t_text = txt
        t_center_x, t_center_y = (t_x1 + t_x2) / 2, (t_y1 + t_y2) / 2
        
        closest_obj = None
        min_distance = float('inf')
        
        for obj in obj_data:
            o_x1, o_y1, o_x2, o_y2, o_label, o_class = obj
            o_center_x, o_center_y = (o_x1 + o_x2) / 2, (o_y1 + o_y2) / 2
            
            distance = math.hypot(t_center_x - o_center_x, t_center_y - o_center_y)
            if distance < min_distance:
                min_distance = distance
                closest_obj = o_label
                
        if closest_obj:
            mappings.append({
                "text_label": t_label, 
                "text": t_text, 
                "mapped_to_object": closest_obj,
                "distance_pixels": round(min_distance, 2)
            })
    return mappings

def generate_comet_knowledge(visual_desc, txt_data):
    """Symbolic Layer (Alt 3): Uses COMET to generate situational common sense."""
    print("\nGenerating Social Commonsense via COMET...")
    
    # FIX 4: Dynamic Action Context based on OCR
    if txt_data:
        target_concepts = [item[5] for item in txt_data][:2] 
        action_context = f"PersonX interacts with {' and '.join(target_concepts)}" 
    else:
        action_context = "PersonX interacts with an object"
    
    print(f"  -> Extracted Action Context: '{action_context}'")
    
    relations = ["xIntent", "xReact", "oReact", "xAttr"]
    knowledge_context = []
    
    for rel in relations:
        prompt = f"{action_context} {rel} [GEN]" 
        inputs = comet_tokenizer(prompt, return_tensors="pt").to(comet_model.device)
        
        with torch.no_grad():
            outputs = comet_model.generate(
                **inputs, 
                max_length=50, 
                num_return_sequences=2, 
                num_beams=2
            )
            
        inferences = comet_tokenizer.batch_decode(outputs, skip_special_tokens=True)
        
        rel_text = {
            "xIntent": "Because they wanted",
            "xReact": "As a result, they feel",
            "oReact": "As a result, others feel",
            "xAttr": "They are seen as"
        }
        
        facts = [inf.strip() for inf in inferences if inf.strip() != "none"]
        if facts:
            knowledge_context.append(f"- {rel_text[rel]}: {', '.join(facts)}")

    if not knowledge_context:
        return "No situational knowledge generated."
        
    return "\n".join(knowledge_context)

# --- 5. Two-Pass LLM Functions (FIX 1: Split Pass 1 and Pass 2) ---
def generate_visual_description(original_img_path):
    """PASS 1: Pure Visual Perception."""
    print("\nPass 1: Forcing Qwen to look at the raw visual scene...")
    pass_1_prompt = """
    Describe the raw visual scene in this image in 2-3 sentences. 
    Focus strictly on the people: What are they doing? What are their facial expressions? Who is looking at whom? 
    Do NOT read, transcribe, or mention any text written on the image.
    """
    
    messages1 = [{"role": "user", "content": pass_1_prompt}]
    formatted_prompt1 = processor.apply_chat_template(messages1, add_generation_prompt=True)
    
    output1 = generate(
        model, processor, prompt=formatted_prompt1, image=[original_img_path], 
        max_tokens=200, temperature=0.0, verbose=False 
    )
    visual_desc = output1.text.strip()
    print(f"  -> Vision perceived: {visual_desc}")
    return visual_desc


def resolve_analogy(annotated_img_path, txt_data, spatial_mappings, visual_description, concept_knowledge):
    """PASS 2: Neurosymbolic Execution."""
    print("\nPass 2: Resolving the analogy using Symbolic Knowledge...")
    text_context = "\n".join([f"{item[4]}: '{item[5]}'" for item in txt_data])
    
    # FIX 5: "Baby-Birding" the JSON mappings into plain English
    english_mappings = []
    for m in spatial_mappings:
        english_mappings.append(f"- The text label '{m['text']}' is physically attached to the person labeled {m['mapped_to_object']}.")
    mapping_context = "\n".join(english_mappings)
    
    pass_2_prompt = f"""
    You are an AI analyzing the analogical reasoning in an internet meme.
    
    1. RAW VISUAL CONTEXT: {visual_description}
    2. TEXTUAL CONTEXT: {text_context}
    3. STRUCTURAL MAPPINGS: 
    {mapping_context}
    4. EXTERNAL SYMBOLIC KNOWLEDGE (COMET Social Inference): 
    {concept_knowledge}
    
    CRITICAL INSTRUCTION: The text labels provided are METAPHORICAL. 
    Use the 'EXTERNAL SYMBOLIC KNOWLEDGE' to bridge the logical gap between the literal objects and the metaphorical meaning of the text.
    
    Task 1: Explain the structural analogy. How does the visual relationship (who is looking at whom) map to the text labels, informed by the symbolic knowledge?
    Task 2: Explain the humor or irony.
    
    You MUST return ONLY valid JSON matching this exact structure:
    {{
      "structural_analogy": "Your explanation here.",
      "humor_mechanism": "Your explanation here."
    }}
    """

    messages2 = [{"role": "user", "content": pass_2_prompt}]
    formatted_prompt2 = processor.apply_chat_template(messages2, add_generation_prompt=True)
    
    output2 = generate(
        model, processor, prompt=formatted_prompt2, image=[annotated_img_path], 
        max_tokens=MAX_TOKENS, temperature=0.0, verbose=False 
    )
    
    output_text = output2.text
    json_match = re.search(r'```json\n(.*?)\n```', output_text, re.DOTALL)
    
    if json_match:
        return json_match.group(1)
    
    try:
        json_fallback = re.search(r'\{.*\}', output_text, re.DOTALL).group()
        return json_fallback
    except:
        return output_text


# --- 6. Execution ---
if __name__ == "__main__":
    target_image = "Distracted_Boyfriend/Distracted_Boyfriend_000.jpg" 
    full_target_path = os.path.join(RAW_DIR, target_image)
    
    if not os.path.exists(full_target_path):
        print(f"Error: Cannot find {full_target_path}. Please check the path.")
    else:
        print(f"Processing image layers for {target_image}...")
        
        # 1. Perception Extraction
        annotated_path, txt_data, obj_data = process_meme(full_target_path)
        
        # 2. Heuristics (Neurosymbolic linking)
        print("Calculating spatial heuristics...")
        spatial_mappings = calculate_spatial_mappings(txt_data, obj_data)
        
        # 3. Pass 1: Visual Scene Extraction
        visual_desc = generate_visual_description(full_target_path)
        
        # 4. Symbolic Knowledge Generation
        comet_knowledge = generate_comet_knowledge(visual_desc, txt_data)
        print("\nRetrieved COMET Knowledge:")
        print(comet_knowledge)
        
        # 5. Pass 2: Analogy Resolution (FIX 2: Only call this once!)
        result_json = resolve_analogy(annotated_path, txt_data, spatial_mappings, visual_desc, comet_knowledge)
        
        print("\n--- Final Output ---")
        print(result_json)