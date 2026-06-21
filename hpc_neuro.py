import os
import argparse
import torch
import cv2
import math
import re
import json
from dotenv import load_dotenv
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration, AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForImageTextToText
from ultralytics import YOLO
import easyocr
from qwen_vl_utils import process_vision_info
from datetime import datetime

try:
    from vllm import LLM, SamplingParams
except ImportError:
    LLM = SamplingParams = None  # only needed for --model maverick

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"   # no nvcc for JIT on HPC

# ==========================================
# 1. LOAD CONFIGURATION
# ==========================================
load_dotenv()
RAW_DIR        = os.getenv("DATASET_RAW_DIR",            "dataset/raw_images")
ANNOTATED_DIR  = os.getenv("DATASET_ANNOTATED_DIR",      "dataset/annotated_images")
RESULTS_DIR    = os.getenv("RESULTS_DIR",                "results")
YOLO_MODEL_VER = os.getenv("YOLO_MODEL_VERSION",         "yolov8n.pt")
YOLO_CONF_THRESH = float(os.getenv("YOLO_CONFIDENCE_THRESHOLD", "0.4"))
OCR_PROB_THRESH  = float(os.getenv("OCR_PROBABILITY_THRESHOLD", "0.3"))
MAX_TOKENS       = int(os.getenv("QWEN_MAX_TOKENS", "512"))

os.makedirs(ANNOTATED_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR,   exist_ok=True)

# ==========================================
# 2. PIPELINE FUNCTIONS (module-level; safe to define before __main__)
# ==========================================

def merge_text_boxes(ocr_results, prob_thresh):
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
                is_stacked  = (x_overlap > -avg_h * 0.2) and (-avg_h * 0.5 < y_gap < avg_h * 1.5)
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
            if changed:
                break

    final_merged_results = []
    for node in nodes:
        rect = tuple(node['rect'])
        node['text_parts'].sort(key=lambda item: (round(item['y'] / 15), item['x']))
        combined_text = " ".join([item['text'] for item in node['text_parts']])
        final_merged_results.append((rect, combined_text))
    return final_merged_results


def process_meme(image_path):
    base_filename = os.path.basename(image_path)
    output_path   = os.path.join(ANNOTATED_DIR, f"annotated_{base_filename}")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    results = yolo_model(img, verbose=False)
    obj_data  = []
    obj_count = 1
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = box.conf[0]
        cls  = int(box.cls[0])
        class_name = yolo_model.names[cls]
        if conf > YOLO_CONF_THRESH:
            label = f"[OBJ-{obj_count}]"
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, f"{label} {class_name}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            obj_data.append((x1, y1, x2, y2, label, class_name))
            obj_count += 1

    raw_ocr_results    = ocr_reader.readtext(image_path)
    merged_text_blocks = merge_text_boxes(raw_ocr_results, OCR_PROB_THRESH)

    txt_data  = []
    txt_count = 1
    for (bbox, text) in merged_text_blocks:
        x1, y1, x2, y2 = bbox
        label      = f"[TXT-{txt_count}]"
        clean_text = text.replace("[", "I").replace("]", "I")
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        txt_data.append((x1, y1, x2, y2, label, clean_text))
        txt_count += 1

    cv2.imwrite(output_path, img)
    return output_path, txt_data, obj_data


def calculate_spatial_mappings(txt_data, obj_data):
    mappings = []
    if not txt_data or not obj_data:
        return mappings
    for txt in txt_data:
        t_x1, t_y1, t_x2, t_y2, t_label, t_text = txt
        t_cx, t_cy = (t_x1 + t_x2) / 2, (t_y1 + t_y2) / 2
        closest_obj  = None
        min_distance = float('inf')
        for obj in obj_data:
            o_x1, o_y1, o_x2, o_y2, o_label, o_class = obj
            o_cx, o_cy = (o_x1 + o_x2) / 2, (o_y1 + o_y2) / 2
            distance = math.hypot(t_cx - o_cx, t_cy - o_cy)
            if distance < min_distance:
                min_distance = distance
                closest_obj  = o_label
        if closest_obj:
            mappings.append({
                "text_label":       t_label,
                "text":             t_text,
                "mapped_to_object": closest_obj,
                "distance_pixels":  round(min_distance, 2)
            })
    return mappings


def generate_comet_knowledge(visual_desc, txt_data, obj_data):
    text_concepts   = [item[5].strip() for item in txt_data if len(item[5].split()) < 5][:1]
    visual_concepts = list(set([item[5] for item in obj_data if item[5] != 'person']))[:1]
    if not visual_concepts and obj_data:
        visual_concepts = [obj_data[0][5]]

    if text_concepts and visual_concepts:
        action_context = f"PersonX uses a {visual_concepts[0]} for {text_concepts[0]}"
    elif visual_concepts:
        action_context = f"PersonX interacts with a {visual_concepts[0]}"
    elif text_concepts:
        action_context = f"PersonX thinks about {text_concepts[0]}"
    else:
        action_context = "PersonX looks at a meme"

    print(f"  [COMET Prompt Context]: '{action_context}'")

    relations         = ["xIntent", "xReact", "oReact", "xAttr"]
    knowledge_context = []
    for rel in relations:
        prompt = f"{action_context} {rel} [GEN]"
        inputs = comet_tokenizer(prompt, return_tensors="pt").to(comet_model.device)
        with torch.no_grad():
            outputs = comet_model.generate(
                **inputs,
                max_length=50,
                num_return_sequences=2,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.2
            )
        inferences = comet_tokenizer.batch_decode(outputs, skip_special_tokens=True)
        rel_text = {
            "xIntent": "Because they wanted",
            "xReact":  "As a result, they feel",
            "oReact":  "As a result, others feel",
            "xAttr":   "They are seen as"
        }
        facts = list(set([inf.strip() for inf in inferences if inf.strip() and inf.strip() != "none"]))
        if facts:
            knowledge_context.append(f"- {rel_text[rel]}: {', '.join(facts)}")

    if not knowledge_context:
        return "No situational knowledge generated."
    return "\n".join(knowledge_context)


def generate_visual_description(original_img_path):
    print("  -> Pass 1: Visual Perception...")
    pass_1_prompt = (
        "Describe the raw visual scene in this image in 2-3 sentences. "
        "Focus strictly on the people: What are they doing? What are their facial expressions? "
        "Who is looking at whom? "
        "Do NOT read, transcribe, or mention any text written on the image."
    )

    if args.model == "maverick":
        messages1 = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"file://{os.path.abspath(original_img_path)}"}},
            {"type": "text",      "text":      pass_1_prompt}
        ]}]
        outputs    = llm_engine.chat(messages=messages1, sampling_params=SamplingParams(max_tokens=200))
        return outputs[0].outputs[0].text.strip()
    else:
        messages1 = [{"role": "user", "content": [
            {"type": "image", "image": original_img_path},
            {"type": "text",  "text":  pass_1_prompt}
        ]}]
        text = processor.apply_chat_template(messages1, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages1)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                           return_tensors="pt").to(device)
        generated_ids = llm_model.generate(**inputs, max_new_tokens=200)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        visual_desc = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return visual_desc.strip()


def resolve_analogy(annotated_img_path, txt_data, spatial_mappings, visual_description, concept_knowledge):
    print("  -> Pass 2: Resolving Neurosymbolic Analogy (Mapping Extraction)...")
    text_context    = "\n".join([f"{item[4]}: '{item[5]}'" for item in txt_data])
    english_mappings = [
        f"- The text label '{m['text']}' is physically attached to the person/object labeled {m['mapped_to_object']}."
        for m in spatial_mappings
    ]
    mapping_context = "\n".join(english_mappings)

    pass_2_prompt = f"""You are an expert AI analyzing the analogical structure of an internet meme.

1. RAW VISUAL CONTEXT: {visual_description}
2. TEXTUAL CONTEXT (OCR): {text_context}
3. SPATIAL HEURISTICS (Physical Proximity):
{mapping_context}
4. EXTERNAL SYMBOLIC KNOWLEDGE:
{concept_knowledge}

CRITICAL INSTRUCTION: Your goal is to identify how the metaphorical text labels map to the visual objects in the image.
For every text label, identify which visual object it represents, and categorize the logic behind the analogy into EXACTLY ONE of these three categories:
- "Internal state": The mapping is based on emotion, intent, or psychological state.
- "Physical quality": The mapping is based on physical appearance, size, or state.
- "Functional role": The mapping is based on action or interaction with the environment.

KNOWLEDGE GRAPH FORMATTING:
You must also generate an analogical 'formal_relationship' string that perfectly follows this grammatical structure:
"[text_label] is [adjective/phrase] as [mapped_object] is [adjective/phrase]"

Examples:
- Internal state: "PARENTS is worried as The animated character is worried"
- Physical quality: "THE BOSS is looming as The giant shadow is looming"
- Functional role: "MY PS5 is distracting as The yellow butterfly is distracting"

You MUST return ONLY valid JSON matching this exact structure:
{{
  "analogical_mappings": [
    {{
      "text_label": "The literal text string",
      "mapped_object": "The visual subject",
      "relationship_category": "Internal state | Physical quality | Functional role",
      "formal_relationship": "Strictly formatted relationship string",
      "justification": "1 sentence explaining why this category fits the mapping based on the context."
    }}
  ]
}}"""

    if args.model == "maverick":
        messages2 = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"file://{os.path.abspath(annotated_img_path)}"}},
            {"type": "text",      "text":      pass_2_prompt}
        ]}]
        outputs    = llm_engine.chat(messages=messages2, sampling_params=SamplingParams(max_tokens=MAX_TOKENS))
        output_text = outputs[0].outputs[0].text
    else:
        messages2 = [{"role": "user", "content": [
            {"type": "image", "image": annotated_img_path},
            {"type": "text",  "text":  pass_2_prompt}
        ]}]
        try:
            text = processor.apply_chat_template(
                messages2, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
        except TypeError:
            text = processor.apply_chat_template(
                messages2, tokenize=False, add_generation_prompt=True
            )
        image_inputs, video_inputs = process_vision_info(messages2)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                           return_tensors="pt").to(device)
        generated_ids = llm_model.generate(**inputs, max_new_tokens=MAX_TOKENS)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

    json_match = re.search(r'```json\n(.*?)\n```', output_text, re.DOTALL)
    if json_match:
        return json_match.group(1)
    try:
        return re.search(r'\{.*\}', output_text, re.DOTALL).group()
    except Exception:
        return output_text


# ==========================================
# 3. MAIN ENTRY POINT
# ==========================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run Meme Neuro-Symbolic Study")
    parser.add_argument("--model", type=str,
                        choices=["qwen2", "qwen3", "maverick", "pixtral"], required=True,
                        help="Which model to use")
    args = parser.parse_args()

    # ---- Model loading ----
    print("Setting up hardware boundaries...")
    llm_model  = None
    llm_engine = None

    if args.model == "qwen2":
        MODEL_ID = "Qwen/Qwen2-VL-72B-Instruct"
        print(f"Loading {MODEL_ID}...")
        gpu_memory_limits = {0: "70GiB", 1: "79GiB", 2: "79GiB"}
        llm_model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto",
            max_memory=gpu_memory_limits
        )
        processor = AutoProcessor.from_pretrained(MODEL_ID)

    elif args.model == "qwen3":
        MODEL_ID = "Qwen/Qwen3-VL-32B-Instruct"
        print(f"Loading {MODEL_ID}...")
        gpu_memory_limits = {0: "70GiB", 1: "79GiB"}
        llm_model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto",
            max_memory=gpu_memory_limits
        )
        processor = AutoProcessor.from_pretrained(MODEL_ID)

    elif args.model == "maverick":
        MODEL_ID = "RedHatAI/Llama-4-Maverick-17B-128E-Instruct-quantized.w4a16"
        print(f"Loading {MODEL_ID} via vLLM (tensor_parallel=4 across all GPUs)...")
        llm_engine = LLM(
            model=MODEL_ID,
            tensor_parallel_size=4,
            gpu_memory_utilization=0.75,
            max_model_len=4096,
            limit_mm_per_prompt={"image": 1},
            disable_custom_all_reduce=True,   # node lacks symmetric memory multicast
            allowed_local_media_path=os.getcwd(),
        )
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        if hasattr(processor, 'tokenizer') and processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token

    elif args.model == "pixtral":
        MODEL_ID = "mistral-community/pixtral-12b"
        print(f"Loading {MODEL_ID}...")
        gpu_memory_limits = {0: "70GiB", 1: "79GiB"}
        llm_model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto",
            max_memory=gpu_memory_limits
        )
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        if hasattr(processor, 'tokenizer') and processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token

    print(f"{MODEL_ID} setup complete!")

    # ---- Auxiliary models ----
    device = "cuda:0"
    print(f"Loading COMET, YOLO and EasyOCR onto {device}...")

    comet_model_name = "mismayil/comet-bart-ai2"
    comet_tokenizer  = AutoTokenizer.from_pretrained(comet_model_name)
    comet_model      = AutoModelForSeq2SeqLM.from_pretrained(
        comet_model_name, device_map={"": "cuda:0"}
    )

    yolo_model = YOLO(YOLO_MODEL_VER).to(device)
    ocr_reader = easyocr.Reader(['en'], gpu=True)

    print("ALL MODELS LOADED SUCCESSFULLY! Beginning batch processing...")

    # ---- Batch loop ----
    print(f"\nStarting batch processing of dataset in: {RAW_DIR}")

    results_file    = os.path.join(RESULTS_DIR, f"{args.model}_comet_kr_results.jsonl")
    processed_files = set()

    if os.path.exists(results_file):
        with open(results_file, 'r') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    processed_files.add(data["image_path"])
                except json.JSONDecodeError:
                    continue
        print(f"Resuming job: Found {len(processed_files)} already processed images in JSONL.")

    TARGET_CATEGORIES = [
        "Distracted_Boyfried", "Epic_Handshake", "Is_This_A_Pigeon",
        "Left_Exit_12", "Woman_Yelling_At_Cat", "Grus_Plan",
        "Always_Has_Been", "Running_Away_Balloon"
    ]
    image_paths = []
    for root, dirs, files in os.walk(RAW_DIR):
        category = os.path.basename(root)
        if category not in TARGET_CATEGORIES:
            continue
        for file in sorted(files):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                rel_path = os.path.relpath(os.path.join(root, file), RAW_DIR)
                if rel_path not in processed_files:
                    image_paths.append(os.path.join(root, file))

    print(f"Found {len(image_paths)} pending images in target categories. Beginning execution...\n")

    for i, img_path in enumerate(image_paths, 1):
        rel_path     = os.path.relpath(img_path, RAW_DIR)
        category     = os.path.basename(os.path.dirname(img_path))
        current_time = datetime.now().strftime('%H:%M:%S')
        print(f"[{current_time}] [{i}/{len(image_paths)}] Processing: {category} / {os.path.basename(img_path)}")

        try:
            annotated_path, txt_data, obj_data = process_meme(img_path)
            spatial_mappings = calculate_spatial_mappings(txt_data, obj_data)

            visual_desc = generate_visual_description(img_path)
            print("\n  [Visual Description Generated]:")
            print(f"  {visual_desc}")

            comet_knowledge = generate_comet_knowledge(visual_desc, txt_data, obj_data)
            print("\n  [COMET Knowledge Injected]:")
            print(f"  {comet_knowledge}")

            result_json = resolve_analogy(
                annotated_path, txt_data, spatial_mappings, visual_desc, comet_knowledge
            )

            print("\n--- Final Output ---")
            print(result_json)
            print("-" * 40 + "\n")

            try:
                parsed_analysis = json.loads(result_json)
            except json.JSONDecodeError:
                parsed_analysis = {"raw_output": result_json, "error": "JSON parse failed"}

            entry = {
                "image_path": rel_path,
                "category":   category,
                "timestamp":  datetime.now().isoformat(),
                "ocr_detected": txt_data,
                "mappings":     spatial_mappings,
                "llm_response": parsed_analysis
            }
            with open(results_file, "a") as f:
                f.write(json.dumps(entry) + "\n")

        except Exception as e:
            print(f" [!] FATAL ERROR processing {rel_path}: {e}")

    print("Batch processing complete!")
