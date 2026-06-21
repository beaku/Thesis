import json
import csv
import os
import random
import subprocess
import time
from collections import defaultdict
from PIL import Image

def close_preview():
    """Close all open Preview windows (macOS)."""
    subprocess.run(
        ['osascript', '-e', 'tell application "Preview" to close every window'],
        capture_output=True
    )

# ==========================================
# CONFIGURATION
# ==========================================
RESULTS_FILE = "results/pixtral_comet_kr_results.jsonl" # .jsonl file
ANNOTATED_IMAGE_DIR = "dataset/annotated_images"
OUTPUT_CSV = "shubh_pixtral_comet_kr_evaluation_results.csv"

SAMPLE_PER_CATEGORY = 1   # number of images to evaluate per meme category
RANDOM_SEED = 42          # fixed seed → same sample every run (for resume support)

def clear_console():
    os.system('cls' if os.name == 'nt' else 'clear')

def load_progress():
    """Reads the CSV to see which images we've already evaluated."""
    evaluated_images = set()
    if os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, mode='r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                evaluated_images.add(row['image_path'])
    return evaluated_images

def main():
    # 1. Initialize CSV with headers if it doesn't exist
    file_exists = os.path.exists(OUTPUT_CSV)
    with open(OUTPUT_CSV, mode='a', newline='', encoding='utf-8') as f:
        # --- UPDATE 1: Added relationship_score to headers ---
        fieldnames = [
            'image_path', 'category', 'overall_mapping_score', 
            'text_label', 'mapped_object', 'predicted_category', 
            'formal_relationship', 'relationship_score', 'is_classification_correct', 'justification'
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        # 2. Load the JSON data safely (Line-by-line for JSONL)
        print(f"Loading data from {RESULTS_FILE}...")
        with open(RESULTS_FILE, 'r', encoding='utf-8') as json_f:
            data = [json.loads(line) for line in json_f if line.strip()]

        # 3. Sample SAMPLE_PER_CATEGORY images per category (fixed seed for reproducibility)
        by_category = defaultdict(list)
        for d in data:
            by_category[d.get('category', 'Unknown')].append(d)

        sampled = []
        rng = random.Random(RANDOM_SEED)
        for cat, entries in sorted(by_category.items()):
            pick = rng.sample(entries, min(SAMPLE_PER_CATEGORY, len(entries)))
            sampled.extend(pick)

        evaluated_images = load_progress()
        remaining_data = [d for d in sampled if d['image_path'] not in evaluated_images]

        total_sample = len(sampled)
        already_done = total_sample - len(remaining_data)

        if not remaining_data:
            print("All sampled images have been evaluated! You are done!")
            return

        print(f"Sample: {SAMPLE_PER_CATEGORY} images × {len(by_category)} categories = {total_sample} total")
        print(f"Already evaluated: {already_done}/{total_sample}. Remaining: {len(remaining_data)}\n")
        input("Press ENTER to start...")

        # 4. The Evaluation Loop
        for idx, entry in enumerate(remaining_data, already_done + 1):
            clear_console()
            img_path = entry['image_path']
            
            # Isolate the filename and add the 'annotated_' prefix
            base_filename = os.path.basename(img_path) 
            filename = f"annotated_{base_filename}"
            full_img_path = os.path.join(ANNOTATED_IMAGE_DIR, filename)
            
            print("="*60)
            print(f"IMAGE [{idx}/{total_sample}]: {img_path}")
            print("="*60)

            # Close previous Preview window, then open next image
            close_preview()
            try:
                subprocess.Popen(['open', '-a', 'Preview', full_img_path])
                time.sleep(0.5)  # give Preview time to load
            except Exception as e:
                print(f"[!] Could not open image automatically: {e}")
                print(f"Please manually open: {full_img_path}")

            # Safely extract the LLM's mappings
            llm_response = entry.get('llm_response', {})
            mappings = llm_response.get('analogical_mappings', [])

            if not mappings:
                print("\n[!] The model did not extract any valid mappings for this image.")
                mapping_score = input("\nEnter overall mapping score (1-5) or 's' to skip: ").strip()
                if mapping_score.lower() == 's':
                    continue
                
                # Write an empty row
                writer.writerow({
                    'image_path': img_path, 'category': entry.get('category', 'Unknown'),
                    'overall_mapping_score': mapping_score, 'text_label': 'NONE',
                    'mapped_object': 'NONE', 'predicted_category': 'NONE',
                    'formal_relationship': 'NONE', 'relationship_score': 1, 
                    'is_classification_correct': 0, 'justification': 'NONE'
                })
                continue

            # Print the formal relationship to the screen
            print("\n--- EXTRACTED MAPPINGS ---")
            for i, m in enumerate(mappings, 1):
                print(f"\n[{i}] Text: '{m.get('text_label', 'N/A')}' -> Object: '{m.get('mapped_object', 'N/A')}'")
                print(f"    Category: {m.get('relationship_category', 'N/A')}")
                print(f"    Triplet:  {m.get('formal_relationship', 'N/A')}")
                print(f"    Reason:   {m.get('justification', 'N/A')}")

            print("\n" + "-"*60)
            
            # GET METRIC 1: Overall Mapping Score
            while True:
                mapping_score = input("1. Rate OVERALL mapping correctness (1=None, 3=Some, 5=All) [1-5]: ").strip()
                if mapping_score in ['1', '2', '3', '4', '5']:
                    break
                print("Invalid input. Please enter a number between 1 and 5.")

            # GET METRIC 2 & 3: Individual Mapping Evaluation
            print("\n2. Mapping-Specific Evaluation")
            for i, m in enumerate(mappings, 1):
                category = m.get('relationship_category', 'Unknown')
                triplet = m.get('formal_relationship', 'N/A')
                
                print(f"\nEvaluating Mapping [{i}]: Text -> {m.get('mapped_object', 'N/A')}")
                
                # Metric 2a: 1-5 Scale for the Knowledge Graph phrase
                while True:
                    rel_score = input(f"   Rate the accuracy of the phrase '{triplet}' (1=Inaccurate, 3=Acceptable, 5=Perfect) [1-5]: ").strip()
                    if rel_score in ['1', '2', '3', '4', '5']:
                        break
                    print("   Invalid input. Please enter a number between 1 and 5.")
                
                # Metric 2b: Binary Structural Category accuracy
                while True:
                    is_correct = input(f"   Is it classified correctly as '{category}'? (y/n): ").strip().lower()
                    if is_correct in ['y', 'n']:
                        bin_score = 1 if is_correct == 'y' else 0
                        break
                    print("   Invalid input. Enter 'y' or 'n'.")
                
                # Write the expanded metrics to the CSV
                writer.writerow({
                    'image_path': img_path,
                    'category': entry.get('category', 'Unknown'),
                    'overall_mapping_score': mapping_score,
                    'text_label': m.get('text_label', 'N/A'),
                    'mapped_object': m.get('mapped_object', 'N/A'),
                    'predicted_category': category,
                    'formal_relationship': triplet,
                    'relationship_score': rel_score,
                    'is_classification_correct': bin_score,
                    'justification': m.get('justification', 'N/A')
                })
            
            f.flush() # Force save to disk after every image

        close_preview()  # close the last image when done

if __name__ == "__main__":
    main()