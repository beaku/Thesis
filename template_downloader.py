import os
import requests
from bs4 import BeautifulSoup
import time
import random

# ==========================================
# CONFIGURATION
# ==========================================
OUTPUT_DIR = "dataset/raw_images"
TARGET_EXAMPLES_PER_TEMPLATE = 20

# The three highly active templates
MEME_GALLERIES = {
    "Grus_Plan": "https://imgflip.com/meme/Grus-Plan",
    "Always_Has_Been": "https://imgflip.com/meme/Always-Has-Been"
}

session = requests.Session()

# Realistic User-Agent
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}

def download_examples():
    for template_name, url in MEME_GALLERIES.items():
        print(f"\n--- Scraping: {template_name} ---")
        
        template_dir = os.path.join(OUTPUT_DIR, template_name)
        os.makedirs(template_dir, exist_ok=True)
        
        download_count = 0
        page_number = 1
        
        while download_count < TARGET_EXAMPLES_PER_TEMPLATE:
            # First page uses the base URL, subsequent pages use ?page=X
            page_url = url if page_number == 1 else f"{url}?page={page_number}"
                
            try:
                response = session.get(page_url, headers=HEADERS, timeout=10)
                soup = BeautifulSoup(response.text, 'html.parser')
                
                if soup.title and "Cloudflare" in soup.title.text:
                    print("[!] BLOCKED BY CLOUDFLARE. Moving to next template.")
                    break

                image_tags = soup.find_all('img', class_='base-img')
                
                if not image_tags:
                    print(f"[!] No images found on page {page_number}.")
                    break
                    
                for img in image_tags:
                    if download_count >= TARGET_EXAMPLES_PER_TEMPLATE:
                        break
                        
                    img_url = img.get('src')
                    if img_url and img_url.startswith('//'):
                        img_url = "https:" + img_url
                        
                    if img_url:
                        try:
                            img_data = session.get(img_url, headers=HEADERS, timeout=10).content
                            filename = f"annotated_{template_name}_{download_count:03d}.jpg"
                            filepath = os.path.join(template_dir, filename)
                            
                            # Only save if the file doesn't already exist (prevents overwriting if you rerun)
                            if not os.path.exists(filepath):
                                with open(filepath, 'wb') as handler:
                                    handler.write(img_data)
                                print(f"[SUCCESS] Downloaded {filename}")
                                download_count += 1
                                time.sleep(random.uniform(0.5, 1.2)) 
                            
                        except Exception as e:
                            print(f"[ERROR] Could not download {img_url}: {e}")
                
                page_number += 1
                time.sleep(random.uniform(1.5, 3.0)) 
                
            except requests.exceptions.RequestException as e:
                print(f"[ERROR] Connection failed for {template_name}: {e}")
                break

if __name__ == "__main__":
    download_examples()
    print("\nDataset compiled. Ready to run YOLO/OCR spatial extraction.")