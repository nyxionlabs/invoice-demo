#!/usr/bin/env python3
"""
Multi-API Invoice Extractor

Supports multiple vision APIs including free options:
1. Google Gemini (Free tier available - 15 requests/min)
2. Anthropic Claude (if you have credits)
3. OpenAI GPT-4 Vision (if you have credits)

Install:
  pip install google-generativeai anthropic openai pillow pandas tqdm python-dotenv

Setup - Choose ONE:
  # Option 1: Google Gemini (FREE)
  export GOOGLE_API_KEY='your-gemini-key'
  Get free key: https://makersuite.google.com/app/apikey

  # Option 2: Anthropic Claude
  export ANTHROPIC_API_KEY='your-claude-key'

  # Option 3: OpenAI
  export OPENAI_API_KEY='your-openai-key'
"""

import argparse
import base64
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# ---------------- Config --------------------------
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
MAX_IMAGE_SIZE = 2000


# ---------------- Utils --------------------------
def log(msg: str):
    print(f"[INVOICE] {msg}", flush=True)


def encode_image_to_base64(image_path: str) -> str:
    """Encode image to base64 string"""
    with Image.open(image_path) as img:
        if max(img.size) > MAX_IMAGE_SIZE:
            ratio = MAX_IMAGE_SIZE / max(img.size)
            new_size = tuple(int(dim * ratio) for dim in img.size)
            img = img.resize(new_size, Image.Resampling.LANCZOS)

        if img.mode not in ('RGB', 'L'):
            img = img.convert('RGB')

        import io
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG", quality=95)
        img_bytes = buffered.getvalue()

    return base64.b64encode(img_bytes).decode('utf-8')


def read_image_bytes(image_path: str) -> bytes:
    """Read image as bytes"""
    with Image.open(image_path) as img:
        if max(img.size) > MAX_IMAGE_SIZE:
            ratio = MAX_IMAGE_SIZE / max(img.size)
            new_size = tuple(int(dim * ratio) for dim in img.size)
            img = img.resize(new_size, Image.Resampling.LANCZOS)

        if img.mode not in ('RGB', 'L'):
            img = img.convert('RGB')

        import io
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG", quality=95)
        return buffered.getvalue()


# ---------------- Prompt --------------------------
EXTRACTION_PROMPT = """You are an expert at extracting data from invoices and receipts.

Analyze this invoice/receipt image and extract the following information in JSON format:

{
  "company": "Company/store name",
  "date": "Date in YYYY-MM-DD format",
  "address": "Full address",
  "total": "Total amount (e.g., 'RM 14.10', '$25.50')",
  "subtotal": "Subtotal if present",
  "tax": "Tax amount if present",
  "items": [
    {
      "description": "Item name/description",
      "quantity": "Quantity",
      "price": "Unit price",
      "total": "Line total"
    }
  ]
}

CRITICAL RULES:
1. For "total": Extract the INVOICE TOTAL or GRAND TOTAL - NOT cash tendered, change, or subtotal
2. Include the currency symbol in all amounts (e.g., "RM 14.10", "$25.50")
3. If a field is not found, set it to null
4. Return ONLY valid JSON, no additional text
5. For dates, convert to YYYY-MM-DD format (e.g., 29-12-2017 becomes 2017-12-29)

Return the JSON object only."""


# ---------------- Extractors --------------------------
class GeminiExtractor:
    """Google Gemini (FREE - 15 requests/min)"""

    def __init__(self, api_key: Optional[str] = None):
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError("Install google-generativeai: pip install google-generativeai")

        api_key = api_key or 'AIzaSyD17tAA1QiJlGrzQXgjKc4OShU_sF2_UAI'
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found")

        genai.configure(api_key='AIzaSyD17tAA1QiJlGrzQXgjKc4OShU_sF2_UAI')
        self.genai = genai

        # Find available vision models
        log("Checking available Gemini models...")
        available_models = []
        try:
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    available_models.append(m.name)

            log(f"Available models: {available_models}")
        except Exception as e:
            log(f"Warning: Could not list models: {e}")
            available_models = []

        # If we found available models, use the first vision-capable one
        if available_models:
            # Prefer models with "vision" or "1.5" in the name
            vision_models = [m for m in available_models if 'vision' in m.lower() or '1.5' in m or '2.0' in m]
            model_name = vision_models[0] if vision_models else available_models[0]
            log(f"Selected model: {model_name}")
        else:
            # Fallback to common model names
            model_name = "models/gemini-1.5-flash"
            log(f"Using fallback model: {model_name}")

        try:
            self.model = genai.GenerativeModel(model_name)
            self.model_name = model_name
            log(f"✓ Successfully initialized model: {model_name}")
        except Exception as e:
            raise ValueError(f"Failed to initialize model {model_name}: {e}")

    def extract(self, image_path: str) -> Dict[str, Any]:
        import io

        # Read and prepare image
        img_bytes = read_image_bytes(image_path)

        # Try with inline_data format (most compatible)
        import base64

        try:
            parts = [
                {"text": EXTRACTION_PROMPT},
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(img_bytes).decode('utf-8')
                    }
                }
            ]

            response = self.model.generate_content(parts)
            content = response.text
        except Exception as e:
            log(f"inline_data failed: {e}")
            # Try with PIL Image
            from PIL import Image as PILImage
            img = PILImage.open(image_path)
            if img.mode != 'RGB':
                img = img.convert('RGB')

            response = self.model.generate_content([EXTRACTION_PROMPT, img])
            content = response.text

        # Clean response
        content = content.strip()
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()

        return json.loads(content)


class ClaudeExtractor:
    """Anthropic Claude"""

    def __init__(self, api_key: Optional[str] = None):
        try:
            import anthropic
        except ImportError:
            raise ImportError("Install anthropic: pip install anthropic")

        api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not found")

        self.client = anthropic.Anthropic(api_key=api_key)

    def extract(self, image_path: str) -> Dict[str, Any]:
        import anthropic

        image_data = read_image_bytes(image_path)
        base64_image = base64.b64encode(image_data).decode('utf-8')

        message = self.client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=1024,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": base64_image,
                            },
                        },
                        {
                            "type": "text",
                            "text": EXTRACTION_PROMPT
                        }
                    ],
                }
            ],
        )

        content = message.content[0].text

        # Clean response
        content = content.strip()
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()

        return json.loads(content)


class OpenAIExtractor:
    """OpenAI GPT-4 Vision"""

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o"):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Install openai: pip install openai")

        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found")

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def extract(self, image_path: str) -> Dict[str, Any]:
        base64_image = encode_image_to_base64(image_path)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": EXTRACTION_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}",
                                "detail": "high"
                            }
                        }
                    ]
                }
            ],
            max_tokens=1000,
            temperature=0.0
        )

        content = response.choices[0].message.content

        # Clean response
        content = content.strip()
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()

        return json.loads(content)


# ---------------- Main Extractor --------------------------
class InvoiceExtractor:
    def __init__(self, provider: str = "gemini", api_key: Optional[str] = None, model: Optional[str] = None):
        """
        Initialize Invoice Extractor

        Args:
            provider: 'gemini' (free), 'claude', or 'openai'
            api_key: API key (if None, reads from env var)
            model: Model name (optional, uses defaults)
        """
        self.provider = provider.lower()

        if self.provider == "gemini":
            self.extractor = GeminiExtractor(api_key)
        elif self.provider == "claude":
            self.extractor = ClaudeExtractor(api_key)
        elif self.provider == "openai":
            self.extractor = OpenAIExtractor(api_key, model or "gpt-4o")
        else:
            raise ValueError(f"Unknown provider: {provider}. Use 'gemini', 'claude', or 'openai'")

    def extract_from_image(self, image_path: str, verbose: bool = False) -> Dict[str, Any]:
        """Extract invoice data from an image file"""

        if verbose:
            log(f"Processing with {self.provider}: {image_path}")

        try:
            result = self.extractor.extract(image_path)

            # Add metadata
            result["_metadata"] = {
                "image_path": str(image_path),
                "provider": self.provider,
                "status": "success"
            }

            return result

        except json.JSONDecodeError as e:
            log(f"Error parsing JSON: {e}")
            return {
                "error": f"JSON parse error: {str(e)}",
                "_metadata": {
                    "image_path": str(image_path),
                    "provider": self.provider,
                    "status": "error"
                }
            }
        except Exception as e:
            log(f"Error processing {image_path}: {str(e)}")
            return {
                "error": str(e),
                "_metadata": {
                    "image_path": str(image_path),
                    "provider": self.provider,
                    "status": "error"
                }
            }

    def extract_from_folder(self, folder_path: str, output_csv: Optional[str] = None) -> pd.DataFrame:
        """Extract invoice data from all images in a folder"""

        folder = Path(folder_path)
        image_files = []

        for ext in IMG_EXTS:
            image_files.extend(folder.rglob(f"*{ext}"))
            image_files.extend(folder.rglob(f"*{ext.upper()}"))

        if not image_files:
            log(f"No images found in {folder_path}")
            return pd.DataFrame()

        log(f"Found {len(image_files)} images")

        results = []
        for img_path in tqdm(image_files, desc="Processing invoices"):
            result = self.extract_from_image(str(img_path))

            # Flatten for CSV
            flat_result = {
                "image_path": str(img_path),
                "company": result.get("company"),
                "date": result.get("date"),
                "address": result.get("address"),
                "total": result.get("total"),
                "subtotal": result.get("subtotal"),
                "tax": result.get("tax"),
                "status": result.get("_metadata", {}).get("status", "unknown"),
                "error": result.get("error"),
                "num_items": len(result.get("items", [])),
            }
            results.append(flat_result)

        df = pd.DataFrame(results)

        if output_csv:
            df.to_csv(output_csv, index=False)
            log(f"Saved results to {output_csv}")

        return df


# ---------------- CLI ----------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Multi-API Invoice Extractor")
    p.add_argument("--image", type=str, help="Path to a single invoice image")
    p.add_argument("--folder", type=str, help="Process all images in folder")
    p.add_argument("--output", type=str, help="Output JSON file (single) or CSV (folder)")
    p.add_argument("--provider", type=str, default="gemini",
                   choices=["gemini", "claude", "openai"],
                   help="API provider (gemini is FREE)")
    p.add_argument("--model", type=str, help="Model name (optional)")
    p.add_argument("--api-key", type=str, help="API key (or set env var)")
    p.add_argument("--verbose", action="store_true", help="Print detailed logs")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.image and not args.folder:
        print(__doc__)
        print("\nExamples:")
        print("  # FREE - Google Gemini")
        print("  python invoice_extractor.py --image receipt.jpg --provider gemini")
        print("  python invoice_extractor.py --folder ./invoices --output results.csv --provider gemini")
        print("\n  # Anthropic Claude")
        print("  python invoice_extractor.py --image receipt.jpg --provider claude")
        print("\n  # OpenAI")
        print("  python invoice_extractor.py --image receipt.jpg --provider openai")
        return

    try:
        extractor = InvoiceExtractor(
            provider=args.provider,
            api_key=args.api_key,
            model=args.model
        )

        if args.image:
            result = extractor.extract_from_image(args.image, verbose=args.verbose)

            if args.output:
                with open(args.output, 'w') as f:
                    json.dump(result, f, indent=2)
                log(f"Saved to {args.output}")
            else:
                print(json.dumps(result, indent=2))

        elif args.folder:
            df = extractor.extract_from_folder(args.folder, output_csv=args.output)
            if not args.output:
                print(df.to_string(index=False))

    except Exception as e:
        log(f"Error: {e}")
        return 1


if __name__ == "__main__":
    main()