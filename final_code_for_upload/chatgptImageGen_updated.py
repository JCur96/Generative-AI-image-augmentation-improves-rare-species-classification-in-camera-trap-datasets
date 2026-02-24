import os
import re
import time
import json
import base64
import argparse
import random
from typing import List, Dict, Any, Optional

from tqdm import tqdm
from openai import OpenAI
from openai import APIError, RateLimitError, APITimeoutError, APIConnectionError

# ----------------------------
# Variation injectors
# ----------------------------

VARIATION_INJECTORS = [
    "Camera mounted low to the ground, slightly tilted.",
    "Lens smudged or lightly fogged.",
    "Foreground branch close to the lens, slightly out of focus.",
    "Uneven terrain causing odd leg placement.",
    "Animal partially blurred due to sudden acceleration.",
    "Animal looking away from the camera.",
    "Frame clipped by time stamp or sensor vignette.",
]

def apply_random_injectors(
    base_prompt: str,
    injector_prob: float = 0.85,
    max_injectors: int = 2,
    prefix: str = "Random variation:",
    newline: bool = True,
) -> str:
    """
    With probability injector_prob, append 1..max_injectors randomly sampled injectors
    to the end of the prompt.
    """
    if not base_prompt or max_injectors <= 0 or not VARIATION_INJECTORS:
        return base_prompt

    if random.random() > injector_prob:
        return base_prompt

    k = random.randint(1, min(max_injectors, len(VARIATION_INJECTORS)))
    chosen = random.sample(VARIATION_INJECTORS, k)

    sep = "\n\n" if newline else " "
    return base_prompt.rstrip() + f"{sep}{prefix} " + " ".join(chosen)


# ----------------------------
# Helpers
# ----------------------------

INDEX_RE = re.compile(r".*_(\d+)\.png$", re.IGNORECASE)

def load_prompts(prompt_file: str) -> List[str]:
    """
    Supports:
      1) .txt: one prompt per line
      2) .json:
         a) ["prompt1", "prompt2", ...]
         b) {"requests":[{"prompt":"...", "n":20}, ...]}  -> flattened to prompts
         c) {"prompts":[...]} -> list of strings
    Returns a flat list[str] of prompts.
    """
    if prompt_file.endswith(".txt"):
        with open(prompt_file, "r", encoding="utf-8") as f:
            prompts = [line.strip() for line in f if line.strip()]
        if not prompts:
            raise ValueError("No prompts found in .txt file.")
        return prompts

    if prompt_file.endswith(".json"):
        with open(prompt_file, "r", encoding="utf-8") as f:
            obj = json.load(f)

        # Case (a): list[str]
        if isinstance(obj, list):
            prompts = [p for p in obj if isinstance(p, str) and p.strip()]
            if not prompts:
                raise ValueError("JSON list contained no non-empty string prompts.")
            return prompts

        # Case (b)/(c): dict with known keys
        if isinstance(obj, dict):
            if "prompts" in obj and isinstance(obj["prompts"], list):
                prompts = [p for p in obj["prompts"] if isinstance(p, str) and p.strip()]
                if not prompts:
                    raise ValueError('"prompts" existed but had no non-empty string prompts.')
                return prompts

            if "requests" in obj and isinstance(obj["requests"], list):
                prompts: List[str] = []
                for req in obj["requests"]:
                    if not isinstance(req, dict):
                        continue
                    p = req.get("prompt")
                    n = req.get("n", 1)
                    if isinstance(p, str) and p.strip():
                        try:
                            n_int = int(n)
                        except Exception:
                            n_int = 1
                        prompts.extend([p.strip()] * max(1, n_int))
                if not prompts:
                    raise ValueError('JSON had "requests" but no valid prompt entries.')
                return prompts

        raise ValueError("Unsupported JSON prompt format. Expected list[str] or dict with 'prompts'/'requests'.")

    raise ValueError("Prompt file must be .json or .txt")


def get_missing_indices(dest_dir: str, total_images: int) -> List[int]:
    os.makedirs(dest_dir, exist_ok=True)

    used_nums = set()
    for fn in os.listdir(dest_dir):
        if not fn.lower().endswith(".png"):
            continue
        m = INDEX_RE.match(fn)
        if m:
            used_nums.add(int(m.group(1)))

    return [i for i in range(1, total_images + 1) if i not in used_nums]


def write_json(path: str, payload: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def backoff_sleep(attempt: int, base: float = 2.0, cap: float = 60.0) -> None:
    delay = min(cap, base ** attempt)
    time.sleep(delay)


# ----------------------------
# Main generation
# ----------------------------

def generate_images(
    species: str,
    prompts: List[str],
    dest_dir: str,
    total_images: int = 1000,
    change_every: int = 4,
    model: str = "gpt-image-1",
    size: str = "1024x1024",
    quality: str = "medium",
    max_retries: int = 6,
    min_sleep_s: float = 0.25,
    # NEW: injector controls
    injector_prob: float = 0.85,
    max_injectors: int = 2,
    injector_prefix: str = "Random variation:",
    injector_newline: bool = True,
) -> None:
    if not prompts:
        raise ValueError("Prompts list is empty.")
    if change_every < 1:
        raise ValueError("--change_every must be >= 1")

    client = OpenAI()  # uses OPENAI_API_KEY from env

    missing_indices = get_missing_indices(dest_dir, total_images)
    if not missing_indices:
        print("All images already generated.")
        return

    print(f"🦊 Generating {len(missing_indices)} '{species}' images into: {dest_dir}")
    prompt_idx = 0

    for i, img_idx in enumerate(tqdm(missing_indices, desc="Generating images")):
        if i > 0 and (i % change_every == 0):
            prompt_idx = (prompt_idx + 1) % len(prompts)

        base_prompt = prompts[prompt_idx]
        prompt = apply_random_injectors(
            base_prompt=base_prompt,
            injector_prob=injector_prob,
            max_injectors=max_injectors,
            prefix=injector_prefix,
            newline=injector_newline,
        )

        filename_base = f"{species}_camera_trap_{img_idx}"
        out_png = os.path.join(dest_dir, f"{filename_base}.png")
        out_meta = os.path.join(dest_dir, f"{filename_base}.json")

        if os.path.exists(out_png):
            continue

        last_err: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                resp = client.images.generate(
                    model=model,
                    prompt=prompt,
                    size=size,
                    quality=quality,
                    n=1
                )

                b64 = resp.data[0].b64_json
                img_bytes = base64.b64decode(b64)

                with open(out_png, "wb") as f:
                    f.write(img_bytes)

                meta = {
                    "species": species,
                    "img_idx": img_idx,
                    "model": model,
                    "size": size,
                    "quality": quality,
                    # keep both for traceability
                    "base_prompt": base_prompt,
                    "final_prompt": prompt,
                    "injectors_enabled": True,
                    "injector_prob": injector_prob,
                    "max_injectors": max_injectors,
                    "created": getattr(resp, "created", None),
                    "usage": getattr(resp, "usage", None),
                }
                write_json(out_meta, meta)

                time.sleep(min_sleep_s)
                last_err = None
                break

            except (RateLimitError,) as e:
                last_err = e
                backoff_sleep(attempt + 1, base=2.5, cap=90.0)
            except (APITimeoutError, APIConnectionError) as e:
                last_err = e
                backoff_sleep(attempt + 1, base=2.0, cap=60.0)
            except APIError as e:
                last_err = e
                backoff_sleep(attempt + 1, base=2.0, cap=60.0)
            except Exception as e:
                last_err = e
                backoff_sleep(attempt + 1, base=2.0, cap=60.0)

        if last_err is not None:
            print(f"⚠️ Failed image {img_idx} after {max_retries} attempts: {last_err}")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic camera trap images using OpenAI image models.")
    parser.add_argument("species", help="Name of the species (e.g. grey_fox)")
    parser.add_argument("--prompt_file", required=True, help="Path to .json or .txt file with prompts")
    parser.add_argument("--dest_dir", default="../data/synthetic", help="Directory to save images")
    parser.add_argument("--total_images", type=int, default=1000, help="Total number of images to ensure exist")
    parser.add_argument("--change_every", type=int, default=4, help="How often to switch prompts (in images)")
    parser.add_argument("--model", default="gpt-image-1", help="Image model (default: gpt-image-1)")
    parser.add_argument("--size", default="1024x1024", help="Image size (e.g. 1024x1024)")
    parser.add_argument("--quality", default="medium", help="Quality for gpt-image-1: low|medium|high|auto")
    parser.add_argument("--max_retries", type=int, default=6, help="Max retries per image")
    parser.add_argument("--min_sleep_s", type=float, default=0.25, help="Minimum sleep between successful requests")

    # NEW: injector CLI
    parser.add_argument("--injector_prob", type=float, default=0.85,
                        help="Probability of adding random variation injectors to a prompt")
    parser.add_argument("--max_injectors", type=int, default=2,
                        help="Maximum number of injectors to add when triggered")
    parser.add_argument("--injector_prefix", default="Random variation:",
                        help="Prefix text before injected clauses")
    parser.add_argument("--injector_newline", action="store_true",
                        help="If set, append injectors on a new paragraph (recommended)")

    args = parser.parse_args()

    prompts = load_prompts(args.prompt_file)

    species_dir = os.path.join(args.dest_dir, args.species, "train")
    os.makedirs(species_dir, exist_ok=True)

    generate_images(
        species=args.species,
        prompts=prompts,
        dest_dir=species_dir,
        total_images=args.total_images,
        change_every=args.change_every,
        model=args.model,
        size=args.size,
        quality=args.quality,
        max_retries=args.max_retries,
        min_sleep_s=args.min_sleep_s,
        injector_prob=args.injector_prob,
        max_injectors=args.max_injectors,
        injector_prefix=args.injector_prefix,
        injector_newline=args.injector_newline,
    )


if __name__ == "__main__":
    main()
