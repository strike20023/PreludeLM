"""Opt in to the reference A800 Triton decode path in a local SGLang checkout."""

import argparse
from hashlib import sha256
from pathlib import Path

SOURCE = "afaeb4bf6fdaa32d6dcd5aad52e16c8ae6e0d6e52555dac1c5089463fbf81a12"
TESTED = "9af880ce2c0d7fbd76585737b81d06d9291892ded6e4066cdb4ca9e72fbcd3a3"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("python_dir", type=Path, help="Path to sglang/python")
    p.add_argument(
        "--apply", action="store_true", help="Update the matching source file"
    )
    args = p.parse_args()
    path = args.python_dir / "sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
    source = path.read_bytes()
    digest = sha256(source).hexdigest()
    if digest == TESTED:
        print("Already matches the SM80 reference")
        return
    if digest != SOURCE:
        p.error("Unknown SGLang revision or local edits. Source unchanged.")
    old = b"\n        if is_hip():\n"
    new = b"\n        if is_hip() or torch.cuda.get_device_capability(q.device) == (8, 0):\n"
    updated = source.replace(old, new)
    if sha256(updated).hexdigest() != TESTED:
        p.error("Unexpected patched digest. Source unchanged.")
    if not args.apply:
        print(f"Compatible source at {path}. Use --apply to enable SM80 Triton decode.")
        return
    path.write_bytes(updated)
    print(f"Applied SM80 Triton decode selection to {path}")


if __name__ == "__main__":
    main()
