"""
VoxCPM2 Voice Cloning & Synthesis CLI

Supports all three VoxCPM2 generation modes:
  1. Controllable Cloning: --ref <audio> --text "..." [--style "cheerful tone"]
  2. Ultimate Cloning:     --ref <audio> --ref-text "<transcript>" --text "..."
  3. Voice Design:         --style "warm, clear female voice" --text "..."

Outputs studio-quality 48kHz WAV audio.
"""

import argparse
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import soundfile as sf
import torch
from voxcpm import VoxCPM


def prepare_reference_audio(ref_path: str) -> tuple[str, str | None]:
    """Ensure reference audio is a clean WAV file (converts via ffmpeg if needed)."""
    src = Path(ref_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Reference audio not found: {src}")

    if src.suffix.lower() == ".wav":
        return str(src), None

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            f"Reference file '{src.name}' is not a .wav file and ffmpeg was not found on PATH."
        )

    tmp_fd, tmp_wav = tempfile.mkstemp(suffix=".wav", prefix="voxcpm_ref_")
    os.close(tmp_fd)
    subprocess.run(
        [ffmpeg, "-y", "-i", str(src), "-ac", "1", "-ar", "16000", tmp_wav],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return tmp_wav, tmp_wav


def load_model(
    source: str,
    model_id: str,
    load_denoiser: bool,
    optimize: bool,
    device: str | None,
) -> VoxCPM:
    """Load VoxCPM2 from Hugging Face or ModelScope."""
    if source == "modelscope":
        from modelscope import snapshot_download

        local_dir = snapshot_download(model_id)
        return VoxCPM(
            voxcpm_model_path=local_dir,
            enable_denoiser=load_denoiser,
            optimize=optimize,
            device=device,
        )

    return VoxCPM.from_pretrained(
        hf_model_id=model_id,
        load_denoiser=load_denoiser,
        optimize=optimize,
        device=device,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clone voices or design new voices locally with OpenBMB/VoxCPM2 (48kHz)."
    )
    parser.add_argument(
        "--text",
        required=True,
        help="Target text to synthesize.",
    )
    parser.add_argument(
        "--ref",
        default=None,
        help="Path to reference speaker audio (.wav, .mp3, .m4a, .flac, etc.).",
    )
    parser.add_argument(
        "--ref-text",
        default=None,
        help="Exact verbatim transcript of --ref audio. Enables Ultimate Cloning mode.",
    )
    parser.add_argument(
        "--style",
        default=None,
        help="Optional natural-language style/voice prompt, e.g. 'cheerful, slightly faster'.",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="output.wav",
        help="Output WAV path (default: output.wav).",
    )
    parser.add_argument(
        "--cfg",
        type=float,
        default=None,
        help="CFG guidance scale (default: 1.5 for Ultimate Cloning, 2.0 otherwise).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=10,
        help="Diffusion inference timesteps (default: 10; higher = slower, slightly finer).",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Enable text normalization (numbers, symbols, etc.).",
    )
    parser.add_argument(
        "--denoise",
        action="store_true",
        help="Load ZipEnhancer denoiser to clean noisy reference audio (uses extra VRAM).",
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Enable torch.compile optimization (off by default for Windows compatibility).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device override: cuda, cpu, mps (default: auto).",
    )
    parser.add_argument(
        "--source",
        choices=["huggingface", "modelscope"],
        default="huggingface",
        help="Model download source (default: huggingface).",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Override model repo ID (default: openbmb/VoxCPM2 on HF, OpenBMB/VoxCPM2 on ModelScope).",
    )
    args = parser.parse_args()

    if args.ref_text and not args.ref:
        parser.error("--ref-text requires --ref.")

    model_id = args.model_id or (
        "OpenBMB/VoxCPM2" if args.source == "modelscope" else "openbmb/VoxCPM2"
    )

    is_ultimate = bool(args.ref and args.ref_text)
    cfg_value = args.cfg if args.cfg is not None else (1.5 if is_ultimate else 2.0)

    final_text = f"({args.style}){args.text}" if args.style else args.text

    ref_wav_path = None
    tmp_file = None
    try:
        if args.ref:
            ref_wav_path, tmp_file = prepare_reference_audio(args.ref)

        mode = (
            "Ultimate Cloning"
            if is_ultimate
            else ("Controllable Cloning" if ref_wav_path else "Voice Design")
        )
        print(f"Mode: {mode} | Source: {args.source} ({model_id})")

        t0 = time.time()
        model = load_model(
            source=args.source,
            model_id=model_id,
            load_denoiser=args.denoise,
            optimize=args.optimize,
            device=args.device,
        )
        print(f"Model loaded in {time.time() - t0:.1f}s")

        gen_kwargs = {
            "text": final_text,
            "cfg_value": cfg_value,
            "inference_timesteps": args.steps,
            "normalize": args.normalize,
            "denoise": args.denoise,
            "retry_badcase": True,
        }
        if is_ultimate:
            gen_kwargs["prompt_wav_path"] = ref_wav_path
            gen_kwargs["prompt_text"] = args.ref_text
            gen_kwargs["reference_wav_path"] = ref_wav_path
        elif ref_wav_path:
            gen_kwargs["reference_wav_path"] = ref_wav_path

        t1 = time.time()
        wav = model.generate(**gen_kwargs)
        elapsed = time.time() - t1

        sr = model.tts_model.sample_rate
        duration = len(wav) / sr
        out_path = Path(args.output).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), wav, sr)

        vram_info = ""
        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            vram_info = f" | Peak VRAM: {peak_gb:.2f} GB"

        print(
            f"Saved: {out_path} ({duration:.2f}s @ {sr} Hz, generated in {elapsed:.1f}s, "
            f"RTF={elapsed / max(duration, 1e-6):.2f}{vram_info})"
        )
    finally:
        if tmp_file and os.path.exists(tmp_file):
            os.remove(tmp_file)


if __name__ == "__main__":
    main()
