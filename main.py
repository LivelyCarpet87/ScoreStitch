import os
import subprocess
import cv2
import numpy as np
from PIL import Image
import argparse
import glob
import shutil
import re


# -----------------------------
# FUNCTIONS
# -----------------------------

def ingest_source(source, video_exts):
    """
    Return list of files to process.
    If YouTube URL, download in max resolution and remove video after processing.
    """
    input_files = []

    if os.path.isfile(source):
        input_files.append(source)
    elif os.path.isdir(source):
        files = sorted(glob.glob(os.path.join(source, "*")))
        if not files:
            raise ValueError("No files found in directory.")
        input_files.extend(files)
    else:
        raise ValueError("Source not recognized (URL, file, or folder).")

    return input_files


def extract_frames_from_video(video_file, frames_dir, change_threshold=5, black_frame_threshold=5):
    """
    Extract all frames from a video, skipping black frames and duplicates.
    """
    os.makedirs(frames_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_file)
    prev = None
    idx = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if np.mean(gray) < black_frame_threshold:
            idx += 1
            continue

        if prev is not None:
            diff = np.mean(cv2.absdiff(gray, prev))
            if diff <= change_threshold:
                idx += 1
                continue

        path = os.path.join(frames_dir, f"frame_{saved:04d}.png")
        cv2.imwrite(path, frame)
        saved += 1
        prev = gray
        idx += 1

    cap.release()
    print(f"Extracted {saved} frames from {video_file}")


def extract_score_region(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    return img[y:y+h, x:x+w]

def tight_crop(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return img
    x, y, w, h = cv2.boundingRect(coords)
    return img[y:y+h, x:x+w]

def process_sources(input_files, cropped_dir, screenshots_dir, frames_dir, video_exts, image_exts, dpi, pdf_page_width_px):
    """
    Process all inputs: extract frames, crop sheet music, upscale if too small.
    """
    os.makedirs(cropped_dir, exist_ok=True)
    os.makedirs(screenshots_dir, exist_ok=True)
    img_index = 1

    for fpath in input_files:
        ext = fpath.split(".")[-1].lower()
        frame_files = []

        if ext in video_exts:
            extract_frames_from_video(fpath, frames_dir)
            frame_files = sorted(os.listdir(frames_dir))
        elif ext in image_exts:
            frame_files = [fpath]

        for frame_path in frame_files:
            if not os.path.isfile(frame_path):
                frame_path = os.path.join(frames_dir, frame_path)
            img = cv2.imread(frame_path)
            if img is None:
                continue

            score = extract_score_region(img)
            tight = tight_crop(score)

            # Upscale if width < PDF page width
            if tight.shape[1] < pdf_page_width_px:
                scale = pdf_page_width_px / tight.shape[1]
                new_w = int(tight.shape[1]*scale)
                new_h = int(tight.shape[0]*scale)
                tight = cv2.resize(tight, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

            out_name = os.path.join(cropped_dir, f"img{img_index:04d}.png")
            cv2.imwrite(out_name, tight)
            img_index += 1

def create_pdf(cropped_dir, final_pdf, tile_count, dpi, row_margin_mm, tile_margin_inch, page_margin_mm):
    files = sorted(os.listdir(cropped_dir))
    images = [Image.open(os.path.join(cropped_dir, f)).convert("RGB") for f in files]

    # Page dimensions
    PDF_PAGE_WIDTH = int(210 / 25.4 * dpi)   # A4 width in pixels
    PDF_PAGE_HEIGHT = int(297 / 25.4 * dpi)  # A4 height in pixels
    ROW_MARGIN = int(row_margin_mm / 25.4 * dpi)
    TILE_MARGIN = int(tile_margin_inch * dpi)
    PAGE_MARGIN_PX = int(page_margin_mm / 25.4 * dpi)

    usable_width = PDF_PAGE_WIDTH - 2*PAGE_MARGIN_PX
    usable_height = PDF_PAGE_HEIGHT - 2*PAGE_MARGIN_PX

    # Organize images into rows
    rows = [images[i:i+tile_count] for i in range(0, len(images), tile_count)]
    row_heights = []
    max_row_width = 0
    for row_imgs in rows:
        row_width = sum(img.width for img in row_imgs) + TILE_MARGIN*(len(row_imgs)-1)
        max_row_width = max(max_row_width, row_width)
        row_heights.append(max(img.height for img in row_imgs))

    # Global scaling to fit widest row
    scale_factor = min(1.0, usable_width / max_row_width)

    pdf_pages = []
    i = 0
    current_page = Image.new("RGB", (PDF_PAGE_WIDTH, PDF_PAGE_HEIGHT), (255, 255, 255))

    while i < len(rows):
        # Determine rows that fit on this page
        page_rows = []
        total_height = 0
        j = i
        while j < len(rows):
            scaled_height = int(row_heights[j] * scale_factor)
            projected_height = total_height + scaled_height + (ROW_MARGIN if page_rows else 0)
            if projected_height > usable_height:
                break
            total_height = projected_height
            page_rows.append(j)
            j += 1

        # Top-aligned: start_y is just the top margin
        y_cursor = PAGE_MARGIN_PX

        for row_idx in page_rows:
            row_imgs = rows[row_idx]
            resized_imgs = [img.resize((int(img.width*scale_factor), int(img.height*scale_factor)), Image.LANCZOS)
                            for img in row_imgs]

            # Horizontal centering for the row
            row_width = sum(img.width for img in resized_imgs) + TILE_MARGIN*(len(resized_imgs)-1)
            x_cursor = PAGE_MARGIN_PX + (usable_width - row_width) // 2

            # Row height for vertical centering of tiles
            row_max_height = max(img.height for img in resized_imgs)

            for img in resized_imgs:
                y_offset_tile = y_cursor + (row_max_height - img.height)//2
                current_page.paste(img, (x_cursor, y_offset_tile))
                x_cursor += img.width + TILE_MARGIN

            # Advance y_cursor by row height + row margin
            y_cursor += row_max_height + ROW_MARGIN

        pdf_pages.append(current_page)
        current_page = Image.new("RGB", (PDF_PAGE_WIDTH, PDF_PAGE_HEIGHT), (255, 255, 255))
        i += len(page_rows)

    # Save PDF
    pdf_pages[0].save(final_pdf, save_all=True, append_images=pdf_pages[1:], resolution=dpi)
    print(f"Saved 300DPI PDF (top-aligned rows): {final_pdf}")

def default_pdf_name(source):
    # If URL, sanitize to safe filename
    if source.startswith("http://") or source.startswith("https://"):
        name = re.sub(r"[^\w\d]+", "_", source)
        return f"{name}.pdf"
    else:
        base = os.path.basename(source)
        if os.path.isdir(source):
            base = base.rstrip("/\\")
        name, _ = os.path.splitext(base)
        return f"{name}.pdf"

# -----------------------------
# MAIN
# -----------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="YouTube URL, or local file/folder path")
    parser.add_argument("--output", type=str, default=None, help="PDF output filename (default based on input)")
    parser.add_argument("--tile_count", type=int, default=2, help="Number of tiles per row")
    parser.add_argument("--row_margin_mm", type=float, default=10.0, help="Vertical margin between rows in mm")
    parser.add_argument("--tile_margin_inch", type=float, default=0.5, help="Horizontal margin between tiles in inches")
    parser.add_argument("--page_margin_mm", type=float, default=15.0, help="Page margin in mm")
    parser.add_argument("--dpi", type=int, default=300, help="Output PDF DPI")
    parser.add_argument("--frame_sample_rate", type=int, default=2, help="Sample every N frames from videos")
    parser.add_argument("--change_threshold", type=float, default=8.0, help="Pixel change threshold to save frame")
    args = parser.parse_args()

    FRAMES_DIR = "frames"
    CROPPED_DIR = "cropped"
    SCREENSHOT_DIR = "screenshots"
    FINAL_PDF = "sheet_music_300dpi_centered.pdf"

    VIDEO_EXTS = ["mp4", "mov", "avi"]
    IMAGE_EXTS = ["png", "jpg", "jpeg", "tiff", "bmp"]

    # Handle YouTube URL: download max resolution, get video title
    if args.source.startswith("http://") or args.source.startswith("https://"):
        out_template = "%(title)s.%(ext)s"
        subprocess.run([
            "yt-dlp",
            "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio",
            "-o", out_template,
            args.source
        ], check=True)

        # Detect downloaded video file
        downloaded_files = [f for f in os.listdir(".") if f.lower().endswith(tuple(VIDEO_EXTS))]
        if not downloaded_files:
            raise FileNotFoundError("Failed to download video.")
        video_file = downloaded_files[0]

        # Generate PDF filename from video title
        base_name, _ = os.path.splitext(video_file)
        pdf_name = re.sub(r"[^\w\d-]+", "_", base_name) + ".pdf"

        FINAL_PDF = args.output if args.output else pdf_name
        input_files = [video_file]

    else:
        # Local file or folder
        input_files = ingest_source(args.source, VIDEO_EXTS)
        FINAL_PDF = args.output if args.output else default_pdf_name(args.source)

    process_sources(input_files, CROPPED_DIR, SCREENSHOT_DIR, FRAMES_DIR, VIDEO_EXTS, IMAGE_EXTS, args.frame_sample_rate, args.change_threshold)
    create_pdf(CROPPED_DIR, FINAL_PDF, args.tile_count, args.dpi, args.row_margin_mm, args.tile_margin_inch, args.page_margin_mm)
    # Step 4: cleanup all intermediates
    for folder in [FRAMES_DIR, CROPPED_DIR, SCREENSHOT_DIR]:
        if os.path.exists(folder):
            shutil.rmtree(folder)
    
    for fpath in input_files:
        ext = fpath.split(".")[-1].lower()
        if ext in VIDEO_EXTS and (args.source.startswith("http://") or args.source.startswith("https://")):
            if os.path.exists(fpath):
                os.remove(fpath)
                print(f"Deleted temporary video file: {fpath}")
    