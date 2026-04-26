# 2XKO Video Analyzer

A Python application that analyzes 2XKO (Project L) gameplay videos to track and count UI elements such as "COUNTER", "ASSIST", "TAG", "SUPER", and more. After processing, the app generates comprehensive statistics and visualizations.

## Features

- **UI Element Detection**: Automatically detects and counts UI elements in 2XKO videos
- **Video Processing**: Processes video files frame by frame using OpenCV
- **Two detection modes**: **OCR (EasyOCR)** by default, or **Roboflow** for better accuracy with a custom-trained model
- **Statistics Generation**: Creates detailed statistics including:
  - Total event counts
  - Events per minute
  - Timeline visualizations
  - Event frequency charts
- **Multiple Export Formats**: Exports data as JSON and CSV
- **Visualizations**: Generates charts and graphs for easy analysis

## Tracked UI Elements

The app tracks the following UI elements:

- COUNTER
- COUNTER HIT
- PUNISH
- ASSIST
- TAG
- TAG CANCEL
- SUPER
- FUSION SUPER
- AWAKENING
- PERFECT
- K.O.
- DOUBLE K.O.
- TIME OUT

## Installation

1. **Clone or download this repository**

2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Note**: EasyOCR will download its model files on first run (this may take a few minutes and requires internet connection).

### GPU support (faster processing)

The app uses the GPU for OCR when available. To enable it:

1. Install **PyTorch with CUDA**:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   ```
2. Run as usual; the app will automatically use the GPU if CUDA is available.
3. To force CPU, use the `--cpu` flag.

## Usage

### Basic Usage

```bash
python main.py path/to/your/video.mp4
```

### YouTube URL

```bash
python main.py "https://www.youtube.com/watch?v=VIDEO_ID"
```

### Command Line Arguments

- `video_path` (required): Local video file path **or** a YouTube URL
- `--output-dir`: Directory to save output files (default: `output`)
- `--frame-skip`: Process every Nth frame (default: 15)
- `--confidence`: OCR confidence threshold 0-1 (default: 0.5)
- `--no-visualizations`: Skip generating visualization charts
- `--cpu`: Force CPU only
- `--cooldown`: Seconds to ignore the same UI element after it appears (default: 2.0)
- `--full-frame`: Scan full frame instead of center hit zone
- `--roboflow MODEL_ID`: Use a Roboflow-trained model instead of OCR
- `--no-mongo`: Do not write to MongoDB
- `--require-match`: With a YouTube URL, require a `matches` document

## Output Files

After processing, the following files will be created in the output directory:

- `stats.json`: Complete statistics and detection data in JSON format
- `detections.csv`: Frame-by-frame detection data in CSV format
- `event_counts.png`: Bar chart showing count of each UI element
- `timeline.png`: Timeline visualization showing when events occurred
- `events_per_minute.png`: Frequency chart showing events per minute

## Example Output

```
============================================================
2XKO VIDEO ANALYSIS SUMMARY
============================================================

Video Duration: 5.23 minutes (313.50 seconds)
Total Events Detected: 47
Events per Minute: 8.98
Unique Event Types: 6

------------------------------------------------------------
EVENT COUNTS:
------------------------------------------------------------
  COUNTER            :   12
  ASSIST             :    8
  TAG                :    5
  SUPER              :    7
  FUSION SUPER       :   10
  AWAKENING          :    5
============================================================
```

## Requirements

- Python 3.8+
- OpenCV
- EasyOCR
- NumPy
- Pandas
- Matplotlib
- Pillow

## License

This project is provided as-is for educational and personal use.

## Contributing

Feel free to submit issues or pull requests to improve the detection accuracy or add new features!
# 2xko-analyzer
