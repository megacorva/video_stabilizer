# Target Video Stabilizer

A Python desktop app that follows a subject in a video while reducing background shake and rotation. Draw a box around the subject in the first frame, adjust the stabilization settings, and export a cropped MP4.

## Quick start

On Windows, double-click `launch_stabilizer.cmd`. The launcher creates or reuses a Python environment and installs missing dependencies. Python 3.10 or later must be available as `python`.

To run from a terminal instead, open the project folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe stabilizer.py
```

The dependencies provide Qt for the interface, OpenCV for tracking, and FFmpeg for MP4 export. On Windows, you can also open `stabilizer.code-workspace` in VS Code and press **Ctrl+Shift+B** to run the launcher.

## Stabilize a video

1. Click **Open Video** and draw a tight box around the subject in the left preview. The yellow box marks the target. The blue box shows the area that will be cropped from the first frame.
2. Optionally click **Select Reference Images** and choose photos of the same subject. The first-frame target is already a template, so you can export without adding photos.
3. Set the output width and height, **Crop Size %**, **Match Interval (frames)**, and **Background Stabilization %**.
4. Click **Export MP4**, choose a destination, and wait for the export to finish. **Play Export** opens the result in your video player. If the source has audio, the first audio track is included as AAC.

## Settings

| Setting | What it controls |
| --- | --- |
| Width and Height | Output dimensions in pixels. Use even numbers. |
| Crop Size % | Size of the crop relative to the largest rectangle with the chosen output aspect ratio that fits in the source. Lower values zoom in. |
| Match Interval (frames) | How often the app matches the subject template. It linearly interpolates between successful matches and holds the last valid position at the end. |
| Background Stabilization % | How much the crop follows the background trajectory and compensates for rotation. The default is 30%. Set it to 0% to follow only the subject, or 100% to use the background trajectory. |

The app estimates background motion between consecutive source frames using features in the blue crop area, outside the target region. It blends that background trajectory with the subject trajectory using the selected weight. Stronger background stabilization can let a moving subject wander from the center or leave the crop. Rotation near the source edge may result in repeated edge pixels. Similar subjects crossing or occluding each other can still cause tracking errors.

## Edit reference images

In **Selected Templates**, hold **Ctrl** to select individual images or **Shift** to select a range. Right-click to open or remove the selected references. Use **Choose External Editor…** to select a program such as Paint.NET or GIMP.

The editor opens temporary PNG copies. Save changes to those same copies to update the thumbnails and matching templates. The original files are preserved, and edited copies are used for the current session. To change the first-frame template, redraw the target box.

## Video compatibility

Exports use a constant frame rate based on the reported source frame rate. If variable-frame-rate footage falls out of sync with its audio, convert it to a constant frame rate before importing it.
