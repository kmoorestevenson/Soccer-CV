"""
The annotated video is written without sound; this copies the original audio track back in.
"""
import os
import subprocess


def add_audio_back(video_path, source):
    tmp = video_path + ".with_audio.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", video_path, "-i", source, "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", "aac", "-shortest", tmp]
    try:
        done = subprocess.run(cmd, capture_output=True)
    except FileNotFoundError:
        print("Could not add the audio: ffmpeg was not found.")
        return
    if done.returncode == 0:
        os.replace(tmp, video_path)
        print(f"Original audio added to {video_path}")
    else:
        if os.path.exists(tmp):
            os.remove(tmp)
        print("Could not add the audio (does the source video have an audio track?)")
