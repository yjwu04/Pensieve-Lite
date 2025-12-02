import os


TOTAL_VIDEO_CHUNCK = 30
BITRATE_LEVELS = 6
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_PATH = os.path.join(BASE_DIR, '..', '..', 'video_server')
VIDEO_FOLDER = 'video'
OUTPUT_DIR = os.path.join(BASE_DIR, '..', 'video_sizes_short')

# assume videos are in ../video_server/video[1, 2, 3, 4, 5, 6]
# the quality at video6 is the lowest and video1 is the highest

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Target ladder for short-video experiments (Kbps)
SCALE_BITRATES = [120, 220, 360, 550, 850, 1200]
ORIG_BITRATES = [300, 750, 1200, 1850, 2850, 4300]
scales = [s / o for s, o in zip(SCALE_BITRATES, ORIG_BITRATES)]

for bitrate in range(BITRATE_LEVELS):
    scale = scales[bitrate]
    with open(os.path.join(OUTPUT_DIR, 'video_size_' + str(bitrate)), 'w') as f:
        for chunk_num in range(1, TOTAL_VIDEO_CHUNCK + 1):
            video_chunk_path = os.path.join(
                VIDEO_PATH,
                VIDEO_FOLDER + str(BITRATE_LEVELS - bitrate),
                str(chunk_num) + '.m4s'
            )
            chunk_size = int(os.path.getsize(video_chunk_path) * scale)
            f.write(str(chunk_size) + '\n')
