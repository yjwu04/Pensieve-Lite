import os
import numpy as np

from dwell_gen import sample_dwell_times


DRAIN_BUFFER_SLEEP_TIME = 500.0  # millisec
MILLISECONDS_IN_SECOND = 1000.0
B_IN_MB = 1000000.0
BITS_IN_BYTE = 8.0
RANDOM_SEED = 42

# Short-video specific settings
VIDEO_CHUNCK_LEN = 1000.0  # millisec, 1s chunks
TOTAL_VIDEO_CHUNCK = 30
BITRATE_LEVELS = 6
BUFFER_THRESH = 120.0 * MILLISECONDS_IN_SECOND  # millisec, max buffer limit
DRAIN_BUFFER_SLEEP_TIME = 500.0  # millisec
PACKET_PAYLOAD_PORTION = 0.95
LINK_RTT = 80  # millisec
PACKET_SIZE = 1500  # bytes
NOISE_LOW = 0.9
NOISE_HIGH = 1.1
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_SIZE_FILE = os.path.join(BASE_DIR, '..', 'video_sizes_short', 'video_size_')

# Target bitrate ladder tuned for short-video traces (Mbps-ish but stored in Kbps)
ORIG_BITRATES = np.array([300, 750, 1200, 1850, 2850, 4300], dtype=np.float32)
NEW_BITRATES = np.array([120, 220, 360, 550, 850, 1200], dtype=np.float32)
# video_size files are pre-scaled to NEW_BITRATES, so no additional scaling here
BITRATE_SCALE = np.ones_like(NEW_BITRATES, dtype=np.float32)

NUM_CLIPS_PER_EP = 50
MIN_CLIP_DURATION = 8.0  # seconds
MAX_CLIP_DURATION = 26.0  # seconds
DWELL_EWMA_ALPHA = 0.7


class Environment:
    def __init__(self, all_cooked_time, all_cooked_bw, random_seed=RANDOM_SEED,
                 clip_durations=None, dwell_times=None):
        assert len(all_cooked_time) == len(all_cooked_bw)

        np.random.seed(random_seed)
        self._schedule_rng = np.random.default_rng(random_seed)

        self.all_cooked_time = all_cooked_time
        self.all_cooked_bw = all_cooked_bw

        self.trace_idx = np.random.randint(len(self.all_cooked_time))
        self.cooked_time = self.all_cooked_time[self.trace_idx]
        self.cooked_bw = self.all_cooked_bw[self.trace_idx]

        self.mahimahi_ptr = np.random.randint(1, len(self.cooked_bw))
        self.last_mahimahi_time = self.cooked_time[self.mahimahi_ptr - 1]

        self.video_size = {}
        for bitrate in range(BITRATE_LEVELS):
            self.video_size[bitrate] = []
            with open(VIDEO_SIZE_FILE + str(bitrate)) as f:
                scale = BITRATE_SCALE[bitrate]
                for line in f:
                    self.video_size[bitrate].append(int(int(line.split()[0]) * scale))

        self.external_schedule = clip_durations is not None or dwell_times is not None
        self.num_clips = len(clip_durations) if clip_durations is not None else NUM_CLIPS_PER_EP
        self.clip_durations = np.array(
            clip_durations if clip_durations is not None else
            self._schedule_rng.uniform(MIN_CLIP_DURATION, MAX_CLIP_DURATION, size=self.num_clips))
        self.dwell_times = np.array(
            dwell_times if dwell_times is not None else
            sample_dwell_times(self.num_clips, seed=random_seed))
        self.clip_idx = 0
        self.dwell_ema = float(np.mean(self.dwell_times))
        self.dwell_pred = self.dwell_ema

        # session level accounting
        self.session_download_bytes = 0.0
        self.session_waste_bytes = 0.0
        self.session_rebuf_s = 0.0
        self.session_played_s = 0.0
        # per-clip accounting
        self.downloaded_chunk_sizes = []
        self.clip_waste_bytes_acc = 0.0

        self._reset_clip_state(reset_trace=False)

    def _reset_clip_state(self, reset_trace=True):
        """Reset per-clip playback counters and optionally pick a new trace start."""
        if reset_trace:
            self.trace_idx = np.random.randint(len(self.all_cooked_time))
            self.cooked_time = self.all_cooked_time[self.trace_idx]
            self.cooked_bw = self.all_cooked_bw[self.trace_idx]
            self.mahimahi_ptr = np.random.randint(1, len(self.cooked_bw))
            self.last_mahimahi_time = self.cooked_time[self.mahimahi_ptr - 1]

        self.video_chunk_counter = 0
        self.buffer_size = 0
        self.clip_played_s = 0.0
        self.downloaded_chunk_sizes = []
        self.clip_waste_bytes_acc = 0.0

        if self.clip_idx >= len(self.clip_durations):
            self.clip_idx = 0
            if not self.external_schedule:
                # resample clip schedule when we exhaust the current list
                self.clip_durations = self._schedule_rng.uniform(
                    MIN_CLIP_DURATION, MAX_CLIP_DURATION, size=self.num_clips)
                self.dwell_times = sample_dwell_times(self.num_clips,
                                                      seed=int(self._schedule_rng.integers(1e9)))

        self.watch_limit = min(self.clip_durations[self.clip_idx],
                               self.dwell_times[self.clip_idx])
        self.dwell_pred = self.dwell_ema

    def get_video_chunk(self, quality):

        assert 0 <= quality < BITRATE_LEVELS

        video_chunk_size = self.video_size[quality][self.video_chunk_counter]

        delay = 0.0
        video_chunk_counter_sent = 0

        while True:
            throughput = self.cooked_bw[self.mahimahi_ptr] * B_IN_MB / BITS_IN_BYTE
            duration = self.cooked_time[self.mahimahi_ptr] - self.last_mahimahi_time

            packet_payload = throughput * duration * PACKET_PAYLOAD_PORTION

            if video_chunk_counter_sent + packet_payload > video_chunk_size:
                fractional_time = (video_chunk_size - video_chunk_counter_sent) / \
                                  throughput / PACKET_PAYLOAD_PORTION
                delay += fractional_time
                self.last_mahimahi_time += fractional_time
                break

            video_chunk_counter_sent += packet_payload
            delay += duration
            self.last_mahimahi_time = self.cooked_time[self.mahimahi_ptr]
            self.mahimahi_ptr += 1

            if self.mahimahi_ptr >= len(self.cooked_bw):
                self.mahimahi_ptr = 1
                self.last_mahimahi_time = 0

        delay *= MILLISECONDS_IN_SECOND
        delay += LINK_RTT

        delay *= np.random.uniform(NOISE_LOW, NOISE_HIGH)

        rebuf = np.maximum(delay - self.buffer_size, 0.0)

        self.buffer_size = np.maximum(self.buffer_size - delay, 0.0)
        self.buffer_size += VIDEO_CHUNCK_LEN

        sleep_time = 0
        if self.buffer_size > BUFFER_THRESH:
            drain_buffer_time = self.buffer_size - BUFFER_THRESH
            sleep_time = np.ceil(drain_buffer_time / DRAIN_BUFFER_SLEEP_TIME) * \
                         DRAIN_BUFFER_SLEEP_TIME
            self.buffer_size -= sleep_time

            while True:
                duration = self.cooked_time[self.mahimahi_ptr] - self.last_mahimahi_time
                if duration > sleep_time / MILLISECONDS_IN_SECOND:
                    self.last_mahimahi_time += sleep_time / MILLISECONDS_IN_SECOND
                    break
                sleep_time -= duration * MILLISECONDS_IN_SECOND
                self.last_mahimahi_time = self.cooked_time[self.mahimahi_ptr]
                self.mahimahi_ptr += 1

                if self.mahimahi_ptr >= len(self.cooked_bw):
                    self.mahimahi_ptr = 1
                    self.last_mahimahi_time = 0

        return_buffer_size = self.buffer_size

        chunk_play_time = VIDEO_CHUNCK_LEN / MILLISECONDS_IN_SECOND
        remaining_watch = max(self.watch_limit - self.clip_played_s, 0.0)
        watched_time = min(chunk_play_time, remaining_watch)
        watched_fraction = watched_time / chunk_play_time
        waste_bytes = video_chunk_size * (1 - watched_fraction)

        self.session_download_bytes += video_chunk_size
        self.session_waste_bytes += waste_bytes
        self.clip_waste_bytes_acc += waste_bytes
        self.downloaded_chunk_sizes.append(video_chunk_size)
        self.session_rebuf_s += rebuf / MILLISECONDS_IN_SECOND
        self.session_played_s += watched_time
        self.clip_played_s += watched_time

        self.video_chunk_counter += 1
        video_chunk_remain = TOTAL_VIDEO_CHUNCK - self.video_chunk_counter

        end_of_video = False
        if self.video_chunk_counter >= TOTAL_VIDEO_CHUNCK or \
                self.clip_played_s >= self.watch_limit:
            end_of_video = True
            observed_dwell = self.clip_played_s
            self.dwell_ema = DWELL_EWMA_ALPHA * observed_dwell + \
                             (1 - DWELL_EWMA_ALPHA) * self.dwell_ema
            # Any downloaded-but-unwatched data is waste
            downloaded_time = len(self.downloaded_chunk_sizes) * (VIDEO_CHUNCK_LEN / MILLISECONDS_IN_SECOND)
            watched_time = min(self.clip_played_s, downloaded_time)
            if downloaded_time > 0:
                total_download_bytes = float(np.sum(self.downloaded_chunk_sizes))
                # remaining buffered seconds is tracked in buffer_size (ms)
                unplayed_seconds = max(self.buffer_size, 0.0) / MILLISECONDS_IN_SECOND
                remaining_waste_bytes = min(1.0, unplayed_seconds / downloaded_time) * total_download_bytes
                # subtract waste already counted from partially watched chunks
                remaining_waste_bytes = max(0.0, remaining_waste_bytes - self.clip_waste_bytes_acc)
                self.session_waste_bytes += remaining_waste_bytes

            self.clip_idx += 1
            self._reset_clip_state(reset_trace=True)

        next_video_chunk_sizes = []
        for i in range(BITRATE_LEVELS):
            next_video_chunk_sizes.append(self.video_size[i][self.video_chunk_counter])

        return delay, \
            sleep_time, \
            return_buffer_size / MILLISECONDS_IN_SECOND, \
            rebuf / MILLISECONDS_IN_SECOND, \
            video_chunk_size, \
            next_video_chunk_sizes, \
            end_of_video, \
            video_chunk_remain, \
            waste_bytes
