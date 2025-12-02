import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys
import numpy as np
import tensorflow as tf

sys.path.append('../sim_lite')
import env_lite as env
import a3c_lite as a3c
import load_trace
from dwell_gen import sample_dwell_times


S_INFO = 8
S_LEN = 8
A_DIM = 6
ACTOR_LR_RATE = 0.0001
CRITIC_LR_RATE = 0.001
VIDEO_BIT_RATE = [120, 220, 360, 550, 850, 1200]  # Kbps
BUFFER_NORM_FACTOR = 10.0
CHUNK_TIL_VIDEO_END_CAP = 30.0
M_IN_K = 1000.0
REBUF_PENALTY = 2.5  # reduced rebuffer penalty
SMOOTH_PENALTY = 1.0
WASTE_PENALTY = 0.1
DEFAULT_QUALITY = 1  # default video quality without agent
RANDOM_SEED = 42
RAND_RANGE = 1000
SUMMARY_DIR = './results'
LOG_FILE = './results/log_sim_rl'
EVAL_CSV = './results/summary_lite.csv'
# NN_MODEL should point to a Pensieve-Lite checkpoint in sim_lite/results
NN_MODEL = "nn_model_ep_100.ckpt"


def make_schedule(seed):
    rng = np.random.default_rng(seed)
    clip_durations = rng.uniform(env.MIN_CLIP_DURATION, env.MAX_CLIP_DURATION,
                                 size=env.NUM_CLIPS_PER_EP)
    dwell_times = sample_dwell_times(env.NUM_CLIPS_PER_EP, seed=seed)
    return clip_durations, dwell_times


def main():

    np.random.seed(RANDOM_SEED)

    assert len(VIDEO_BIT_RATE) == A_DIM

    if not os.path.exists(SUMMARY_DIR):
        os.makedirs(SUMMARY_DIR)
    if not os.path.exists(EVAL_CSV):
        with open(EVAL_CSV, 'w') as f:
            f.write('scheme,trace,seed,qoe,rebuf_pct,waste_pct\n')

    all_cooked_time, all_cooked_bw, all_file_names = load_trace.load_trace()

    clip_durations, dwell_times = make_schedule(RANDOM_SEED)
    net_env = env.Environment(all_cooked_time=all_cooked_time,
                              all_cooked_bw=all_cooked_bw,
                              clip_durations=clip_durations,
                              dwell_times=dwell_times)

    current_trace = all_file_names[net_env.trace_idx]
    log_path = LOG_FILE + '_' + current_trace
    log_file = open(log_path, 'w')

    last_download = net_env.session_download_bytes
    last_waste = net_env.session_waste_bytes
    last_rebuf = net_env.session_rebuf_s
    last_played = net_env.session_played_s

    with tf.compat.v1.Session() as sess:

        actor = a3c.ActorNetwork(sess,
                                 state_dim=[S_INFO, S_LEN], action_dim=A_DIM,
                                 learning_rate=ACTOR_LR_RATE)

        critic = a3c.CriticNetwork(sess,
                                   state_dim=[S_INFO, S_LEN],
                                   learning_rate=CRITIC_LR_RATE)

        sess.run(tf.compat.v1.global_variables_initializer())
        saver = tf.compat.v1.train.Saver()  # save neural net parameters

        # restore neural net parameters
        nn_model = NN_MODEL
        if nn_model is not None:  # nn_model is the path to file
            saver.restore(sess, nn_model)
            print("Model restored.")

        time_stamp = 0

        last_bit_rate = DEFAULT_QUALITY
        bit_rate = DEFAULT_QUALITY

        action_vec = np.zeros(A_DIM)
        action_vec[bit_rate] = 1

        s_batch = [np.zeros((S_INFO, S_LEN))]
        a_batch = [action_vec]
        r_batch = []
        entropy_record = []

        video_count = 0

        while True:  # serve video forever
            # the action is from the last decision
            # this is to make the framework similar to the real
            delay, sleep_time, buffer_size, rebuf, \
            video_chunk_size, next_video_chunk_sizes, \
            end_of_video, video_chunk_remain, waste_bytes = \
                net_env.get_video_chunk(bit_rate)

            time_stamp += delay  # in ms
            time_stamp += sleep_time  # in ms

            # reward is video quality - rebuffer penalty - smoothness
            waste_mb = waste_bytes / 1e6
            reward = VIDEO_BIT_RATE[bit_rate] / M_IN_K \
                     - REBUF_PENALTY * rebuf \
                     - SMOOTH_PENALTY * np.abs(VIDEO_BIT_RATE[bit_rate] -
                                               VIDEO_BIT_RATE[last_bit_rate]) / M_IN_K \
                     - WASTE_PENALTY * waste_mb

            r_batch.append(reward)

            last_bit_rate = bit_rate

            # log time_stamp, bit_rate, buffer_size, reward
            log_file.write(str(time_stamp / M_IN_K) + '\t' +
                           str(VIDEO_BIT_RATE[bit_rate]) + '\t' +
                           str(buffer_size) + '\t' +
                           str(rebuf) + '\t' +
                           str(video_chunk_size) + '\t' +
                           str(delay) + '\t' +
                           str(waste_bytes) + '\t' +
                           str(reward) + '\n')
            log_file.flush()

            # retrieve previous state
            if len(s_batch) == 0:
                state = np.zeros((S_INFO, S_LEN))
            else:
                state = np.array(s_batch[-1], copy=True)

            # dequeue history record
            state = np.roll(state, -1, axis=1)

            # this should be S_INFO number of terms
            state[0, -1] = VIDEO_BIT_RATE[bit_rate] / float(np.max(VIDEO_BIT_RATE))  # last quality
            state[1, -1] = buffer_size / BUFFER_NORM_FACTOR  # 10 sec
            state[2, -1] = float(video_chunk_size) / float(delay) / M_IN_K  # kilo byte / ms
            state[3, -1] = float(delay) / M_IN_K / BUFFER_NORM_FACTOR  # 10 sec
            state[4, :A_DIM] = np.array(next_video_chunk_sizes) / M_IN_K / M_IN_K  # mega byte
            clip_duration = net_env.clip_durations[net_env.clip_idx]
            state[5, -1] = np.minimum(video_chunk_remain, CHUNK_TIL_VIDEO_END_CAP) / float(CHUNK_TIL_VIDEO_END_CAP)
            state[6, -1] = net_env.clip_played_s / clip_duration
            dwell_ratio = min(net_env.dwell_pred, clip_duration) / clip_duration
            state[7, -1] = dwell_ratio

            action_prob = actor.predict(np.reshape(state, (1, S_INFO, S_LEN)))
            action_cumsum = np.cumsum(action_prob)
            bit_rate = (action_cumsum > np.random.randint(1, RAND_RANGE) / float(RAND_RANGE)).argmax()
            # Note: we need to discretize the probability into 1/RAND_RANGE steps,
            # because there is an intrinsic discrepancy in passing single state and batch states

            s_batch.append(state)

            entropy_record.append(a3c.compute_entropy(action_prob[0]))

            if end_of_video:
                log_file.write('\n')
                log_file.close()

                # per-clip accounting
                download = net_env.session_download_bytes - last_download
                waste = net_env.session_waste_bytes - last_waste
                rebuf_s = net_env.session_rebuf_s - last_rebuf
                played_s = net_env.session_played_s - last_played
                qoe_clip = np.sum(r_batch)
                rebuf_pct = 100.0 * rebuf_s / max(played_s + rebuf_s, 1e-6)
                waste_pct = 100.0 * waste / max(download, 1.0)

                with open(EVAL_CSV, 'a') as f:
                    f.write('Pensieve-Lite' + ',' +
                            current_trace + ',' +
                            str(RANDOM_SEED) + ',' +
                            str(qoe_clip) + ',' +
                            str(rebuf_pct) + ',' +
                            str(waste_pct) + '\n')

                last_download = net_env.session_download_bytes
                last_waste = net_env.session_waste_bytes
                last_rebuf = net_env.session_rebuf_s
                last_played = net_env.session_played_s

                last_bit_rate = DEFAULT_QUALITY
                bit_rate = DEFAULT_QUALITY  # use the default action here

                del s_batch[:]
                del a_batch[:]
                del r_batch[:]

                action_vec = np.zeros(A_DIM)
                action_vec[bit_rate] = 1

                s_batch.append(np.zeros((S_INFO, S_LEN)))
                a_batch.append(action_vec)
                entropy_record = []

                print("video count", video_count)
                video_count += 1

                if video_count >= len(all_file_names):
                    break

                current_trace = all_file_names[net_env.trace_idx]
                log_path = LOG_FILE + '_' + current_trace
                log_file = open(log_path, 'w')


if __name__ == '__main__':
    main()
