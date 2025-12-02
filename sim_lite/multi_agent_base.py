import datetime
import os, time
import logging
import numpy as np
import multiprocessing as mp
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"]="0,1"
import tensorflow as tf
import env_lite as env
import a3c_base as a3c
import load_trace


def _get_env_list(name, default):
    val = os.environ.get(name)
    if not val:
        return default
    try:
        return [int(x) for x in val.split(',') if x]
    except Exception:
        return default


def _get_env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except Exception:
        return default


S_INFO = 6  # original state
S_LEN = 8
A_DIM = 6
ACTOR_LR_RATE = 0.0001
CRITIC_LR_RATE = 0.001
NUM_AGENTS = 8
TRAIN_SEQ_LEN = 80
MODEL_SAVE_INTERVAL = 50
MAX_EPOCH = int(os.environ.get("PENSIEVE_MAX_EPOCH", 10000))
RUN_TEST = False  # disable blocking testing during training
VIDEO_BIT_RATE = _get_env_list("PENSIEVE_BITRATES", [120, 220, 360, 550, 850, 1200])  # Kbps
A_DIM = len(VIDEO_BIT_RATE)
HD_REWARD = [1, 2, 3, 12, 15, 20]
BUFFER_NORM_FACTOR = 10.0
CHUNK_TIL_VIDEO_END_CAP = 30.0
M_IN_K = 1000.0
QUALITY_SCALE = _get_env_float("PENSIEVE_QUALITY_SCALE", 10.0)  # boost bitrate weight
REBUF_PENALTY = _get_env_float("PENSIEVE_REBUF", 2.5)
SMOOTH_PENALTY = _get_env_float("PENSIEVE_SMOOTH", 0.8)
WASTE_PENALTY = _get_env_float("PENSIEVE_WASTE", 0.1)
DEFAULT_QUALITY = 1
RANDOM_SEED = 42
RAND_RANGE = 1000
SUMMARY_DIR = os.environ.get("PENSIEVE_SUMMARY_DIR", './results_base')
LOG_FILE = os.path.join(SUMMARY_DIR, 'log')
TEST_LOG_FOLDER = './test_results_base/'
TRAIN_TRACES = './cooked_traces/'
NN_MODEL = None


def central_agent(net_params_queues, exp_queues):

    assert len(net_params_queues) == NUM_AGENTS
    assert len(exp_queues) == NUM_AGENTS

    logging.basicConfig(filename=LOG_FILE + '_central',
                        filemode='w',
                        level=logging.INFO)

    with tf.compat.v1.Session() as sess, open(LOG_FILE + '_test', 'w') as test_log_file:

        actor = a3c.ActorNetwork(sess,
                                 state_dim=[S_INFO, S_LEN], action_dim=A_DIM,
                                 learning_rate=ACTOR_LR_RATE)
        critic = a3c.CriticNetwork(sess,
                                   state_dim=[S_INFO, S_LEN],
                                   learning_rate=CRITIC_LR_RATE)

        sess.run(tf.compat.v1.global_variables_initializer())
        curr_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        TRAIN_SUMMARY_DIR = os.path.join(SUMMARY_DIR, curr_time, 'train')
        TEST_SUMMARY_DIR = os.path.join(SUMMARY_DIR, curr_time, 'test')
        writer = tf.compat.v1.summary.FileWriter(TRAIN_SUMMARY_DIR, sess.graph)
        test_writer = tf.compat.v1.summary.FileWriter(TEST_SUMMARY_DIR, sess.graph)
        saver = tf.compat.v1.train.Saver()

        nn_model = NN_MODEL
        if nn_model is not None:
            saver.restore(sess, nn_model)
            print("Model restored.")

        epoch = 0
        test_avg_reward, test_avg_entropy, test_avg_td_loss = 0, 0.5, 0

        while True:
            actor_net_params = actor.get_network_params()
            critic_net_params = critic.get_network_params()
            for i in range(NUM_AGENTS):
                net_params_queues[i].put([actor_net_params, critic_net_params])

            total_batch_len = 0.0
            total_reward = 0.0
            total_td_loss = 0.0
            total_entropy = 0.0
            total_agents = 0.0

            actor_gradient_batch = []
            critic_gradient_batch = []

            for i in range(NUM_AGENTS):
                s_batch, a_batch, r_batch, terminal, info = exp_queues[i].get()

                actor_gradient, critic_gradient, td_batch = \
                    a3c.compute_gradients(
                        s_batch=np.stack(s_batch, axis=0),
                        a_batch=np.vstack(a_batch),
                        r_batch=np.vstack(r_batch),
                        terminal=terminal, actor=actor, critic=critic)

                actor_gradient_batch.append(actor_gradient)
                critic_gradient_batch.append(critic_gradient)

                total_reward += np.sum(r_batch)
                total_td_loss += np.sum(td_batch)
                total_batch_len += len(r_batch)
                total_agents += 1.0
                total_entropy += np.sum(info['entropy'])

            for i in range(len(actor_gradient_batch)):
                actor.apply_gradients(actor_gradient_batch[i])
                critic.apply_gradients(critic_gradient_batch[i])

            epoch += 1
            avg_reward = total_reward  / total_agents
            avg_td_loss = total_td_loss / total_batch_len
            avg_entropy = total_entropy / total_batch_len

            logging.info('Epoch: ' + str(epoch) +
                         ' TD_loss: ' + str(avg_td_loss) +
                         ' Avg_reward: ' + str(avg_reward) +
                         ' Avg_entropy: ' + str(avg_entropy))

            if epoch % MODEL_SAVE_INTERVAL == 0:
                save_path = saver.save(sess, SUMMARY_DIR + "/nn_model_ep_" + str(epoch) + ".ckpt")
                logging.info("Model saved in file: " + save_path)
                if RUN_TEST:
                    print("[DEBUG] Starting testing at epoch", epoch, "model", save_path, flush=True)
                    # test_avg_reward, test_avg_entropy = testing(epoch, save_path, test_log_file)
                    print("[DEBUG] Finished testing at epoch", epoch, flush=True)

            if epoch >= MAX_EPOCH:
                for i in range(NUM_AGENTS):
                    net_params_queues[i].put(None)
                break


def agent(agent_id, all_cooked_time, all_cooked_bw, net_params_queue, exp_queue):

    net_env = env.Environment(all_cooked_time=all_cooked_time,
                              all_cooked_bw=all_cooked_bw,
                              random_seed=agent_id)

    with tf.compat.v1.Session() as sess, open(LOG_FILE + '_agent_' + str(agent_id), 'w') as log_file:
        actor = a3c.ActorNetwork(sess,
                                 state_dim=[S_INFO, S_LEN], action_dim=A_DIM,
                                 learning_rate=ACTOR_LR_RATE)
        critic = a3c.CriticNetwork(sess,
                                   state_dim=[S_INFO, S_LEN],
                                   learning_rate=CRITIC_LR_RATE)

        init_params = net_params_queue.get()
        if init_params is None:
            return
        actor_net_params, critic_net_params = init_params
        actor.set_network_params(actor_net_params)
        critic.set_network_params(critic_net_params)

        last_bit_rate = DEFAULT_QUALITY
        bit_rate = DEFAULT_QUALITY

        action_vec = np.zeros(A_DIM)
        action_vec[bit_rate] = 1

        s_batch = [np.zeros((S_INFO, S_LEN))]
        a_batch = [action_vec]
        r_batch = []
        entropy_record = []

        time_stamp = 0
        while True:
            delay, sleep_time, buffer_size, rebuf, \
            video_chunk_size, next_video_chunk_sizes, \
            end_of_video, video_chunk_remain, waste_bytes = \
                net_env.get_video_chunk(bit_rate)

            time_stamp += delay
            time_stamp += sleep_time

            waste_mb = waste_bytes / 1e6
            reward = QUALITY_SCALE * VIDEO_BIT_RATE[bit_rate] / M_IN_K \
                    - REBUF_PENALTY * rebuf \
                    - SMOOTH_PENALTY * np.abs(VIDEO_BIT_RATE[bit_rate] -
                                              VIDEO_BIT_RATE[last_bit_rate]) / M_IN_K \
                    - WASTE_PENALTY * waste_mb

            r_batch.append(reward)
            last_bit_rate = bit_rate

            state = np.array(s_batch[-1], copy=True)
            state = np.roll(state, -1, axis=1)
            state[0, -1] = VIDEO_BIT_RATE[bit_rate] / float(np.max(VIDEO_BIT_RATE))
            state[1, -1] = buffer_size / BUFFER_NORM_FACTOR
            state[2, -1] = float(video_chunk_size) / max(float(delay), 1.0) / M_IN_K
            state[3, -1] = float(delay) / M_IN_K / BUFFER_NORM_FACTOR
            state[4, :A_DIM] = np.array(next_video_chunk_sizes) / M_IN_K / M_IN_K
            state[5, -1] = np.minimum(video_chunk_remain, CHUNK_TIL_VIDEO_END_CAP) / float(CHUNK_TIL_VIDEO_END_CAP)

            action_prob = actor.predict(np.reshape(state, (1, S_INFO, S_LEN)))
            action_cumsum = np.cumsum(action_prob)
            bit_rate = (action_cumsum > np.random.randint(1, RAND_RANGE) / float(RAND_RANGE)).argmax()

            entropy_record.append(a3c.compute_entropy(action_prob[0]))

            log_file.write(str(time_stamp) + '\\t' +
                           str(VIDEO_BIT_RATE[bit_rate]) + '\\t' +
                           str(buffer_size) + '\\t' +
                           str(rebuf) + '\\t' +
                           str(video_chunk_size) + '\\t' +
                           str(delay) + '\\t' +
                           str(waste_bytes) + '\\t' +
                           str(reward) + '\\n')
            log_file.flush()

            if len(r_batch) >= TRAIN_SEQ_LEN or end_of_video:
                exp_queue.put([s_batch[1:], a_batch[1:], r_batch[1:], end_of_video,
                               {'entropy': entropy_record}])

                res = net_params_queue.get()
                if res is None:
                    break
                actor_net_params, critic_net_params = res
                actor.set_network_params(actor_net_params)
                critic.set_network_params(critic_net_params)

                del s_batch[:]
                del a_batch[:]
                del r_batch[:]
                del entropy_record[:]

            if end_of_video:
                last_bit_rate = DEFAULT_QUALITY
                bit_rate = DEFAULT_QUALITY
                action_vec = np.zeros(A_DIM)
                action_vec[bit_rate] = 1
                s_batch.append(np.zeros((S_INFO, S_LEN)))
                a_batch.append(action_vec)
            else:
                s_batch.append(state)
                action_vec = np.zeros(A_DIM)
                action_vec[bit_rate] = 1
                a_batch.append(action_vec)


def main():
    np.random.seed(RANDOM_SEED)
    assert len(VIDEO_BIT_RATE) == A_DIM

    all_cooked_time, all_cooked_bw, _ = load_trace.load_trace()

    os.makedirs(SUMMARY_DIR, exist_ok=True)

    net_params_queues = []
    exp_queues = []
    for i in range(NUM_AGENTS):
        net_params_queues.append(mp.Queue(1))
        exp_queues.append(mp.Queue(1))

    coordinator = mp.Process(target=central_agent, args=(net_params_queues, exp_queues))
    coordinator.start()

    workers = []
    for i in range(NUM_AGENTS):
        p = mp.Process(target=agent, args=(i, all_cooked_time, all_cooked_bw,
                                           net_params_queues[i], exp_queues[i]))
        p.start()
        workers.append(p)

    for p in workers:
        p.join()
    coordinator.join()


if __name__ == '__main__':
    main()
