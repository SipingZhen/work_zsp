from contextlib import contextmanager
import multiprocessing as mp
import signal

import numpy as np

from depth_policy import DepthPolicy
from lower_body_policy import LowerBodyPolicy


def add_inference_argument(parser):
    parser.add_argument("--inference-frames", type=int, choices=range(1, 6), default=1,
                        help="1: synchronous; 2–5: worker process, wait that many 2 ms ticks")


def run_policy(connection, policy_type, args):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with connection:
        policy = policy_type(*args)
        auxiliary = (np.ones(policy.config["inputs"]["depth_m"][-2:], dtype=np.float32)
                     if policy_type is DepthPolicy else None)
        policy.step(policy.stand_pos, np.zeros_like(policy.stand_pos), [0, 0, 0, 1],
                    np.zeros(3), np.zeros(3), auxiliary)
        connection.send((policy.config, policy.stand_pos, policy.kp, policy.kd, policy.command_gain))
        while True:
            try:
                reset, inputs = connection.recv()
            except EOFError:
                return
            if reset:
                policy.reset()
            try:
                target = policy.step(*inputs)
                result = target, policy.attention
            except ValueError as error:
                result = str(error)
            try:
                connection.send(result)
            except BrokenPipeError:
                return


class ProcessPolicy:
    def __init__(self, connection, inference_frames):
        self.connection = connection
        self.inference_frames = inference_frames
        if not connection.poll(30):
            raise RuntimeError("Timed out starting the policy worker")
        try:
            self.config, self.stand_pos, self.kp, self.kd, self.command_gain = connection.recv()
        except EOFError as error:
            raise RuntimeError("Policy worker failed to start") from error
        self.pending = False
        self.reset()

    def reset(self):
        self.attention = None
        self.reset_next = True

    def submit(self, *inputs):
        if self.pending:
            if self.reset_next:
                return False  # A switched-out request is still finishing.
            raise ValueError("Policy inference did not finish within one policy period")
        try:
            # One small request can be in flight at a time. send() serializes the sensor snapshot.
            self.connection.send((self.reset_next, inputs))
        except OSError as error:
            raise ValueError("Policy worker disconnected") from error
        self.reset_next = False
        self.pending = True
        return True

    def poll(self):
        if not self.pending:
            return None
        try:
            if not self.connection.poll():
                return None
            result = self.connection.recv()
        except (EOFError, OSError) as error:
            raise ValueError("Policy worker disconnected") from error
        self.pending = False
        if self.reset_next:
            return None  # A result from before the most recent mode reset.
        if isinstance(result, str):
            raise ValueError(result)
        target, self.attention = result
        return target


def open_depth_policy(path, inference_frames, observation_library):
    return open_policy(DepthPolicy, (path, observation_library), inference_frames)


def open_lower_body_policy(path, config, inference_frames, observation_library):
    return open_policy(LowerBodyPolicy, (path, config, observation_library), inference_frames)


@contextmanager
def open_policy(policy_type, args, inference_frames):
    if inference_frames == 1:
        yield policy_type(*args)
        return

    context = mp.get_context("spawn")
    connection, worker_connection = context.Pipe()
    with connection, worker_connection:
        worker = context.Process(target=run_policy, args=(worker_connection, policy_type, args), daemon=True)
        worker.start()
        worker_connection.close()
        try:
            yield ProcessPolicy(connection, inference_frames)
        finally:
            connection.close()
            worker.join(timeout=1)
            if worker.is_alive():
                worker.terminate()
                worker.join()
            worker.close()
