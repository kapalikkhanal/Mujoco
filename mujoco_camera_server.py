#!/usr/bin/env python3
"""
mujoco_camera_server.py
Publishes MuJoCo camera frames as JPEG over ZMQ.
Run this alongside:  python gear_sonic/scripts/run_sim_loop.py
"""
import mujoco
import zmq
import numpy as np
from PIL import Image
import io
import time
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to G1 MJCF/XML (e.g. g1_23dof.xml)")
    ap.add_argument("--camera", default="head_camera", help="Camera name in MJCF")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--port", type=int, default=5556, help="ZMQ port to publish on")
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    # Load MuJoCo model
    model = mujoco.MjModel.from_xml_path(args.model)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, args.height, args.width)

    for i in range(model.ncam):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i)
        print(f"Found camera: {name}")

    # Setup ZMQ PUB socket (broadcasts to any subscriber)
    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    socket.bind(f"tcp://*:{args.port}")
    print(f"[Camera Server] Broadcasting {args.width}x{args.height} @ {args.fps}Hz on port {args.port}")

    # Warmup sim so robot is settled (press 9 in viewer if running separately)
    for _ in range(100):
        mujoco.mj_step(model, data)

    period = 1.0 / args.fps
    next_time = time.time()

    while True:
        # Step physics
        mujoco.mj_step(model, data)

        # Render
        renderer.update_scene(data, camera=args.camera)
        frame = renderer.render()  # RGB numpy array (H, W, 3)

        # Encode to JPEG
        img = Image.fromarray(frame)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        jpeg_bytes = buf.getvalue()

        # Publish: prepend a simple topic frame so SUB can filter if needed
        socket.send_multipart([b"camera", jpeg_bytes])

        # Throttle to FPS
        next_time += period
        sleep_time = next_time - time.time()
        if sleep_time > 0:
            time.sleep(sleep_time)

if __name__ == "__main__":
    main()