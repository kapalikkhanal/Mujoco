#!/usr/bin/env python3
import zmq
import cv2
import numpy as np

def main():
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.connect("tcp://localhost:5556")   # adjust IP if server runs elsewhere
    socket.setsockopt_string(zmq.SUBSCRIBE, "camera")  # subscribe to topic "camera"

    print("Connected to camera server. Press ESC to exit.")

    while True:
        # Receive multipart message: [topic, jpeg_bytes]
        topic, jpeg_bytes = socket.recv_multipart()
        # Convert bytes to numpy array and decode
        np_arr = np.frombuffer(jpeg_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        if frame is not None:
            cv2.imshow("MuJoCo Camera View", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC key
                break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()