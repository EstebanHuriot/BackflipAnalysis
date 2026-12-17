import cv2
import matplotlib.pyplot as plt


cap = cv2.VideoCapture(r"assets\backflip.mov")
n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

def show_frame(frame):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ret, img = cap.read()

    if ret:
        plt.figure(figsize=(10, 6))
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title(f"Frame {frame}")
        plt.axis("off")
        plt.show()
