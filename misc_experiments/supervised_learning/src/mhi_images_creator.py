"""createMotion History Images (MHIs)"""

import os
import cv2
import numpy as np
import random
import pandas as pd

# import deeplake
# ds = deeplake.load("hub://activeloop/kth-actions")


def normalize(image):
    temp_image = np.copy(image)
    temp_image = temp_image.astype(np.float64)
    min = np.min(temp_image)
    max_range = np.max(temp_image) - min
    if max_range != 0:
        scale_range = 255 / max_range
    else:
        scale_range = 0
    temp_image = (temp_image - min) * scale_range
    return temp_image


def read_video(video_file, show=False):
    frames = []
    cap = cv2.VideoCapture(video_file)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

        if show:
            cv2.imshow("classifier_input", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if show:
        cv2.destroyAllWindows()
    return frames


def create_mhi_image(frames, theta=0.15, tau=1, debug=False):
    """Create motion history images based on video file
    Args:
        filename
    Returns:
        an array of motion history images
    """
    step = 1
    mhis = []
    mhi = np.zeros(frames[0].shape[:2], dtype=np.float32)
    for i in range(0, len(frames) - step, step):
        img_a = frames[i]
        img_b = frames[i + step]
        img_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
        img_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
        img_a = img_a / 255.0
        img_b = img_b / 255.0

        bt = cv2.absdiff(img_a, img_b)

        # theta = 10 * np.mean(frame_diff)
        bt[bt >= theta] = 1
        bt[bt < theta] = 0

        mhi = np.maximum(mhi - 1. / tau, 0)
        mhi[bt == 1] = 1

        mhis.append(mhi)
        if debug:
            cv2.imshow("classifier_input", mhi)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    return mhis


def create_hu_moments(image):
    moments = cv2.moments(image)

    nu20 = moments["nu20"]
    nu02 = moments["nu02"]
    nu11 = moments["nu11"]
    nu30 = moments["nu30"]
    nu21 = moments["nu21"]
    nu12 = moments["nu12"]
    nu03 = moments["nu03"]
    # nu22 = moments["nu22"]

    hu1 = nu20 + nu02
    hu2 = (nu20 - nu02) ** 2 + 4 * nu11**2
    hu3 = (nu30 - 3 * nu12) ** 2 + (3 * nu21 - nu03) ** 2
    hu4 = (nu30 + nu12) ** 2 + (nu21 + nu03) ** 2
    hu5 = (nu30 - 3 * nu12) * (nu30 + nu12) * (
        (nu30 + nu12) ** 2 - 3 * (nu21 + nu03) ** 2
    ) + (3 * nu21 - nu03) * (nu21 + nu03) * (
        3 * (nu30 + nu12) ** 2 - (nu21 + nu03) ** 2
    )
    hu6 = (nu20 - nu02) * ((nu30 + nu12) ** 2 - (nu21 + nu03) ** 2) + 4 * nu11 * (
        nu30 + nu12
    ) * (nu21 + nu03)
    hu7 = (3 * nu21 - nu03) * (nu30 + nu12) * (
        (nu30 + nu12) ** 2 - 3 * (nu21 + nu03) ** 2
    ) - (nu30 - 3 * nu12) * (nu21 + nu03) * (
        3 * (nu30 + nu12) ** 2 - (nu21 + nu03) ** 2
    )

    hu_moments = {
        "hu1": hu1,
        "hu2": hu2,
        "hu3": hu3,
        "hu4": hu4,
        "hu5": hu5,
        "hu6": hu6,
        "hu7": hu7
    }
    return hu_moments


def process_video_file(filename, debug=False):
    """Process vido to create a combination of motion history images
    based on video file using several different parameters
    Args:
        filename
    Returns:
        an array of an array of motion history images
    """
    frames = read_video(filename)

    mh_frames_combo = []
    params = [
        (0.15, 8),
        (0.15, 16),
        (0.15, 32),
        (0.15, 64),
        (0.15, 128),
    ]
    for param in params:
        mh_frames = create_mhi_image(frames=frames, theta=param[0], tau=param[1], debug=debug)
        if debug:
            for i, frame in enumerate(mh_frames):
                if i % 10 == 0:
                    cv2.imwrite(f"output/mh_frames_{param[1]}_{i}.jpg", normalize(frame))
        mh_frames_combo.append(mh_frames)
    return [p[1] for p in params], frames, mh_frames_combo


def load_data(input_path):
    labels = []
    hu_motions_df = pd.DataFrame()

    class_names = [f for f in os.listdir(input_path) if not f.startswith(".")]

    for class_name in class_names:
        class_path = os.path.join(input_path, class_name)
        if os.path.isdir(class_path):
            video_paths = [os.path.join(class_path, f) for f in os.listdir(class_path)]
            video_paths = [v for v in video_paths if v.endswith((".avi"))]
            train_video_paths = random.sample(video_paths, 3)

            for path in train_video_paths:
                params, _, mh_frames_combo = process_video_file(path, debug=False)

                for i, mh_frame in enumerate(mh_frames_combo[0]):

                    hu_motion_combo_df = pd.DataFrame()
                    for param, mh_frames in zip(params, mh_frames_combo):
                        hu_motion = create_hu_moments(mh_frames[i])
                        hu_motion_renamed = {f"{param}_{key}": value for key, value in hu_motion.items()}
                        hu_motion_df_renamed = pd.DataFrame([hu_motion_renamed])
                        hu_motion_combo_df = pd.concat([hu_motion_combo_df, hu_motion_df_renamed], axis=1)

                    hu_motion_combo_df.loc[hu_motion_combo_df.index[0], "class"] = class_name
                    hu_motions_df = pd.concat([hu_motions_df, hu_motion_combo_df], ignore_index=True)

    return hu_motions_df


if __name__ == "__main__":
    debug = True
    file_boxing_1 = "input_videos/boxing/person01_boxing_d1_uncomp.avi"
    file_handclapping_1 = (
        "input_videos/handclapping/person01_handclapping_d1_uncomp.avi"
    )
    file_handwaving_1 = "input_videos/handwaving/person01_handwaving_d1_uncomp.avi"
    file_jogging_1 = "input_videos/jogging/person01_jogging_d1_uncomp.avi"
    file_run_1 = "input_videos/running/person01_running_d1_uncomp.avi"
    file_walk_1 = "input_videos/walking/person01_walking_d1_uncomp.avi"

    hu_df = load_data("input_videos")
    hu_df.to_csv("data/human_activity_labelled.csv", index=False)
