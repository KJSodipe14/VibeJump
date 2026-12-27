import mediapipe as mp
import cv2 as cv

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

model_path = "models/pose_landmarker_heavy.task"
VISIBILITY_THRESHOLD = 0.5
DEFAULT_COLOR = (255, 0, 0)  # Blue color in BGR format
LOW_VISIBILITY_COLOR = (128, 128, 128)  # Gray color in BGR format

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    num_poses=1,
)

landmarker = PoseLandmarker.create_from_options(options)
print("PoseLandmarker created successfully.")

image_paths = [
    "sample_videos/approach_test.png",
    "sample_videos/hop_test1.png",
    "sample_videos/hop_test2.png",
    "sample_videos/step_test.png",
    "sample_videos/jump_test.png"
]

connections = [
    (23, 25), #Left hip to left knee
    (25, 27), #Left knee to left ankle
    (24, 26), #Right hip to right knee
    (26, 28), #Right knee to right ankle
    (23, 24), #Left hip to right hip
    (11, 12), #Left shoulder to right shoulder
    (11, 13), #Left shoulder to left elbow
    (13, 15), #Left elbow to left wrist
    (11, 23), #Left shoulder to left hip
    (12, 24), #Right shoulder to right hip
    (12, 14), #Right shoulder to right elbow
    (14, 16), #Right elbow to right wrist
    (28, 30), #Right ankle to right heel
    (30, 32), #Right heel to right forefoot
    (28, 32), #Right ankle to right forefoot
    (27, 29), #Left ankle to left heel
    (29, 31), #Left heel to left forefoot
    (27, 31)  #Left ankle to left forefoot
]

def detect_from_file(pose_landmarker: PoseLandmarker, path: str):
    mp_image = mp.Image.create_from_file(path)
    return pose_landmarker.detect(mp_image)

def extract_landmarks(result):
    if not result.pose_landmarks:
        return None

    first_pose = result.pose_landmarks[0]
    left_hip = first_pose[23]
    right_hip = first_pose[24]
    left_knee = first_pose[25]
    right_knee = first_pose[26]
    left_ankle = first_pose[27]
    right_ankle = first_pose[28]
        
    return left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle

def normalized_to_pixel(landmark, image_width, image_height):
    pixel_x = int(landmark.x * image_width)
    pixel_y = int(landmark.y * image_height)

    return pixel_x, pixel_y

def draw_landmarks(image, landmarks):
    image_height, image_width = image.shape[:2]
    for landmark in landmarks:
        pixel_x, pixel_y = normalized_to_pixel(landmark, image_width, image_height)
        if landmark.visibility < VISIBILITY_THRESHOLD:
            color = LOW_VISIBILITY_COLOR
        else:
            color = DEFAULT_COLOR
            
        cv.circle(image, (pixel_x, pixel_y), 5, color, -1)

    return image

def draw_connections(image, landmarks, connections):
    image_height, image_width = image.shape[:2]

    for start, end in connections:
        start_landmark = landmarks[start]
        end_landmark = landmarks[end]

        start_pixel = normalized_to_pixel(start_landmark, image_width, image_height)
        end_pixel = normalized_to_pixel(end_landmark, image_width, image_height)
        
        if start_landmark.visibility < VISIBILITY_THRESHOLD or end_landmark.visibility < VISIBILITY_THRESHOLD:
            color = LOW_VISIBILITY_COLOR
        else:
            color = DEFAULT_COLOR

        cv.line(image, start_pixel, end_pixel, color, 2)

    return image


successful = 0
failed = 0

cv.namedWindow("Image", cv.WINDOW_NORMAL)
cv.resizeWindow("Image", 1000, 700)

for image_path in image_paths:
    result = detect_from_file(landmarker, image_path)

    if result.pose_landmarks:
        left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle = extract_landmarks(result)
        print(f"{image_path}: Athlete detected")

        image = cv.imread(image_path)
        image_height, image_width = image.shape[:2]

        print(f"Number of landmarks: {len(result.pose_landmarks[0])}")

        left_knee_x, left_knee_y = normalized_to_pixel(left_knee, image_width, image_height)

        image = draw_connections(image, result.pose_landmarks[0], connections)
        image = draw_landmarks(image, result.pose_landmarks[0])
        cv.imshow("Image", image)
        cv.waitKey(0)

        print("Left knee:")
        print(f"X: {left_knee.x:.4f}")
        print(f"Y: {left_knee.y:.4f}")
        print(f"Z: {left_knee.z:.4f}")
        print(f"Visibility: {left_knee.visibility:.2%}")
        print(f"Pixel coordinates: ({left_knee_x}, {left_knee_y})")
        successful += 1
    else:
        print(f"{image_path}: No athlete detected")
        failed += 1

cv.destroyAllWindows()
print(f"Total images: {len(image_paths)}")
print(f"Successful detections: {successful}")
print(f"Failed detections: {failed}")
print(f"Success rate: {successful / (successful + failed) * 100:.2f}%")


