import cv2
import numpy as np
import dlib
from imutils import face_utils
import pyglet.media
# import pyfirmata
import time

# Load sound for alarm
sound = pyglet.media.load("voic.alert.mp3", streaming=False)
sound1= pyglet.media.load("alram.wav.wav", streaming=False)

# Initialize the camera
cap = cv2.VideoCapture(0)

# Initialize face detector and landmark predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Variables to track state
sleep = 0
status = ""
color = (0, 0, 0)
sleep_start_time = None
drowsy_alarm_triggered = False

#arduino
# pin = 7
# port = "COM5"
# board = pyfirmata.Arduino(port)
# board.digital[pin].write(1)

def compute(ptA, ptB):
    return np.linalg.norm(ptA - ptB)

def blinked(a, b, c, d, e, f):
    up = compute(b, d) + compute(c, e)
    down = compute(a, f)
    ratio = up / (2.0 * down)
    if ratio > 0.25:
        return 2  # Eyes open
    elif ratio > 0.21:
        return 1  # Partially open
    else:
        return 0  # Eyes closed

#Function to play sound for 15 seconds
# def play_sound_for_duration(sound, duration):
#     start_time = time.time()
#     while time.time() - start_time < duration:
#         sound1.play()
#         time.sleep(sound.duration)
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("Failed to capture frame from camera.")
#         continue
#
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#
#         # Debugging grayscale image
#     print(f"Gray type: {type(gray)}, shape: {gray.shape}, dtype: {gray.dtype}")
#
#     if gray.dtype != np.uint8:  # Ensure correct format
#         gray = gray.astype(np.uint8)
#
#     faces = detector(gray)  # Detect faces
#     if len(faces) == 0:
#         print("No faces detected.")
#         continue
while True:
    _, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    #imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    faces = detector(gray)

    for face in faces:
        x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
        face_frame = frame.copy()
        cv2.rectangle(face_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        landmarks = predictor(gray, face)
        landmarks = face_utils.shape_to_np(landmarks)

        left_blink = blinked(landmarks[36], landmarks[37], landmarks[38], landmarks[41], landmarks[40], landmarks[39])
        right_blink = blinked(landmarks[42], landmarks[43], landmarks[44], landmarks[47], landmarks[46], landmarks[45])

        if left_blink == 0 or right_blink == 0:
            if sleep_start_time is None:
                sleep_start_time = time.time()# Start timer
                drowsy_alarm_triggered = False
            sleep_duration = time.time() - sleep_start_time

            if sleep_duration > 1 and sleep_duration < 4:  # Trigger alarm after 10 seconds
                status = "Drowsy!!!"
                color = (0, 255, 255)#yellow
                if not drowsy_alarm_triggered:
                    sound.play()
                    drowsy_alarm_triggered = True
                # sound.play()
                # drowsy_alarm_triggered = True

            elif sleep_duration > 4:  # Trigger alarm after 10 seconds
                status = "SLEEPING!!!"
                color = (0, 0, 255)#Red
                #play_sound_for_duration(sound1, 10)
                # board.digital[pin].write(0)
                sound1.play()

            else:
                status = "Alert..."
                color = (0, 255, 0)#Green
        else:
            sleep_start_time = None  # Reset timer if not sleeping
            status = "Active :)"#Green
            color = (0, 255, 0)

        cv2.putText(frame, status, (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

        for n in range(0, 68):
            (x, y) = landmarks[n]
            cv2.circle(face_frame, (x, y), 1, (255, 255, 255), -1)

    cv2.imshow("Frame", frame)
    cv2.imshow("Result of detector", face_frame)

    if cv2.waitKey(1) & 0xFF == 27:  # Press 'ESC' to exit
        break

cap.release()
cv2.destroyAllWindows()