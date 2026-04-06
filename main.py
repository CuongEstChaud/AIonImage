import cv2
import numpy as np
import tensorflow as tf

# MODEL_PATH = r"C:\Users\HP\Downloads\Strawberry_flower_int8.tflite"
# MODEL_PATH = r"C:\Users\HP\Downloads\Straw_detect_int8.tflite"
# MODEL_PATH = r"C:\Users\HP\Downloads\Straw_HoaQua_int8.tflite"
MODEL_PATH = r"C:\Users\HP\Downloads\Straw_4stages_int8.tflite"
IMAGE_PATH = r"C:\Users\HP\Downloads\test images\test13.jfif"

INPUT_SIZE = 320
CONF_THRESHOLD = 0.35
NMS_THRESHOLD = 0.45

# class_names = ["Flower"]
# class_names = ["Strawberry"]
# class_names = ["Strawberry", "Flower"]
class_names = ["Green", "Ripe", "Damaged", "Turning"]

# ======================
# LOAD MODEL
# ======================
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# ======================
# READ IMAGE
# ======================
image = cv2.imread(IMAGE_PATH)
orig_h, orig_w = image.shape[:2]

# ======================
# PREPROCESS
# ======================
img = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

scale, zero_point = input_details[0]['quantization']

img = img.astype(np.float32) / 255.0
img = img / scale + zero_point
img = img.astype(np.int8)

img = np.expand_dims(img, axis=0)

# ======================
# INFERENCE
# ======================
interpreter.set_tensor(input_details[0]['index'], img)
interpreter.invoke()

output = interpreter.get_tensor(output_details[0]['index'])

# ======================
# DEQUANTIZE
# ======================
out_scale, out_zero = output_details[0]['quantization']
output = (output.astype(np.float32) - out_zero) * out_scale

# ======================
# POSTPROCESS
# ======================
pred = output[0]   # (6,2100)

boxes = pred[0:4]
class_probs = pred[4:]   # 🔥 FIX

boxes_xywh = []
conf_list = []
class_ids = []

# ======================
# PARSE DETECTIONS
# ======================
for i in range(class_probs.shape[1]):

    # get best class
    class_id = np.argmax(class_probs[:, i])
    conf = class_probs[class_id][i]

    if conf < CONF_THRESHOLD:
        continue

    x = boxes[0][i]
    y = boxes[1][i]
    w = boxes[2][i]
    h = boxes[3][i]

    x1 = int((x - w/2) * orig_w)
    y1 = int((y - h/2) * orig_h)
    x2 = int((x + w/2) * orig_w)
    y2 = int((y + h/2) * orig_h)

    boxes_xywh.append([x1, y1, x2-x1, y2-y1])
    conf_list.append(float(conf))
    class_ids.append(class_id)

# ======================
# NMS
# ======================
indices = cv2.dnn.NMSBoxes(
    boxes_xywh,
    conf_list,
    CONF_THRESHOLD,
    NMS_THRESHOLD
)

# ======================
# DRAW
# ======================
if len(indices) > 0:

    for i in indices:

        i = i[0] if isinstance(i, (list, tuple, np.ndarray)) else i

        x, y, w, h = boxes_xywh[i]
        class_id = class_ids[i]

        color = (0,255,0) if class_id == 0 else (0,0,255)

        cv2.rectangle(image, (x, y), (x+w, y+h), color, 1)

        label = f"{class_names[class_id]} {conf_list[i]:.2f}"

        #cv2.putText(image,
        #            label,
        #            (x, y-5),
        #            cv2.FONT_HERSHEY_SIMPLEX,
        #            0.4,
        #            color,
        #            1)
        ####Center label in the bounding box####
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.4
        thickness = 1
        # Get text size
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        # Compute center of bounding box
        center_x = x + w // 2
        center_y = y + h // 2
        # Compute bottom-left corner of text so it's centered
        text_x = int(center_x - text_w / 2)
        text_y = int(center_y + text_h / 2)
        # Draw text
        cv2.putText(image,
                    label,
                    (text_x, text_y),
                    font,
                    font_scale,
                    color,
                    thickness)

# ======================
# RESIZE TO SCREEN
# ======================
screen_w = 1280
screen_h = 720

h, w = image.shape[:2]
scale = min(screen_w/w, screen_h/h)

resized = cv2.resize(image, (int(w*scale), int(h*scale)))

# ======================
# SHOW
# ======================
cv2.imshow("Strawberry Detection", resized)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Save result
cv2.imwrite("result.jpg", image)