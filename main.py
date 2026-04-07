from ultralytics import YOLO
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Global variables


selected_class = None
class_names_global = None


#  Load model & run segmentation

def load_and_segment(image_path, model_path="models/yolov8n-seg.pt"):
    model = YOLO(model_path)
    image = cv2.imread(image_path)
    results = model(image)
    yolo_result = results[0]

    if yolo_result.masks is None:
        print("No objects detected!")
        return None, None, None

    return image, results, yolo_result


# Display segmentation result

def show_segmentation(yolo_result):
    segmented_img = yolo_result.plot()
    plt.figure(figsize=(5, 5))
    plt.imshow(cv2.cvtColor(segmented_img, cv2.COLOR_BGR2RGB))
    plt.title("Segmentation Result")
    plt.axis("off")
    plt.show()


# Select class by typing its name

def select_class_by_name(yolo_result):
    class_names = yolo_result.names
    classes = yolo_result.boxes.cls.cpu().numpy().astype(int)
    detected_classes = list(set([class_names[c] for c in classes]))

    print(f"Detected classes: {', '.join(detected_classes)}")

    global selected_class, class_names_global
    class_names_global = class_names

    while True:
        user_input = input(
            "Enter the class name you want to process: ").strip().lower()
        matches = [c for c in detected_classes if c.lower() == user_input]

        if matches:
            selected_class = matches[0]
            print(f"✔ Selected: {selected_class}")
            break
        else:
            print(
                f"✘ '{user_input}' not found. Available: {', '.join(detected_classes)}")


# Object Removal (Inpainting)

def remove_object(image, yolo_result, selected_class, class_names):
    h, w, _ = image.shape
    binary_mask = np.zeros((h, w), dtype=np.uint8)
    masks_data = yolo_result.masks.data.cpu().numpy()

    for i, cls in enumerate(yolo_result.boxes.cls):
        if class_names[int(cls)] == selected_class:
            mask = masks_data[i]
            mask_resized = cv2.resize(
                mask, (w, h), interpolation=cv2.INTER_LINEAR)
            binary_mask = np.maximum(
                binary_mask, (mask_resized > 0.5).astype(np.uint8) * 255)

    kernel = np.ones((7, 7), np.uint8)
    binary_mask = cv2.dilate(binary_mask, kernel, iterations=1)
    output = cv2.inpaint(image, binary_mask, 3, cv2.INPAINT_NS)

    plt.imshow(cv2.cvtColor(binary_mask, cv2.COLOR_BGR2RGB))
    plt.title("Binary Mask")
    plt.axis("off")
    plt.show()

    plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
    plt.title("Object Removed")
    plt.axis("off")
    plt.show()

    cv2.imwrite("outputs/object_removed.jpg", output)
    print("Saved: outputs/object_removed.jpg")

    return output, binary_mask


#  Object Replacement (Poisson Blending)

def replace_object(image, results, yolo_result, selected_class, replacement_path):
    replacement = cv2.imread(replacement_path, cv2.IMREAD_UNCHANGED)

    for i, cls_id in enumerate(yolo_result.boxes.cls):
        if results[0].names[int(cls_id)] == selected_class:
            box = results[0].boxes.xyxy[i].cpu().numpy().astype(int)
            break

    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    replacement_resized = cv2.resize(replacement, (w, h))

    if replacement_resized.shape[2] == 4:
        replacement_mask = replacement_resized[:, :, 3]
    else:
        replacement_mask = 255 * np.ones((h, w), dtype=np.uint8)

    center = (x1 + w // 2, y1 + h // 2)

    img_replaced = cv2.seamlessClone(
        replacement_resized[:, :, :3],
        image.copy(),
        replacement_mask,
        center,
        cv2.NORMAL_CLONE
    )

    plt.figure(figsize=(5, 5))
    plt.imshow(cv2.cvtColor(img_replaced, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title("Object Replaced")
    plt.show()

    cv2.imwrite("outputs/object_replaced.jpg", img_replaced)
    print("Saved: outputs/object_replaced.jpg")

    return img_replaced


# Background Removal → Transparent PNG

def remove_background(image, results):
    if results[0].masks is None:
        print("No segmentation masks found!")
        return None, None

    all_masks = results[0].masks.data.cpu().numpy()
    combined_mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)

    for mask in all_masks:
        mask = (mask > 0.5).astype(np.uint8) * 255
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
        combined_mask = cv2.bitwise_or(combined_mask, mask)

    combined_mask = cv2.GaussianBlur(combined_mask, (11, 11), 0)

    rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = combined_mask

    plt.figure(figsize=(5, 5))
    plt.imshow(cv2.cvtColor(rgba, cv2.COLOR_BGRA2RGBA))
    plt.axis("off")
    plt.title("Background Removed")
    plt.show()

    cv2.imwrite("outputs/bg_removed.png", rgba)
    print("Saved: outputs/bg_removed.png")

    return rgba, combined_mask


#  Background Replacement (Mask Blending)

def replace_background(image, combined_mask, new_bg_path):
    new_bg = cv2.imread(new_bg_path)

    if new_bg is None:
        print("Background image not found!")
        return None

    new_bg = cv2.resize(new_bg, (image.shape[1], image.shape[0]))

    mask_float = combined_mask.astype(np.float32) / 255.0
    mask_float = np.expand_dims(mask_float, axis=2)

    bg_result = image * mask_float + new_bg * (1 - mask_float)
    bg_result = bg_result.astype(np.uint8)

    plt.figure(figsize=(5, 5))
    plt.imshow(cv2.cvtColor(bg_result, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title("Background Replaced")
    plt.show()

    cv2.imwrite("outputs/bg_replaced.jpg", bg_result)
    print("Saved: outputs/bg_replaced.jpg")

    return bg_result


# Main

if __name__ == "__main__":
    image_path = "input/image.jpg"
    replacement_path = "input/new_background.jpg"
    new_bg_path = "input/packground.jpg"

    # Load & Segment
    image, results, yolo_result = load_and_segment(image_path)

    if yolo_result is not None:
        show_segmentation(yolo_result)

        #  User types the class name
        select_class_by_name(yolo_result)

        #  Process selected object
        if selected_class:
            print(f"\nProcessing: {selected_class}\n")

            output, binary_mask = remove_object(
                image, yolo_result, selected_class, class_names_global
            )

            replace_object(
                image, results, yolo_result, selected_class, replacement_path
            )

        # Background operations
        rgba, combined_mask = remove_background(image, results)

        if combined_mask is not None:
            replace_background(image, combined_mask, new_bg_path)
