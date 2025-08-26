import os
import cv2
import matplotlib.pyplot as plt

def count_black_pixels_in_folder(folder_path, threshold=30):
    image_files = sorted([
        f for f in os.listdir(folder_path)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])

    counts = []
    filenames = []

    for file in image_files:
        img_path = os.path.join(folder_path, file)
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"[跳过] 无法读取图像: {img_path}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        black_mask = cv2.inRange(gray, 0, threshold)
        black_pixel_count = cv2.countNonZero(black_mask)

        counts.append(black_pixel_count)
        filenames.append(file)

        print(f"[处理] {file} → 黑色像素数: {black_pixel_count}")

    return filenames, counts

def plot_black_pixel_counts(filenames, counts):
    plt.figure(figsize=(10, 5))
    plt.plot(filenames, counts, marker='o', linestyle='-', color='black')
    plt.xticks(rotation=45)
    plt.xlabel("图像文件名")
    plt.ylabel("黑色像素数量")
    plt.title("每张图像中的黑色像素数量变化")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# 🧪 修改这里为你的图像文件夹路径
image_folder = "images"
filenames, counts = count_black_pixels_in_folder(image_folder)
plot_black_pixel_counts(filenames, counts)
