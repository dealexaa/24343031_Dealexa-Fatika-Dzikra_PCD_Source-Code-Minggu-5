#24343031_DEALEXA FATIKA DZIKRA_MINGGU 5
import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from skimage.metrics import structural_similarity as ssim

# ==============================
# Load image
# ==============================

image = cv2.imread("image.png", cv2.IMREAD_GRAYSCALE)

# ==============================
# Noise Functions
# ==============================

def add_gaussian_noise(img, mean=0, sigma=25):
    noise = np.random.normal(mean, sigma, img.shape)
    noisy = img + noise
    return np.clip(noisy,0,255).astype(np.uint8)

def add_salt_pepper(img, prob=0.02):
    noisy = img.copy()
    rnd = np.random.rand(*img.shape)
    noisy[rnd < prob] = 0
    noisy[rnd > 1-prob] = 255
    return noisy

def add_speckle(img):
    noise = np.random.randn(*img.shape)
    noisy = img + img * noise
    return np.clip(noisy,0,255).astype(np.uint8)

# Create noisy images
gaussian_img = add_gaussian_noise(image)
sp_img = add_salt_pepper(image)
speckle_img = add_speckle(image)

# ==============================
# Evaluation Metrics
# ==============================

def mse(original, filtered):
    return np.mean((original.astype("float") - filtered.astype("float")) ** 2)

def psnr(original, filtered):
    mse_val = mse(original, filtered)
    if mse_val == 0:
        return 100
    return 10 * np.log10((255**2) / mse_val)

def compute_ssim(original, filtered):
    score, _ = ssim(original, filtered, full=True)
    return score

# ==============================
# Filtering Functions
# ==============================

def mean_filter(img, k):
    return cv2.blur(img, (k,k))

def gaussian_filter(img, sigma):
    return cv2.GaussianBlur(img, (5,5), sigma)

def median_filter(img, k):
    return cv2.medianBlur(img, k)

def min_filter(img):
    kernel = np.ones((3,3),np.uint8)
    return cv2.erode(img,kernel)

# ==============================
# Filter configurations
# ==============================

filters = {
    "Mean 3x3": lambda x: mean_filter(x,3),
    "Mean 5x5": lambda x: mean_filter(x,5),
    "Gaussian sigma1": lambda x: gaussian_filter(x,1),
    "Gaussian sigma2": lambda x: gaussian_filter(x,2),
    "Median 3x3": lambda x: median_filter(x,3),
    "Median 5x5": lambda x: median_filter(x,5),
    "Min Filter": lambda x: min_filter(x)
}

# ==============================
# Evaluation Function
# ==============================

def evaluate_filters(noisy_img, original):

    results = []

    fig, axes = plt.subplots(2,4, figsize=(16,8))
    axes = axes.ravel()

    axes[0].imshow(noisy_img, cmap='gray')
    axes[0].set_title("Noisy Image")
    axes[0].axis("off")

    idx = 1

    for name, func in filters.items():

        start = time.time()
        filtered = func(noisy_img)
        runtime = time.time() - start

        mse_val = mse(original, filtered)
        psnr_val = psnr(original, filtered)
        ssim_val = compute_ssim(original, filtered)

        results.append({
            "filter": name,
            "mse": mse_val,
            "psnr": psnr_val,
            "ssim": ssim_val,
            "time": runtime
        })

        axes[idx].imshow(filtered, cmap='gray')
        axes[idx].set_title(f"{name}\nPSNR:{psnr_val:.2f}")
        axes[idx].axis("off")

        idx += 1

    plt.tight_layout()
    plt.show()

    return results


# ==============================
# Run Evaluations
# ==============================

print("\n=== Gaussian Noise Evaluation ===")
gaussian_results = evaluate_filters(gaussian_img, image)

print("\n=== Salt Pepper Noise Evaluation ===")
sp_results = evaluate_filters(sp_img, image)

print("\n=== Speckle Noise Evaluation ===")
speckle_results = evaluate_filters(speckle_img, image)

# ==============================
# Print Results Table
# ==============================

def print_results(results, title):

    print("\n",title)
    print("--------------------------------------------------------")
    print(f"{'Filter':15} {'MSE':10} {'PSNR':10} {'SSIM':10} {'Time'}")
    print("--------------------------------------------------------")

    for r in results:
        print(f"{r['filter']:15} {r['mse']:<10.2f} {r['psnr']:<10.2f} {r['ssim']:<10.3f} {r['time']:.5f}")

print_results(gaussian_results,"Gaussian Noise Results")
print_results(sp_results,"Salt Pepper Noise Results")
print_results(speckle_results,"Speckle Noise Results")