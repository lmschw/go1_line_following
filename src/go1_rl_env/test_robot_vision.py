import rclpy
import cv2
import numpy as np
from zebra_crossing_env import ZebraCrossingEnv  # Make sure this is accessible
import time

def find_black_center(image):
    """
    Analyzes an image to find the center of the largest black area.

    This function converts the image to grayscale, applies a threshold to
    isolate dark regions, and then finds the centroid of the largest
    contour, which corresponds to the main black object in view.

    Args:
        image: The input image as a NumPy array (in BGR format).

    Returns:
        A tuple (cx, cy) of the center coordinates, or None if no
        black area is found.
    """
    # Ensure the image is not empty
    if image is None or image.size == 0:
        return None

    # Convert the BGR image to grayscale for easier processing
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply a binary threshold. Pixels with a value below 50 (out of 255)
    # are set to white (255), and all others to black (0).
    # THRESH_BINARY_INV inverts the colors, making black areas white in the mask.
    _, binary_mask = cv2.threshold(gray_image, 50, 255, cv2.THRESH_BINARY_INV)

    # Find all contours in the resulting binary mask
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # If no contours were found, it means there's no black area
    if not contours:
        return None

    # Find the largest contour based on its area
    largest_contour = max(contours, key=cv2.contourArea)

    # Calculate the geometric moments of the largest contour
    M = cv2.moments(largest_contour)

    # Calculate the centroid (center x, y) from the moments
    # We check for M["m00"] != 0 to avoid division by zero
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        return (cx, cy)
    else:
        return None

def main():
    """
    Main function to initialize the environment, run the robot,
    and process its camera feed.
    """
    # Initialize the ROS 2 communication
    if not rclpy.ok():
        rclpy.init()

    env = None
    try:
        # Create an instance of your custom robot environment
        print("[INFO] Creating the ZebraCrossingEnv environment...")
        env = ZebraCrossingEnv()
        obs = env.reset()
        print("[INFO] Environment created and reset. Starting test loop.")

        step_count = 0
        while rclpy.ok():
            # Define a constant action to move straight forward.
            # This assumes the action space is [linear_velocity_x, angular_velocity_z].
            # A positive first value means forward, zero for the second means no turning.
            # You can adjust the speed (e.g., 0.2 for slower, 0.5 for faster).
            forward_action = np.array([0.3, 0.0])

            # The observation `obs` from the environment is expected to be the camera image
            center_point = find_black_center(obs)

            if center_point:
                print(f"Step {step_count}: Center of black object found at pixel coordinates {center_point}")
            else:
                print(f"Step {step_count}: No black object was found in the camera view.")

            # Send the action to the robot and get the next state
            obs, _, done, _ = env.step(forward_action)
            step_count += 1

            # If the episode ends (e.g., robot falls, task complete), reset it
            if done:
                print("[INFO] Episode has ended. Resetting the environment...")
                obs = env.reset()
                step_count = 0  # Reset counter for the new episode

            # A small delay to make the output readable and control the loop frequency
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n[INFO] Test interrupted by user. Shutting down.")
    except Exception as e:
        print(f"[ERROR] An unexpected error occurred: {e}")
    finally:
        # Ensure the environment is closed and ROS is shut down properly
        if env is not None:
            print("[INFO] Closing the environment...")
            env.close()
        if rclpy.ok():
            print("[INFO] Shutting down ROS 2...")
            rclpy.shutdown()
        print("[INFO] Cleanup complete.")

if __name__ == "__main__":
    main()
