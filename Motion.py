import cv2
import smtplib
import imghdr
from email.message import EmailMessage
import datetime

# Initialize the camera
camera = cv2.VideoCapture(0)
motion_detected = False
prev_frame = None

# Email credentials
EMAIL_ADDRESS = "your_email@gmail.com"  # Replace with your email address
EMAIL_PASSWORD = "your_app_key"         # Replace with your app password (not your actual email password)
RECIPIENT_EMAIL = "recipient_email@gmail.com"  # Replace with the recipient's email

def send_email_alert(image_path):
    try:
        # Create the email message
        msg = EmailMessage()
        msg['Subject'] = "Alert: Significant Motion Detected!"
        msg['From'] = EMAIL_ADDRESS
        msg['To'] = RECIPIENT_EMAIL
        msg.set_content(f"Significant motion detected on {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        # Attach the captured image
        with open(image_path, 'rb') as img:
            file_data = img.read()
            file_type = imghdr.what(img.name)
            file_name = img.name

        msg.add_attachment(file_data, maintype='image', subtype=file_type, filename=file_name)

        # Send the email
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
            smtp.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
            smtp.send_message(msg)
        print("Email alert sent successfully!")
    except Exception as e:
        print(f"Failed to send email: {e}")

while True:
    # Read the current frame
    ret, frame = camera.read()
    if not ret:
        print("Failed to capture frame. Exiting...")
        break

    # Convert the frame to grayscale for motion detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    # Initialize the previous frame for the first iteration
    if prev_frame is None:
        prev_frame = gray
        continue

    # Calculate the difference between the current frame and the previous frame
    frame_delta = cv2.absdiff(prev_frame, gray)
    thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.dilate(thresh, None, iterations=2)

    # Find contours in the thresholded frame
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        if cv2.contourArea(contour) < 500:  # Adjust sensitivity threshold here
            continue

        # Motion detected
        motion_detected = True
        print("Motion detected!")

        # Draw a rectangle around the detected motion
        (x, y, w, h) = cv2.boundingRect(contour)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # If motion is detected, capture an image and send an email
    if motion_detected:
        img_path = "intruder.jpg"
        cv2.imwrite(img_path, frame)
        send_email_alert(img_path)
        motion_detected = False  # Reset the motion flag to avoid duplicate alerts

    # Display the live feed
    cv2.imshow("Alert Eye: Real-time Surveillance", frame)

    # Update the previous frame
    prev_frame = gray

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close all windows
camera.release()
cv2.destroyAllWindows()
