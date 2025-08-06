import cv2
import numpy as np
import torch
from efficientnet_pytorch import EfficientNet
from torchvision.transforms import Compose, Resize, ToTensor
from PIL import Image
import torch.nn as nn
import time

# Define the number of classes
num_classes = 29  # Số lượng lớp trong tập dữ liệu

# Danh sách các kí tự tương ứng với mỗi lớp
class_characters = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
                    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
                    'del', 'nothing', 'space']

# Load your trained model
model = EfficientNet.from_pretrained('efficientnet-b0')
model._fc = nn.Linear(model._fc.in_features, num_classes)

# Load model weights
model.load_state_dict(torch.load('model/model_kg2.pth', map_location=torch.device('cpu')))
model.eval()

# Global variables for text input
text_input = ""
last_action_time = 0

# Function to predict from an image
def predict_image(image):
    # Preprocess the image
    preprocess = Compose([Resize((128, 128)), ToTensor()])
    image_tensor = preprocess(image).unsqueeze(0)  # Add batch dimension

    # Perform prediction
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs, 1)
        return predicted.item()

# Function to capture and process image from camera
def capture_and_process():
    global text_input, last_action_time

    cap = cv2.VideoCapture(0)  # Open camera

    # Open a text file to write the predictions
    with open('ketqua.txt', 'w') as file:
        while True:
            ret, frame = cap.read()  # Read frame from camera
            if not ret:
                break

            # Flip the frame horizontally
            frame = cv2.flip(frame, 1)

            # Display the captured frame
            cv2.imshow('Camera', frame)

            # Draw a rectangle for the region of interest
            x, y, width, height = 150, 150, 250, 250
            cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 0, 0), 2)

            # Crop the region of interest for prediction
            roi = frame[y:y+height, x:x+width]

            # Convert cropped frame to PIL Image
            pil_image = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))

            # Predict from the image
            predicted_class = predict_image(pil_image)

            # Get the character corresponding to the predicted class
            predicted_character = class_characters[predicted_class]

            # Calculate time elapsed since last action
            current_time = time.time()
            elapsed_time = current_time - last_action_time

            # If elapsed time is more than 2 seconds and not 'nothing', process the predicted character
            if elapsed_time > 2 and predicted_character != 'nothing':
                if predicted_character == 'space':
                    text_input += ' '
                elif predicted_character == 'del':
                    text_input = text_input[:-1]  # Delete the last character
                else:
                    text_input += predicted_character

                # Update last action time
                last_action_time = current_time

                # Clear the console before writing the updated text input to the file
                print("\033c", end="")

                # Write the updated text input to the file
                file.seek(0)
                file.write(text_input[:len(class_characters)] + '\n')

            # Display the predicted character on the frame
            cv2.putText(frame, f"Ket qua : {predicted_character}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            print('ky tu duoc nhan: ' + predicted_character);
            # Display the frame with prediction
            cv2.imshow('Camera with Prediction', frame)

            # Check for 'q' key to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # Release the camera and close OpenCV windows
    cap.release()
    cv2.destroyAllWindows()

# Call the function to start capturing and processing from camera
capture_and_process()
