import gradio as gr
import numpy as np
import cv2

def process_image(image):
    gray_image = image.convert("L")  # Convert to grayscale
    inverted_image = 255 - np.array(gray_image)  # Invert the grayscale image
    blurred_image = cv2.GaussianBlur(inverted_image, (25,25), 0)  # Apply Gaussian blur
    inverted_blurred = 255 - blurred_image  # Invert the blurred image
    pencil_sketch = cv2.divide(np.array(gray_image), inverted_blurred, scale=256.0)  # Create pencil sketch effect
    return pencil_sketch

demo = gr.Interface(
    fn=process_image,
    inputs=gr.Image(label='upload image', type="pil"), 
    outputs=gr.Image(label="pencil sketch"),
    title='Pencil Sketch Converter',
    description='Upload an image to see it transformed into a pencil sketch.',
)
demo.launch(share=True)  
