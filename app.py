# app.py — entry point, kept in the root because Hugging Face Spaces looks for it here
# The app itself is in step4_app/gradio_app.py
from step4_app.gradio_app import demo

if __name__ == "__main__":
    demo.launch()
