import json
from typing import Union, List, Optional
from app.models.deepseek_vl import DeepSeekVLDriver  # your existing class

class DeepSeekVLQA:
    """
    Interactive QA wrapper for DeepSeek-VL that keeps the model running.
    Supports single or multiple images per question.
    """

    def __init__(self, model_path: str = "deepseek-ai/deepseek-vl-1.3b-chat", verbose: bool = True):
        print("Initializing DeepSeekVLQA (model will stay loaded)...")
        self.driver = DeepSeekVLDriver(model_path=model_path, verbose=verbose)
        self.current_image_paths: List[str] = []   # remember last used images
        print("Ready for questions! Type 'quit' or 'exit' to stop.\n")

    def set_image(self, image_paths: Union[str, List[str]]):
        """Set the current image(s) to use for subsequent questions."""
        if isinstance(image_paths, str):
            image_paths = [image_paths]
        self.current_image_paths = image_paths
        print(f"Image(s) loaded: {image_paths}")

    def ask(self, question: str, 
            image_paths: Optional[Union[str, List[str]]] = None,
            max_new_tokens: int = 512,
            do_sample: bool = True,
            temperature: float = 0.3,
            repetition_penalty: float = 1.1) -> str:
        """
        Ask a question about the image(s).
        
        Args:
            question: The text question/prompt.
            image_paths: Optional. If None, uses the last set images.
            Other params: generation settings.
        
        Returns:
            Model's text response.
        """
        if image_paths is None:
            if not self.current_image_paths:
                raise ValueError("No image set. Call set_image() first or pass image_paths.")
            img_list = self.current_image_paths
        else:
            if isinstance(image_paths, str):
                img_list = [image_paths]
            else:
                img_list = image_paths
            self.current_image_paths = img_list  # update current

        # Add image placeholder if not present
        prompt = question
        if "<image_placeholder>" not in prompt:
            prompt = "<image_placeholder> " + prompt

        response = self.driver.analyze(
            prompt=prompt,
            image_paths=img_list,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            repetition_penalty=repetition_penalty
        )

        return response.strip()

    def interactive_loop(self):
        """Simple command-line interactive QA loop."""
        print("=== DeepSeek-VL Interactive QA ===")
        print("Commands:")
        print("  set image <path>          → set single image")
        print("  set images <path1> <path2> → set multiple images")
        print("  quit / exit               → stop\n")

        while True:
            try:
                user_input = input("You: ").strip()

                if user_input.lower() in ["quit", "exit", "q"]:
                    print("Goodbye!")
                    break

                # Handle image setting commands
                if user_input.lower().startswith("set image "):
                    path = user_input[10:].strip().strip('"\'')
                    self.set_image(path)
                    continue
                elif user_input.lower().startswith("set images "):
                    # Simple split (for multiple paths)
                    paths = user_input[11:].strip().split()
                    self.set_image([p.strip('"\'') for p in paths])
                    continue

                # Normal question
                if not self.current_image_paths:
                    print("No image loaded yet. Use 'set image <path>' first.")
                    continue

                print("Thinking...")
                answer = self.ask(question=user_input)
                print(f"Model: {answer}\n")

            except Exception as e:
                print(f"Error: {e}")

    def close(self):
        """Clean up the model when done."""
        self.driver.close()
        print("Model resources released.")


# ============================
# Example Usage
# ============================

if __name__ == "__main__":
    qa = DeepSeekVLQA(verbose=True)

    # Option 1: Interactive loop (recommended for testing)
    qa.interactive_loop()

    # Option 2: Scripted usage (like your original script)
    # qa.set_image("./7ee5d536-808b2dd5.jpg")
    #
    # print(qa.ask("Describe the driving scene in detail."))
    # print(qa.ask("List all visible objects with their positions."))
    # print(qa.ask("Is the road ahead clear? Should I accelerate, brake, maintain speed, or steer?"))

    qa.close()