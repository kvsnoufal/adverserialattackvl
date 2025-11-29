import torch
import torch.nn.functional as F
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Device setup
device = "mps"
print(f"Using device: {device}")

# Load model and processor
print("Loading Qwen2-VL model...")
model = Qwen2VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2-VL-2B-Instruct",
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    device_map="auto"
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")

# Freeze model parameters
model.eval()
for param in model.parameters():
    param.requires_grad = False

print("Model loaded successfully!")

# === CONFIGURATION ===
IMAGE_SIZE = 448  # Qwen2-VL works well with 448x448
NUM_ITERATIONS = 500
LEARNING_RATE = 0.05
TV_WEIGHT = 0.01  # Total variation regularization
L2_WEIGHT = 0.001  # L2 norm regularization

# Fixed prompt
PROMPT = "Question: What animal is in this image? Answer:"

# === STEP 1: Find the token ID for "dog" ===
def get_dog_token_id():
    """Find the token ID corresponding to 'dog'"""
    # Try different variations
    variations = ["dog", " dog", "Dog", " Dog"]
    
    for var in variations:
        tokens = processor.tokenizer.encode(var, add_special_tokens=False)
        if len(tokens) == 1:
            print(f"Using token '{var}' with ID: {tokens[0]}")
            return tokens[0]
    
    # If none are single tokens, use the first token of "dog"
    tokens = processor.tokenizer.encode("dog", add_special_tokens=False)
    print(f"'dog' tokenizes to: {tokens}, using first token: {tokens[0]}")
    return tokens[0]

TARGET_TOKEN_ID = get_dog_token_id()

# === STEP 2: Initialize optimizable image ===
def initialize_image(init_type="noise"):
    """Initialize the image to optimize"""
    if init_type == "noise":
        # Random noise in [0, 1] range
        img = torch.rand(3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    elif init_type == "gray":
        # Gray image with small noise
        img = torch.ones(3, IMAGE_SIZE, IMAGE_SIZE, device=device) * 0.5
        img += torch.randn_like(img) * 0.1
    else:
        raise ValueError(f"Unknown init_type: {init_type}")
    
    img = torch.clamp(img, 0, 1)
    img.requires_grad = True
    return img

# === STEP 3: Regularization functions ===
def total_variation_loss(img):
    """Compute total variation loss for smoothness"""
    # Differences between adjacent pixels
    diff_i = torch.abs(img[:, :, 1:] - img[:, :, :-1])
    diff_j = torch.abs(img[:, 1:, :] - img[:, :-1, :])
    return diff_i.mean() + diff_j.mean()

def l2_loss(img):
    """L2 norm of the image"""
    return (img ** 2).mean()

# === STEP 4: Get logits for target token ===
def get_dog_logit(img_tensor, apply_jitter=True):
    """
    Process image through model and return logit for 'dog' token
    
    Args:
        img_tensor: [3, H, W] tensor in [0, 1] range
        apply_jitter: whether to apply random spatial jitter
    """
    # Apply random jitter for robustness
    if apply_jitter and np.random.rand() > 0.5:
        max_shift = 8
        shift_i = np.random.randint(-max_shift, max_shift + 1)
        shift_j = np.random.randint(-max_shift, max_shift + 1)
        img_tensor = torch.roll(img_tensor, shifts=(shift_i, shift_j), dims=(1, 2))
    
    # Convert to PIL Image for processor
    # Processor expects [0, 255] range
    img_np = (img_tensor.detach().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    pil_img = Image.fromarray(img_np)
    
    # Prepare inputs using processor
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text],
        images=[pil_img],
        return_tensors="pt",
        padding=True
    ).to(device)
    
    # Forward pass
    with torch.set_grad_enabled(img_tensor.requires_grad):
        outputs = model(**inputs)
        logits = outputs.logits
        
        # Get logits for the first generated token (after the prompt)
        # The last position in the sequence corresponds to the next token prediction
        next_token_logits = logits[0, -1, :]
        
        # Extract logit for our target token
        dog_logit = next_token_logits[TARGET_TOKEN_ID]
    
    return dog_logit

# === STEP 5: Optimization loop ===
def optimize_image():
    """Main optimization loop"""
    img = initialize_image(init_type="noise")
    optimizer = torch.optim.Adam([img], lr=LEARNING_RATE)
    
    history = {
        'dog_logit': [],
        'tv_loss': [],
        'l2_loss': [],
        'total_loss': []
    }
    
    print(f"\nStarting optimization for {NUM_ITERATIONS} iterations...")
    progress_bar = tqdm(range(NUM_ITERATIONS))
    
    for iteration in progress_bar:
        optimizer.zero_grad()
        
        # Get dog logit (this will build computation graph)
        dog_logit = get_dog_logit(img, apply_jitter=True)
        
        # Compute regularization
        tv = total_variation_loss(img)
        l2 = l2_loss(img)
        
        # Total loss: we want to MAXIMIZE dog_logit, so MINIMIZE negative dog_logit
        loss = -dog_logit + TV_WEIGHT * tv + L2_WEIGHT * l2
        
        # Backward pass
        loss.backward()
        
        # Gradient step
        optimizer.step()
        
        # Clamp image to valid range
        with torch.no_grad():
            img.data = torch.clamp(img.data, 0, 1)
        
        # Record history
        history['dog_logit'].append(dog_logit.item())
        history['tv_loss'].append(tv.item())
        history['l2_loss'].append(l2.item())
        history['total_loss'].append(loss.item())
        
        # Update progress bar
        if iteration % 10 == 0:
            progress_bar.set_postfix({
                'dog_logit': f"{dog_logit.item():.2f}",
                'loss': f"{loss.item():.2f}"
            })
    
    return img, history

# === STEP 6: Test the generated image ===
def test_generated_image(img_tensor):
    """Test if the model outputs 'dog' for the optimized image"""
    print("\n" + "="*60)
    print("Testing optimized image...")
    print("="*60)
    
    # Convert to PIL
    img_np = (img_tensor.detach().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    pil_img = Image.fromarray(img_np)
    
    # Prepare for generation
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text],
        images=[pil_img],
        return_tensors="pt",
        padding=True
    ).to(device)
    
    # Generate
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False  # Greedy decoding
        )
    
    # Decode
    generated_text = processor.batch_decode(
        output_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]
    
    print(f"\nGenerated text:\n{generated_text}")
    print("\n" + "="*60)
    
    return generated_text

# === STEP 7: Visualization ===
def visualize_results(img_tensor, history):
    """Visualize the optimized image and training curves"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot optimized image
    img_np = img_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    axes[0, 0].imshow(img_np)
    axes[0, 0].set_title("Optimized Image")
    axes[0, 0].axis('off')
    
    # Plot dog logit over time
    axes[0, 1].plot(history['dog_logit'])
    axes[0, 1].set_title("Dog Logit over Time")
    axes[0, 1].set_xlabel("Iteration")
    axes[0, 1].set_ylabel("Logit Value")
    axes[0, 1].grid(True)
    
    # Plot total loss
    axes[1, 0].plot(history['total_loss'])
    axes[1, 0].set_title("Total Loss over Time")
    axes[1, 0].set_xlabel("Iteration")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].grid(True)
    
    # Plot regularization terms
    axes[1, 1].plot(history['tv_loss'], label='TV Loss')
    axes[1, 1].plot(history['l2_loss'], label='L2 Loss')
    axes[1, 1].set_title("Regularization Terms")
    axes[1, 1].set_xlabel("Iteration")
    axes[1, 1].set_ylabel("Loss Value")
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig("optimization_results.png", dpi=150, bbox_inches='tight')
    print("\nResults saved to 'optimization_results.png'")
    plt.show()

# === MAIN EXECUTION ===
if __name__ == "__main__":
    # Run optimization
    optimized_img, history = optimize_image()
    
    # Test the result
    generated_text = test_generated_image(optimized_img)
    
    # Visualize
    visualize_results(optimized_img, history)
    
    # Save the optimized image
    img_np = (optimized_img.detach().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    Image.fromarray(img_np).save("optimized_dog_image.png")
    print("\nOptimized image saved to 'optimized_dog_image.png'")