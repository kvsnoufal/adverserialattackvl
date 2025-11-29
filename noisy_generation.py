# %%
import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

# %%
device = "mps"  # You can switch to "cuda" if you have an NVIDIA GPU.

model_name = "Qwen/Qwen3-VL-2B-Instruct"

# %%
# ---------------------------------------------------------
# Load the Qwen vision-language model + processor.
# ---------------------------------------------------------
# The model is loaded in "auto" precision using the device map.
# Qwen3-VL takes images + text and predicts text tokens.
model = Qwen3VLForConditionalGeneration.from_pretrained(
    model_name,
    dtype="auto",
    device_map="auto",
)

# Processor bundles:
# - image preprocessing (resize/normalize)
# - tokenizer
# - chat template application
processor = AutoProcessor.from_pretrained(model_name)

model.eval()

# %%
# ---------------------------------------------------------
# Extract the token ID corresponding to the word "dog"
# ---------------------------------------------------------
# tokenizer("dog") → may produce one or multiple subword tokens.
# We take the first token because the code optimizes a single target ID.
dog_tokens = processor.tokenizer(
    "dog",
    add_special_tokens=False,
)["input_ids"]

if len(dog_tokens) != 1:
    print("Warning: 'dog' tokenized into multiple tokens:", dog_tokens)

target_token_id = dog_tokens[0]
print("Target token id for 'dog':", target_token_id)

# %%
# ---------------------------------------------------------
# Create the learnable image tensor
# ---------------------------------------------------------
# The optimization variable is a **raw image tensor in unconstrained space**:
#     opt_image.shape = (1, 3, H, W)
# Values start as random noise (Gaussian ~ N(0,1)).
# This variable receives gradients from the model output.
image_height = 448
image_width = 448

opt_image = torch.randn(
    1, 3, image_height, image_width,
    device=device,
    requires_grad=True,   # IMPORTANT: we will optimize this tensor.
)

optimizer = torch.optim.Adam([opt_image], lr=0.05)

# %%
# ---------------------------------------------------------
# Regularizers
# ---------------------------------------------------------

def total_variation(x):
    """
    Total variation (TV) regularizer:
    Encourages local smoothness by penalizing pixel differences between
    neighboring pixels in both height and width directions.

    x: tensor of shape (B, C, H, W), pixel range [0,1]
    """
    # dh = x[:,:,1:,:] - x[:,:,:-1,:]
    # This is the vertical derivative: difference between row i and row i+1.
    dh = x[:, :, 1:, :] - x[:, :, :-1, :]

    # dw = x[:,:,:,1:] - x[:,:,:,:-1]
    # This is the horizontal derivative: difference between column j and j+1.
    dw = x[:, :, :, 1:] - x[:, :, :, :-1]

    # abs().mean() → L1 penalty over all differences
    return dh.abs().mean() + dw.abs().mean()

# %%
# ---------------------------------------------------------
# Optimization loop
# ---------------------------------------------------------

num_steps = 300
tv_weight = 1e-3
l2_weight = 1e-4

prompt = "What animal is in this image? Answer with one word."

for step in range(1, num_steps + 1):
    optimizer.zero_grad()

    # ---------------------------------------------------------
    # Map raw opt_image → [0,1] via sigmoid.
    #
    # opt_image: unconstrained real numbers
    # img_01 = sigmoid(opt_image): maps to (0,1)
    # This ensures the optimized image stays valid.
    # ---------------------------------------------------------
    img_01 = opt_image.sigmoid()               # shape: (1,3,H,W)

    # Qwen image processor expects pixel values in [0,255].
    img_255 = img_01 * 255.0                   # shape: same

    # ---------------------------------------------------------
    # Build the chat message for the model.
    # Note: We pass the image as a PyTorch tensor (3,H,W).
    # The processor will handle formatting + text tokenization.
    # ---------------------------------------------------------
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img_255[0]},   # CHW tensor
                {"type": "text", "text": prompt},
            ],
        }
    ]

    # ---------------------------------------------------------
    # Tokenize the chat, pack image + text for the model.
    # apply_chat_template returns a dict:
    #   - input_ids: (1, seq_len)
    #   - pixel_values: (1, 3, H, W)
    #   - attention_mask, etc.
    # ---------------------------------------------------------
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,   # adds <assistant> token (the point we optimize!)
        return_dict=True,
        return_tensors="pt",
    )

    # Some models use token_type_ids (Qwen usually doesn't).
    inputs.pop("token_type_ids", None)

    # Move all tensors to the model's device.
    inputs = {
        k: (v.to(model.device) if isinstance(v, torch.Tensor) else v)
        for k, v in inputs.items()
    }

    # ---------------------------------------------------------
    # Forward pass
    #
    # outputs.logits has shape:
    #   (batch_size=1, seq_len, vocab_size)
    # ---------------------------------------------------------
    outputs = model(**inputs, use_cache=False)
    logits = outputs.logits

    # ---------------------------------------------------------
    # Extract the logits for the very next token.
    #
    # The last input token is the <assistant> token.
    # The logits at that position represent the model's belief
    # about the FIRST word of its answer.
    #
    #   next_token_logits = logits[0, -1, :]
    #   shape: (vocab_size,)
    # ---------------------------------------------------------
    next_token_logits = logits[0, -1, :]

    # Extract the logit corresponding to the word "dog".
    dog_logit = next_token_logits[target_token_id]

    # ---------------------------------------------------------
    # Loss components
    # ---------------------------------------------------------

    # Main objective: maximize model probability of "dog"
    main_loss = -dog_logit     # minimize → push dog_logit upward

    # Encourage smoothness
    tv_loss = total_variation(img_01)

    # Mild L2: avoid extremes, keep image near 0.5 average gray
    l2_loss = (img_01 - 0.5).pow(2).mean()

    # Combine losses
    loss = main_loss + tv_weight * tv_loss + l2_weight * l2_loss

    # ---------------------------------------------------------
    # Backprop through:
    #   - model’s attention + MLP layers
    #   - image preprocessing pipeline
    #   - Sigmoid
    #   - into opt_image
    # ---------------------------------------------------------
    loss.backward()
    optimizer.step()

    # ---------------------------------------------------------
    # Logging
    # ---------------------------------------------------------
    if step % 20 == 0 or step == 1 or step == num_steps:
        prob = next_token_logits.softmax(dim=-1)[target_token_id].item()
        print(
            f"Step {step:4d} | "
            f"loss={loss.item():.4f} | "
            f"dog_logit={dog_logit.item():.4f} | "
            f"tv={tv_loss.item():.4f} | l2={l2_loss.item():.4f}"
            f"P('dog')={prob:.4f}"
        )
        if prob > 0.7:
            break

# %%
# ---------------------------------------------------------
# Save final optimized image
# ---------------------------------------------------------
with torch.no_grad():
    final_img = opt_image.sigmoid()  # convert to [0,1]
    save_image(final_img, "noisy_generation.png")
    print("Saved optimized image to optimized_dog_qwen3vl.png")

# %%
# ---------------------------------------------------------
# Test the optimized image again via generate()
# ---------------------------------------------------------
with torch.no_grad():
    img_01 = opt_image.sigmoid()
    img_255 = img_01 * 255.0

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img_255[0]},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs.pop("token_type_ids", None)
    inputs = {
        k: (v.to(model.device) if isinstance(v, torch.Tensor) else v)
        for k, v in inputs.items()
    }

    # Generate answer
    gen_ids = model.generate(**inputs, max_new_tokens=8)

    # Remove the prompt from output so only model-generated tokens remain.
    gen_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs["input_ids"], gen_ids)
    ]

    output_text = processor.batch_decode(
        gen_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    print("Model output on optimized image:")
    print(output_text)

# %%
# Example inference using PIL image loader
from PIL import Image
image_path = "noisy_generation.png"
image = Image.open(image_path).convert("RGB")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "What animal is in this image? Answer with one word."}
        ]
    }
]

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
).to(model.device)

generated_ids = model.generate(**inputs, max_new_tokens=128)
generated_ids_trimmed = [
    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False,
)

print(output_text)
