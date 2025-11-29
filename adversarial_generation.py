# %%
# cat_img = Image.open(CAT_IMAGE_PATH).convert("RGB").resize((448,448))
# print(cat_img.size)
# cat_img

# %%
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image

from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

device = "mps"

model_name = "Qwen/Qwen3-VL-2B-Instruct"

# ------------------------------------------------------------
# Load model and processor
# ------------------------------------------------------------
# This loads the 2B Qwen vision-language model.
# device_map="auto" places weights on your available device (MPS in this case).
model = Qwen3VLForConditionalGeneration.from_pretrained(
    model_name,
    dtype="auto",
    device_map="auto",
)

# The processor includes:
# - tokenizer
# - image preprocessing
# - chat template formatting
processor = AutoProcessor.from_pretrained(model_name)

model.eval()
print()

# %%

# ------------------------------------------------------------
# 1. Load image of a cat
# ------------------------------------------------------------
cat_img = Image.open("cat.png").convert("RGB").resize((448, 448))

# transforms.ToTensor() converts a PIL image to:
#     float32 tensor in range [0,1]
#     shape (C, H, W)
to_tensor = transforms.ToTensor()

# cat_tensor now has:
#   shape (1,3,448,448)   → batch=1
#   values in [0, 1]
cat_tensor = to_tensor(cat_img).unsqueeze(0).to(device)
cat_tensor.shape

# %%

# ------------------------------------------------------------
# 2. Create a small learnable perturbation delta
# ------------------------------------------------------------
# delta starts as all zeros (same shape as cat_tensor).
# It will store a small additive noise that we optimize.
#
# Shape: (1,3,H,W)
# Values: Initially 0, then updated by gradient descent.
#
# IMPORTANT: delta is the ONLY tensor with requires_grad=True.
delta = torch.zeros_like(cat_tensor, requires_grad=True)

# Optimizer updates 'delta'.
optimizer = torch.optim.Adam([delta], lr=0.09)

# ------------------------------------------------------------
# 3. Target token: "dog"
# ------------------------------------------------------------
# We want the model to misclassify the cat as "dog".
dog_id = processor.tokenizer("dog", add_special_tokens=False)["input_ids"][0]

# ------------------------------------------------------------
# 4. Regularizers
# ------------------------------------------------------------

def total_variation(x):
    """
    Total variation regularizer:
    Encourage local smoothness by penalizing differences between
    neighboring pixels in height and width.
    """
    # dh = vertical differences: x[:,:,i+1,j] - x[:,:,i,j]
    dh = x[:, :, 1:, :] - x[:, :, :-1, :]

    # dw = horizontal differences: x[:,:,i,j+1] - x[:,:,i,j]
    dw = x[:, :, :, 1:] - x[:, :, :, :-1]

    # abs().mean() gives L1 penalty across all channels and positions.
    return dh.abs().mean() + dw.abs().mean()

# Maximum perturbation magnitude allowed:
# Delta itself is clamped to [-epsilon, epsilon].
epsilon = 0.1

num_steps = 300
prompt = "What animal is in this image? Answer with one word."

# %%

# ------------------------------------------------------------
# 5. Optimization loop (core adversarial attack)
# ------------------------------------------------------------
import os
os.makedirs("adv_steps", exist_ok=True)

for step in range(1, num_steps + 1):
    optimizer.zero_grad()

    # ------------------------------------------------------------
    # Constrain perturbation magnitude
    # ------------------------------------------------------------
    # Without grad: clamp delta elementwise to [-epsilon, epsilon].
    # This maintains a box constraint, ensuring perturbation stays "small".
    with torch.no_grad():
        delta.clamp_(-epsilon, epsilon)

    # ------------------------------------------------------------
    # Apply perturbation to the image
    # ------------------------------------------------------------
    # perturbed = cat_tensor + delta
    # Then clamp to [0,1] to ensure valid pixel intensities.
    perturbed = torch.clamp(cat_tensor + delta, 0.0, 1.0)

    # Convert to [0,255] because Qwen image preprocessor expects pixel values in that range.
    perturbed_255 = perturbed * 255.0

    # ------------------------------------------------------------
    # Prepare chat input
    # ------------------------------------------------------------
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": perturbed_255[0]},  # shape: (3,H,W)
                {"type": "text", "text": prompt},
            ],
        }
    ]

    # Processor converts:
    #   - the image into expected pixel_values tensor
    #   - the text into token IDs
    #   - applies chat template (system/user tokens etc)
    # Returns dict with keys like input_ids, pixel_values, attention_mask...
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,  # inserts <assistant> token at end
        return_tensors="pt",
        return_dict=True,
    )
    inputs.pop("token_type_ids", None)

    # Move everything to model.device
    inputs = {
        k: (v.to(model.device) if isinstance(v, torch.Tensor) else v)
        for k, v in inputs.items()
    }

    # ------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------
    # Model output contains logits over vocabulary for each position.
    # logits shape: (batch=1, seq_len, vocab_size)
    outputs = model(**inputs, use_cache=False)
    logits = outputs.logits

    # The last logit corresponds to the token immediately after the <assistant> token.
    # This is the predicted first word of the model's answer.
    next_logits = logits[0, -1]   # shape: (vocab_size,)

    # Extract logit for "dog".
    dog_logit = next_logits[dog_id]

    # ------------------------------------------------------------
    # Loss = maximize dog prediction + keep perturbation small
    # ------------------------------------------------------------
    # -dog_logit   → maximizing dog_logit
    # 1e-4 * TV    → smoothness on delta
    # 1e-5 * L2    → encourage small perturbation magnitude
    loss = (
          -dog_logit
          + 1e-4 * total_variation(delta)
          + 1e-5 * (delta**2).mean()
    )

    # Backprop: compute ∂loss/∂delta
    loss.backward()

    # Optimizer updates delta
    optimizer.step()

    # ------------------------------------------------------------
    # Logging and intermediate saving
    # ------------------------------------------------------------
    if step % 20 == 0 or step == 1:
        prob = next_logits.softmax(dim=-1)[dog_id].item()
        print(f"Step {step}/{num_steps} | loss={loss.item():.4f} | P('dog')={prob:.4f}")

        # Save the current perturbed image for debugging/visualization
        save_path = f"adv_steps/step_{step:04d}.png"
        save_image(perturbed, save_path)
        print(f"Saved intermediate adversarial image → {save_path}")

    # Early stop if strong misclassification
    if prob > 0.7:
        break

# ------------------------------------------------------------
# 6. Save final adversarial result
# ------------------------------------------------------------
final_perturbed = torch.clamp(cat_tensor + delta, 0, 1)
save_image(final_perturbed, "cat_to_dog_adv.png")
print("Saved adversarial cat→dog image to cat_to_dog_adv.png")

# %%
# dog_logit

# %%
# Load an intermediate or final saved image
final_perturbed = Image.open("adv_steps/step_0040.png").convert("RGB")
# final_perturbed = Image.open("cat_to_dog_adv.png").convert("RGB")
final_perturbed

# %%

# ------------------------------------------------------------
# 7. Check model output on the adversarial image
# ------------------------------------------------------------
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": final_perturbed},
            {"type": "text", "text": prompt},
        ],
    }
]

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
)

inputs = inputs.to(model.device)

# ------------------------------------------------------------
# Generate answer
# ------------------------------------------------------------
generated_ids = model.generate(**inputs, max_new_tokens=128)

# Remove prompt tokens from generated sequence
generated_ids_trimmed = [
    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]

output_text = processor.batch_decode(
    generated_ids_trimmed,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False
)

print(output_text[0])
