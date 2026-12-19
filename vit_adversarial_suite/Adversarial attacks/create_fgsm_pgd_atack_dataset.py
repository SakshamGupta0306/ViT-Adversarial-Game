import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import os

# ==========================================
# 1. ATTACKER CLASS
# ==========================================
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD  = [0.229, 0.224, 0.225]

class ViTAttacker:
    def __init__(self, model, epsilon=0.03, alpha=0.01, iterations=10):
        self.model      = model
        self.epsilon    = epsilon
        self.alpha      = alpha
        self.iterations = iterations
        # FIX BUG-3: normalisation lives here so pgd() always pre-processes correctly
        self._norm = transforms.Normalize(NORM_MEAN, NORM_STD)

    def pgd(self, images, labels):
        """
        images : raw float tensor in [0, 1]  — NOT pre-normalised
        labels : long tensor
        returns: adversarial tensor in [0, 1] — NOT normalised
        """
        # FIX: use detach().clone() instead of .data to avoid shared storage
        original_images  = images.detach().clone()
        perturbed_images = images.detach().clone()

        for _ in range(self.iterations):
            perturbed_images.requires_grad_(True)
            # FIX BUG-3: normalise before passing to model
            outputs = self.model(self._norm(perturbed_images))
            loss    = F.cross_entropy(outputs, labels)

            self.model.zero_grad()
            loss.backward()

            with torch.no_grad():
                adv_images       = perturbed_images + self.alpha * perturbed_images.grad.sign()
                eta              = torch.clamp(adv_images - original_images,
                                               min=-self.epsilon, max=self.epsilon)
                # clamp to [0,1] is correct here because perturbed is raw pixel space
                perturbed_images = torch.clamp(original_images + eta, 0.0, 1.0).detach()

        return perturbed_images  # raw [0,1]


# ==========================================
# 2. CONFIGURATION (constants only — no side-effects at module level)
# ==========================================
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLEAN_DATA_DIR = "./clean_balanced_dataset_3000"
ADV_DATA_DIR   = "./fgsm&pgd"
MODEL_PATH     = "./age_vit_baseline_model.pth"


# ==========================================
# 3. MAIN — everything that touches disk or
#    loads data/models is inside this guard
# ==========================================
if __name__ == "__main__":

    # Directories
    for cls in ["Adult", "Child"]:
        os.makedirs(os.path.join(ADV_DATA_DIR, cls), exist_ok=True)

    # Transform: raw [0,1] — normalisation is handled inside ViTAttacker
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    clean_dataset = datasets.ImageFolder(CLEAN_DATA_DIR, transform=transform)
    loader        = DataLoader(clean_dataset, batch_size=1, shuffle=False)

    from create_hybrid_delta_potential_well_qpso_dataset import load_trained_model
    model = load_trained_model(MODEL_PATH).to(DEVICE)
    model.eval()

    attacker = ViTAttacker(model, epsilon=0.03, iterations=20)

    # ==========================================
    # 4. GENERATION LOOP & ASR CALCULATION
    # ==========================================
    total_images  = 0
    fooled_images = 0
    norm          = transforms.Normalize(NORM_MEAN, NORM_STD)

    print(f"🚀 Generating adversarial dataset in {ADV_DATA_DIR}...")

    for i, (image, label) in enumerate(loader):
        image, label = image.to(DEVICE), label.to(DEVICE)
        class_name   = clean_dataset.classes[label.item()]

        # image is raw [0,1]; pgd handles normalisation internally
        adv_image = attacker.pgd(image, label)

        # FIX BUG-3: normalise before model inference
        with torch.no_grad():
            output = model(norm(adv_image))
            pred   = output.argmax(dim=1)
            if pred != label:
                fooled_images += 1

        save_path = os.path.join(ADV_DATA_DIR, class_name, f"adv_{i}.png")
        save_image(adv_image, save_path)

        total_images += 1
        if i % 100 == 0:
            print(f"Processed {i}/{len(clean_dataset)} images...")

    # ==========================================
    # 5. FINAL METRICS
    # ==========================================
    asr = (fooled_images / total_images) * 100

    print("\n" + "=" * 30)
    print("ADVERSARIAL DATASET COMPLETE")
    print(f"Total Images Processed : {total_images}")
    print(f"Successfully Fooled    : {fooled_images}")
    print(f"ASR                    : {asr:.2f}%")
    print("=" * 30)