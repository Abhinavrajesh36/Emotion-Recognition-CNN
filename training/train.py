# # import os
# # import torch
# # import torch.nn as nn
# # from torch.utils.data import DataLoader, WeightedRandomSampler
# # from torch.cuda.amp import autocast, GradScaler
# # import pandas as pd
# # from collections import Counter

# # from datasets.emotion_dataset import EmotionDataset, LABEL2IDX
# # from models.emotion_net import ScratchEmotionNet

# # TRAIN_CSV = "data/train_metadata.csv"
# # VAL_CSV = "data/val_metadata.csv"
# # BATCH_SIZE = 128
# # EPOCHS = 35
# # LR = 3e-4
# # IMG_SIZE = 112
# # DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# # NUM_CLASSES = 7
# # SAVE_PATH = "checkpoints/emotion_net_best.pt"

# # os.makedirs("checkpoints", exist_ok=True)

# # def make_weighted_sampler(csv_file):
# #     df = pd.read_csv(csv_file)
# #     counts = Counter(df["label"].tolist())
# #     weights = [1.0 / counts[label] for label in df["label"].tolist()]
# #     return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

# # def evaluate(model, loader, criterion):
# #     model.eval()
# #     total_loss = 0.0
# #     total = 0
# #     correct = 0
# #     with torch.no_grad():
# #         for x, y in loader:
# #             x, y = x.to(DEVICE), y.to(DEVICE)
# #             logits = model(x, y)
# #             loss = criterion(logits, y)
# #             total_loss += loss.item() * x.size(0)
# #             pred = logits.argmax(dim=1)
# #             correct += (pred == y).sum().item()
# #             total += x.size(0)
# #     return total_loss / total, correct / total

# # def main():
# #     train_ds = EmotionDataset(TRAIN_CSV, train=True, img_size=IMG_SIZE)
# #     val_ds = EmotionDataset(VAL_CSV, train=False, img_size=IMG_SIZE)

# #     sampler = make_weighted_sampler(TRAIN_CSV)
# #     train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=4, pin_memory=True)
# #     val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

# #     model = ScratchEmotionNet(num_classes=NUM_CLASSES).to(DEVICE)
# #     optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
# #     scheduler = torch.optim.lr_scheduler.OneCycleLR(
# #         optimizer,
# #         max_lr=LR,
# #         epochs=EPOCHS,
# #         steps_per_epoch=len(train_loader),
# #         pct_start=0.15
# #     )
# #     criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
# #     scaler = GradScaler(enabled=(DEVICE == "cuda"))

# #     best_acc = 0.0

# #     for epoch in range(EPOCHS):
# #         model.train()
# #         running_loss = 0.0
# #         running_total = 0
# #         running_correct = 0

# #         for x, y in train_loader:
# #             x, y = x.to(DEVICE), y.to(DEVICE)
# #             optimizer.zero_grad(set_to_none=True)

# #             with autocast(enabled=(DEVICE == "cuda")):
# #                 logits = model(x, y)
# #                 loss = criterion(logits, y)

# #             scaler.scale(loss).backward()
# #             scaler.step(optimizer)
# #             scaler.update()
# #             scheduler.step()

# #             running_loss += loss.item() * x.size(0)
# #             pred = logits.argmax(dim=1)
# #             running_correct += (pred == y).sum().item()
# #             running_total += x.size(0)

# #         train_loss = running_loss / running_total
# #         train_acc = running_correct / running_total
# #         val_loss, val_acc = evaluate(model, val_loader, criterion)

# #         print(f"Epoch {epoch+1}/{EPOCHS} | "
# #               f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
# #               f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

# #         if val_acc > best_acc:
# #             best_acc = val_acc
# #             torch.save({
# #                 "model_state_dict": model.state_dict(),
# #                 "label2idx": LABEL2IDX
# #             }, SAVE_PATH)
# #             print(f"Saved best model to {SAVE_PATH}")

# # if __name__ == "__main__":
# #     main()


# import os
# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader, WeightedRandomSampler
# from torch.cuda.amp import autocast, GradScaler
# import pandas as pd
# from collections import Counter

# from datasets.emotion_dataset import EmotionDataset, LABEL2IDX
# from models.emotion_net import ScratchEmotionNet

# TRAIN_CSV = r"C:\Users\Abhinav\Desktop\emotion-recognition-project\training\datasets\train_metadata.csv"

# BATCH_SIZE = 128
# EPOCHS = 35
# LR = 3e-4
# IMG_SIZE = 112
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# NUM_CLASSES = 7
# SAVE_PATH = "checkpoints/emotion_net_best.pt"

# os.makedirs("checkpoints", exist_ok=True)

# def make_weighted_sampler(csv_file):
#     df = pd.read_csv(csv_file)
#     counts = Counter(df["label"].tolist())
#     weights = [1.0 / counts[label] for label in df["label"].tolist()]
#     return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

# def main():
#     train_ds = EmotionDataset(TRAIN_CSV, train=True, img_size=IMG_SIZE)

#     sampler = make_weighted_sampler(TRAIN_CSV)

#     train_loader = DataLoader(
#         train_ds,
#         batch_size=BATCH_SIZE,
#         sampler=sampler,
#         num_workers=4,
#         pin_memory=True
#     )

#     model = ScratchEmotionNet(num_classes=NUM_CLASSES).to(DEVICE)

#     optimizer = torch.optim.AdamW(
#         model.parameters(),
#         lr=LR,
#         weight_decay=1e-4
#     )

#     scheduler = torch.optim.lr_scheduler.OneCycleLR(
#         optimizer,
#         max_lr=LR,
#         epochs=EPOCHS,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.15
#     )

#     criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

#     scaler = GradScaler(enabled=(DEVICE == "cuda"))

#     best_acc = 0.0

#     for epoch in range(EPOCHS):

#         model.train()

#         running_loss = 0.0
#         running_total = 0
#         running_correct = 0

#         for x, y in train_loader:

#             x, y = x.to(DEVICE), y.to(DEVICE)

#             optimizer.zero_grad(set_to_none=True)

#             with autocast(enabled=(DEVICE == "cuda")):
#                 logits = model(x, y)
#                 loss = criterion(logits, y)

#             scaler.scale(loss).backward()
#             scaler.step(optimizer)
#             scaler.update()

#             scheduler.step()

#             running_loss += loss.item() * x.size(0)

#             pred = logits.argmax(dim=1)

#             running_correct += (pred == y).sum().item()

#             running_total += x.size(0)

#         train_loss = running_loss / running_total
#         train_acc = running_correct / running_total

#         print(
#             f"Epoch {epoch+1}/{EPOCHS} | "
#             f"train_loss={train_loss:.4f} "
#             f"train_acc={train_acc:.4f}"
#         )

#         if train_acc > best_acc:
#             best_acc = train_acc

#             torch.save(
#                 {
#                     "model_state_dict": model.state_dict(),
#                     "label2idx": LABEL2IDX
#                 },
#                 SAVE_PATH
#             )

#             print(f"Saved best model to {SAVE_PATH}")

# if __name__ == "__main__":
#     main()

# import os
# import torch
# import torch.nn as nn
# import pandas as pd

# from collections import Counter
# from sklearn.model_selection import train_test_split

# from torch.utils.data import (
#     DataLoader,
#     WeightedRandomSampler,
#     Subset
# )

# from torch.amp import autocast, GradScaler

# from datasets.emotion_dataset import EmotionDataset, LABEL2IDX
# from models.emotion_net import ScratchEmotionNet

# # =========================================================
# # CONFIG
# # =========================================================

# TRAIN_CSV = r"C:\Users\Abhinav\Desktop\emotion-recognition-project\training\datasets\train_metadata.csv"

# BATCH_SIZE = 64
# EPOCHS = 10

# # Lower LR improves stability
# LR = 1e-4

# IMG_SIZE = 112

# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# NUM_CLASSES = 7

# SAVE_PATH = "checkpoints/emotion_net_best.pt"

# EARLY_STOPPING_PATIENCE = 7

# os.makedirs("checkpoints", exist_ok=True)

# # =========================================================
# # WEIGHTED SAMPLER
# # =========================================================

# def make_weighted_sampler(df):

#     counts = Counter(df["label"].tolist())

#     weights = [
#         1.0 / counts[label]
#         for label in df["label"].tolist()
#     ]

#     return WeightedRandomSampler(
#         weights,
#         num_samples=len(weights),
#         replacement=True
#     )

# # =========================================================
# # EVALUATE
# # =========================================================

# def evaluate(model, loader, criterion):

#     model.eval()

#     total_loss = 0.0
#     total = 0
#     correct = 0

#     with torch.no_grad():

#         for x, y in loader:

#             x = x.to(DEVICE)
#             y = y.to(DEVICE)

#             with autocast(device_type="cuda", enabled=(DEVICE == "cuda")):

#                 logits = model(x, y)

#                 loss = criterion(logits, y)

#             total_loss += loss.item() * x.size(0)

#             pred = logits.argmax(dim=1)

#             correct += (pred == y).sum().item()

#             total += x.size(0)

#     return total_loss / total, correct / total

# # =========================================================
# # MAIN
# # =========================================================

# def main():

#     full_df = pd.read_csv(TRAIN_CSV)

#     train_idx, val_idx = train_test_split(
#         list(range(len(full_df))),
#         test_size=0.15,
#         stratify=full_df["label"],
#         random_state=42
#     )

#     train_ds_full = EmotionDataset(
#         TRAIN_CSV,
#         train=True,
#         img_size=IMG_SIZE
#     )

#     val_ds_full = EmotionDataset(
#         TRAIN_CSV,
#         train=False,
#         img_size=IMG_SIZE
#     )

#     train_ds = Subset(train_ds_full, train_idx)

#     val_ds = Subset(val_ds_full, val_idx)

#     train_df = full_df.iloc[train_idx]

#     sampler = make_weighted_sampler(train_df)

#     train_loader = DataLoader(
#         train_ds,
#         batch_size=BATCH_SIZE,
#         sampler=sampler,
#         num_workers=4,
#         pin_memory=True
#     )

#     val_loader = DataLoader(
#         val_ds,
#         batch_size=BATCH_SIZE,
#         shuffle=False,
#         num_workers=4,
#         pin_memory=True
#     )

#     model = ScratchEmotionNet(
#         num_classes=NUM_CLASSES
#     ).to(DEVICE)

#     optimizer = torch.optim.AdamW(
#         model.parameters(),
#         lr=LR,
#         weight_decay=1e-3
#     )

#     scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
#         optimizer,
#         T_max=EPOCHS
#     )

#     criterion = nn.CrossEntropyLoss(
#         label_smoothing=0.1
#     )

#     scaler = GradScaler(
#         "cuda",
#         enabled=(DEVICE == "cuda")
#     )

#     best_val_acc = 0.0

#     early_stop_counter = 0

#     # =====================================================
#     # TRAIN LOOP
#     # =====================================================

#     for epoch in range(EPOCHS):

#         model.train()

#         running_loss = 0.0
#         running_correct = 0
#         running_total = 0

#         for x, y in train_loader:

#             x = x.to(DEVICE)
#             y = y.to(DEVICE)

#             optimizer.zero_grad(set_to_none=True)

#             with autocast(
#                 device_type="cuda",
#                 enabled=(DEVICE == "cuda")
#             ):

#                 logits = model(x, y)

#                 loss = criterion(logits, y)

#             scaler.scale(loss).backward()

#             # Prevent exploding gradients
#             scaler.unscale_(optimizer)

#             torch.nn.utils.clip_grad_norm_(
#                 model.parameters(),
#                 max_norm=1.0
#             )

#             scaler.step(optimizer)

#             scaler.update()

#             running_loss += loss.item() * x.size(0)

#             pred = logits.argmax(dim=1)

#             running_correct += (pred == y).sum().item()

#             running_total += x.size(0)

#         scheduler.step()

#         train_loss = running_loss / running_total

#         train_acc = running_correct / running_total

#         val_loss, val_acc = evaluate(
#             model,
#             val_loader,
#             criterion
#         )

#         print(
#             f"Epoch {epoch+1}/{EPOCHS} | "
#             f"train_loss={train_loss:.4f} | "
#             f"train_acc={train_acc:.4f} | "
#             f"val_loss={val_loss:.4f} | "
#             f"val_acc={val_acc:.4f}"
#         )

#         # =================================================
#         # SAVE BEST MODEL
#         # =================================================

#         if val_acc > best_val_acc:

#             best_val_acc = val_acc

#             early_stop_counter = 0

#             torch.save(
#                 {
#                     "model_state_dict": model.state_dict(),
#                     "label2idx": LABEL2IDX
#                 },
#                 SAVE_PATH
#             )

#             print(f"Saved Best Model -> {SAVE_PATH}")

#         else:

#             early_stop_counter += 1

#             print(
#                 f"No improvement "
#                 f"({early_stop_counter}/{EARLY_STOPPING_PATIENCE})"
#             )

#         # =================================================
#         # EARLY STOPPING
#         # =================================================

#         if early_stop_counter >= EARLY_STOPPING_PATIENCE:

#             print("\nEarly stopping triggered.")

#             break

#     print(f"\nBest Validation Accuracy: {best_val_acc:.4f}")

# # =========================================================
# # RUN
# # =========================================================

# if __name__ == "__main__":
#     main()

import os
import torch
import torch.nn as nn
import pandas as pd

from collections import Counter

from sklearn.model_selection import train_test_split

from torch.utils.data import (
    DataLoader,
    WeightedRandomSampler,
    Subset
)

from torch.amp import autocast, GradScaler

from datasets.emotion_dataset import EmotionDataset, LABEL2IDX
from models.emotion_net import ScratchEmotionNet

# =========================================================
# CONFIG
# =========================================================

TRAIN_CSV = r"C:\Users\Abhinav\Desktop\emotion-recognition-project\training\datasets\train_metadata.csv"

BATCH_SIZE = 64

EPOCHS = 25

LR = 1e-4

IMG_SIZE = 112

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_CLASSES = 7

SAVE_PATH = "checkpoints/emotion_net_best.pt"

EARLY_STOPPING_PATIENCE = 7

os.makedirs("checkpoints", exist_ok=True)

# =========================================================
# WEIGHTED SAMPLER
# =========================================================

def make_weighted_sampler(df):

    counts = Counter(df["label"].tolist())

    weights = [
        1.0 / counts[label]
        for label in df["label"].tolist()
    ]

    return WeightedRandomSampler(
        weights,
        num_samples=len(weights),
        replacement=True
    )

# =========================================================
# EVALUATE
# =========================================================

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():

        for x, y in loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            with autocast(
                device_type="cuda",
                enabled=(DEVICE == "cuda")
            ):

                # FIXED
                logits = model(x)

                loss = criterion(logits, y)

            total_loss += loss.item() * x.size(0)

            preds = logits.argmax(dim=1)

            total_correct += (preds == y).sum().item()

            total_samples += x.size(0)

    avg_loss = total_loss / total_samples

    avg_acc = total_correct / total_samples

    return avg_loss, avg_acc

# =========================================================
# MAIN
# =========================================================

def main():

    print(f"\nUsing Device: {DEVICE}")

    # =====================================================
    # LOAD CSV
    # =====================================================

    full_df = pd.read_csv(TRAIN_CSV)

    # =====================================================
    # TRAIN / VAL SPLIT
    # =====================================================

    train_idx, val_idx = train_test_split(
        list(range(len(full_df))),
        test_size=0.15,
        stratify=full_df["label"],
        random_state=42
    )

    # =====================================================
    # DATASETS
    # =====================================================

    train_ds_full = EmotionDataset(
        TRAIN_CSV,
        train=True,
        img_size=IMG_SIZE
    )

    val_ds_full = EmotionDataset(
        TRAIN_CSV,
        train=False,
        img_size=IMG_SIZE
    )

    train_ds = Subset(train_ds_full, train_idx)

    val_ds = Subset(val_ds_full, val_idx)

    # =====================================================
    # SAMPLER
    # =====================================================

    train_df = full_df.iloc[train_idx]

    sampler = make_weighted_sampler(train_df)

    # =====================================================
    # DATALOADERS
    # =====================================================

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # =====================================================
    # MODEL
    # =====================================================

    model = ScratchEmotionNet(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    # =====================================================
    # OPTIMIZER
    # =====================================================

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-3
    )

    # =====================================================
    # SCHEDULER
    # =====================================================

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    # =====================================================
    # LOSS
    # =====================================================

    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.1
    )

    # =====================================================
    # MIXED PRECISION
    # =====================================================

    scaler = GradScaler(
        "cuda",
        enabled=(DEVICE == "cuda")
    )

    # =====================================================
    # EARLY STOPPING
    # =====================================================

    best_val_acc = 0.0

    early_stop_counter = 0

    # =====================================================
    # TRAIN LOOP
    # =====================================================

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for x, y in train_loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            with autocast(
                device_type="cuda",
                enabled=(DEVICE == "cuda")
            ):

                # FIXED
                logits = model(x)

                loss = criterion(logits, y)

            scaler.scale(loss).backward()

            # Gradient clipping
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            scaler.step(optimizer)

            scaler.update()

            running_loss += loss.item() * x.size(0)

            preds = logits.argmax(dim=1)

            running_correct += (preds == y).sum().item()

            running_total += x.size(0)

        scheduler.step()

        train_loss = running_loss / running_total

        train_acc = running_correct / running_total

        val_loss, val_acc = evaluate(
            model,
            val_loader,
            criterion
        )

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f}"
        )

        # =================================================
        # SAVE BEST MODEL
        # =================================================

        if val_acc > best_val_acc:

            best_val_acc = val_acc

            early_stop_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "label2idx": LABEL2IDX
                },
                SAVE_PATH
            )

            print(f"Saved Best Model -> {SAVE_PATH}")

        else:

            early_stop_counter += 1

            print(
                f"No improvement "
                f"({early_stop_counter}/{EARLY_STOPPING_PATIENCE})"
            )

        # =================================================
        # EARLY STOPPING
        # =================================================

        if early_stop_counter >= EARLY_STOPPING_PATIENCE:

            print("\nEarly stopping triggered.")

            break

    print(f"\nBest Validation Accuracy: {best_val_acc:.4f}")

# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":
    main()