"""Oxford-IIIT Pet. Compare ORB visual words with two DenseNet-121 runs."""

import argparse
from pathlib import Path
import numpy as np


def make_histogram(descriptors, kmeans_model, k):
    if descriptors is None or len(descriptors) == 0:  # Empty image
        return np.zeros(k)

    words = kmeans_model.predict(descriptors)

    hist = np.zeros(k)
    for w in words:
        hist[w] += 1

    if hist.sum() > 0:
        hist = hist / hist.sum()
    return hist


def run(dataset_dir, out, epochs, workers, download):
    import matplotlib.pyplot as plt
    import cv2
    import torch
    import torch.nn as nn
    import torchvision.transforms as transforms
    import torchvision.datasets as datasets
    import torchvision.models as models
    from torch.utils.data import DataLoader, Subset
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        ConfusionMatrixDisplay,
    )
    import random

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    out.mkdir(parents=True, exist_ok=False)

    # Use CUDA when available.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("using device:", device)

    # Data Exploration and Preprocessing

    # Only the first run needs --download.
    # transform used to resize images to the same size
    basic_transform = transforms.Compose(
        [transforms.Resize((224, 224)), transforms.ToTensor()]
    )

    # loads trainval split and test split
    trainval_data = datasets.OxfordIIITPet(
        root=str(dataset_dir),
        split="trainval",
        download=download,
        transform=basic_transform,
    )
    test_data = datasets.OxfordIIITPet(
        root=str(dataset_dir),
        split="test",
        download=download,
        transform=basic_transform,
    )

    print("number of trainval images:", len(trainval_data))
    print("number of test images:", len(test_data))
    print("number of classes:", len(trainval_data.classes))
    print("first 5 class names:", trainval_data.classes[:5])

    class_names = trainval_data.classes

    class_examples = {}  # Dictionary which stores one index per image
    for i in range(len(trainval_data)):
        label = trainval_data[i][1]
        if label not in class_examples:
            class_examples[label] = i
        if all(k in class_examples for k in range(12)):
            break

    # plots
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    axes = axes.flatten()

    for i in range(12):
        img, label = trainval_data[class_examples[i]]
        img_show = img.permute(1, 2, 0).numpy()
        axes[i].imshow(img_show)
        axes[i].set_title(class_names[i], fontsize=8)
        axes[i].axis("off")

    plt.suptitle("Figure 1 - Sample images from 12 classes")
    plt.tight_layout()
    plt.savefig(out / "figure1_samples.png")
    plt.close()

    # Stratified 80/20 training and validation split. Test stays separate.
    class_indices = {}
    for i in range(len(trainval_data)):
        label = trainval_data[i][1]
        if label not in class_indices:
            class_indices[label] = []
        class_indices[label].append(i)

    train_index = []
    val_index = []

    for label in class_indices:
        indices = class_indices[label]
        random.shuffle(indices)
        split = int(len(indices) * 0.8)
        train_index.extend(indices[:split])
        val_index.extend(indices[split:])

    print("training images:", len(train_index))
    print("validation images:", len(val_index))
    print("test images:", len(test_data))

    cnn_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),  # resize image to 224x224
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    print("transform defined")

    # Feature Extraction using ORB

    orb = cv2.ORB_create(nfeatures=500)  # Up to 500 keypoints

    def get_descriptors(dataset, index_list):
        all_desc = []  # to store desciptors
        all_labels = []  # to store class labels

        for step, i in enumerate(index_list, 1):
            img_tensor, label = dataset[i]

            # to grayscale
            img_np = (img_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

            # detection of keypoints
            keypoints, descriptors = orb.detectAndCompute(gray, None)

            if descriptors is not None:
                all_desc.append(descriptors.astype(np.float32))
            else:
                all_desc.append(None)

            all_labels.append(label)

            if step % 500 == 0:
                print(f"done {step} / {len(index_list)}")

        return all_desc, all_labels

    print("extracting training descriptors...")
    train_desc, train_labels = get_descriptors(trainval_data, train_index)
    print("done training")

    print("extracting validation descriptors...")
    val_desc, val_labels = get_descriptors(trainval_data, val_index)
    print("done validation")

    print("extracting test descriptors...")
    test_index = list(range(len(test_data)))
    test_desc, test_labels = get_descriptors(test_data, test_index)
    print("done test")

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))  # 2x4 grid subplot
    axes = axes.flatten()

    for i in range(8):
        idx = train_index[i * 30]
        img_tensor, label = trainval_data[idx]
        img_np = (img_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        kps, _ = orb.detectAndCompute(gray, None)
        img_with_kps = cv2.drawKeypoints(gray, kps, None)
        axes[i].imshow(img_with_kps, cmap="gray")
        axes[i].set_title(
            class_names[label] + "\n" + str(len(kps)) + " keypoints", fontsize=8
        )
        axes[i].axis("off")

    plt.suptitle("Figure 2 - ORB keypoints on sample images")
    plt.tight_layout()
    plt.savefig(out / "figure2_keypoints.png")
    plt.close()

    # Codebook Generation and Representation

    stacked = np.vstack([d for d in train_desc if d is not None])
    print("total descriptors:", stacked.shape[0])  # total descriptors
    print("descriptor size:", stacked.shape[1])

    K_values = [100, 300, 500]

    codebooks = {}
    train_hists = {}
    val_hists = {}
    test_hists = {}

    for K in K_values:
        print(f"\ntraining kmeans with K={K}...")
        km = MiniBatchKMeans(n_clusters=K, random_state=42, batch_size=2048, n_init=3)
        km.fit(stacked)
        codebooks[K] = km
        print("kmeans done, building histograms...")

        train_hists[K] = np.array([make_histogram(d, km, K) for d in train_desc])
        val_hists[K] = np.array([make_histogram(d, km, K) for d in val_desc])
        test_hists[K] = np.array([make_histogram(d, km, K) for d in test_desc])

        print(
            f"histogram shapes - train: {train_hists[K].shape}, val: {val_hists[K].shape}"
        )

    print("\nall done")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for i, K in enumerate(K_values):
        axes[i].bar(range(K), train_hists[K][0], color="steelblue")
        axes[i].set_title(f"K={K} visual word histogram")
        axes[i].set_xlabel("word index")
        axes[i].set_ylabel("frequency")

    plt.suptitle("Figure 3 - Example visual word histograms for one image")
    plt.tight_layout()
    plt.savefig(out / "figure3_histograms.png")
    plt.close()

    # Classification with Gradient Boosting

    # label to array
    y_train = np.array(train_labels)  # train label
    y_val = np.array(val_labels)  # validation label
    y_test = np.array(test_labels)  # test label

    results = {}  # to store result for k value

    for K in K_values:
        print(f"\n--- K = {K} ---")

        clf = GradientBoostingClassifier(
            n_estimators=30, learning_rate=0.1, max_depth=4, random_state=42
        )
        clf.fit(train_hists[K], y_train)

        preds = clf.predict(val_hists[K])

        acc = accuracy_score(y_val, preds)
        prec = precision_score(y_val, preds, average="weighted", zero_division=0)
        rec = recall_score(y_val, preds, average="weighted", zero_division=0)
        f1 = f1_score(y_val, preds, average="weighted", zero_division=0)

        results[K] = {"clf": clf, "acc": acc, "prec": prec, "rec": rec, "f1": f1}

        print("accuracy: ", round(acc, 4))
        print("precision:", round(prec, 4))
        print("recall:   ", round(rec, 4))
        print("f1 score: ", round(f1, 4))

    # to compare the k values
    print("\ncomparison of K values on validation set:")
    print(f"{'K':<6} {'Accuracy':<12} {'Precision':<12} {'Recall':<10} {'F1':<10}")
    print("-" * 50)
    for K in K_values:
        r = results[K]
        print(
            f"{K:<6} {r['acc']:<12.4f} {r['prec']:<12.4f} {r['rec']:<10.4f} {r['f1']:<10.4f}"
        )

    # k with best score
    best_K = max(K_values, key=lambda k: results[k]["f1"])
    print(f"\nbest K value is: {best_K}")

    # plot
    labels_plot = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(labels_plot))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, K in enumerate(K_values):
        vals = [
            results[K]["acc"],
            results[K]["prec"],
            results[K]["rec"],
            results[K]["f1"],
        ]
        ax.bar(x + i * w, vals, w, label=f"K={K}")

    ax.set_xticks(x + w)
    ax.set_xticklabels(labels_plot)
    ax.set_ylim(0, 1)
    ax.set_ylabel("score")
    ax.set_title("Figure 4 - Gradient Boosting results for different K values")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out / "figure4_gb_comparison.png")
    plt.close()

    # retraining the best model
    print(f"retraining with K={best_K} on train+val combined...")

    X_all = np.vstack([train_hists[best_K], val_hists[best_K]])
    y_all = np.concatenate([y_train, y_val])

    final_clf = GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42
    )
    final_clf.fit(X_all, y_all)

    test_preds_bovw = final_clf.predict(test_hists[best_K])

    print("\nfinal test results (BoVW + Gradient Boosting):")
    print("accuracy: ", round(accuracy_score(y_test, test_preds_bovw), 4))
    print(
        "precision:",
        round(
            precision_score(
                y_test, test_preds_bovw, average="weighted", zero_division=0
            ),
            4,
        ),
    )
    print(
        "recall:   ",
        round(
            recall_score(y_test, test_preds_bovw, average="weighted", zero_division=0),
            4,
        ),
    )
    print(
        "f1 score: ",
        round(
            f1_score(y_test, test_preds_bovw, average="weighted", zero_division=0), 4
        ),
    )

    # plot confusion matrix
    cm = confusion_matrix(y_test, test_preds_bovw)

    fig, ax = plt.subplots(figsize=(18, 16))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, xticks_rotation=90, colorbar=True)
    ax.set_title(f"Figure 5 - Confusion Matrix BoVW K={best_K} on test set")
    plt.tight_layout()
    plt.savefig(out / "figure5_confusion_bovw.png")
    plt.close()

    # Deep Learning with DenseNet-121

    BATCH = 32
    EPOCHS = epochs
    LR = 0.0001
    NUM_CLASSES = 37

    # reload the dataset with cnn normalisation transform
    cnn_trainval = datasets.OxfordIIITPet(
        root=str(dataset_dir), split="trainval", download=False, transform=cnn_transform
    )
    cnn_test_set = datasets.OxfordIIITPet(
        root=str(dataset_dir), split="test", download=False, transform=cnn_transform
    )

    # creating subsets
    cnn_train = Subset(cnn_trainval, train_index)
    cnn_val = Subset(cnn_trainval, val_index)

    train_loader = DataLoader(
        cnn_train, batch_size=BATCH, shuffle=True, num_workers=workers
    )
    val_loader = DataLoader(
        cnn_val, batch_size=BATCH, shuffle=False, num_workers=workers
    )
    test_loader = DataLoader(
        cnn_test_set, batch_size=BATCH, shuffle=False, num_workers=workers
    )

    print("data loaders ready")
    print("train batches:", len(train_loader))

    # to load densenet121 with weights
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)

    num_features = model.classifier.in_features
    model.classifier = nn.Linear(num_features, NUM_CLASSES)

    model = model.to(device)

    print("model loaded")
    print("original features going into classifier:", num_features)
    print("new output classes:", NUM_CLASSES)

    # loss function and optimizer
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    best_val_acc = -1

    print("starting training...")

    for epoch in range(EPOCHS):
        # train phase
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / len(train_loader)
        train_acc = correct / total

        # validation phase
        model.eval()
        val_loss_total = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = loss_fn(outputs, labels)
                val_loss_total += loss.item()
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_loss_total / len(val_loader)
        val_acc = val_correct / val_total

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        # to save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), out / "best_model.pth")

        print(
            f"epoch {epoch + 1}/{EPOCHS} - train loss: {train_loss:.4f} acc: {train_acc:.4f} - val loss: {val_loss:.4f} acc: {val_acc:.4f}"
        )

    print("training done. best val acc:", round(best_val_acc, 4))

    # plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(train_losses, label="train")
    ax1.plot(val_losses, label="val")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax1.set_title("loss over epochs")
    ax1.legend()

    ax2.plot(train_accs, label="train")
    ax2.plot(val_accs, label="val")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("accuracy")
    ax2.set_title("accuracy over epochs")
    ax2.legend()

    plt.suptitle("Figure 6 - DenseNet training curves (no augmentation)")
    plt.tight_layout()
    plt.savefig(out / "figure6_training_curves.png")
    plt.close()

    # load the best saved model and evaluate on test set
    model.load_state_dict(
        torch.load(out / "best_model.pth", map_location=device, weights_only=True)
    )
    model.eval()

    all_preds = []
    all_true = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_true.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_true = np.array(all_true)

    print("test results (DenseNet no augmentation):")
    print("accuracy: ", round(accuracy_score(all_true, all_preds), 4))
    print(
        "precision:",
        round(
            precision_score(all_true, all_preds, average="weighted", zero_division=0), 4
        ),
    )
    print(
        "recall:   ",
        round(
            recall_score(all_true, all_preds, average="weighted", zero_division=0), 4
        ),
    )
    print(
        "f1 score: ",
        round(f1_score(all_true, all_preds, average="weighted", zero_division=0), 4),
    )

    # plotting confusion matrix for densenet
    cm_cnn = confusion_matrix(all_true, all_preds)

    fig, ax = plt.subplots(figsize=(18, 16))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_cnn, display_labels=class_names)
    disp.plot(ax=ax, xticks_rotation=90, colorbar=True)
    ax.set_title("Figure 7 - Confusion Matrix DenseNet-121 no augmentation (test set)")
    plt.tight_layout()
    plt.savefig(out / "figure7_confusion_cnn.png")
    plt.close()

    # Data Augmentation

    # augmentation transforms
    aug_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(degrees=[0, 270]),  # continuous angle in [0, 270]
            transforms.RandomResizedCrop(224, scale=(0.8, 1.2)),  # slight scaling
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    print("augmentation transform defined")

    aug_display_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(degrees=[0, 270]),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.2)),
            transforms.ToTensor(),
        ]
    )

    aug_display_data = datasets.OxfordIIITPet(
        root=str(dataset_dir),
        split="trainval",
        download=False,
        transform=aug_display_transform,
    )

    fig, axes = plt.subplots(2, 5, figsize=(15, 7))
    sample_idx = train_index[0]

    # top row - original image
    for col in range(5):
        orig, label = trainval_data[sample_idx]
        axes[0, col].imshow(orig.permute(1, 2, 0).numpy())
        axes[0, col].set_title("original")
        axes[0, col].axis("off")

    # bottom row - augmented
    for col in range(5):
        aug, label = aug_display_data[sample_idx]
        axes[1, col].imshow(aug.permute(1, 2, 0).numpy().clip(0, 1))
        axes[1, col].set_title("augmented")
        axes[1, col].axis("off")

    plt.suptitle("Figure 8 - Original vs augmented images")
    plt.tight_layout()
    plt.savefig(out / "figure8_augmentation.png")
    plt.close()

    aug_trainval = datasets.OxfordIIITPet(
        root=str(dataset_dir), split="trainval", download=False, transform=aug_transform
    )
    aug_train_subset = Subset(aug_trainval, train_index)
    aug_val_subset = Subset(cnn_trainval, val_index)  # no augmentation on val

    aug_train_loader = DataLoader(
        aug_train_subset, batch_size=BATCH, shuffle=True, num_workers=workers
    )
    aug_val_loader = DataLoader(
        aug_val_subset, batch_size=BATCH, shuffle=False, num_workers=workers
    )

    print("augmented loaders ready")

    # train a new densenet with augmented data
    model_aug = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    model_aug.classifier = nn.Linear(model_aug.classifier.in_features, NUM_CLASSES)
    model_aug = model_aug.to(device)

    optimizer_aug = torch.optim.Adam(model_aug.parameters(), lr=LR)

    aug_train_losses = []
    aug_val_losses = []
    aug_train_accs = []
    aug_val_accs = []

    best_aug_acc = -1

    print("training with augmentation...")

    for epoch in range(EPOCHS):
        model_aug.train()
        total_loss = 0
        correct = 0
        total = 0

        for images, labels in aug_train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer_aug.zero_grad()
            outputs = model_aug(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer_aug.step()
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / len(aug_train_loader)
        train_acc = correct / total

        model_aug.eval()
        val_loss_total = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in aug_val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model_aug(images)
                loss = loss_fn(outputs, labels)
                val_loss_total += loss.item()
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_loss_total / len(aug_val_loader)
        val_acc = val_correct / val_total

        aug_train_losses.append(train_loss)
        aug_val_losses.append(val_loss)
        aug_train_accs.append(train_acc)
        aug_val_accs.append(val_acc)

        if val_acc > best_aug_acc:
            best_aug_acc = val_acc
            torch.save(model_aug.state_dict(), out / "best_model_aug.pth")

        print(
            f"epoch {epoch + 1}/{EPOCHS} - train loss: {train_loss:.4f} acc: {train_acc:.4f} - val loss: {val_loss:.4f} acc: {val_acc:.4f}"
        )

    print("done. best val acc:", round(best_aug_acc, 4))

    # test augmented model
    model_aug.load_state_dict(
        torch.load(out / "best_model_aug.pth", map_location=device, weights_only=True)
    )
    model_aug.eval()

    aug_preds = []
    aug_true = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model_aug(images)
            preds = outputs.argmax(dim=1)
            aug_preds.extend(preds.cpu().numpy())
            aug_true.extend(labels.numpy())

    aug_preds = np.array(aug_preds)
    aug_true = np.array(aug_true)

    print("test results (DenseNet WITH augmentation):")
    print("accuracy: ", round(accuracy_score(aug_true, aug_preds), 4))
    print(
        "precision:",
        round(
            precision_score(aug_true, aug_preds, average="weighted", zero_division=0), 4
        ),
    )
    print(
        "recall:   ",
        round(
            recall_score(aug_true, aug_preds, average="weighted", zero_division=0), 4
        ),
    )
    print(
        "f1 score: ",
        round(f1_score(aug_true, aug_preds, average="weighted", zero_division=0), 4),
    )

    # comparing training curves with and without augmentation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(val_losses, label="no augmentation")
    ax1.plot(aug_val_losses, label="with augmentation")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("val loss")
    ax1.set_title("validation loss comparison")
    ax1.legend()

    ax2.plot(val_accs, label="no augmentation")
    ax2.plot(aug_val_accs, label="with augmentation")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("val accuracy")
    ax2.set_title("validation accuracy comparison")
    ax2.legend()

    plt.suptitle("Figure 9 - Effect of augmentation on validation performance")
    plt.tight_layout()
    plt.savefig(out / "figure9_aug_comparison.png")
    plt.close()

    # summary of all methods
    print("=== FINAL RESULTS SUMMARY ===")
    print(f"{'Method':<28} {'Accuracy':<12} {'F1 Score'}")
    print("-" * 52)

    bovw_acc = accuracy_score(y_test, test_preds_bovw)
    bovw_f1 = f1_score(y_test, test_preds_bovw, average="weighted", zero_division=0)
    cnn_acc = accuracy_score(all_true, all_preds)
    cnn_f1 = f1_score(all_true, all_preds, average="weighted", zero_division=0)
    aug_acc = accuracy_score(aug_true, aug_preds)
    aug_f1 = f1_score(aug_true, aug_preds, average="weighted", zero_division=0)

    print(
        f"{'BoVW + GradBoost (K=' + str(best_K) + ')':<28} {bovw_acc:<12.4f} {bovw_f1:.4f}"
    )
    print(f"{'DenseNet-121 (no aug)':<28} {cnn_acc:<12.4f} {cnn_f1:.4f}")
    print(f"{'DenseNet-121 (with aug)':<28} {aug_acc:<12.4f} {aug_f1:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument(
        "--out",
        type=Path,
        default=Path("runs/pets"),
        help="A new directory for figures and checkpoints.",
    )
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument(
        "--download",
        action="store_true",
        help="Let torchvision fetch the Oxford-IIIT Pet dataset. Pretrained network weights use the PyTorch cache.",
    )
    args = p.parse_args()
    if args.epochs < 1 or args.workers < 0:
        p.error("Provide at least one epoch and a nonnegative worker count.")
    run(args.data, args.out, args.epochs, args.workers, args.download)
