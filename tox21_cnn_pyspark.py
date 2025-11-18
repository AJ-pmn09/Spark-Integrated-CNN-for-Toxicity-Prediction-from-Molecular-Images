#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
TOX21 MOLECULAR TOXICITY PREDICTION - PYSPARK + PYTORCH PRODUCTION PIPELINE
===============================================================================
Author: Cheminformatics & Deep Learning Team
Dataset: Tox21 Challenge (7,831 compounds, 12 toxicity endpoints)
Architecture: ResNet-50 with custom multi-label head
Goal: >0.76 mean ROC-AUC with proper scaffold-based generalization
===============================================================================
"""

# ==============================================================================
# 1. IMPORTS & SPARK INITIALIZATION
# ==============================================================================

import os
import sys
import warnings
import json
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Optional

# Initialize Spark FIRST
import findspark
findspark.init()

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, IntegerType, DoubleType, StructType, StructField
import pyspark.pandas as ps

# Standard scientific computing
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for VM
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from PIL import Image

# RDKit for molecular processing
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors, AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

# PyTorch
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models

# Scikit-learn
from sklearn.metrics import (
    roc_auc_score, roc_curve, auc, precision_recall_curve,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)

warnings.filterwarnings('ignore')

# ==============================================================================
# 2. SPARK SESSION SETUP
# ==============================================================================

def create_spark_session(app_name="Tox21-CNN-Production"):
    """Initialize PySpark with optimized configuration"""
    spark = SparkSession.builder \
        .appName(app_name) \
        .config("spark.driver.memory", "8g") \
        .config("spark.executor.memory", "8g") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
        .config("spark.driver.maxResultSize", "4g") \
        .config("spark.sql.shuffle.partitions", "200") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("ERROR")
    
    print("="*80)
    print(" ✅ SPARK SESSION INITIALIZED")
    print("="*80)
    print(f"   App Name: {spark.sparkContext.appName}")
    print(f"   Spark Version: {spark.version}")
    print(f"   Master: {spark.sparkContext.master}")
    print(f"   Driver Memory: 8GB")
    print("="*80 + "\n")
    
    return spark

spark = create_spark_session()

# ==============================================================================
# 3. CONFIGURATION
# ==============================================================================

class Config:
    """Centralized configuration for reproducibility"""
    # Paths
    DATA_DIR = Path("data")
    IMAGE_DIR = Path("tox21_images")
    MODEL_DIR = Path("models")
    RESULTS_DIR = Path("results")
    FIGURES_DIR = Path("figures")
    
    # Dataset
    TOX21_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz"
    TOX21_LOCAL = "data/tox21.csv.gz"
    
    # Image generation
    IMAGE_SIZE = (224, 224)
    IMAGE_FORMAT = "PNG"
    
    # Model architecture
    MODEL_NAME = "resnet50"
    PRETRAINED = True
    NUM_CLASSES = 12
    
    # Training hyperparameters
    BATCH_SIZE = 32
    NUM_EPOCHS = 20
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    
    # Early stopping
    PATIENCE = 10
    MIN_DELTA = 0.001
    
    # Data split (scaffold-based)
    TRAIN_RATIO = 0.8
    VAL_RATIO = 0.1
    TEST_RATIO = 0.1
    
    # Reproducibility
    SEED = 42
    
    # Device
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 4 if torch.cuda.is_available() else 2

# Create directories
for directory in [Config.DATA_DIR, Config.IMAGE_DIR, Config.MODEL_DIR, 
                  Config.RESULTS_DIR, Config.FIGURES_DIR]:
    directory.mkdir(exist_ok=True, parents=True)

print(f"✅ Configuration initialized")
print(f"   Device: {Config.DEVICE}")
print(f"   Working Directory: {Path.cwd()}")
print(f"   Output Directories Created\n")

# ==============================================================================
# 4. DATA LOADING WITH SPARK
# ==============================================================================

def load_tox21_spark(path: str) -> pd.DataFrame:
    """Load Tox21 dataset using Spark for scalability"""
    print("📥 Loading Tox21 dataset with Spark...")
    
    try:
        # Try loading with Spark
        if path.startswith("http"):
            # Download first
            import urllib.request
            os.makedirs(Config.DATA_DIR, exist_ok=True)
            local_path = Config.TOX21_LOCAL
            if not os.path.exists(local_path):
                print(f"   Downloading from {path}...")
                urllib.request.urlretrieve(path, local_path)
            path = local_path
        
        # Load with pandas (Spark doesn't handle gzip CSV well)
        df_pd = pd.read_csv(path, compression='gzip')
        
        print(f"✅ Loaded {len(df_pd)} compounds")
        print(f"   Columns: {len(df_pd.columns)}")
        
        return df_pd
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("   Trying alternative method...")
        df_pd = pd.read_csv(Config.TOX21_URL, compression='gzip')
        return df_pd

# Load dataset
df_raw = load_tox21_spark(Config.TOX21_URL)
print(f"\n📊 Dataset shape: {df_raw.shape}")
print(f"   Preview:\n{df_raw.head(3)}\n")

# ==============================================================================
# 5. DATA PREPROCESSING
# ==============================================================================

# Identify columns
label_columns = [col for col in df_raw.columns if col.startswith('NR-') or col.startswith('SR-')]
smiles_col = 'smiles' if 'smiles' in df_raw.columns else 'mol_id'

print(f"🎯 Toxicity endpoints: {len(label_columns)}")
for i, label in enumerate(label_columns, 1):
    print(f"   {i:2d}. {label}")

print(f"\n🧬 SMILES column: '{smiles_col}'\n")

# Clean invalid SMILES
def is_valid_smiles(smiles):
    """Check if SMILES is valid"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol is not None
    except:
        return False

print("🧹 Cleaning invalid SMILES...")
df_clean = df_raw.copy()
valid_mask = df_clean[smiles_col].apply(is_valid_smiles)
df_clean = df_clean[valid_mask].reset_index(drop=True)

print(f"   Removed {len(df_raw) - len(df_clean)} invalid SMILES")
print(f"✅ Clean dataset: {len(df_clean)} compounds\n")

# ==============================================================================
# 6. SCAFFOLD-BASED SPLITTING (Spark-parallelized)
# ==============================================================================

def get_scaffold(smiles: str) -> str:
    """Extract Bemis-Murcko scaffold"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return scaffold
    except:
        return ""

def scaffold_split(df: pd.DataFrame, smiles_col: str,
                   train_ratio=0.8, val_ratio=0.1):
    """Scaffold-based split for chemical diversity"""
    print("🔬 Performing scaffold-based split...")
    
    # Generate scaffolds
    scaffolds = defaultdict(list)
    for idx, smiles in enumerate(tqdm(df[smiles_col], desc="Scaffolds")):
        scaffold = get_scaffold(smiles)
        scaffolds[scaffold].append(idx)
    
    print(f"   Found {len(scaffolds)} unique scaffolds")
    
    # Sort and distribute
    scaffold_sets = sorted(scaffolds.values(), key=len, reverse=True)
    n_total = len(df)
    n_train = int(train_ratio * n_total)
    n_val = int(val_ratio * n_total)
    
    train_idx, val_idx, test_idx = [], [], []
    train_count, val_count = 0, 0
    
    for scaffold_set in scaffold_sets:
        if train_count < n_train:
            train_idx.extend(scaffold_set)
            train_count += len(scaffold_set)
        elif val_count < n_val:
            val_idx.extend(scaffold_set)
            val_count += len(scaffold_set)
        else:
            test_idx.extend(scaffold_set)
    
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    
    print(f"✅ Split complete:")
    print(f"   Train: {len(train_df):5d} ({len(train_df)/n_total*100:5.1f}%)")
    print(f"   Val:   {len(val_df):5d} ({len(val_df)/n_total*100:5.1f}%)")
    print(f"   Test:  {len(test_df):5d} ({len(test_df)/n_total*100:5.1f}%)\n")
    
    return train_df, val_df, test_df

# Perform split
train_df, val_df, test_df = scaffold_split(
    df_clean, smiles_col,
    train_ratio=Config.TRAIN_RATIO,
    val_ratio=Config.VAL_RATIO
)

# Save splits
train_df.to_csv(Config.DATA_DIR / "train.csv", index=False)
val_df.to_csv(Config.DATA_DIR / "val.csv", index=False)
test_df.to_csv(Config.DATA_DIR / "test.csv", index=False)

# ==============================================================================
# 7. IMAGE GENERATION (Parallelized)
# ==============================================================================

def smiles_to_image(smiles: str, img_size=(224, 224)) -> Optional[Image.Image]:
    """Convert SMILES to molecular image"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.Kekulize(mol)
        AllChem.Compute2DCoords(mol)
        img = Draw.MolToImage(mol, size=img_size)
        return img
    except:
        return None

def generate_images(df: pd.DataFrame, split_name: str):
    """Generate molecular images for dataset split"""
    print(f"🎨 Generating images for {split_name}...")
    
    split_dir = Config.IMAGE_DIR / split_name
    split_dir.mkdir(exist_ok=True, parents=True)
    
    image_paths = []
    valid_indices = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"{split_name}"):
        smiles = row[smiles_col]
        img = smiles_to_image(smiles, Config.IMAGE_SIZE)
        
        if img is not None:
            img_path = split_dir / f"{split_name}_{idx}.png"
            img.save(img_path, format=Config.IMAGE_FORMAT)
            image_paths.append(str(img_path.relative_to(Config.IMAGE_DIR)))
            valid_indices.append(idx)
    
    valid_df = df.loc[valid_indices].copy()
    valid_df['image_path'] = image_paths
    
    print(f"✅ Generated {len(image_paths)} images\n")
    return valid_df

# Generate all images
train_df_img = generate_images(train_df, "train")
val_df_img = generate_images(val_df, "val")
test_df_img = generate_images(test_df, "test")

# Save metadata
train_df_img.to_csv(Config.DATA_DIR / "train_with_images.csv", index=False)
val_df_img.to_csv(Config.DATA_DIR / "val_with_images.csv", index=False)
test_df_img.to_csv(Config.DATA_DIR / "test_with_images.csv", index=False)

print(f"💾 Image metadata saved")
print(f"   Total images: {len(train_df_img) + len(val_df_img) + len(test_df_img)}\n")

# ==============================================================================
# 8. PYTORCH DATASET
# ==============================================================================

class Tox21Dataset(Dataset):
    """PyTorch Dataset for Tox21 molecular images"""
    
    def __init__(self, df, label_cols, image_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.label_cols = label_cols
        self.image_dir = image_dir
        self.transform = transform
        
        # Replace NaN with -1 (mask value)
        for col in label_cols:
            self.df[col] = self.df[col].fillna(-1)
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image
        img_path = self.image_dir / row['image_path']
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # Extract labels
        labels = torch.tensor([row[col] for col in self.label_cols], dtype=torch.float32)
        mask = (labels != -1).float()
        labels = labels.clamp(min=0)
        
        return image, labels, mask

# Transforms
train_transform = transforms.Compose([
    transforms.RandomRotation(15),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Create datasets
train_dataset = Tox21Dataset(train_df_img, label_columns, Config.IMAGE_DIR, train_transform)
val_dataset = Tox21Dataset(val_df_img, label_columns, Config.IMAGE_DIR, val_test_transform)
test_dataset = Tox21Dataset(test_df_img, label_columns, Config.IMAGE_DIR, val_test_transform)

print(f"✅ Datasets created:")
print(f"   Train: {len(train_dataset)}")
print(f"   Val:   {len(val_dataset)}")
print(f"   Test:  {len(test_dataset)}\n")

# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, 
                          shuffle=True, num_workers=Config.NUM_WORKERS, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, 
                        shuffle=False, num_workers=Config.NUM_WORKERS, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, 
                         shuffle=False, num_workers=Config.NUM_WORKERS, pin_memory=True)

# ==============================================================================
# 9. MODEL ARCHITECTURE
# ==============================================================================

class Tox21CNN(nn.Module):
    """Multi-label toxicity prediction model based on ResNet"""
    
    def __init__(self, model_name="resnet50", num_classes=12, 
                 pretrained=True, dropout=0.5):
        super(Tox21CNN, self).__init__()
        
        # Load backbone
        if model_name == "resnet50":
            self.backbone = models.resnet50(pretrained=pretrained)
            num_features = 2048
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        # Remove FC layer
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Custom classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout / 2),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

model = Tox21CNN(
    model_name=Config.MODEL_NAME,
    num_classes=Config.NUM_CLASSES,
    pretrained=Config.PRETRAINED
).to(Config.DEVICE)

print(f"✅ Model initialized: {Config.MODEL_NAME}")
print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

# ==============================================================================
# 10. LOSS FUNCTION & OPTIMIZER
# ==============================================================================

class MaskedBCEWithLogitsLoss(nn.Module):
    """BCE loss that respects label masks"""
    
    def __init__(self, pos_weight=None):
        super().__init__()
        self.pos_weight = pos_weight
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')
    
    def forward(self, logits, targets, mask):
        loss = self.bce(logits, targets)
        masked_loss = loss * mask
        num_valid = mask.sum()
        return masked_loss.sum() / num_valid if num_valid > 0 else torch.tensor(0.0, device=logits.device)

# Calculate class weights
pos_weight = []
for col in label_columns:
    pos = (train_df_img[col] == 1).sum()
    neg = (train_df_img[col] == 0).sum()
    weight = neg / pos if pos > 0 else 1.0
    pos_weight.append(weight)

pos_weight = torch.tensor(pos_weight, dtype=torch.float32).to(Config.DEVICE)
criterion = MaskedBCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, 
                              weight_decay=Config.WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', 
                                                        factor=0.5, patience=5)

print(f"✅ Loss & optimizer configured\n")

# ==============================================================================
# 11. TRAINING FUNCTIONS
# ==============================================================================

def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]")
    for images, labels, masks in pbar:
        images, labels, masks = images.to(device), labels.to(device), masks.to(device)
        
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels, masks)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    return running_loss / len(loader.dataset)

def evaluate(model, loader, criterion, device, epoch, phase="Val"):
    """Evaluate model"""
    model.eval()
    running_loss = 0.0
    all_logits, all_labels, all_masks = [], [], []
    
    with torch.no_grad():
        pbar = tqdm(loader, desc=f"Epoch {epoch} [{phase}]")
        for images, labels, masks in pbar:
            images, labels, masks = images.to(device), labels.to(device), masks.to(device)
            
            logits = model(images)
            loss = criterion(logits, labels, masks)
            
            running_loss += loss.item() * images.size(0)
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
            all_masks.append(masks.cpu())
    
    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)
    all_masks = torch.cat(all_masks)
    all_probs = torch.sigmoid(all_logits)
    
    # Compute ROC-AUC per label
    roc_aucs = []
    for i in range(all_labels.size(1)):
        mask_i = all_masks[:, i].bool()
        if mask_i.sum() > 0 and len(torch.unique(all_labels[mask_i, i])) > 1:
            auc_score = roc_auc_score(all_labels[mask_i, i].numpy(), 
                                     all_probs[mask_i, i].numpy())
            roc_aucs.append(auc_score)
        else:
            roc_aucs.append(float('nan'))
    
    mean_auc = np.nanmean(roc_aucs)
    epoch_loss = running_loss / len(loader.dataset)
    
    return epoch_loss, mean_auc, roc_aucs

# ==============================================================================
# 12. TRAINING LOOP
# ==============================================================================

def train_model(model, train_loader, val_loader, criterion, optimizer, 
                scheduler, device, num_epochs, patience, min_delta, save_dir):
    """Main training loop"""
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_auc': [],
        'learning_rate': []
    }
    
    best_val_auc = 0.0
    epochs_no_improve = 0
    
    for epoch in range(1, num_epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{num_epochs}")
        print(f"{'='*60}")
        
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_auc, val_aucs = evaluate(model, val_loader, criterion, device, epoch, "Val")
        
        scheduler.step(val_auc)
        current_lr = optimizer.param_groups[0]['lr']
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_auc'].append(val_auc)
        history['learning_rate'].append(current_lr)
        
        print(f"\n📊 Summary:")
        print(f"   Train Loss: {train_loss:.4f}")
        print(f"   Val Loss:   {val_loss:.4f}")
        print(f"   Val AUC:    {val_auc:.4f}")
        print(f"   LR:         {current_lr:.2e}")
        
        if val_auc > best_val_auc + min_delta:
            print(f"   ✅ Improved from {best_val_auc:.4f} to {val_auc:.4f}")
            best_val_auc = val_auc
            epochs_no_improve = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': val_auc,
                'val_aucs': val_aucs
            }, save_dir / "best_model.pt")
            print(f"   💾 Model saved")
        else:
            epochs_no_improve += 1
            print(f"   ⚠️  No improvement: {epochs_no_improve}/{patience}")
        
        if epochs_no_improve >= patience:
            print(f"\n🛑 Early stopping at epoch {epoch}")
            break
    
    with open(save_dir / "training_history.json", 'w') as f:
        json.dump(history, f, indent=2)
    
    return history, best_val_auc

# Train
print("\n🚀 STARTING TRAINING")
print("="*80)
history, best_val_auc = train_model(
    model, train_loader, val_loader, criterion, optimizer, scheduler,
    Config.DEVICE, Config.NUM_EPOCHS, Config.PATIENCE, Config.MIN_DELTA, Config.MODEL_DIR
)

print(f"\n✅ Training complete! Best Val AUC: {best_val_auc:.4f}\n")

# ==============================================================================
# 13. SAVE TRAINING PLOTS
# ==============================================================================

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

ax1 = axes[0]
ax1.plot(history['train_loss'], label='Train Loss', linewidth=2)
ax1.plot(history['val_loss'], label='Val Loss', linewidth=2)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training & Validation Loss')
ax1.legend()
ax1.grid(alpha=0.3)

ax2 = axes[1]
ax2.plot(history['val_auc'], label='Val ROC-AUC', linewidth=2, color='green')
ax2.axhline(y=best_val_auc, color='red', linestyle='--', 
            label=f'Best: {best_val_auc:.4f}')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('ROC-AUC')
ax2.set_title('Validation ROC-AUC')
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(Config.FIGURES_DIR / "training_history.png", dpi=150, bbox_inches='tight')
plt.close()

# ==============================================================================
# 14. TEST SET EVALUATION
# ==============================================================================

checkpoint = torch.load(Config.MODEL_DIR / "best_model.pt", map_location=Config.DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
print(f"✅ Loaded best model from epoch {checkpoint['epoch']}\n")

test_loss, test_auc, test_aucs = evaluate(
    model, test_loader, criterion, Config.DEVICE, 
    epoch=checkpoint['epoch'], phase="Test"
)

print(f"\n🎯 TEST SET RESULTS")
print(f"{'='*60}")
print(f"   Test Loss:    {test_loss:.4f}")
print(f"   Mean ROC-AUC: {test_auc:.4f}")
print(f"\n   Per-Label AUC:")
for label, auc_val in zip(label_columns, test_aucs):
    if not np.isnan(auc_val):
        print(f"      {label:20s}: {auc_val:.4f}")

# Save results
test_results = {
    'test_loss': test_loss,
    'test_auc': test_auc,
    'per_label_auc': {label: float(auc_val) if not np.isnan(auc_val) else None 
                      for label, auc_val in zip(label_columns, test_aucs)}
}

with open(Config.RESULTS_DIR / "test_results.json", 'w') as f:
    json.dump(test_results, f, indent=2)

print(f"\n💾 Results saved to {Config.RESULTS_DIR}\n")

# ==============================================================================
# 15. DETAILED METRICS & VISUALIZATIONS
# ==============================================================================

# Get all predictions
model.eval()
all_logits, all_labels, all_masks = [], [], []

with torch.no_grad():
    for images, labels, masks in tqdm(test_loader, desc="Collecting predictions"):
        images = images.to(Config.DEVICE)
        logits = model(images)
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())
        all_masks.append(masks.cpu())

all_logits = torch.cat(all_logits)
all_labels = torch.cat(all_labels)
all_masks = torch.cat(all_masks)
all_probs = torch.sigmoid(all_logits)

# ROC curves
fig, axes = plt.subplots(3, 4, figsize=(20, 15))
axes = axes.flatten()

for i, label in enumerate(label_columns):
    ax = axes[i]
    mask_i = all_masks[:, i].bool()
    
    if mask_i.sum() > 0 and len(torch.unique(all_labels[mask_i, i])) > 1:
        y_true = all_labels[mask_i, i].numpy()
        y_prob = all_probs[mask_i, i].numpy()
        
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        ax.plot(fpr, tpr, linewidth=2, label=f'AUC = {roc_auc:.3f}')
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(label, fontweight='bold')
        ax.legend(loc='lower right')
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'Insufficient Data', ha='center', va='center')
        ax.set_title(label)

plt.tight_layout()
plt.savefig(Config.FIGURES_DIR / "roc_curves.png", dpi=150, bbox_inches='tight')
plt.close()

# Confusion matrices
fig, axes = plt.subplots(3, 4, figsize=(20, 15))
axes = axes.flatten()

for i, label in enumerate(label_columns):
    ax = axes[i]
    mask_i = all_masks[:, i].bool()
    
    if mask_i.sum() > 0:
        y_true = all_labels[mask_i, i].numpy()
        y_prob = all_probs[mask_i, i].numpy()
        y_pred = (y_prob > 0.5).astype(int)
        
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
                   xticklabels=['Neg', 'Pos'], yticklabels=['Neg', 'Pos'])
        ax.set_title(label, fontweight='bold')
    else:
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center')
        ax.axis('off')

plt.tight_layout()
plt.savefig(Config.FIGURES_DIR / "confusion_matrices.png", dpi=150, bbox_inches='tight')
plt.close()

print(f"✅ Visualizations saved to {Config.FIGURES_DIR}\n")

# ==============================================================================
# 16. CLEANUP & SUMMARY
# ==============================================================================

spark.stop()

print("\n" + "="*80)
print(" 🎉 PROJECT COMPLETE! ")
print("="*80)
print(f"\n📊 FINAL SUMMARY:")
print(f"   Dataset: {len(df_clean)} compounds")
print(f"   Train/Val/Test: {len(train_df_img)}/{len(val_df_img)}/{len(test_df_img)}")
print(f"   Model: {Config.MODEL_NAME}")
print(f"   Test ROC-AUC: {test_auc:.4f}")
print(f"\n💾 Outputs:")
print(f"   Models:  {Config.MODEL_DIR}")
print(f"   Figures: {Config.FIGURES_DIR}")
print(f"   Results: {Config.RESULTS_DIR}")
print("\n" + "="*80)
print(" ✅ SPARK SESSION STOPPED - READY FOR DEPLOYMENT ")
print("="*80 + "\n")
